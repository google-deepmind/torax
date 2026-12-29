# Copyright 2024 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# pylint: disable=invalid-name

"""Cyclotron radiation heat sink for electron heat equation.."""

import dataclasses
from typing import Annotated, ClassVar, Literal, Self

import chex
import jax
from jax import numpy as jnp
import pydantic
from torax._src import array_typing
from torax._src import constants
from torax._src import jax_utils
from torax._src import math_utils
from torax._src.config import runtime_params as runtime_params_lib
from torax._src.core_profiles import solver_profiles as solver_profiles_lib
from torax._src.geometry import geometry
from torax._src.sources import base
from torax._src.sources import core_sources
from torax._src.sources import runtime_params as sources_runtime_params_lib
from torax._src.sources import source
from torax._src.sources import source_state as source_state_lib
from torax._src.torax_pydantic import torax_pydantic


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class RuntimeParams(sources_runtime_params_lib.RuntimeParams):
  wall_reflection_coeff: array_typing.FloatScalar
  beta_min: float = jax.tree.static()
  beta_max: float = jax.tree.static()
  beta_grid_size: int = jax.tree.static()


def _alpha_closed_form(
    *,
    beta: array_typing.FloatScalar,
    rho_norm: array_typing.FloatVector,
    profile_data: array_typing.FloatVector,
    profile_edge_value: array_typing.FloatScalar,
) -> array_typing.FloatScalar:
  """Returns analytical closed form of alpha for parameterized profiles.

  See albajar_artaud for more details.

  We find alpha for the best fit for either the n_e_data or te_data to the
  parameterized functions:

  n_e = n_e_data[0]*(1 - rhonorm**2)**alpha
  te = (te_data[0] - te_edge)*(1 - rhonorm**beta)**alpha + te_edge

  Where n_e_edge = 0 above. The parameterizations are from the Albajar paper.

  The fit is from the magnetic axis to rhonorm=0.9, to avoid pedestal effects.

  We analytically solve for alpha by taking the derivative of the loss function
  with respect to alpha.

  Defining:
  T = (profile_data - profile_edge_data)/(profile_data[0] - profile_edge_data)

  The loss function is:
  loss = sum((log(T) -  alpha * log(1 - rhonorm**beta)) ** 2) / 2

  The solution is provided by setting d loss / d alpha = 0.

  Because the Albajar parameterization (F. Albajar et al., Nucl. Fusion 41, 665,
  2001, Eqs. 11-13) is only defined for peaked or flat profiles (alpha >= 0),
  differences from profile_edge_value are clamped to eps to avoid non-positive
  logarithm arguments, and the fitted alpha is clamped to >= 0.0 so flat,
  hollow, or inverted profiles fall back to the flat-profile limit (alpha = 0)
  without producing NaNs in the profile factor K.

  Args:
    beta: The beta parameter to use in the parameterized functions. For the
      density fit, this is always 2.
    rho_norm: Normalized toroidal flux coordinate.
    profile_data: The profile data to be fit (i.e. density or temperature).
    profile_edge_value: The value of profile data at the edge to use. This can't
      be taken from profile_data since there are different assumptions for the
      temperature and density fits.

  Returns:
    The non-negative alpha parameter being fit for either the density or
    temperature fits.
  """
  # Clamp differences from edge value to eps to keep log arguments positive.
  profile_data_norm = jnp.maximum(
      profile_data - profile_edge_value, constants.CONSTANTS.eps
  ) / jnp.maximum(profile_data[0] - profile_edge_value, constants.CONSTANTS.eps)
  # Exclude rho_norm <= 0 and rho_norm >= 0.9 with a safe interior dummy base
  # (0.5) so 0.0**beta never produces NaN tangents under forward/reverse AD.
  mask = (rho_norm > 0.0) & (rho_norm < 0.9)
  safe_rhonorm = jnp.where(mask, rho_norm, 0.5)
  log_term = jnp.where(mask, jnp.log1p(-(safe_rhonorm**beta)), 0.0)
  log_prof = jnp.where(mask, jnp.log(profile_data_norm), 0.0)

  num = jnp.sum(log_prof * log_term)
  den = jnp.sum(log_term**2)

  # Clamp alpha >= 0.0 for the peaked/flat Albajar parameterization.
  return jnp.maximum(num / den, 0.0)


def _loss_for_beta_t(
    beta_t: array_typing.FloatScalar,
    rho_norm: array_typing.FloatVector,
    te_data: array_typing.FloatVector,
) -> array_typing.FloatScalar:
  """Returns the loss function for the temperature fit for a given beta_t.

  The fit is from the magnetic axis to rhonorm=0.9, to avoid pedestal effects.
  alpha_t is calculated with an analytical closed form solution.

  Args:
    beta_t: The beta parameter to use in the parameterized functions.
    rho_norm: Normalized toroidal flux coordinate.
    te_data: The temperature data to be fit, assumed to be on the face grid.

  Returns:
    The loss function for the temperature fit for a given beta_t.
  """
  alpha_t = _alpha_closed_form(
      profile_data=te_data,
      profile_edge_value=te_data[-1],
      rho_norm=rho_norm,
      beta=beta_t,
  )
  return _te_loss_fn(
      alpha_t=alpha_t,
      beta_t=beta_t,
      rho_norm=rho_norm,
      te_data=te_data,
  )


def _te_pred_fn(
    *,
    alpha_t: array_typing.FloatScalar,
    beta_t: array_typing.FloatScalar,
    rho_norm: array_typing.FloatVector,
    te_data: array_typing.FloatVector,
) -> array_typing.FloatVector:
  return (te_data[0] - te_data[-1]) * (
      (1 - rho_norm**beta_t)
  ) ** alpha_t + te_data[-1]


def _te_loss_fn(
    *,
    alpha_t: array_typing.FloatScalar,
    beta_t: array_typing.FloatScalar,
    rho_norm: array_typing.FloatVector,
    te_data: array_typing.FloatVector,
) -> array_typing.FloatScalar:
  """Returns the loss function for the temperature fit.

  The fit is from the magnetic axis to rhonorm=0.9, to avoid pedestal effects.
  The pedestal will not extend to rhonorm=0.9. The choice of this value is from
  the Artaud paper.

  Args:
    alpha_t: The alpha parameter to use in the parameterized functions.
    beta_t: The beta parameter to use in the parameterized functions.
    rho_norm: Normalized toroidal flux coordinate.
    te_data: The temperature data to be fit, assumed to be on the face grid.

  Returns:
    The loss function for the temperature fit.
  """
  te_pred = _te_pred_fn(
      alpha_t=alpha_t,
      beta_t=beta_t,
      rho_norm=rho_norm,
      te_data=te_data,
  )
  mask = rho_norm < 0.9
  sliced_diff = jnp.where(mask, te_pred - te_data, 0.0)
  return jnp.sum(sliced_diff**2) / 2


def _solve_alpha_t_beta_t_grid_search(
    *,
    rho_norm: array_typing.FloatVector,
    te_data: array_typing.FloatVector,
    beta_scan_parameters: tuple[float, float, int],
) -> tuple[array_typing.FloatScalar, array_typing.FloatScalar]:
  """Returns alpha and beta parameters minimizing the temperature loss.

  Grid search is used for computational efficiency.

  Args:
    rho_norm: Normalized toroidal flux coordinate.
    te_data: The temperature data to be fit, assumed to be on the face grid.
    beta_scan_parameters: A tuple of (beta_min, beta_max, beta_grid_size)
      parameters for the grid search.

  Returns:
    The alpha and beta parameters that minimize the temperature loss function.
  """
  beta_t_trials = jnp.linspace(
      beta_scan_parameters[0],
      beta_scan_parameters[1],
      beta_scan_parameters[2],
  )

  # losses only feeds non-differentiable argmin; stop_gradient avoids computing
  # discarded tangents over all grid trials under forward-mode AD.
  losses = jax.vmap(_loss_for_beta_t, in_axes=(0, None, None))(
      jax.lax.stop_gradient(beta_t_trials),
      jax.lax.stop_gradient(rho_norm),
      jax.lax.stop_gradient(te_data),
  )
  min_index = jnp.argmin(jnp.array(losses, dtype=jax_utils.get_dtype()))
  best_beta_t = beta_t_trials[min_index]
  best_alpha_t = _alpha_closed_form(
      beta=best_beta_t,
      rho_norm=rho_norm,
      profile_data=te_data,
      profile_edge_value=te_data[-1],
  )
  return best_alpha_t, best_beta_t


@dataclasses.dataclass(kw_only=True, frozen=True, eq=False)
class CyclotronRadiationHeatSink(source.Source):
  """Cyclotron radiation heat sink for electron heat equation."""

  SOURCE_ID: ClassVar[str] = 'cyclotron_radiation'
  POPULATED_SOURCE_OUTPUTS: ClassVar[
      tuple[core_sources.PopulatedSourceOutput, ...]
  ] = (core_sources.PopulatedSourceOutput.POWER_DENSITY_E,)

  def _get_model_value(
      self,
      runtime_params: runtime_params_lib.RuntimeParams,
      geo: geometry.Geometry,
      solver_profiles: solver_profiles_lib.SolverProfiles,
      source_state: source_state_lib.SourceState,
  ) -> tuple[core_sources.SourceOutput, source_state_lib.SourceState]:
    """Calculates cyclotron radiation heat sink for electron heat equation.

    Total cyclotron radiation is from:
    F. Albajar et al 2001 Nucl. Fusion 41 665
    https://doi.org/10.1088/0029-5515/41/6/301

    Radial profile of the cyclotron radiation is from:
    J.F. Artaud et al 2018 Nucl. Fusion 58 105001
    https://doi.org/10.1088/1741-4326/aad5b1

    The alpha_n, alpha_T and beta_T parameters are calculated from best fits
    of the following electron density and temperature parameterization to the
    actual plasma data.

    n_e = n_e(0)*(1 - rhonorm**2)**alpha_n
    T_e = (T_e(0)-T_e(a))*(1 - rhonorm**beta_T)**alpha_T + T_e(a)

    Where we take a=0.9 in rhonorm space, and perform the best fit between
    0<rhonorm<0.9, to avoid pedestal effects.

    Args:
      runtime_params: A slice of runtime parameters.
      geo: The geometry object.
      solver_profiles: The core profiles object.
      source_state: Source state carried over from the previous timestep. Unused
        by this model and passed through unchanged.

    Returns:
      A tuple containing:
        - SourceOutput, with the power_density_e profile populated.
        - SourceState for this source.
    """
    source_params = runtime_params.sources[self.SOURCE_ID]
    assert isinstance(source_params, RuntimeParams)

    # Notation conventions based on the Albajar and Artaud papers
    # pylint: disable=invalid-name

    n_e20_face = jnp.asarray(solver_profiles.kinetic.n_e.face_value() / 1e20)
    n_e20_cell = solver_profiles.kinetic.n_e.value / 1e20
    te_face = jnp.asarray(solver_profiles.kinetic.T_e.face_value())

    # Dimensionless optical thickness parameter, on-axis:
    # Simplified form of omega_pe**2 / (c * omega_ce) where omega_pe is the
    # plasma frequency and omega_ce is the cyclotron frequency.
    p_a_0 = 6.04e3 * geo.a_minor * n_e20_face[0] / geo.B_0

    # Dimensionless correction term for aspect ratio (equation 15 in Albajar)
    G = 0.93 * (1 + 0.85 * jnp.exp(-0.82 * geo.R_major / geo.a_minor))

    # Calculate profile fit parameters
    alpha_n = _alpha_closed_form(
        beta=2.0,
        rho_norm=geo.rho_face_norm,
        profile_data=n_e20_face,
        profile_edge_value=0.0,
    )
    beta_scan_parameters = (
        source_params.beta_min,
        source_params.beta_max,
        source_params.beta_grid_size,
    )
    alpha_t, beta_t = _solve_alpha_t_beta_t_grid_search(
        rho_norm=geo.rho_face_norm,
        te_data=te_face,
        beta_scan_parameters=beta_scan_parameters,
    )

    # The "profile factor" (equation 13 in Albajar)
    K = (
        (alpha_n + 3.87 * alpha_t + 1.46) ** -0.79
        * (1.98 + alpha_t) ** 1.36
        * beta_t**2.14
        * (beta_t**1.53 + 1.87 * alpha_t - 0.16) ** -1.33
    )

    # Calculate power loss in [W]
    P_cycl_total = (
        3.84e-2
        * jnp.sqrt(1 - source_params.wall_reflection_coeff)
        * geo.R_major
        * geo.a_minor**1.38
        * geo.elongation_face[-1] ** 0.79
        * geo.B_0**2.62
        * n_e20_face[0] ** 0.38
        * te_face[0]
        * (16 + te_face[0]) ** 2.61
        * (1 + 0.12 * te_face[0] / p_a_0**0.41) ** -1.51
        * K
        * G
    )

    # Calculate the radial profile on the cell grid,
    # according to the Artaud formula (A.45)
    Q_cycl_shape = (
        geo.R_major_profile
        * geo.elongation**0.79
        * (geo.F / geo.R_major_profile) ** 2.62
        * n_e20_cell**0.38
        * solver_profiles.kinetic.T_e.value**3.61
    )

    # Scale the profile shape to match the total integrated power loss
    denom = math_utils.volume_integration(Q_cycl_shape, geo)
    rescaling_factor = P_cycl_total / denom
    Q_cycl = Q_cycl_shape * rescaling_factor

    return core_sources.SourceOutput(power_density_e=-Q_cycl), source_state  # pyrefly: ignore[unsupported-operation]


class CyclotronRadiationHeatSinkConfig(base.SourceConfigBase):
  """Cyclotron radiation heat sink for the electron heat equation.

  Attributes:
    model_name: Name of the cyclotron radiation model (`'albajar_artaud'`).
    wall_reflection_coeff: Machine-dependent dimensionless parameter
      corresponding to the fraction of cyclotron radiation reflected off the
      wall and re-absorbed by the plasma.
    beta_min: Lower bound of the grid search range `[beta_min, beta_max]` for
      the temperature profile shape parameter $beta_T$ in the Albajar
      parameterization.
    beta_max: Upper bound of the grid search range `[beta_min, beta_max]` for
      the temperature profile shape parameter $beta_T$ in the Albajar
      parameterization.
    beta_grid_size: Number of uniformly spaced grid points in `[beta_min,
      beta_max]` used to fit $beta_T$ in the Albajar temperature profile
      parameterization. Must be positive.
  """

  model_name: Annotated[
      Literal['albajar_artaud'], torax_pydantic.JAX_STATIC
  ] = 'albajar_artaud'
  wall_reflection_coeff: float = 0.9
  beta_min: Annotated[float, torax_pydantic.JAX_STATIC] = 0.5
  beta_max: Annotated[float, torax_pydantic.JAX_STATIC] = 8.0
  beta_grid_size: Annotated[pydantic.PositiveInt, torax_pydantic.JAX_STATIC] = (
      32
  )

  @pydantic.model_validator(mode='after')
  def _check_fields(self) -> Self:
    if not self.beta_min < self.beta_max:
      raise ValueError('beta_min must be less than beta_max.')
    return self

  def build_runtime_params(
      self,
      t: chex.Numeric,
  ) -> 'RuntimeParams':
    base_params = super().build_runtime_params(t)
    return RuntimeParams(
        **vars(base_params),
        wall_reflection_coeff=self.wall_reflection_coeff,
        beta_min=self.beta_min,
        beta_max=self.beta_max,
        beta_grid_size=self.beta_grid_size,
    )

  def build_source(self) -> CyclotronRadiationHeatSink:
    return CyclotronRadiationHeatSink()
