# Copyright 2026 DeepMind Technologies Limited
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

"""L-mode edge kinetic profile model parameterized by beta_poloidal_prime."""

import dataclasses
import enum
from typing import override

import jax
import jax.numpy as jnp
from torax._src import array_typing
from torax._src import constants
from torax._src import math_utils
from torax._src.config import runtime_params as runtime_params_lib
from torax._src.core_profiles import core_profiles as core_profiles_lib
from torax._src.geometry import geometry
from torax._src.internal_boundary_conditions import base_model
from torax._src.internal_boundary_conditions import internal_boundary_conditions
from torax._src.internal_boundary_conditions import runtime_params as ibc_runtime_params
from torax._src.physics import psi_calculations
from torax._src.sources import core_sources as core_sources_lib

# pylint: disable=invalid-name


@enum.unique
class Mode(enum.StrEnum):
  """Controls how beta_poloidal_prime is determined in the edge region.

  Attributes:
    CONSTANT: Uses the prescribed beta_poloidal_prime directly.
    POWER_DEPENDENT: Scales beta_poloidal_prime smoothly with the power crossing
      the separatrix (P_SOL) from beta_poloidal_prime_min at zero power to
      beta_poloidal_prime at high power, mocking the behaviour of L-mode
      non-stiff edge profiles.
  """

  CONSTANT = 'constant'
  POWER_DEPENDENT = 'power_dependent'


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class RuntimeParams(ibc_runtime_params.RuntimeParams):
  """Runtime parameters for the beta_poloidal_prime IBC model.

  Attributes:
    rho_norm_edge: Normalized radial coordinate (rho_norm) where the edge model
      starts.
    beta_poloidal_prime: Critical poloidal beta gradient with respect to
      normalized poloidal flux, -d(beta_pol) / d(psi_norm), in the edge region.
      In POWER_DEPENDENT mode, this serves as the asymptotic upper value at high
      P_SOL.
    T_i_T_e_ratio: Ratio of ion to electron temperature (T_i / T_e) in the edge.
    n_e_edge: Target electron density at rho_norm_edge. In units of m^-3 if
      n_e_is_f_GW is False, or in Greenwald fraction if n_e_is_f_GW is True.
      Mutually exclusive with n_e_edge_multiplier.
    n_e_edge_multiplier: Multiplier applied to the right boundary condition
      density (n_e_right_bc) to set the target electron density at
      rho_norm_edge. Mutually exclusive with n_e_edge.
    n_e_is_f_GW: Whether n_e_edge is provided in units of Greenwald fraction.
    mode: Mode for determining the effective beta_poloidal_prime.
    beta_poloidal_prime_min: Minimum poloidal beta gradient at P_SOL <= 0 when
      mode is POWER_DEPENDENT. The default of 0.2 reflects typical low-power
      (ohmic) L-mode edge normalized pressure gradients.
    P_SOL_scaling: Characteristic power crossing the separatrix [W] for the
      transition from beta_poloidal_prime_min to beta_poloidal_prime when mode
      is POWER_DEPENDENT. P_SOL_scaling sets the knee of the power scaling
      curve, so that a scaled P_SOL of 1 is approximately where
      beta_poloidal_prime saturates.
  """

  rho_norm_edge: array_typing.FloatScalar
  beta_poloidal_prime: array_typing.FloatScalar
  T_i_T_e_ratio: array_typing.FloatScalar
  n_e_edge: array_typing.FloatScalar | None = None
  n_e_edge_multiplier: array_typing.FloatScalar | None = None
  n_e_is_f_GW: bool = jax.tree.static(default=False)
  mode: Mode = jax.tree.static(default=Mode.CONSTANT)
  beta_poloidal_prime_min: array_typing.FloatScalar = 0.2
  P_SOL_scaling: array_typing.FloatScalar | None = None


def _calculate_power_dependent_beta_poloidal_prime(
    P_SOL: array_typing.FloatScalar,
    P_SOL_scaling: array_typing.FloatScalar,
    beta_poloidal_prime_min: array_typing.FloatScalar,
    beta_poloidal_prime: array_typing.FloatScalar,
) -> jax.Array:
  """Calculates effective beta_poloidal_prime from P_SOL."""
  normalized_P_SOL = jnp.maximum(P_SOL, 0.0) / P_SOL_scaling
  # Set a desired beta_poloidal_prime scaling with normalized P_SOL.
  # This was hand-designed to mimic expected L-mode edge profiles, but
  # much more could be done to set a curve with better physical grounding.
  # The desiderata were:
  #  - beta_poloidal_prime_min at P_SOL = 0
  #  - beta_poloidal_prime at P_SOL >> P_SOL_scaling
  #  - Smooth transition between the two.
  #  - "Significant" derivative in beta_poloidal_prime at P_SOL = 0.
  #  - Positive second derivative throughout "most" of the transition.
  #  - Sharp saturation to beta_poloidal_prime at P_SOL = P_SOL_scaling.
  # Within these desiderata, the choice of the curve and numeric constants
  # was chosen to seem reasonable.

  # Build a quadratic to give smooth transition with positive curvature
  # and non-zero slope at P_SOL = 0. Normalize the curve so that it
  # passes through (1, 1) (scaled P_SOL, normalized beta_poloidal_prime).
  bpp_growth = (normalized_P_SOL**2 + 0.3 * normalized_P_SOL) / 1.3
  # Use a softmin with a large exponent to sharply transition from the
  # quadratic growth to a saturated value.
  softmin_exponent = 15.0
  # Clever computational formula to avoid NaN gradients near zero, and prevent
  # overflow.
  bpp_growth = jnp.minimum(bpp_growth, 10.0)
  bpp_fraction = bpp_growth * (1.0 + bpp_growth**softmin_exponent) ** (
      -1.0 / softmin_exponent
  )
  return jnp.asarray(
      beta_poloidal_prime_min
      + (beta_poloidal_prime - beta_poloidal_prime_min) * bpp_fraction
  )


@dataclasses.dataclass(frozen=True, eq=False)
class BetaPoloidalPrimeIBCModel(base_model.InternalBoundaryConditionModel):
  """L-mode edge profile model parameterized by critical beta_poloidal_prime.

  The model parameterizes L-mode edge kinetic profiles by assuming a critical
  poloidal beta gradient with respect to normalized poloidal flux (motivated by
  empirical observations of critical edge pressure gradients, e.g. B. LaBombard
  et al., Phys. Plasmas 15 (2008) 056106):
    beta_pol' = -d(beta_pol) / d(psi_norm)

  In POWER_DEPENDENT mode, the normalized P_SOL maps to a normalized gradient
  factor from a smooth min and a quadratic.

  Integrating inward from the separatrix (where 1 - psi_norm = 0):
    beta_pol(psi_norm) = beta_pol_sep + beta_pol' * (1 - psi_norm)

  The local total pressure is reconstructed from beta_pol and local B_pol^2:
    p_total = beta_pol * B_pol^2 / (2 * mu_0)

  After subtracting the fast ion pressure to isolate the thermal pressure, the
  electron and ion temperature profiles are derived using the prescribed
  density profile and T_i / T_e ratio.
  """

  @override
  def get_active_cell_mask(
      self,
      runtime_params: runtime_params_lib.RuntimeParams,
      geo: geometry.Geometry,
  ) -> array_typing.BoolVectorCell:
    params = runtime_params.profile_conditions.internal_boundary_conditions
    assert isinstance(params, RuntimeParams), (
        'Expected params to be beta_poloidal_prime.RuntimeParams, got'
        f' {type(params)}.'
    )
    return geo.rho_norm >= params.rho_norm_edge

  def __call__(
      self,
      runtime_params: runtime_params_lib.RuntimeParams,
      geo: geometry.Geometry,
      core_profiles: core_profiles_lib.CoreProfiles,
      source_profiles: core_sources_lib.CoreSources,
  ) -> internal_boundary_conditions.InternalBoundaryConditions:
    """Evaluates edge kinetic profiles (T_e, T_i, n_e) from beta_poloidal_prime.

    Args:
      runtime_params: Runtime parameters containing the beta_poloidal_prime IBC
        configuration.
      geo: Magnetic geometry of the torus.
      core_profiles: Core plasma state profiles.
      source_profiles: Core source profiles, used when mode is POWER_DEPENDENT
        to compute P_SOL.

    Returns:
      Active InternalBoundaryConditions with T_e, T_i, and n_e profiles masked
      to the edge region (geo.rho_norm >= params.rho_norm_edge).
    """
    params = runtime_params.profile_conditions.internal_boundary_conditions
    assert isinstance(params, RuntimeParams), (
        'Expected params to be beta_poloidal_prime.RuntimeParams, got'
        f' {type(params)}.'
    )

    psi_norm_cell = core_profiles.psi_norm

    # Map the edge model boundary location rho_norm_edge to psi_norm_edge.
    psi_norm_edge = jnp.interp(
        params.rho_norm_edge, geo.rho_face_norm, core_profiles.psi_norm_face
    )
    edge_mask = self.get_active_cell_mask(runtime_params, geo)

    if params.n_e_edge_multiplier is not None:
      n_e_edge = (
          params.n_e_edge_multiplier
          * core_profiles.kinetic.n_e.right_face_value
      )
    else:
      assert (
          params.n_e_edge is not None
      ), 'Expected either n_e_edge or n_e_edge_multiplier to be set.'
      if params.n_e_is_f_GW:
        nGW = (
            runtime_params.profile_conditions.I_p
            / 1e6
            / (jnp.pi * geo.a_minor**2)
            * 1e20
        )
        n_e_edge = params.n_e_edge * nGW
      else:
        n_e_edge = params.n_e_edge

    # Linearly interpolate n_e in normalized poloidal flux between n_e_edge
    # (at psi_norm_edge) and n_e.right_face_value (at psi_norm = 1.0).
    edge_flux_frac = jnp.clip(
        (psi_norm_cell - psi_norm_edge)
        / (1.0 - psi_norm_edge + constants.CONSTANTS.eps),
        0.0,
        1.0,
    )
    n_e_edge_profile = (
        n_e_edge
        + (core_profiles.kinetic.n_e.right_face_value - n_e_edge)
        * edge_flux_frac
    )
    n_e_target = jnp.where(edge_mask, n_e_edge_profile, 0.0)

    bpol2_face = psi_calculations.calc_bpol_squared(
        geo, core_profiles.poloidal_flux.psi
    )
    bpol2_cell = geometry.face_to_cell(bpol2_face)
    bpol2_sep = bpol2_face[-1]
    p_total_sep = core_profiles.pressure_total.right_face_value
    beta_pol_sep = p_total_sep / (
        bpol2_sep / (2.0 * constants.CONSTANTS.mu_0) + constants.CONSTANTS.eps
    )

    match params.mode:
      case Mode.CONSTANT:
        beta_poloidal_prime = params.beta_poloidal_prime
      case Mode.POWER_DEPENDENT:
        assert params.P_SOL_scaling is not None
        P_SOL = math_utils.cell_integration(
            source_profiles.total_sources('power_density_e', geo)
            + source_profiles.total_sources('power_density_i', geo),
            geo,
        )
        beta_poloidal_prime = _calculate_power_dependent_beta_poloidal_prime(
            P_SOL=P_SOL,
            P_SOL_scaling=params.P_SOL_scaling,
            beta_poloidal_prime_min=params.beta_poloidal_prime_min,
            beta_poloidal_prime=params.beta_poloidal_prime,
        )

    beta_pol_local_cell = beta_pol_sep + beta_poloidal_prime * (
        1.0 - psi_norm_cell
    )
    p_total_cell = beta_pol_local_cell * (
        bpol2_cell / (2.0 * constants.CONSTANTS.mu_0) + constants.CONSTANTS.eps
    )

    p_thermal_cell = p_total_cell - core_profiles.pressure_fast_i.value

    # Assuming T_i = T_imp,
    # p_thermal = n_e * T_e * (1 + (T_i / T_e) * (n_i + n_imp) / n_e).
    n_i_n_e_ratio = (
        core_profiles.kinetic.n_i.value
        + core_profiles.n_impurity_total_thermal.value
    ) / (core_profiles.kinetic.n_e.value + constants.CONSTANTS.eps)

    T_e_edge_profile = p_thermal_cell / (
        constants.CONSTANTS.keV_to_J
        * n_e_edge_profile
        * (1.0 + params.T_i_T_e_ratio * n_i_n_e_ratio)
        + constants.CONSTANTS.eps
    )
    T_i_edge_profile = params.T_i_T_e_ratio * T_e_edge_profile

    T_e_target = jnp.where(edge_mask, T_e_edge_profile, 0.0)
    T_i_target = jnp.where(edge_mask, T_i_edge_profile, 0.0)

    return internal_boundary_conditions.InternalBoundaryConditions(
        T_i=T_i_target,
        T_e=T_e_target,
        n_e=n_e_target,
    )
