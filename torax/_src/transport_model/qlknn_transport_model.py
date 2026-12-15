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

"""A transport model that uses a QLKNN model."""

import dataclasses
import functools
import logging
import os
from typing import Final

import jax
from jax import numpy as jnp
from torax._src import array_typing
from torax._src import constants
from torax._src import jax_utils
from torax._src import math_utils
from torax._src.config import runtime_params as runtime_params_lib
from torax._src.core_profiles import core_profiles as core_profiles_lib
from torax._src.geometry import geometry
from torax._src.transport_model import base_qlknn_model
from torax._src.transport_model import qlknn_10d
from torax._src.transport_model import qlknn_model_wrapper
from torax._src.transport_model import qualikiz_based_transport_model
from torax._src.transport_model import runtime_params as transport_runtime_params_lib
from torax._src.transport_model import transport_coeffs
from torax._src.transport_model import transport_state as transport_state_lib


# pylint: disable=invalid-name
@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class RuntimeParams(qualikiz_based_transport_model.RuntimeParams):
  """Runtime parameters for QLKNN transport model."""

  include_ITG: bool
  include_TEM: bool
  include_ETG: bool
  ITG_flux_ratio_correction: float
  ETG_correction_factor: float
  clip_inputs: bool
  clip_margin: float
  shear_suppression_alpha: float
  output_mode_contributions: bool = jax.tree.static()


_EPSILON_NN: Final[float] = (
    1 / 3
)  # fixed inverse aspect ratio used to train QLKNN models


# Rotation rule constants.
# Defined in the van de Plassche 2020 paper.(https://arxiv.org/abs/1911.05617)
_C1: Final[float] = 0.13
_C2: Final[float] = 0.41
_C3: Final[float] = 0.09
_C4: Final[float] = 1.65

# Normalized ExB shear width over which the Waltz quench is softened.
_SHEAR_QUENCH_WIDTH: Final[float] = 0.3


# Memoize, but evict the old model if a new path is given.
@functools.lru_cache(maxsize=1)
def get_model(path: str, name: str) -> base_qlknn_model.BaseQLKNNModel:
  """Load the model."""
  try:
    if path:
      if not path.endswith('.qlknn'):
        logging.info('Loading QLKNN10D model from path %s.', path)
        return qlknn_10d.QLKNN10D(path, name)
      else:
        return qlknn_model_wrapper.QLKNNModelWrapper(path, name)
    elif name == qlknn_10d.QLKNN10D_NAME:
      raise ValueError(
          'To use QLKNN10D, please provide a path to the qlknn-hyper directory.'
      )
    return qlknn_model_wrapper.QLKNNModelWrapper(path, name)
  except FileNotFoundError as fnfe:
    raise FileNotFoundError(
        f'Failed to load model with path "{path}" and name "{name}". Check that'
        ' the path exists.'
    ) from fnfe


def _filter_model_output(
    model_output: base_qlknn_model.ModelOutput,
    include_ITG: bool,
    include_TEM: bool,
    include_ETG: bool,
) -> base_qlknn_model.ModelOutput:
  """Potentially filtering out some fluxes."""
  filter_map = {
      'qi_itg': include_ITG,
      'qe_itg': include_ITG,
      'pfe_itg': include_ITG,
      'qe_tem': include_TEM,
      'qi_tem': include_TEM,
      'pfe_tem': include_TEM,
      'qe_etg': include_ETG,
  }

  def filter_flux(flux_name: str, value: jax.Array) -> jax.Array:
    return jax.lax.cond(
        filter_map.get(flux_name, True),
        lambda: value,
        lambda: jnp.zeros_like(value),
    )

  return {k: filter_flux(k, v) for k, v in model_output.items()}


def clip_inputs(
    feature_scan: jax.Array,
    clip_margin: float,
    inputs_and_ranges: base_qlknn_model.InputsAndRanges,
) -> jax.Array:
  """Clip input values according to the training set limits + optional user-defined margin for qlknn."""
  for i, key in enumerate(inputs_and_ranges.keys()):
    bounds = inputs_and_ranges[key]
    # set min or max if present in the bounds dict
    min_val = bounds.get('min', -jnp.inf)
    max_val = bounds.get('max', jnp.inf)
    # increase/decrease bounds based on clip_margin
    min_val += jnp.where(
        jnp.isfinite(min_val), jnp.abs(min_val) * (1 - clip_margin), 0.0
    )
    max_val -= jnp.where(
        jnp.isfinite(max_val), jnp.abs(max_val) * (1 - clip_margin), 0.0
    )
    feature_scan = feature_scan.at[:, i].set(
        jnp.clip(
            feature_scan[:, i],
            min_val,
            max_val,
        )
    )
  return feature_scan


def _shear_quench_factor(raw_scaling: jax.Array, width: float) -> jax.Array:
  """Returns the softened Waltz quench factor for ITG and TEM fluxes.

  For the Waltz rule alone, `raw_scaling = 1 - s` with `s` the ExB shear
  normalized by `gamma_max`. The factor is

    F = raw_scaling                            for raw_scaling >= width,
    F = (raw_scaling + width)**2 / (4 * width) for |raw_scaling| < width,
    F = 0                                      for raw_scaling <= -width.

  This keeps the linear Waltz rule for `s <= 1 - width` and fades turbulence
  out quadratically over `s` in `[1 - width, 1 + width]` instead of quenching
  it at `s = 1`. `F` and its derivative are continuous.

  Args:
    raw_scaling: Unclipped Waltz and Victor scaling factor.
    width: Half-width of the quadratic transition in `raw_scaling`.

  Returns:
    Non-negative flux scaling factor.
  """
  return math_utils.smooth_lower_clip(raw_scaling, 0.0, margin=width)


def _maybe_apply_rotation_rule(
    model_output: base_qlknn_model.ModelOutput,
    qualikiz_inputs: qualikiz_based_transport_model.QualikizInputs,
    rotation_mode: qualikiz_based_transport_model.RotationMode,
    shear_suppression_alpha: float,
    geo: geometry.Geometry,
) -> base_qlknn_model.ModelOutput:
  """Apply combined rotation scaling factor to the model output.

  This function applies both shear suppression models:
  - Waltz rule to the poloidal/pressure contribution to gamma_E_GB:
    Waltz et al., PoP 1998 (https://doi.org/10.1063/1.872847)
  - Victor rule to the toroidal contribution to gamma_E_GB:
    Van de Plassche et al., PoP 2020 (https://doi.org/10.1063/1.5134126)

  The combined scaling factor is:
    scaling = 1 + f_waltz * |gamma_E_GB_poloidal_and_pressure| / gamma_max
                + f_victor * |gamma_E_GB_toroidal| / gamma_max

  Args:
    model_output: The raw model output from QLKNN.
    qualikiz_inputs: Prepared inputs for the quasilinear model.
    rotation_mode: Controls where the rotation rule is applied.
    shear_suppression_alpha: Alpha parameter for Waltz rule.
    geo: Geometry of the torus.

  Returns:
    Model output with rotation scaling applied to ITG and TEM modes.
  """
  if rotation_mode == qualikiz_based_transport_model.RotationMode.OFF:
    # Rotation is disabled. Do not apply the rotation rule.
    return model_output

  gamma_E_GB_pp = qualikiz_inputs.gamma_E_GB_poloidal_and_pressure
  gamma_E_GB_tor = qualikiz_inputs.gamma_E_GB_toroidal
  if rotation_mode == qualikiz_based_transport_model.RotationMode.HALF_RADIUS:
    # Only consider contribution from the outer half-radius.
    # We use a linear ramp-up between rho 0.4 and 0.6 to avoid a discontinuity.
    # jnp.interp uses constant extrapolation by default for values outside of
    # the interpolation range.
    scaling = jnp.interp(
        geo.rho_face_norm,
        jnp.array([0.4, 0.6], dtype=jax_utils.get_dtype()),
        jnp.array([0.0, 1.0], dtype=jax_utils.get_dtype()),
    )
    gamma_E_GB_pp = gamma_E_GB_pp * scaling
    gamma_E_GB_tor = gamma_E_GB_tor * scaling

  f_rot_waltz = -shear_suppression_alpha

  f_rot_victor = (
      _C1 * qualikiz_inputs.q
      + _C2 * qualikiz_inputs.smag
      + _C3 / (_EPSILON_NN * qualikiz_inputs.x)
      - _C4
  )

  lower_bound = 1e-4
  gamma_max = jnp.maximum(model_output['gamma_max'].squeeze(), lower_bound)

  raw_scaling = (
      1.0
      + f_rot_waltz * jnp.abs(gamma_E_GB_pp) / gamma_max
      + f_rot_victor * jnp.abs(gamma_E_GB_tor) / gamma_max
  )
  scaling_factor = _shear_quench_factor(raw_scaling, _SHEAR_QUENCH_WIDTH)
  # Add an extra dimension to match model outputs.
  scaling_factor = scaling_factor[..., jnp.newaxis]

  # Apply the scaling factor to ITG and TEM modes
  updated_model_output = dict(model_output)
  for flux in updated_model_output:
    if flux.endswith('_itg') or flux.endswith('_tem'):
      updated_model_output[flux] = scaling_factor * updated_model_output[flux]

      # Make tiny flux values exactly zero.
      # This effectively clamps gradients in the stability region. This
      # prevents the solver from "waking up" zero-flux modes with spurious or
      # unstable gradients.
      updated_model_output[flux] = jnp.where(
          jnp.abs(updated_model_output[flux]) < constants.CONSTANTS.eps,
          0.0,
          updated_model_output[flux],
      )

  return updated_model_output


@dataclasses.dataclass(frozen=True, eq=False)
class QLKNNTransportModel(
    qualikiz_based_transport_model.QualikizBasedTransportModel
):
  """Calculates turbulent transport coefficients."""

  path: str
  name: str

  def call_implementation(
      self,
      transport_runtime_params: (
          transport_runtime_params_lib.ComponentRuntimeParams
      ),
      runtime_params: runtime_params_lib.RuntimeParams,
      geo: geometry.Geometry,
      core_profiles: core_profiles_lib.CoreProfiles,
      two_point_mask: array_typing.BoolVectorFace,
      component_state: transport_state_lib.ComponentTransportState,
  ) -> tuple[
      transport_coeffs.TransportCoeffs,
      transport_state_lib.ComponentTransportState,
  ]:
    """Calculates several transport coefficients and state simultaneously.

    Args:
      transport_runtime_params: Input runtime parameters for this transport
        model.
      runtime_params: Input runtime parameters for all components of the
        simulation.
      geo: Geometry of the torus.
      core_profiles: Core plasma profiles.
      two_point_mask: Boolean mask on the face grid indicating where to use
        2-point central differencing instead of 3-point polynomial interpolation
        for gradients.
      component_state: Component transport state carried over from the previous
        timestep. Unused by this model and passed through unchanged.

    Returns:
      A tuple of (transport_coeffs, component_state), where transport_coeffs
      contains the transport coefficients and component_state is passed
      through unchanged.
    """
    # Required for pytype
    assert isinstance(transport_runtime_params, RuntimeParams)

    return (
        self._combined(
            transport_runtime_params,
            geo,
            core_profiles,
            two_point_mask,
            D_e_min=runtime_params.transport.D_e_min,
        ),
        component_state,
    )

  def _combined(
      self,
      transport: RuntimeParams,
      geo: geometry.Geometry,
      core_profiles: core_profiles_lib.CoreProfiles,
      two_point_mask: array_typing.BoolVectorFace,
      D_e_min: array_typing.FloatScalar = 0.0,
  ) -> transport_coeffs.TransportCoeffs:
    """Actual implementation of `__call__`.

    Args:
      transport: Input runtime parameters for this transport model.
      geo: Geometry of the torus.
      core_profiles: Core plasma profiles.
      two_point_mask: Boolean mask on the face grid indicating where to use
        2-point central differencing instead of 3-point polynomial interpolation
        for gradients.
      D_e_min: Flux-conserving lower floor on `d_face_el` [m^2/s].

    Returns:
      chi_face_ion: Chi for ion temperature, along faces.
      chi_face_el: Chi for electron temperature, along faces.
      d_face_ne: Diffusivity for electron density, along faces.
      v_face_ne: Convectivity for electron density, along faces.
    """
    qualikiz_inputs = self._prepare_qualikiz_inputs(
        transport=transport,
        geo=geo,
        core_profiles=core_profiles,
        two_point_mask=two_point_mask,
    )
    model = get_model(self.path, self.name)

    # To take into account a different aspect ratio compared to the qlknn
    # training set, the qlknn input normalized radius needs to be rescaled by
    # the inverse aspect ratio. This ensures that the model is evaluated with
    # the correct trapped electron fraction.
    qualikiz_inputs = dataclasses.replace(
        qualikiz_inputs,
        x=qualikiz_inputs.x * qualikiz_inputs.epsilon[-1] / _EPSILON_NN,
    )

    feature_scan = model.get_model_inputs_from_qualikiz_inputs(qualikiz_inputs)
    # Clip inputs if requested.
    # TODO(b/364218524): Consider better clipping of out-of-distribution inputs.
    feature_scan = jax.lax.cond(
        transport.clip_inputs,
        lambda: clip_inputs(
            feature_scan,
            transport.clip_margin,
            model.inputs_and_ranges,
        ),  # Called when True
        lambda: feature_scan,  # Called when False
    )
    model_output = model.predict(feature_scan)

    model_output = _maybe_apply_rotation_rule(
        model_output,
        qualikiz_inputs,
        transport.rotation_mode,
        transport.shear_suppression_alpha,
        geo,
    )

    model_output = _filter_model_output(
        model_output=model_output,
        include_ITG=transport.include_ITG,
        include_TEM=transport.include_TEM,
        include_ETG=transport.include_ETG,
    )

    # combine fluxes
    qi_itg = model_output['qi_itg'].squeeze()
    qi_tem = model_output['qi_tem'].squeeze()
    qe_itg = (
        model_output['qe_itg'].squeeze()
        * transport.ITG_flux_ratio_correction
    )
    qe_tem = model_output['qe_tem'].squeeze()
    qe_etg = (
        model_output['qe_etg'].squeeze()
        * transport.ETG_correction_factor
    )
    pfe_itg = model_output['pfe_itg'].squeeze()
    pfe_tem = model_output['pfe_tem'].squeeze()

    # Combine fluxes for total transport
    qi_total = qi_itg + qi_tem
    qe_total = qe_itg + qe_tem + qe_etg
    pfe_total = pfe_itg + pfe_tem

    base_transport = self._make_transport_coeffs(
        qi=qi_total,
        qe=qe_total,
        pfe=pfe_total,
        qualikiz_inputs=qualikiz_inputs,
        transport=transport,
        geo=geo,
        core_profiles=core_profiles,
        two_point_mask=two_point_mask,
        D_e_min=D_e_min,
    )

    def add_mode_contributions() -> (
        qualikiz_based_transport_model.QualikizTransportModelOutput
    ):
      """Decompose transport coefficients into mode contributions."""
      eps = constants.CONSTANTS.eps

      # Decompose ion heat diffusivity
      chi_ion_itg = base_transport.chi_face_ion * qi_itg / (qi_total + eps)
      chi_ion_tem = base_transport.chi_face_ion * qi_tem / (qi_total + eps)

      # Decompose electron heat diffusivity
      chi_el_itg = base_transport.chi_face_el * qe_itg / (qe_total + eps)
      chi_el_tem = base_transport.chi_face_el * qe_tem / (qe_total + eps)
      chi_el_etg = base_transport.chi_face_el * qe_etg / (qe_total + eps)

      # Decompose particle diffusivity
      d_el_itg = base_transport.d_face_el * pfe_itg / (pfe_total + eps)
      d_el_tem = base_transport.d_face_el * pfe_tem / (pfe_total + eps)
      v_el_itg = base_transport.v_face_el * pfe_itg / (pfe_total + eps)
      v_el_tem = base_transport.v_face_el * pfe_tem / (pfe_total + eps)

      return qualikiz_based_transport_model.QualikizTransportModelOutput(
          chi_face_ion=base_transport.chi_face_ion,
          chi_face_el=base_transport.chi_face_el,
          d_face_el=base_transport.d_face_el,
          v_face_el=base_transport.v_face_el,
          v_heat_face_ion=base_transport.v_heat_face_ion,
          v_heat_face_el=base_transport.v_heat_face_el,
          chi_face_ion_itg=chi_ion_itg,
          chi_face_ion_tem=chi_ion_tem,
          chi_face_el_itg=chi_el_itg,
          chi_face_el_tem=chi_el_tem,
          chi_face_el_etg=chi_el_etg,
          d_face_el_itg=d_el_itg,
          d_face_el_tem=d_el_tem,
          v_face_el_itg=v_el_itg,
          v_face_el_tem=v_el_tem,
      )

    if transport.output_mode_contributions:
      base_transport = add_mode_contributions()
    return base_transport
