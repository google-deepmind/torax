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
"""TGLFNN-ukaea transport model."""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import types
from typing import Literal

from fusion_surrogates.tglfnn_ukaea import tglfnn_ukaea_model
import jax
import jax.numpy as jnp
from torax._src import array_typing
from torax._src.config import runtime_params as runtime_params_lib
from torax._src.core_profiles import core_profiles as core_profiles_lib
from torax._src.geometry import geometry
from torax._src.transport_model import tglf_based_transport_model
from torax._src.transport_model import transport_coeffs
from torax._src.transport_model import transport_state as transport_state_lib


# Training input bounds (min, max) for each machine, ordered to match
# `TGLFNNukaeaModel.input_labels`. Taken from Zanisi et al., "TGLFNN-UKAEA:
# Multi-machine surrogate models of TGLF for EuroFusion tokamaks and STEP".
#
# `multimachine` was trained on a Latin hypercube; bounds are the hypercube
# ranges from Table 1 of the paper.
_INPUT_RANGES_MULTIMACHINE: Mapping[str, tuple[float, float]] = (
    types.MappingProxyType({
        "RLNS_1": (-2.0, 15.0),
        "RLTS_1": (0.0, 25.0),
        "RLTS_2": (0.0, 25.0),
        "TAUS_2": (0.25, 2.5),
        "RMIN_LOC": (0.1, 1.0),
        "DRMAJDX_LOC": (-0.3, 0.0),
        "Q_LOC": (0.66, 8.0),
        "SHAT": (-1.0, 5.0),
        "XNUE": (1e-5, 5.0),
        "KAPPA_LOC": (1.0, 1.5),
        "DELTA_LOC": (-0.2, 0.3),
        "ZEFF": (1.0, 3.0),
        "VEXB_SHEAR": (-0.2, 0.2),
    })
)

# STEP was trained on samples from a kernel density estimate of STEP ramp-up
# simulations rather than a hypercube, so there is no tabulated range. Bounds
# are the support of the training distributions in Figure 2 of the paper
# (`BETAE` converted from % to a fraction).
_INPUT_RANGES_STEP: Mapping[str, tuple[float, float]] = types.MappingProxyType({
    "RLNS_1": (-1.4, 2.6),
    "RLTS_1": (0.08, 6.1),
    "RLTS_2": (0.07, 7.5),
    "TAUS_2": (0.2, 1.1),
    "RMIN_LOC": (0.095, 0.89),
    "DRMAJDX_LOC": (-0.49, 0.0),
    "Q_LOC": (0.87, 21.5),
    "SHAT": (-0.94, 4.1),
    "XNUE": (8.5e-4, 0.066),
    "KAPPA_LOC": (1.38, 3.03),
    "S_KAPPA_LOC": (-0.13, 0.58),
    "DELTA_LOC": (-0.063, 0.46),
    "S_DELTA_LOC": (-0.042, 0.69),
    "BETAE": (3.7e-4, 0.0226),
    "ZEFF": (1.0, 3.0),
})


def get_input_ranges(
    machine: Literal["step", "multimachine"],
) -> Mapping[str, tuple[float, float]]:
  """Returns training input ranges for the given machine."""
  match machine:
    case "step":
      return _INPUT_RANGES_STEP
    case "multimachine":
      return _INPUT_RANGES_MULTIMACHINE
    case _:
      raise ValueError(f"Unsupported machine: {machine}")


def clip_inputs(
    inputs: jax.Array,
    clip_margin: float,
    input_ranges: Mapping[str, tuple[float, float]],
) -> jax.Array:
  """Clips TGLFNN input features to within `clip_margin` of training bounds.

  Args:
    inputs: Unnormalized input tensor of shape `(..., n_inputs)`, ordered to
      match `input_ranges`.
    clip_margin: Multiplicative inward margin factor (e.g. `0.95` shrinks each
      finite bound inward by 5% of its magnitude, matching QLKNN).
    input_ranges: Ordered mapping from input feature name to `(min, max)`
      training bounds.

  Returns:
    Clipped input tensor with the same shape as `inputs`.
  """
  min_vals = jnp.asarray(
      [bounds[0] for bounds in input_ranges.values()], dtype=inputs.dtype
  )
  max_vals = jnp.asarray(
      [bounds[1] for bounds in input_ranges.values()], dtype=inputs.dtype
  )
  min_vals = min_vals + jnp.where(
      jnp.isfinite(min_vals), jnp.abs(min_vals) * (1.0 - clip_margin), 0.0
  )
  max_vals = max_vals - jnp.where(
      jnp.isfinite(max_vals), jnp.abs(max_vals) * (1.0 - clip_margin), 0.0
  )
  return jnp.clip(inputs, min_vals, max_vals)


# pylint: disable=invalid-name
@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class RuntimeParams(tglf_based_transport_model.RuntimeParams):
  """Runtime parameters for TGLFNN-ukaea transport model."""

  clip_margin: float
  clip_inputs: bool = jax.tree.static()
  clip_heat_fluxes: bool = jax.tree.static()


@dataclasses.dataclass(frozen=True, eq=False)
class TGLFNNukaeaTransportModel(
    tglf_based_transport_model.TGLFBasedTransportModel
):
  """TGLFNN-ukaea transport model."""

  machine: Literal["step", "multimachine"]

  # The following fields are set by __post_init__
  model: tglfnn_ukaea_model.TGLFNNukaeaModel = dataclasses.field(init=False)

  def __post_init__(self):
    # Load weights in post-init, so that they are not reloaded on every call.
    # Use __setattr__ as this is a frozen dataclass, so we can't just do
    # self.model = ...
    object.__setattr__(
        self, "model", tglfnn_ukaea_model.TGLFNNukaeaModel(self.machine)
    )
    super().__post_init__()

  def _make_input_tensor_step(
      self,
      tglf_inputs: tglf_based_transport_model.TGLFInputs,
  ) -> jax.Array:
    # Note: TGLFNN-ukaea uses a different definition of the magnetic shear
    # to TGLF. This is not the same as S_HAT_LOC in s-alpha geometry.
    s_hat = (
        tglf_inputs.RMIN_LOC / tglf_inputs.Q_LOC
    ) ** 2 * tglf_inputs.Q_PRIME_LOC
    return jnp.stack(
        [
            tglf_inputs.RLNS_1,
            tglf_inputs.RLTS_1,
            tglf_inputs.RLTS_2,
            tglf_inputs.TAUS_2,
            tglf_inputs.RMIN_LOC,
            tglf_inputs.DRMAJDX_LOC,
            tglf_inputs.Q_LOC,
            s_hat,
            tglf_inputs.XNUE,
            tglf_inputs.KAPPA_LOC,
            tglf_inputs.S_KAPPA_LOC,
            tglf_inputs.DELTA_LOC,
            tglf_inputs.S_DELTA_LOC,
            tglf_inputs.BETAE,
            tglf_inputs.ZEFF,
        ],
        axis=-1,
    )

  def _make_input_tensor_multimachine(
      self,
      tglf_inputs: tglf_based_transport_model.TGLFInputs,
  ) -> jax.Array:
    # Note: TGLFNN-ukaea uses a different definition of the magnetic shear
    # to TGLF. This is not the same as S_HAT_LOC in s-alpha geometry.
    s_hat = (
        tglf_inputs.RMIN_LOC / tglf_inputs.Q_LOC
    ) ** 2 * tglf_inputs.Q_PRIME_LOC

    return jnp.stack(
        [
            tglf_inputs.RLNS_1,
            tglf_inputs.RLTS_1,
            tglf_inputs.RLTS_2,
            tglf_inputs.TAUS_2,
            tglf_inputs.RMIN_LOC,
            tglf_inputs.DRMAJDX_LOC,
            tglf_inputs.Q_LOC,
            s_hat,
            tglf_inputs.XNUE,
            tglf_inputs.KAPPA_LOC,
            tglf_inputs.DELTA_LOC,
            tglf_inputs.ZEFF,
            tglf_inputs.VEXB_SHEAR,
        ],
        axis=-1,
    )

  def _prepare_tglfnn_inputs(
      self,
      tglf_inputs: tglf_based_transport_model.TGLFInputs,
  ) -> jax.Array:
    match self.machine:
      case "step":
        return self._make_input_tensor_step(tglf_inputs)
      case "multimachine":
        return self._make_input_tensor_multimachine(tglf_inputs)
      case _:
        raise ValueError(f"Unsupported machine: {self.machine}")

  @property
  def input_ranges(self) -> Mapping[str, tuple[float, float]]:
    """Training input ranges for the configured machine."""
    return get_input_ranges(self.machine)

  def call_implementation(
      self,
      transport: tglf_based_transport_model.RuntimeParams,
      runtime_params: runtime_params_lib.RuntimeParams,
      geo: geometry.Geometry,
      core_profiles: core_profiles_lib.CoreProfiles,
      two_point_mask: array_typing.BoolVectorFace,
      component_state: transport_state_lib.ComponentTransportState,
  ) -> tuple[
      transport_coeffs.TransportCoeffs,
      transport_state_lib.ComponentTransportState,
  ]:
    assert isinstance(transport, RuntimeParams)
    tglf_inputs = self._prepare_tglf_inputs(
        transport=transport,
        geo=geo,
        core_profiles=core_profiles,
        two_point_mask=two_point_mask,
    )
    tglfnn_inputs = self._prepare_tglfnn_inputs(tglf_inputs)
    if transport.clip_inputs:
      tglfnn_inputs = clip_inputs(
          tglfnn_inputs,
          transport.clip_margin,
          self.input_ranges,
      )
    predictions = self.model.predict(tglfnn_inputs)

    ion_heat_flux_GB = predictions["efi_gb"][..., 0]
    electron_heat_flux_GB = predictions["efe_gb"][..., 0]
    if transport.clip_heat_fluxes:
      # Clip turbulent heat fluxes to be non-negative (matching QLKNN) to
      # prevent anti-diffusive heat transport when extrapolating near the edge.
      ion_heat_flux_GB = jnp.maximum(ion_heat_flux_GB, 0.0)
      electron_heat_flux_GB = jnp.maximum(electron_heat_flux_GB, 0.0)

    # TODO(b/323504363): expose variance outputs
    return (
        self._make_transport_coeffs(
            ion_heat_flux_GB=ion_heat_flux_GB,
            electron_heat_flux_GB=electron_heat_flux_GB,
            # TODO(b/323504363): Convert pfi to pfe for multi-ion plasmas
            electron_particle_flux_GB=predictions["pfi_gb"][..., 0],
            tglf_inputs=tglf_inputs,
            transport=transport,
            geo=geo,
            core_profiles=core_profiles,
            two_point_mask=two_point_mask,
        ),
        component_state,
    )
