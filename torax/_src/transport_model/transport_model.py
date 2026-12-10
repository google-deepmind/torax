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

"""The TransportModel class.

A container class that combines transport model components for core and pedestal
regions.
"""

import dataclasses
from typing import Mapping
import jax
import jax.numpy as jnp
from torax._src import array_typing
from torax._src import jax_utils
from torax._src import math_utils
from torax._src import static_dataclass
from torax._src.config import runtime_params as runtime_params_lib
from torax._src.core_profiles import core_profiles as core_profiles_lib
from torax._src.geometry import geometry
from torax._src.internal_boundary_conditions import (
    internal_boundary_conditions as internal_boundary_conditions_lib,
)
from torax._src.output_tools import output_keys
from torax._src.pedestal_model import (
    pedestal_model_output as pedestal_model_output_lib,
)
from torax._src.transport_model import component
from torax._src.transport_model import enums
from torax._src.transport_model import (
    runtime_params as transport_runtime_params_lib,
)
from torax._src.transport_model import transport_coeffs
from torax._src.transport_model import transport_state as transport_state_lib
import xarray as xr

MIN_SMOOTHING_WIDTH = 1e-5
# Smoothing kernel values below this fraction of the peak are set to zero,
# limiting the range of the convolution independently of grid resolution.
SMOOTHING_KERNEL_LOWER_CUTOFF = 0.01


@dataclasses.dataclass(frozen=True, eq=False)
class TransportModel(static_dataclass.StaticDataclass):
  """Combines coefficients from a dict of named transport models."""

  core_transport_models: Mapping[str, component.ComponentTransportModel]
  pedestal_transport_models: Mapping[str, component.ComponentTransportModel]

  def initial_state(
      self,
      runtime_params: runtime_params_lib.RuntimeParams,
  ) -> transport_state_lib.TransportState:
    """Returns the initial TransportState."""
    return transport_state_lib.TransportState(
        core_transport_states={
            name: model.initial_state(runtime_params)
            for name, model in self.core_transport_models.items()
        },
        pedestal_transport_states={
            name: model.initial_state(runtime_params)
            for name, model in self.pedestal_transport_models.items()
        },
    )

  def initial_state_from_datatree(
      self,
      transport_datatree: xr.DataTree | None,
      runtime_params: runtime_params_lib.RuntimeParams,
  ) -> transport_state_lib.TransportState:
    """Reconstructs TransportState from a DataTree.

    Args:
      transport_datatree: DataTree containing transport model states, or None.
      runtime_params: Runtime parameters for the simulation.

    Returns:
      Reconstructed TransportState.
    """
    core_node = (
        transport_datatree.children.get(output_keys.CORE)
        if transport_datatree is not None
        else None
    )
    core_children = core_node.children if core_node is not None else {}

    pedestal_node = (
        transport_datatree.children.get(output_keys.PEDESTAL)
        if transport_datatree is not None
        else None
    )
    pedestal_children = (
        pedestal_node.children if pedestal_node is not None else {}
    )

    return transport_state_lib.TransportState(
        core_transport_states={
            name: sub.initial_state_from_datatree(
                core_children.get(name), runtime_params
            )
            for name, sub in self.core_transport_models.items()
        },
        pedestal_transport_states={
            name: sub.initial_state_from_datatree(
                pedestal_children.get(name), runtime_params
            )
            for name, sub in self.pedestal_transport_models.items()
        },
    )

  def __call__(
      self,
      runtime_params: runtime_params_lib.RuntimeParams,
      geo: geometry.Geometry,
      core_profiles: core_profiles_lib.CoreProfiles,
      pedestal_model_output: pedestal_model_output_lib.PedestalModelOutput,
      internal_boundary_conditions: (
          internal_boundary_conditions_lib.InternalBoundaryConditions
      ),
      transport_state: transport_state_lib.TransportState,
  ) -> tuple[
      transport_coeffs.TurbulentTransport, transport_state_lib.TransportState
  ]:
    r"""Calculates transport coefficients and state using TransportModel.

    Combines coefficients from core and pedestal transport models, applies
    min/max clipping, and smooths the result.

    Args:
      runtime_params: Runtime parameters for the simulation at the current time.
      geo: Geometry of the torus at the current time.
      core_profiles: Core plasma profiles at the current time.
      pedestal_model_output: Output of the pedestal model.
      internal_boundary_conditions: Active internal boundary conditions on the
        cell grid.
      transport_state: Transport state carried over from the previous timestep,
        containing core and pedestal component states.

    Returns:
      A tuple of (turbulent_transport, updated_transport_state), where
      turbulent_transport contains the combined transport coefficients and
      individual model outputs, and updated_transport_state is the updated
      TransportState.
    """
    two_point_mask = internal_boundary_conditions.get_two_point_face_mask(geo)
    pedestal_mask = jnp.asarray(
        pedestal_model_output.is_active
        & pedestal_model_output_lib.pedestal_face_mask(
            geo.rho_face_norm,
            pedestal_model_output.rho_norm_top,
        )
    )
    if isinstance(
        pedestal_model_output, pedestal_model_output_lib.IBCPedestalModelOutput
    ):
      core_domain_mask = ~get_combined_ibc_face_mask(
          geo, pedestal_model_output, internal_boundary_conditions
      )
    else:
      # Only reached when pedestal.mode == Mode.ADAPTIVE_TRANSPORT (which
      # forbids IBCs); NoPedestal still uses IBCPedestalModelOutput.
      core_domain_mask = jnp.ones_like(pedestal_mask, dtype=bool)

    core_smoothing_matrix = _build_smoothing_matrix(
        runtime_params.transport,
        geo,
        pedestal_model_output,
        internal_boundary_conditions,
    )
    pedestal_smoothing_matrix = _build_pedestal_smoothing_matrix(
        runtime_params.transport,
        geo,
        pedestal_model_output,
    )

    core, core_components, new_core_states = self._compute_domain_coeffs(
        self.core_transport_models,
        runtime_params.transport.core_transport_model_params,
        runtime_params,
        geo,
        core_profiles,
        two_point_mask,
        domain_mask=core_domain_mask,
        smoothing_matrix=core_smoothing_matrix,
        component_states=transport_state.core_transport_states,
    )
    pedestal, pedestal_components, new_pedestal_states = (
        self._compute_domain_coeffs(
            self.pedestal_transport_models,
            runtime_params.transport.pedestal_transport_model_params,
            runtime_params,
            geo,
            core_profiles,
            two_point_mask,
            domain_mask=pedestal_mask,
            smoothing_matrix=pedestal_smoothing_matrix,
            component_states=transport_state.pedestal_transport_states,
        )
    )

    new_transport_state = transport_state_lib.TransportState(
        core_transport_states=new_core_states,
        pedestal_transport_states=new_pedestal_states,
    )

    return (
        transport_coeffs.TurbulentTransport(
            core=core,
            pedestal=pedestal,
            core_components=core_components,
            pedestal_components=pedestal_components,
        ),
        new_transport_state,
    )

  def _compute_domain_coeffs(
      self,
      models: Mapping[str, component.ComponentTransportModel],
      params_map: Mapping[
          str, transport_runtime_params_lib.ComponentRuntimeParams
      ],
      runtime_params: runtime_params_lib.RuntimeParams,
      geo: geometry.Geometry,
      core_profiles: core_profiles_lib.CoreProfiles,
      two_point_mask: array_typing.BoolVectorFace,
      domain_mask: array_typing.BoolVectorFace,
      smoothing_matrix: jax.Array,
      component_states: Mapping[
          str, transport_state_lib.ComponentTransportState
      ],
  ) -> tuple[
      transport_coeffs.TransportCoeffs,
      dict[str, transport_coeffs.TransportCoeffs],
      dict[str, transport_state_lib.ComponentTransportState],
  ]:
    """Combines, clips, masks, and smooths transport models for a domain."""
    # Note: Even when models is empty, we still apply clipping to provide a
    # baseline minimum transport floor (chi_min) in the domain. In
    # ADAPTIVE_TRANSPORT mode, this means we may have slightly more transport
    # in the pedestal region.
    combined, model_outputs, new_component_states = self._combine(
        models,
        params_map,
        runtime_params,
        geo,
        core_profiles,
        two_point_mask,
        component_states=component_states,
    )
    clipped = self._apply_clipping(runtime_params.transport, combined)
    masked = jax.tree.map(
        lambda x: jnp.where(domain_mask, x, 0.0),
        clipped,
    )
    smoothed = self._smooth_coeffs(
        masked,
        smoothing_matrix,
    )
    return smoothed, model_outputs, new_component_states

  def _combine(
      self,
      models: Mapping[str, component.ComponentTransportModel],
      params_map: Mapping[
          str, transport_runtime_params_lib.ComponentRuntimeParams
      ],
      runtime_params: runtime_params_lib.RuntimeParams,
      geo: geometry.Geometry,
      core_profiles: core_profiles_lib.CoreProfiles,
      two_point_mask: array_typing.BoolVectorFace,
      component_states: Mapping[
          str, transport_state_lib.ComponentTransportState
      ],
  ) -> tuple[
      transport_coeffs.TransportCoeffs,
      dict[str, transport_coeffs.TransportCoeffs],
      dict[str, transport_state_lib.ComponentTransportState],
  ]:
    """Calculates and combines transport coefficients from a dict of models."""

    # Initialize accumulators with zeros. Will be iteratively updated based on
    # model outputs and merge modes.
    zero_profile = jnp.zeros_like(
        geo.rho_face_norm, dtype=jax_utils.get_dtype()
    )
    zero_bool = jnp.zeros_like(geo.rho_face_norm, dtype=bool)
    accumulators = {}
    locks = {}

    for channel in (
        'chi_face_ion',
        'chi_face_el',
        'd_face_el',
        'v_face_el',
        'v_heat_face_ion',
        'v_heat_face_el',
    ):
      accumulators[channel] = zero_profile
      locks[channel] = zero_bool
    model_outputs: dict[str, transport_coeffs.TransportCoeffs] = {}
    new_component_states: dict[
        str, transport_state_lib.ComponentTransportState
    ] = {}

    for name in models:
      model = models[name]
      params = params_map[name]
      component_state = component_states[name]
      # Calculate raw coefficients and zero out disabled channels.
      coeffs, new_component_state = model(
          params,
          runtime_params,
          geo,
          core_profiles,
          two_point_mask=two_point_mask,
          component_state=component_state,
      )

      radial_range_mask = component.compute_radial_range_mask(params, geo)

      model_outputs[name] = coeffs
      new_component_states[name] = new_component_state

      channels_and_flags = (
          ('chi_face_ion', params.disable_chi_i),
          ('chi_face_el', params.disable_chi_e),
          ('d_face_el', params.disable_D_e),
          ('v_face_el', params.disable_V_e),
          ('v_heat_face_ion', params.disable_chi_i),
          ('v_heat_face_el', params.disable_chi_e),
      )

      for channel, is_disabled in channels_and_flags:
        # A channel is active for this model if it's in the domain AND enabled.
        channel_active = jnp.logical_and(
            radial_range_mask, jnp.logical_not(is_disabled)
        )

        val = getattr(coeffs, channel)
        if val is None:
          val = zero_profile
        if params.merge_mode == enums.MergeMode.OVERWRITE:
          # Wiping: Replace accumulator values where active.
          accumulators[channel] = jnp.where(
              channel_active, val, accumulators[channel]
          )
          # Update lock.
          locks[channel] = jnp.logical_or(locks[channel], channel_active)
        else:  # ADD
          # Add where active and not locked.
          condition = channel_active & ~locks[channel]
          accumulators[channel] = accumulators[channel] + jnp.where(
              condition, val, 0.0
          )

    return (
        transport_coeffs.TransportCoeffs(**accumulators),
        model_outputs,
        new_component_states,
    )

  def _apply_clipping(
      self,
      transport_runtime_params: transport_runtime_params_lib.RuntimeParams,
      input_coeffs: transport_coeffs.TransportCoeffs,
  ) -> transport_coeffs.TransportCoeffs:
    """Applies min/max clipping to transport coefficients for PDE stability."""
    chi_face_ion = jnp.clip(
        input_coeffs.chi_face_ion,
        transport_runtime_params.chi_min,
        transport_runtime_params.chi_max,
    )
    chi_face_el = jnp.clip(
        input_coeffs.chi_face_el,
        transport_runtime_params.chi_min,
        transport_runtime_params.chi_max,
    )
    d_face_el = jnp.clip(
        input_coeffs.d_face_el,
        transport_runtime_params.D_e_min,
        transport_runtime_params.D_e_max,
    )
    v_face_el = jnp.clip(
        input_coeffs.v_face_el,
        transport_runtime_params.V_e_min,
        transport_runtime_params.V_e_max,
    )

    def _clip_v_heat(
        coeff: array_typing.FloatVectorFace | None,
    ) -> array_typing.FloatVectorFace | None:
      if coeff is None:
        return None
      return jnp.clip(
          coeff,
          transport_runtime_params.V_heat_min,
          transport_runtime_params.V_heat_max,
      )

    return transport_coeffs.TransportCoeffs(
        chi_face_ion=chi_face_ion,
        chi_face_el=chi_face_el,
        d_face_el=d_face_el,
        v_face_el=v_face_el,
        v_heat_face_ion=_clip_v_heat(input_coeffs.v_heat_face_ion),
        v_heat_face_el=_clip_v_heat(input_coeffs.v_heat_face_el),
    )

  def _smooth_coeffs(
      self,
      input_coeffs: transport_coeffs.TransportCoeffs,
      smoothing_matrix: jax.Array,
  ) -> transport_coeffs.TransportCoeffs:
    """Gaussian smoothing of turbulent transport coefficients."""
    return jax.tree.map(
        lambda coeff: jnp.dot(smoothing_matrix, coeff), input_coeffs
    )


def get_combined_ibc_face_mask(
    geo: geometry.Geometry,
    pedestal_model_output: pedestal_model_output_lib.IBCPedestalModelOutput,
    internal_boundary_conditions: (
        internal_boundary_conditions_lib.InternalBoundaryConditions
    ),
) -> array_typing.BoolVectorFace:
  """Returns faces masked by an active IBC pedestal or IBC-only cells.

  Both masks are needed because in SET_AT_TOP pedestal mode only one cell is
  pinned in `internal_boundary_conditions`, so `get_ibc_only_face_mask()` does
  not cover the pedestal faces (`rho_face_norm >= rho_norm_top`) that still
  need to be masked.

  Args:
    geo: Geometry of the torus.
    pedestal_model_output: IBC pedestal model output for this step.
    internal_boundary_conditions: Active internal boundary conditions.

  Returns:
    Boolean face-grid mask (True on masked faces).
  """
  return (
      pedestal_model_output.is_active
      & pedestal_model_output_lib.pedestal_face_mask(
          geo.rho_face_norm,
          pedestal_model_output.rho_norm_top,
      )
  ) | internal_boundary_conditions.get_ibc_only_face_mask()


def _build_smoothing_matrix(
    transport_runtime_params: transport_runtime_params_lib.RuntimeParams,
    geo: geometry.Geometry,
    pedestal_model_output: pedestal_model_output_lib.PedestalModelOutput,
    internal_boundary_conditions: (
        internal_boundary_conditions_lib.InternalBoundaryConditions
    ),
) -> jax.Array:
  """Builds a smoothing matrix for the transport model."""
  # 1. Build smoothing width profile
  # Spatially-varying sigma(rho) is constructed across radial grid points.
  # This supports multiple smoothing_zones with distinct widths.
  has_zones = len(transport_runtime_params.smoothing_zones) > 0

  def build_profile_from_zones():
    profile = jnp.zeros_like(geo.rho_face_norm)
    for zone in transport_runtime_params.smoothing_zones:
      in_zone = jnp.logical_and(
          geo.rho_face_norm >= zone.rho_min,
          geo.rho_face_norm <= zone.rho_max,
      )
      profile = jnp.where(in_zone, zone.smoothing_width, profile)
    return profile

  def build_profile_fallback():
    return jnp.full_like(
        geo.rho_face_norm, transport_runtime_params.smoothing_width
    )

  if has_zones:
    smoothing_width_profile = build_profile_from_zones()
  else:
    smoothing_width_profile = build_profile_fallback()

  # Apply pedestal and IBC masks when in INTERNAL_BOUNDARY_CONDITION mode.
  # Zeros out smoothing_width_profile in the pedestal (rho >= rho_norm_top) and
  # on IBC-only faces so fixed-gradient IBC transport values do not bleed into
  # evolved core faces.
  if isinstance(
      pedestal_model_output, pedestal_model_output_lib.IBCPedestalModelOutput
  ):
    combined_ibc_mask = get_combined_ibc_face_mask(
        geo, pedestal_model_output, internal_boundary_conditions
    )
    smoothing_width_profile = jnp.where(
        combined_ibc_mask,
        0.0,
        smoothing_width_profile,
    )

  return math_utils.gaussian_smoothing_matrix(
      geo.rho_face_norm,
      smoothing_width_profile,
      active=smoothing_width_profile > MIN_SMOOTHING_WIDTH,
      lower_cutoff=SMOOTHING_KERNEL_LOWER_CUTOFF,
  )


def _build_pedestal_smoothing_matrix(
    transport_runtime_params: transport_runtime_params_lib.RuntimeParams,
    geo: geometry.Geometry,
    pedestal_model_output: pedestal_model_output_lib.PedestalModelOutput,
) -> jax.Array:
  """Builds a smoothing matrix localized to the pedestal region."""
  rho_norm_top = pedestal_model_output.rho_norm_top
  smoothing_width_profile = jnp.where(
      pedestal_model_output_lib.pedestal_face_mask(
          geo.rho_face_norm, rho_norm_top
      ),
      transport_runtime_params.pedestal_smoothing_width,
      0.0,
  )
  return math_utils.gaussian_smoothing_matrix(
      geo.rho_face_norm,
      smoothing_width_profile,
      active=smoothing_width_profile > MIN_SMOOTHING_WIDTH,
      lower_cutoff=SMOOTHING_KERNEL_LOWER_CUTOFF,
  )
