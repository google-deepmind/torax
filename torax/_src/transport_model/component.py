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

"""Component transport model base class and output types.

Defines the `ComponentTransportModel` abstract base class for individual
transport physics models (such as Bohm-GyroBohm, QLKNN, or TGLF) that compute
turbulent heat and particle transport coefficients.
"""

import abc
import dataclasses

import jax
from jax import numpy as jnp
from torax._src import array_typing
from torax._src import static_dataclass
from torax._src.config import runtime_params as runtime_params_lib
from torax._src.core_profiles import core_profiles as core_profiles_lib
from torax._src.geometry import geometry
from torax._src.transport_model import runtime_params as transport_runtime_params_lib
from torax._src.transport_model import transport_coeffs
from torax._src.transport_model import transport_state as transport_state_lib
import xarray as xr

# pylint: disable=invalid-name


@dataclasses.dataclass(frozen=True, eq=False)
class ComponentTransportModel(static_dataclass.StaticDataclass, abc.ABC):
  """Calculates various coefficients related to heat and particle transport."""

  def initial_state(
      self,
      runtime_params: runtime_params_lib.RuntimeParams,
  ) -> transport_state_lib.ComponentTransportState:
    """Returns the initial `ComponentTransportState` for this model."""
    del runtime_params
    return transport_state_lib.ComponentTransportState()

  def initial_state_from_datatree(
      self,
      datatree: xr.DataTree | None,
      runtime_params: runtime_params_lib.RuntimeParams,
  ) -> transport_state_lib.ComponentTransportState:
    """Reconstructs ComponentTransportState from a DataTree.

    Args:
      datatree: DataTree containing component transport state, or None.
      runtime_params: Runtime parameters for the simulation.

    Returns:
      Reconstructed ComponentTransportState.
    """
    del datatree, runtime_params
    return transport_state_lib.ComponentTransportState()

  def __call__(
      self,
      transport_runtime_params: transport_runtime_params_lib.ComponentRuntimeParams,
      runtime_params: runtime_params_lib.RuntimeParams,
      geo: geometry.Geometry,
      core_profiles: core_profiles_lib.CoreProfiles,
      two_point_mask: array_typing.BoolVectorFace,
      component_state: transport_state_lib.ComponentTransportState,
  ) -> tuple[
      transport_coeffs.TransportCoeffs,
      transport_state_lib.ComponentTransportState,
  ]:
    """Computes transport coefficients and zeros out disabled channels.

    Delegates to call_implementation to compute the raw transport coefficients,
    then zeros out any channels that are disabled in the runtime params.

    Args:
      transport_runtime_params: Runtime parameters for the transport model.
      runtime_params: Runtime parameters for the simulation.
      geo: Geometry of the torus.
      core_profiles: Core plasma profiles.
      two_point_mask: Boolean mask on the face grid (`shape=(n_rho_face,)`)
        indicating where to use 2-point central differencing instead of
        3-point polynomial interpolation for gradients (e.g., across internal
        boundary conditions).
      component_state: ComponentTransportState for this model.

    Returns:
      tuple of (TransportCoeffs with disabled channels zeroed out,
      updated ComponentTransportState).
    """
    coeffs, component_state = self.call_implementation(
        transport_runtime_params,
        runtime_params,
        geo,
        core_profiles,
        two_point_mask=two_point_mask,
        component_state=component_state,
    )
    coeffs = self.zero_out_disabled_channels(transport_runtime_params, coeffs)
    return coeffs, component_state

  @abc.abstractmethod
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
    """Calculates transport coefficients for this component model.

    Args:
      transport_runtime_params: Runtime parameters for the transport model.
      runtime_params: Runtime parameters for the simulation.
      geo: The magnetic geometry of the tokamak.
      core_profiles: Core plasma profiles.
      two_point_mask: Boolean mask on the face grid (`shape=(n_rho_face,)`)
        indicating where to use 2-point central differencing instead of
        3-point polynomial interpolation for gradients (e.g., across internal
        boundary conditions).
      component_state: ComponentTransportState for this model.

    Returns:
      Tuple of (`TransportCoeffs`, updated `ComponentTransportState`).
    """
    pass

  def zero_out_disabled_channels(
      self,
      transport_runtime_params: (
          transport_runtime_params_lib.ComponentRuntimeParams
      ),
      coeffs: transport_coeffs.TransportCoeffs,
  ) -> transport_coeffs.TransportCoeffs:
    """Sets coefficients to zero for channels that are disabled."""
    v_heat_face_ion = coeffs.v_heat_face_ion
    if v_heat_face_ion is not None:
      v_heat_face_ion = jnp.where(
          transport_runtime_params.disable_chi_i, 0.0, v_heat_face_ion
      )
    v_heat_face_el = coeffs.v_heat_face_el
    if v_heat_face_el is not None:
      v_heat_face_el = jnp.where(
          transport_runtime_params.disable_chi_e, 0.0, v_heat_face_el
      )
    return dataclasses.replace(
        coeffs,
        chi_face_ion=jnp.where(
            transport_runtime_params.disable_chi_i,
            0.0,
            coeffs.chi_face_ion,
        ),
        chi_face_el=jnp.where(
            transport_runtime_params.disable_chi_e,
            0.0,
            coeffs.chi_face_el,
        ),
        d_face_el=jnp.where(
            transport_runtime_params.disable_D_e,
            0.0,
            coeffs.d_face_el,
        ),
        v_face_el=jnp.where(
            transport_runtime_params.disable_V_e,
            0.0,
            coeffs.v_face_el,
        ),
        v_heat_face_ion=v_heat_face_ion,
        v_heat_face_el=v_heat_face_el,
    )


def compute_radial_range_mask(
    transport_runtime_params: transport_runtime_params_lib.ComponentRuntimeParams,
    geo: geometry.Geometry,
) -> jax.Array:
  """Calculates the active radial domain mask [rho_min, rho_max] for a model.

  Args:
    transport_runtime_params: Runtime parameters for the transport model.
    geo: Geometry of the torus.

  Returns:
    active_mask: A boolean array indicating the active radial range.
  """
  # Active range is rho_min < rho <= rho_max.
  active_mask = (geo.rho_face_norm > transport_runtime_params.rho_min) & (
      geo.rho_face_norm <= transport_runtime_params.rho_max
  )
  # Special case: if rho_min is 0, lower bound of active range is the first
  # grid point.
  return jnp.asarray(active_mask).at[0].set(
      transport_runtime_params.rho_min == 0
  )
