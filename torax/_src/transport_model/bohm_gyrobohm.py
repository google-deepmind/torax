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

"""The BohmGyroBohmModel class."""

import dataclasses

import jax
from jax import numpy as jnp
from torax._src import array_typing
from torax._src import constants as constants_module
from torax._src.config import runtime_params as runtime_params_lib
from torax._src.core_profiles import core_profiles as core_profiles_lib
from torax._src.geometry import geometry
from torax._src.output_tools import output_grid_context
from torax._src.output_tools import output_keys
from torax._src.transport_model import component
from torax._src.transport_model import runtime_params as transport_runtime_params_lib
from torax._src.transport_model import transport_coeffs
from torax._src.transport_model import transport_state as transport_state_lib

# pylint: disable=invalid-name


@jax.tree_util.register_dataclass
@dataclasses.dataclass(kw_only=True, frozen=True)
class BohmGyroBohmTransportOutput(transport_coeffs.TransportCoeffs):
  """Bohm-GyroBohm transport coefficients with required sub-mode decompositions.

  Attributes:
    chi_face_el_bohm: Bohm contribution for electron heat conductivity [m^2/s].
    chi_face_el_gyrobohm: GyroBohm contribution for electron heat conductivity
      [m^2/s].
    chi_face_ion_bohm: Bohm contribution for ion heat conductivity [m^2/s].
    chi_face_ion_gyrobohm: GyroBohm contribution for ion heat conductivity
      [m^2/s].
  """

  chi_face_el_bohm: array_typing.FloatVectorFace
  chi_face_el_gyrobohm: array_typing.FloatVectorFace
  chi_face_ion_bohm: array_typing.FloatVectorFace
  chi_face_ion_gyrobohm: array_typing.FloatVectorFace

  def to_output_dict(
      self,
      context: output_grid_context.OutputGridContext,
  ) -> dict[str, output_grid_context.OutputVar]:
    """Converts Bohm-GyroBohm channels to an OutputVar mapping."""
    out_dict = super().to_output_dict(context)
    out_dict[output_keys.CHI_BOHM_E] = context.pack(
        output_keys.CHI_BOHM_E, self.chi_face_el_bohm
    )
    out_dict[output_keys.CHI_GYROBOHM_E] = context.pack(
        output_keys.CHI_GYROBOHM_E, self.chi_face_el_gyrobohm
    )
    out_dict[output_keys.CHI_BOHM_I] = context.pack(
        output_keys.CHI_BOHM_I, self.chi_face_ion_bohm
    )
    out_dict[output_keys.CHI_GYROBOHM_I] = context.pack(
        output_keys.CHI_GYROBOHM_I, self.chi_face_ion_gyrobohm
    )
    return out_dict


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class RuntimeParams(transport_runtime_params_lib.ComponentRuntimeParams):
  """Runtime params for the BgB transport model."""

  chi_e_bohm_coeff: array_typing.FloatScalar
  chi_e_gyrobohm_coeff: array_typing.FloatScalar
  chi_i_bohm_coeff: array_typing.FloatScalar
  chi_i_gyrobohm_coeff: array_typing.FloatScalar
  D_face_c1: array_typing.FloatScalar
  D_face_c2: array_typing.FloatScalar
  V_face_coeff: array_typing.FloatScalar
  chi_e_bohm_multiplier: array_typing.FloatScalar
  chi_e_gyrobohm_multiplier: array_typing.FloatScalar
  chi_i_bohm_multiplier: array_typing.FloatScalar
  chi_i_gyrobohm_multiplier: array_typing.FloatScalar


@dataclasses.dataclass(kw_only=True, frozen=True, eq=False)
class BohmGyroBohmTransportModel(component.ComponentTransportModel):
  """Calculates various coefficients related to particle transport according to the Bohm + gyro-Bohm Model."""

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
      BohmGyroBohmTransportOutput,
      transport_state_lib.ComponentTransportState,
  ]:
    r"""Calculates transport coefficients and state using BohmGyroBohm model.

    We use the implementation from Tholerus et al, Section 3.3.
    https://doi.org/10.1088/1741-4326/ad6ea2

    A description is provided in physics_models/transport.rst.
    https://torax.readthedocs.io/en/latest/physics_models/transport.html

    Args:
      transport_runtime_params: Input runtime parameters for this transport
        model at the current time.
      runtime_params: Input runtime parameters at the current time.
      geo: Geometry of the torus.
      core_profiles: Core plasma profiles.
      two_point_mask: Boolean mask on the face grid indicating where to use
        2-point central differencing instead of 3-point polynomial interpolation
        for gradients.
      component_state: Component transport state carried over from the previous
        timestep. Unused by this model and passed through unchanged.

    Returns:
      A tuple of (output, component_state), where output contains the transport
      coefficients and component_state is passed through unchanged.
    """
    # Required for pytype
    assert isinstance(transport_runtime_params, RuntimeParams)

    # Bohm term of heat transport
    chi_e_B = (
        geo.r_mid_face
        * core_profiles.poloidal_flux.q_face**2
        / (
            constants_module.CONSTANTS.q_e
            * geo.B_0
            * core_profiles.kinetic.n_e.face_value()
        )
        * (
            jnp.abs(
                core_profiles.kinetic.n_e.face_grad(
                    two_point_mask=two_point_mask
                )
            )
            * core_profiles.kinetic.T_e.face_value()
            + jnp.abs(
                core_profiles.kinetic.T_e.face_grad(
                    two_point_mask=two_point_mask
                )
            )
            * core_profiles.kinetic.n_e.face_value()
        )
        * constants_module.CONSTANTS.keV_to_J
        / geo.rho_b
    )

    # Set proportionality of chi_i to chi_e according to the assumptions of the
    # Bohm model.
    chi_i_B = 2 * chi_e_B

    # Gyrobohm term of heat transport
    chi_e_gB = (
        jnp.sqrt(runtime_params.plasma_composition.main_ion.A_avg / 2)
        * jnp.sqrt(core_profiles.kinetic.T_e.face_value() * 1e3)
        / geo.B_0**2
        * jnp.abs(
            core_profiles.kinetic.T_e.face_grad(two_point_mask=two_point_mask)
            * 1e3
        )
        / geo.rho_b
    )

    # Set proportionality of chi_i to chi_e according to the assumptions of the
    # GyroBohm model.
    chi_i_gB = 0.5 * chi_e_gB

    # Calibrated transport coefficients
    chi_e_bohm = (
        transport_runtime_params.chi_e_bohm_coeff
        * transport_runtime_params.chi_e_bohm_multiplier
        * chi_e_B
    )
    chi_e_gyrobohm = (
        transport_runtime_params.chi_e_gyrobohm_coeff
        * transport_runtime_params.chi_e_gyrobohm_multiplier
        * chi_e_gB
    )

    chi_i_bohm = (
        transport_runtime_params.chi_i_bohm_coeff
        * transport_runtime_params.chi_i_bohm_multiplier
        * chi_i_B
    )
    chi_i_gyrobohm = (
        transport_runtime_params.chi_i_gyrobohm_coeff
        * transport_runtime_params.chi_i_gyrobohm_multiplier
        * chi_i_gB
    )

    # Total heat transport (combined contributions)
    chi_e = chi_e_gyrobohm + chi_e_bohm
    chi_i = chi_i_gyrobohm + chi_i_bohm

    # Electron diffusivity
    weighting = (
        transport_runtime_params.D_face_c1
        + (
            transport_runtime_params.D_face_c2
            - transport_runtime_params.D_face_c1
        )
        * geo.rho_face_norm
    )

    # Diffusion: d_face_el is zero on-axis by definition.
    # We add a small epsilon to the denominator to avoid cases where
    # chi_i + chi_e = 0.
    d_face_el = jnp.concatenate([
        jnp.zeros(1),
        weighting[1:]
        * chi_e[1:]
        * chi_i[1:]
        / (chi_e[1:] + chi_i[1:] + constants_module.CONSTANTS.eps),
    ])

    # Electron convectivity set proportional to the electron diffusivity
    v_face_el = transport_runtime_params.V_face_coeff * d_face_el

    return (
        BohmGyroBohmTransportOutput(
            chi_face_ion=chi_i,
            chi_face_el=chi_e,
            d_face_el=d_face_el,
            v_face_el=v_face_el,
            chi_face_el_bohm=chi_e_bohm,
            chi_face_el_gyrobohm=chi_e_gyrobohm,
            chi_face_ion_bohm=chi_i_bohm,
            chi_face_ion_gyrobohm=chi_i_gyrobohm,
        ),
        component_state,
    )
