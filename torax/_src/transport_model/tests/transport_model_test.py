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

import dataclasses
from typing import Annotated, Literal
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax.numpy as jnp
import numpy as np
from torax._src import array_typing
from torax._src import jax_utils
from torax._src.config import build_runtime_params
from torax._src.config import runtime_params as runtime_params_lib
from torax._src.core_profiles import core_profiles as core_profiles_lib
from torax._src.geometry import geometry
from torax._src.internal_boundary_conditions import (
    internal_boundary_conditions as internal_boundary_conditions_lib,
)
from torax._src.pedestal_model import (
    pedestal_model_output as pedestal_model_output_lib,
)
from torax._src.pedestal_model import (
    runtime_params as pedestal_runtime_params_lib,
)
from torax._src.pedestal_model.structure import pedestal_structure
from torax._src.test_utils import core_profile_helpers
from torax._src.test_utils import default_configs
from torax._src.torax_pydantic import config
from torax._src.torax_pydantic import torax_pydantic
from torax._src.transport_model import component
from torax._src.transport_model import config_base as transport_config_base
from torax._src.transport_model import enums
from torax._src.transport_model import register_model
from torax._src.transport_model import (
    runtime_params as transport_runtime_params_lib,
)
from torax._src.transport_model import transport_coeffs
from torax._src.transport_model import transport_model
from torax._src.transport_model import transport_state as transport_state_lib


@dataclasses.dataclass(frozen=True, eq=False)
class FixedTransportModel(component.ComponentTransportModel):
  """Fixed TransportModel for testing purposes."""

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
    chi_face_ion = jnp.linspace(
        0.5, 2, geo.rho_face_norm.shape[0], dtype=jax_utils.get_dtype()
    )
    chi_face_el = jnp.linspace(
        0.25, 1, geo.rho_face_norm.shape[0], dtype=jax_utils.get_dtype()
    )
    d_face_el = jnp.linspace(
        2, 3, geo.rho_face_norm.shape[0], dtype=jax_utils.get_dtype()
    )
    v_face_el = jnp.linspace(
        -0.2, -2, geo.rho_face_norm.shape[0], dtype=jax_utils.get_dtype()
    )
    v_heat_face_ion = jnp.linspace(
        0.5, 2, geo.rho_face_norm.shape[0], dtype=jax_utils.get_dtype()
    )
    v_heat_face_el = jnp.linspace(
        -0.5, -2, geo.rho_face_norm.shape[0], dtype=jax_utils.get_dtype()
    )

    return (
        transport_coeffs.TransportCoeffs(
            chi_face_ion=chi_face_ion,
            chi_face_el=chi_face_el,
            d_face_el=d_face_el,
            v_face_el=v_face_el,
            v_heat_face_ion=v_heat_face_ion,
            v_heat_face_el=v_heat_face_el,
        ),
        component_state,
    )


class FixedTransportConfig(transport_config_base.ComponentTransportConfigBase):
  """Fixed transport config for a model that always returns fixed values."""

  model_name: Annotated[Literal['fixed'], torax_pydantic.JAX_STATIC] = 'fixed'

  def build_transport_model(self) -> FixedTransportModel:
    return FixedTransportModel()


def setUpModule():
  # Register the fixed transport config.
  register_model.register_transport_model(FixedTransportConfig)


def _make_pedestal_output(
    rho_norm_top: float = 1.0,
    confinement_mode: pedestal_runtime_params_lib.ConfinementMode = (
        pedestal_runtime_params_lib.ConfinementMode.L_MODE
    ),
    adaptive_transport: bool = False,
) -> pedestal_model_output_lib.PedestalModelOutput:
  structure = pedestal_structure.PedestalStructure(
      rho_norm_top=jnp.asarray(rho_norm_top),
      T_i_top=jnp.asarray(4.0),
      T_e_top=jnp.asarray(4.0),
      n_e_top=jnp.asarray(0.6e20),
  )
  if adaptive_transport:
    return pedestal_model_output_lib.AdaptiveTransportPedestalModelOutput(
        structure=structure,
        confinement_mode=jnp.asarray(confinement_mode),
    )
  return pedestal_model_output_lib.IBCPedestalModelOutput(
      structure=structure,
      confinement_mode=jnp.asarray(confinement_mode),
  )


def _build_smoothing_matrix_for_n_rho(
    n_rho: int,
) -> tuple[array_typing.Array, array_typing.Array]:
  """Returns the transport smoothing matrix and face grid for a circular geo."""
  config_dict = default_configs.get_default_config_dict()
  config_dict['geometry'] = {'model_name': 'circular', 'n_rho': n_rho}
  config_dict['transport'] = {
      'smoothing_width': 0.1,
      'core_transport_models': {
          'prescribed': {'model_name': 'prescribed', 'chi_i': 1.0}
      },
  }
  torax_config = config.ToraxConfig.from_dict(config_dict)
  runtime_params = build_runtime_params.RuntimeParamsProvider.from_config(
      torax_config
  )(t=torax_config.time_step_calculator.t_initial)
  geo = torax_config.geometry.build_runtime_params(
      t=torax_config.time_step_calculator.t_initial
  ).geometry
  matrix = transport_model._build_smoothing_matrix(
      runtime_params.transport,
      geo,
      _make_pedestal_output(rho_norm_top=1.0),
      internal_boundary_conditions_lib.InternalBoundaryConditions.empty(geo),
  )
  return matrix, geo.rho_face_norm


class TransportMaskingTest(parameterized.TestCase):
  """Tests for output masking in transport models."""

  def test_single_model_masking(self):
    """Tests that disabling a channel zeroes its output in a single model."""
    config_dict = default_configs.get_default_config_dict()
    config_dict['transport'] = {
        # Set the min values to 0.0 to avoid clipping overriding the masking.
        'chi_min': 0.0,
        'D_e_min': 0.0,
        'core_transport_models': {
            'fixed': {
                'model_name': 'fixed',
                'disable_chi_i': True,  # Should be zeroed
                'disable_D_e': False,  # Should be present
            },
        },
    }
    torax_config = config.ToraxConfig.from_dict(config_dict)
    core_profiles, runtime_params, geo = (
        core_profile_helpers.make_initial_inputs(torax_config)
    )
    ibc = internal_boundary_conditions_lib.InternalBoundaryConditions.empty(geo)
    model = torax_config.transport.build_transport_model()
    coeffs, _ = model(
        runtime_params,
        geo,
        core_profiles,
        pedestal_model_output_lib.IBCPedestalModelOutput.empty(),
        ibc,
        transport_state=model.initial_state(runtime_params),
    )

    # Verify chi_i and v_heat_face_ion are zeroed out, while v_heat_face_el is
    # preserved.
    np.testing.assert_allclose(coeffs.total.chi_face_ion, 0.0)
    self.assertIsNotNone(coeffs.core_components['fixed'].v_heat_face_ion)
    self.assertIsNotNone(coeffs.total.v_heat_face_ion)
    self.assertIsNotNone(coeffs.total.v_heat_face_el)
    np.testing.assert_allclose(
        coeffs.core_components['fixed'].v_heat_face_ion, 0.0
    )
    np.testing.assert_allclose(coeffs.total.v_heat_face_ion, 0.0)
    self.assertFalse(np.allclose(coeffs.total.v_heat_face_el, 0.0))

    # Verify D_e is non-zero (FixedTransportModel returns non-zero values)
    self.assertFalse(np.allclose(coeffs.total.d_face_el, 0.0))

  def test_combined_model_masking(self):
    """Tests that masking works correctly in a combined model."""
    config_dict = default_configs.get_default_config_dict()
    config_dict['transport'] = {
        'core_transport_models': {
            'base': {
                'model_name': 'fixed',  # Base model
                'disable_chi_i': False,
                'disable_D_e': False,
            },
            'additive': {
                'model_name': 'fixed',  # Additive model with selective enable
                'disable_chi_i': True,  # Should NOT add to chi_i
                'disable_D_e': False,  # Should add to D_e
            },
        },
        'chi_min': 0.0,
        'D_e_min': 0.0,
    }
    torax_config = config.ToraxConfig.from_dict(config_dict)
    model = torax_config.transport.build_transport_model()
    core_profiles, runtime_params, geo = (
        core_profile_helpers.make_initial_inputs(torax_config)
    )
    pedestal_output = _make_pedestal_output(rho_norm_top=1.0)

    ibc = internal_boundary_conditions_lib.InternalBoundaryConditions.empty(geo)
    coeffs, _ = model(
        runtime_params,
        geo,
        core_profiles,
        pedestal_output,
        ibc,
        transport_state=model.initial_state(runtime_params),
    )

    # Reference single model run to compare against
    single_config_dict = default_configs.get_default_config_dict()
    single_config_dict['transport'] = {
        'core_transport_models': {
            'fixed': {
                'model_name': 'fixed',
                'disable_chi_i': False,
                'disable_D_e': False,
            }
        },
        'chi_min': 0.0,
        'D_e_min': 0.0,
    }
    single_torax_config = config.ToraxConfig.from_dict(single_config_dict)
    single_model = single_torax_config.transport.build_transport_model()
    single_runtime = build_runtime_params.RuntimeParamsProvider.from_config(
        single_torax_config
    )(t=0.0)
    ref_coeffs, _ = single_model(
        single_runtime,
        geo,
        core_profiles,
        pedestal_output,
        ibc,
        transport_state=single_model.initial_state(single_runtime),
    )

    # chi_i should be approx equal to single model (1x contribution)
    # The first model adds it, the second model has it disabled (adds 0)
    np.testing.assert_allclose(
        coeffs.total.chi_face_ion, ref_coeffs.total.chi_face_ion, rtol=1e-5
    )

    # D_e should be approx double the single model (2x contribution)
    # Both models add to it.
    np.testing.assert_allclose(
        coeffs.total.d_face_el, 2 * ref_coeffs.total.d_face_el, rtol=1e-5
    )

  def test_zero_out_channel_enabled(self):
    model = FixedTransportModel()
    runtime_params = mock.create_autospec(
        transport_runtime_params_lib.ComponentRuntimeParams,
        disable_chi_i=False,
        disable_chi_e=False,
        disable_D_e=False,
        disable_V_e=False,
    )

    coeffs = transport_coeffs.TransportCoeffs(
        chi_face_ion=jnp.array([1.0]),
        chi_face_el=jnp.array([1.0]),
        d_face_el=jnp.array([1.0]),
        v_face_el=jnp.array([1.0]),
    )
    new_coeffs = model.zero_out_disabled_channels(runtime_params, coeffs)
    self.assertEqual(new_coeffs.chi_face_ion[0], 1.0)
    self.assertEqual(new_coeffs.d_face_el[0], 1.0)

  def test_zero_out_channel_disabled(self):
    model = FixedTransportModel()
    runtime_params = mock.create_autospec(
        transport_runtime_params_lib.ComponentRuntimeParams,
        disable_chi_i=True,
        disable_chi_e=False,
        disable_D_e=False,
        disable_V_e=False,
    )

    coeffs = transport_coeffs.TransportCoeffs(
        chi_face_ion=jnp.array([1.0]),
        chi_face_el=jnp.array([1.0]),
        d_face_el=jnp.array([1.0]),
        v_face_el=jnp.array([1.0]),
        v_heat_face_ion=jnp.array([2.0]),
        v_heat_face_el=jnp.array([-3.0]),
    )
    new_coeffs_disabled = model.zero_out_disabled_channels(
        runtime_params, coeffs
    )
    self.assertEqual(new_coeffs_disabled.chi_face_ion[0], 0.0)
    self.assertEqual(new_coeffs_disabled.d_face_el[0], 1.0)
    self.assertIsNotNone(new_coeffs_disabled.v_heat_face_ion)
    self.assertIsNotNone(new_coeffs_disabled.v_heat_face_el)
    self.assertEqual(new_coeffs_disabled.v_heat_face_ion[0], 0.0)
    self.assertEqual(new_coeffs_disabled.v_heat_face_el[0], -3.0)

  def test_domain_restriction(self):
    """Tests that channels are masked by domain restriction."""
    config_dict = default_configs.get_default_config_dict()
    config_dict['transport'] = {
        'chi_min': 0.0,
        'D_e_min': 0.0,
        'V_e_min': 0.0,
        'smoothing_width': 0.0,
        'core_transport_models': {
            'fixed': {
                'model_name': 'fixed',
                'rho_max': 0.8,
            },
        },
    }
    torax_config = config.ToraxConfig.from_dict(config_dict)
    core_profiles, runtime_params, geo = (
        core_profile_helpers.make_initial_inputs(torax_config)
    )
    ibc = internal_boundary_conditions_lib.InternalBoundaryConditions.empty(geo)
    transport_model_instance = torax_config.transport.build_transport_model()
    coeffs, _ = transport_model_instance(
        runtime_params,
        geo,
        core_profiles,
        pedestal_model_output_lib.IBCPedestalModelOutput.empty(),
        ibc,
        transport_state=transport_model_instance.initial_state(runtime_params),
    )

    # Find index where rho > 0.8
    cutoff_idx = np.searchsorted(geo.rho_face_norm, 0.8, side='right')

    # Verify main channel is zeroed
    np.testing.assert_allclose(coeffs.total.chi_face_ion[cutoff_idx:], 0.0)

    # Verify individual model output in core_components remains raw/unmasked.
    model_output = coeffs.core_components['fixed']
    self.assertIsInstance(model_output, transport_coeffs.TransportCoeffs)
    expected_raw_chi_i = jnp.linspace(
        0.5, 2, geo.rho_face_norm.shape[0], dtype=jax_utils.get_dtype()
    )
    np.testing.assert_allclose(model_output.chi_face_ion, expected_raw_chi_i)


class TransportModelTest(parameterized.TestCase):

  def test_combining(self):
    config_dict = default_configs.get_default_config_dict()
    config_dict['transport'] = {
        'core_transport_models': {
            'inner': {
                'model_name': 'prescribed',
                'rho_max': 0.2,
                'chi_i': 1.0,
            },
            'mid': {
                'model_name': 'prescribed',
                'rho_min': 0.2,
                'rho_max': 0.8,
                'chi_i': 2.0,
            },
            'outer': {
                'model_name': 'prescribed',
                'rho_min': 0.5,
                'chi_i': 3.0,
            },
        },
        'pedestal_transport_models': {
            'pedestal_prescribed': {'model_name': 'prescribed', 'chi_i': 0.1}
        },
    }
    config_dict['pedestal'] = {
        'structure_model': {'model_name': 'set_T_top_n_top'}
    }
    torax_config = config.ToraxConfig.from_dict(config_dict)
    model = torax_config.transport.build_transport_model()
    core_profiles, runtime_params, geo = (
        core_profile_helpers.make_initial_inputs(torax_config)
    )
    pedestal_output = _make_pedestal_output(
        rho_norm_top=0.91,
        confinement_mode=pedestal_runtime_params_lib.ConfinementMode.H_MODE,
    )

    ibc = internal_boundary_conditions_lib.InternalBoundaryConditions.empty(geo)
    coeffs, _ = model(
        runtime_params,
        geo,
        core_profiles,
        pedestal_output,
        ibc,
        transport_state=model.initial_state(runtime_params),
    )
    # Target:
    # - 0.1 for rho = [rho_norm_top, rho_max]
    # - 3 for rho = (0.8, rho_norm_top), to check pedestal overrides it
    # - 5 for rho = (0.5, 0.8], to check case where models overlap
    # - 2 for rho = (0.2, 0.5], to check case rho_min_1 == rho_max_2
    # - 1 for rho = [0, 0.2], to check case where rho_min = 0
    target = jnp.where(geo.rho_face_norm <= 0.91, 3.0, 0.1)
    target = jnp.where(geo.rho_face_norm <= 0.8, 5.0, target)
    target = jnp.where(geo.rho_face_norm <= 0.5, 2.0, target)
    target = jnp.where(geo.rho_face_norm <= 0.2, 1.0, target)
    np.testing.assert_allclose(coeffs.total.chi_face_ion, target)
    expected_core = jnp.where(geo.rho_face_norm <= 0.91, target, 0.0)
    expected_pedestal = jnp.where(geo.rho_face_norm > 0.91, 0.1, 0.0)
    np.testing.assert_allclose(coeffs.core.chi_face_ion, expected_core)
    np.testing.assert_allclose(coeffs.pedestal.chi_face_ion, expected_pedestal)

  def test_chi_min(self):
    config_dict = default_configs.get_default_config_dict()
    config_dict['transport'] = {
        'core_transport_models': {
            'prescribed': {
                'model_name': 'prescribed',
                'rho_min': 0.5,
                'chi_i': 2.0,
            }
        },
        'chi_min': 1.0,
    }
    config_dict['pedestal'] = {
        'structure_model': {'model_name': 'set_T_top_n_top'}
    }
    torax_config = config.ToraxConfig.from_dict(config_dict)
    model = torax_config.transport.build_transport_model()
    core_profiles, runtime_params, geo = (
        core_profile_helpers.make_initial_inputs(torax_config)
    )
    pedestal_output = _make_pedestal_output(
        rho_norm_top=0.91,
        confinement_mode=pedestal_runtime_params_lib.ConfinementMode.H_MODE,
    )

    ibc = internal_boundary_conditions_lib.InternalBoundaryConditions.empty(geo)
    coeffs, _ = model(
        runtime_params,
        geo,
        core_profiles,
        pedestal_output,
        ibc,
        transport_state=model.initial_state(runtime_params),
    )
    # Target:
    # - 1.0 for rho > rho_norm_top, set by pedestal chi_min
    # - 2.0 for rho = (0.5, rho_norm_top), set by the core model
    # - 1.0 for rho = [0.0, 0.5], set by core chi_min
    target = jnp.where(geo.rho_face_norm <= 0.91, 2.0, 1.0)
    target = jnp.where(geo.rho_face_norm <= 0.5, 1.0, target)
    expected_core = jnp.where(geo.rho_face_norm <= 0.5, 1.0, 2.0)
    expected_core = jnp.where(geo.rho_face_norm <= 0.91, expected_core, 0.0)
    expected_pedestal = jnp.where(geo.rho_face_norm > 0.91, 1.0, 0.0)
    np.testing.assert_allclose(coeffs.total.chi_face_ion, target)
    np.testing.assert_allclose(coeffs.core.chi_face_ion, expected_core)
    np.testing.assert_allclose(coeffs.pedestal.chi_face_ion, expected_pedestal)

  def test_build_smoothing_matrix_zero_width_is_identity(self):
    """Tests that a zero smoothing width produces an identity matrix."""
    config_dict = {
        'smoothing_width': 0.0,
        'core_transport_models': {
            'prescribed': {'model_name': 'prescribed', 'chi_i': 1.0}
        },
    }
    _, runtime_params, geo = self._build_model_and_params(config_dict)
    pedestal_output = _make_pedestal_output(rho_norm_top=0.91)
    matrix = transport_model._build_smoothing_matrix(
        runtime_params.transport,
        geo,
        pedestal_output,
        internal_boundary_conditions_lib.InternalBoundaryConditions.empty(geo),
    )
    np.testing.assert_allclose(
        matrix, np.eye(len(geo.rho_face_norm)), atol=1e-7
    )

  def test_build_smoothing_matrix_row_sums_and_constant_invariance(self):
    """Tests that matrix rows sum to 1 and preserve constant profiles."""
    config_dict = {
        'smoothing_width': 0.08,
        'core_transport_models': {
            'prescribed': {'model_name': 'prescribed', 'chi_i': 1.0}
        },
    }
    _, runtime_params, geo = self._build_model_and_params(config_dict)
    pedestal_output = _make_pedestal_output(rho_norm_top=0.91)
    matrix = transport_model._build_smoothing_matrix(
        runtime_params.transport,
        geo,
        pedestal_output,
        internal_boundary_conditions_lib.InternalBoundaryConditions.empty(geo),
    )
    row_sums = np.sum(matrix, axis=1)
    np.testing.assert_allclose(row_sums, np.ones_like(row_sums), atol=1e-6)

    constant_profile = jnp.full_like(geo.rho_face_norm, 3.5)
    smoothed = jnp.dot(matrix, constant_profile)
    np.testing.assert_allclose(smoothed, constant_profile, atol=1e-6)

  def test_build_smoothing_matrix_zone_isolation(self):
    """Tests that matrix is identity for points outside defined smoothing zones."""
    config_dict = {
        'smoothing_zones': [
            {'rho_min': 0.3, 'rho_max': 0.7, 'smoothing_width': 0.05},
        ],
        'core_transport_models': {
            'prescribed': {'model_name': 'prescribed', 'chi_i': 1.0}
        },
    }
    _, runtime_params, geo = self._build_model_and_params(config_dict)
    pedestal_output = _make_pedestal_output(rho_norm_top=0.91)
    matrix = transport_model._build_smoothing_matrix(
        runtime_params.transport,
        geo,
        pedestal_output,
        internal_boundary_conditions_lib.InternalBoundaryConditions.empty(geo),
    )

    outside_mask = (geo.rho_face_norm < 0.3) | (geo.rho_face_norm > 0.7)
    outside_indices = np.where(outside_mask)[0]
    for idx in outside_indices:
      expected_row = np.zeros(len(geo.rho_face_norm))
      expected_row[idx] = 1.0
      np.testing.assert_allclose(matrix[idx], expected_row, atol=1e-7)

  def test_build_smoothing_matrix_pedestal_boundary_isolation(self):
    """Tests that smoothing matrix is identity at/above pedestal top in IBC mode."""
    config_dict = default_configs.get_default_config_dict()
    config_dict['transport'] = {
        'smoothing_width': 0.08,
        'core_transport_models': {
            'prescribed': {'model_name': 'prescribed', 'chi_i': 1.0}
        },
    }
    config_dict['pedestal'] = {
        'structure_model': {'model_name': 'set_T_top_n_top'},
        'mode': 'internal_boundary_condition',
    }
    torax_config = config.ToraxConfig.from_dict(config_dict)
    runtime_params = build_runtime_params.RuntimeParamsProvider.from_config(
        torax_config
    )(t=torax_config.time_step_calculator.t_initial)
    geo = torax_config.geometry.build_runtime_params(
        t=torax_config.time_step_calculator.t_initial
    ).geometry
    pedestal_output = _make_pedestal_output(
        rho_norm_top=0.8,
        confinement_mode=pedestal_runtime_params_lib.ConfinementMode.H_MODE,
    )
    matrix = transport_model._build_smoothing_matrix(
        runtime_params.transport,
        geo,
        pedestal_output,
        internal_boundary_conditions_lib.InternalBoundaryConditions.empty(geo),
    )

    pedestal_mask = geo.rho_face_norm >= 0.8
    pedestal_indices = np.where(pedestal_mask)[0]
    for idx in pedestal_indices:
      expected_row = np.zeros(len(geo.rho_face_norm))
      expected_row[idx] = 1.0
      np.testing.assert_allclose(matrix[idx], expected_row, atol=1e-7)

  def test_build_pedestal_smoothing_matrix_zero_width_is_identity(self):
    config_dict = default_configs.get_default_config_dict()
    config_dict['transport'] = {'pedestal_smoothing_width': 0.0}
    torax_config = config.ToraxConfig.from_dict(config_dict)
    runtime_params = build_runtime_params.RuntimeParamsProvider.from_config(
        torax_config
    )(t=torax_config.time_step_calculator.t_initial)
    geo = torax_config.geometry.build_runtime_params(
        t=torax_config.time_step_calculator.t_initial
    ).geometry
    pedestal_output = _make_pedestal_output(rho_norm_top=0.8)
    matrix = transport_model._build_pedestal_smoothing_matrix(
        runtime_params.transport,
        geo,
        pedestal_output,
    )
    np.testing.assert_allclose(matrix, np.eye(len(geo.rho_face_norm)))

  def test_build_pedestal_smoothing_matrix_isolation_and_row_sums(self):
    config_dict = default_configs.get_default_config_dict()
    config_dict['transport'] = {'pedestal_smoothing_width': 0.05}
    torax_config = config.ToraxConfig.from_dict(config_dict)
    runtime_params = build_runtime_params.RuntimeParamsProvider.from_config(
        torax_config
    )(t=torax_config.time_step_calculator.t_initial)
    geo = torax_config.geometry.build_runtime_params(
        t=torax_config.time_step_calculator.t_initial
    ).geometry
    pedestal_output = _make_pedestal_output(rho_norm_top=0.8)
    matrix = transport_model._build_pedestal_smoothing_matrix(
        runtime_params.transport,
        geo,
        pedestal_output,
    )

    core_mask = geo.rho_face_norm < 0.8
    ped_mask = geo.rho_face_norm >= 0.8
    # Core rows should be identity.
    for idx in np.where(core_mask)[0]:
      expected_row = np.zeros(len(geo.rho_face_norm))
      expected_row[idx] = 1.0
      np.testing.assert_allclose(matrix[idx], expected_row, atol=1e-7)

    # Pedestal rows should have zero weights in the core.
    np.testing.assert_allclose(matrix[ped_mask][:, core_mask], 0.0)
    # Row sums in the pedestal region should normalize to 1.
    np.testing.assert_allclose(np.sum(matrix[ped_mask], axis=1), 1.0, atol=1e-6)

  def test_smoothing_zones(self):
    """Tests that smoothing_zones smoothes transport coefficients in the specified region."""
    config_dict = default_configs.get_default_config_dict()
    config_dict['transport'] = {
        'smoothing_zones': [
            {'rho_min': 0.3, 'rho_max': 0.7, 'smoothing_width': 0.08},
        ],
        'core_transport_models': {
            'inner': {
                'model_name': 'prescribed',
                'rho_max': 0.5,
                'chi_i': 1.0,
            },
            'outer': {
                'model_name': 'prescribed',
                'rho_min': 0.5,
                'chi_i': 5.0,
            },
        },
        'chi_min': 0.0,
    }
    torax_config = config.ToraxConfig.from_dict(config_dict)
    model = torax_config.transport.build_transport_model()
    core_profiles, runtime_params, geo = (
        core_profile_helpers.make_initial_inputs(torax_config)
    )
    pedestal_output = _make_pedestal_output(rho_norm_top=0.95)
    ibc = internal_boundary_conditions_lib.InternalBoundaryConditions.empty(geo)
    coeffs, _ = model(
        runtime_params,
        geo,
        core_profiles,
        pedestal_output,
        ibc,
        transport_state=model.initial_state(runtime_params),
    )
    self.assertEqual(coeffs.total.chi_face_ion.shape, geo.rho_face_norm.shape)

    # 1. Unsmoothed regions: rho < 0.25 should equal 1.0,
    # rho > 0.75 should equal 5.0
    unsmoothed_left = geo.rho_face_norm < 0.25
    unsmoothed_right = geo.rho_face_norm > 0.75
    np.testing.assert_allclose(
        coeffs.total.chi_face_ion[unsmoothed_left], 1.0, atol=1e-5
    )
    np.testing.assert_allclose(
        coeffs.total.chi_face_ion[unsmoothed_right], 5.0, atol=1e-5
    )

    # 2. Inside smoothing zone: left of step (rho in (0.4, 0.5))
    # smoothed upwards (> 1.0), right of step (rho in (0.5, 0.6))
    # smoothed downwards (< 5.0).
    near_step_left = np.where(
        (geo.rho_face_norm > 0.4) & (geo.rho_face_norm < 0.5)
    )[0]
    near_step_right = np.where(
        (geo.rho_face_norm > 0.5) & (geo.rho_face_norm < 0.6)
    )[0]
    self.assertTrue(np.all(coeffs.total.chi_face_ion[near_step_left] > 1.0))
    self.assertTrue(np.all(coeffs.total.chi_face_ion[near_step_right] < 5.0))

  def test_smoothing_width_shortcut(self):
    """Tests that setting smoothing_width applies full-domain smoothing."""
    config_small = {
        'smoothing_width': 0.02,
        'core_transport_models': {
            'inner': {
                'model_name': 'prescribed',
                'rho_max': 0.5,
                'chi_i': 1.0,
            },
            'outer': {
                'model_name': 'prescribed',
                'rho_min': 0.5,
                'chi_i': 5.0,
            },
        },
        'chi_min': 0.0,
    }
    config_large = {
        'smoothing_width': 0.12,
        'core_transport_models': {
            'inner': {
                'model_name': 'prescribed',
                'rho_max': 0.5,
                'chi_i': 1.0,
            },
            'outer': {
                'model_name': 'prescribed',
                'rho_min': 0.5,
                'chi_i': 5.0,
            },
        },
        'chi_min': 0.0,
    }

    model_small, params_small, geo = self._build_model_and_params(config_small)
    model_large, params_large, _ = self._build_model_and_params(config_large)

    pedestal_output = _make_pedestal_output(rho_norm_top=1.0)

    ibc = internal_boundary_conditions_lib.InternalBoundaryConditions.empty(geo)
    coeffs_small, _ = model_small(
        params_small,
        geo,
        mock.ANY,
        pedestal_output,
        ibc,
        transport_state=model_small.initial_state(params_small),
    )
    coeffs_large, _ = model_large(
        params_large,
        geo,
        mock.ANY,
        pedestal_output,
        ibc,
        transport_state=model_large.initial_state(params_large),
    )

    idx_left = np.where(
        (geo.rho_face_norm > 0.35) & (geo.rho_face_norm < 0.45)
    )[0]
    self.assertTrue(
        np.all(
            coeffs_large.total.chi_face_ion[idx_left]
            > coeffs_small.total.chi_face_ion[idx_left]
        )
    )

  def test_error_if_pedestal_model_defines_rho_min(self):
    config_dict = default_configs.get_default_config_dict()
    config_dict['transport'] = {
        'core_transport_models': {'prescribed': {'model_name': 'prescribed'}},
        'pedestal_transport_models': {
            'pedestal_prescribed': {
                'model_name': 'prescribed',
                'rho_min': 0.1,
            }
        },
    }
    with self.assertRaisesRegex(
        ValueError, 'rho_min and rho_max not supported'
    ):
      config.ToraxConfig.from_dict(config_dict)

  def test_error_if_pedestal_model_defines_rho_max(self):
    config_dict = default_configs.get_default_config_dict()
    config_dict['transport'] = {
        'core_transport_models': {'prescribed': {'model_name': 'prescribed'}},
        'pedestal_transport_models': {
            'pedestal_prescribed': {
                'model_name': 'prescribed',
                'rho_max': 0.9,
            }
        },
    }
    with self.assertRaisesRegex(
        ValueError, 'rho_min and rho_max not supported'
    ):
      config.ToraxConfig.from_dict(config_dict)

  def _build_model_and_params(self, transport_config, *, n_rho=None):
    config_dict = default_configs.get_default_config_dict()
    if n_rho is not None:
      config_dict['geometry'] = {'model_name': 'circular', 'n_rho': n_rho}
    config_dict['transport'] = transport_config
    torax_config = config.ToraxConfig.from_dict(config_dict)
    model = torax_config.transport.build_transport_model()
    geo = torax_config.geometry.build_runtime_params(
        t=torax_config.time_step_calculator.t_initial
    ).geometry
    runtime_params = build_runtime_params.RuntimeParamsProvider.from_config(
        torax_config
    )(
        t=torax_config.time_step_calculator.t_initial,
    )
    return model, runtime_params, geo

  def test_merge_mode_overwrite(self):
    """Tests that OVERWRITE mode wipes previous values in active region."""
    # Model 1: Value 1.0 everywhere.
    # Model 2: Value 2.0 in rho > 0.5. MergeMode = OVERWRITE.
    config_dict = {
        'core_transport_models': {
            'model_1': {'model_name': 'prescribed', 'chi_i': 1.0},
            'model_2': {
                'model_name': 'prescribed',
                'rho_min': 0.5,
                'chi_i': 2.0,
                'merge_mode': 'overwrite',
            },
        },
        'chi_min': 0.0,
    }
    model, runtime_params, geo = self._build_model_and_params(config_dict)
    pedestal_output = _make_pedestal_output(
        rho_norm_top=1.0
    )  # No pedestal restriction for this test

    ibc = internal_boundary_conditions_lib.InternalBoundaryConditions.empty(geo)
    coeffs, _ = model(
        runtime_params,
        geo,
        mock.ANY,
        pedestal_output,
        ibc,
        transport_state=model.initial_state(runtime_params),
    )

    # Expected: 1.0 for rho <= 0.5, 2.0 for rho > 0.5
    target = jnp.where(geo.rho_face_norm <= 0.5, 1.0, 2.0)
    np.testing.assert_allclose(coeffs.total.chi_face_ion, target)

  def test_overwrite_locks_subsequent(self):
    """Tests that OVERWRITE mode prevents subsequent ADD models from modifying the region."""
    # Model 1: Overwrite, Value 1.0 in rho > 0.5.
    # Model 2: Add, Value 2.0 everywhere.
    config_dict = {
        'core_transport_models': {
            'model_1': {
                'model_name': 'prescribed',
                'rho_min': 0.5,
                'chi_i': 1.0,
                'merge_mode': 'overwrite',
            },
            'model_2': {
                'model_name': 'prescribed',
                'chi_i': 2.0,
                'merge_mode': 'add',
            },
        },
        'chi_min': 0.0,
    }
    model, runtime_params, geo = self._build_model_and_params(config_dict)
    pedestal_output = _make_pedestal_output(rho_norm_top=1.0)

    ibc = internal_boundary_conditions_lib.InternalBoundaryConditions.empty(geo)
    coeffs, _ = model(
        runtime_params,
        geo,
        mock.ANY,
        pedestal_output,
        ibc,
        transport_state=model.initial_state(runtime_params),
    )

    expected = jnp.where(geo.rho_face_norm <= 0.5, 2.0, 1.0)
    # Model 2 is locked out of rho > 0.5 by Model 1's OVERWRITE.
    np.testing.assert_allclose(coeffs.total.chi_face_ion, expected)

  def test_disable_channel_transparency(self):
    """Tests that disabling a channel makes the overwrite transparent for that channel."""
    # Model 1: Value 1.0 for chi_i and chi_e.
    # Model 2: Overwrite, Value 2.0 in rho > 0.5. BUT disable_chi_e = True.
    # Result: chi_i should be 1.0 then 2.0. chi_e should be 1.0 everywhere
    # (transparent overwrite).
    config_dict = {
        'core_transport_models': {
            'model_1': {
                'model_name': 'prescribed',
                'chi_i': 1.0,
                'chi_e': 1.0,
            },
            'model_2': {
                'model_name': 'prescribed',
                'rho_min': 0.5,
                'chi_i': 2.0,
                'chi_e': 2.0,
                'merge_mode': 'overwrite',
                'disable_chi_e': True,
            },
        },
        'chi_min': 0.0,
    }
    model, runtime_params, geo = self._build_model_and_params(config_dict)
    pedestal_output = _make_pedestal_output(rho_norm_top=1.0)

    ibc = internal_boundary_conditions_lib.InternalBoundaryConditions.empty(geo)
    coeffs, _ = model(
        runtime_params,
        geo,
        mock.ANY,
        pedestal_output,
        ibc,
        transport_state=model.initial_state(runtime_params),
    )

    # chi_i: Overwritten in outer half.
    target_i = jnp.where(geo.rho_face_norm <= 0.5, 1.0, 2.0)
    np.testing.assert_allclose(coeffs.total.chi_face_ion, target_i)

    # chi_e: Not overwritten (transparent), so Model 1 value remains.
    # Model 2 contributes 0 because disable_chi_e=True, and it doesn't wipe
    # because it's disabled.
    target_e = jnp.ones_like(geo.rho_face_norm) * 1.0
    np.testing.assert_allclose(coeffs.total.chi_face_el, target_e)

  def test_call_invokes_constituent_models_and_combines(self):
    """Tests that TransportModel.__call__ invokes component models with correct arguments."""
    # We use a mock model to verify argument passing and output combining.
    mock_model = mock.MagicMock(spec=component.ComponentTransportModel)
    geo = mock.Mock(spec=geometry.Geometry)
    geo.rho_face_norm = jnp.linspace(0, 1, 10, dtype=jax_utils.get_dtype())
    geo.n_rho = 9

    mock_coeffs = transport_coeffs.TransportCoeffs(
        chi_face_ion=jnp.ones_like(geo.rho_face_norm),
        chi_face_el=jnp.ones_like(geo.rho_face_norm),
        d_face_el=jnp.ones_like(geo.rho_face_norm),
        v_face_el=jnp.ones_like(geo.rho_face_norm),
    )
    mock_model.return_value = (
        mock_coeffs,
        transport_state_lib.ComponentTransportState(),
    )
    mock_model.initial_state.return_value = (
        transport_state_lib.ComponentTransportState()
    )

    combined_model = transport_model.TransportModel(
        core_transport_models={'mock': mock_model},
        pedestal_transport_models={},
    )

    mock_params = mock.Mock()
    mock_params.disable_chi_i = False
    mock_params.disable_chi_e = False
    mock_params.disable_D_e = False
    mock_params.disable_V_e = False
    mock_params.merge_mode = enums.MergeMode.ADD
    mock_params.rho_min = 0.0
    mock_params.rho_max = 1.0

    combined_params = mock.create_autospec(
        transport_runtime_params_lib.RuntimeParams, instance=True
    )
    combined_params.core_transport_model_params = {'mock': mock_params}
    combined_params.pedestal_transport_model_params = {}
    combined_params.chi_min = 0.0
    combined_params.chi_max = 100.0
    combined_params.D_e_min = 0.0
    combined_params.D_e_max = 100.0
    combined_params.V_e_min = -100.0
    combined_params.V_e_max = 100.0
    combined_params.V_heat_min = -100.0
    combined_params.V_heat_max = 100.0
    combined_params.smoothing_width = 0.0
    combined_params.pedestal_smoothing_width = 0.0
    combined_params.smoothing_zones = ()

    pedestal_output = _make_pedestal_output(rho_norm_top=1.0)

    runtime_params = mock.Mock()
    runtime_params.transport = combined_params
    runtime_params.pedestal.mode = (
        pedestal_runtime_params_lib.Mode.INTERNAL_BOUNDARY_CONDITION
    )
    runtime_params.profile_conditions.internal_boundary_conditions = None
    core_profiles = mock.Mock()

    ibc = internal_boundary_conditions_lib.InternalBoundaryConditions.empty(geo)
    expected_two_point_mask = ibc.get_two_point_face_mask(geo)
    coeffs, _ = combined_model(
        runtime_params,
        geo,
        core_profiles,
        pedestal_output,
        ibc,
        transport_state=combined_model.initial_state(runtime_params),
    )

    self.assertEqual(mock_model.call_count, 1)
    call_args = mock_model.call_args
    self.assertEqual(call_args[0][0], mock_params)
    self.assertEqual(call_args[0][1], runtime_params)
    self.assertEqual(call_args[0][2], geo)
    self.assertEqual(call_args[0][3], core_profiles)
    np.testing.assert_array_equal(
        call_args[1]['two_point_mask'], expected_two_point_mask
    )
    self.assertIsInstance(
        call_args[1]['component_state'],
        transport_state_lib.ComponentTransportState,
    )

    # Check individual model outputs are preserved.
    self.assertIn('mock', coeffs.core_components)
    np.testing.assert_allclose(
        coeffs.core_components['mock'].chi_face_ion, mock_coeffs.chi_face_ion
    )
    np.testing.assert_allclose(
        coeffs.core_components['mock'].chi_face_el, mock_coeffs.chi_face_el
    )
    np.testing.assert_allclose(
        coeffs.core_components['mock'].d_face_el, mock_coeffs.d_face_el
    )
    np.testing.assert_allclose(
        coeffs.core_components['mock'].v_face_el, mock_coeffs.v_face_el
    )

    # Check that total matches combined output.
    np.testing.assert_allclose(
        coeffs.total.chi_face_ion, mock_coeffs.chi_face_ion
    )
    np.testing.assert_allclose(
        coeffs.total.chi_face_el, mock_coeffs.chi_face_el
    )
    np.testing.assert_allclose(coeffs.total.d_face_el, mock_coeffs.d_face_el)
    np.testing.assert_allclose(coeffs.total.v_face_el, mock_coeffs.v_face_el)

  @parameterized.named_parameters(
      dict(
          testcase_name='ibc_l_mode',
          confinement_mode=pedestal_runtime_params_lib.ConfinementMode.L_MODE,
          adaptive_transport=False,
          expected_core_in_ped=2.0,
          expected_ped_in_ped=0.0,
      ),
      dict(
          testcase_name='ibc_h_mode',
          confinement_mode=pedestal_runtime_params_lib.ConfinementMode.H_MODE,
          adaptive_transport=False,
          expected_core_in_ped=0.0,
          expected_ped_in_ped=0.5,
      ),
      dict(
          testcase_name='ibc_transitioning_to_h_mode',
          confinement_mode=(
              pedestal_runtime_params_lib.ConfinementMode
              .TRANSITIONING_TO_H_MODE
          ),
          adaptive_transport=False,
          expected_core_in_ped=0.0,
          expected_ped_in_ped=0.5,
      ),
      dict(
          testcase_name='ibc_transitioning_to_l_mode',
          confinement_mode=(
              pedestal_runtime_params_lib.ConfinementMode
              .TRANSITIONING_TO_L_MODE
          ),
          adaptive_transport=False,
          expected_core_in_ped=0.0,
          expected_ped_in_ped=0.5,
      ),
      dict(
          testcase_name='adaptive_transport_h_mode',
          confinement_mode=pedestal_runtime_params_lib.ConfinementMode.H_MODE,
          adaptive_transport=True,
          expected_core_in_ped=2.0,
          expected_ped_in_ped=0.5,
      ),
  )
  def test_pedestal_output_internal_boundary_condition_masking(
      self,
      confinement_mode,
      adaptive_transport,
      expected_core_in_ped,
      expected_ped_in_ped,
  ):
    model, runtime_params, geo = self._build_model_and_params({
        'core_transport_models': {
            'prescribed': {'model_name': 'prescribed', 'chi_i': 2.0}
        },
        'pedestal_transport_models': {
            'prescribed': {'model_name': 'prescribed', 'chi_i': 0.5}
        },
    })
    ibc = internal_boundary_conditions_lib.InternalBoundaryConditions.empty(geo)
    ped_mask = geo.rho_face_norm >= 0.8
    output = _make_pedestal_output(
        rho_norm_top=0.8,
        confinement_mode=confinement_mode,
        adaptive_transport=adaptive_transport,
    )
    coeffs, _ = model(
        runtime_params,
        geo,
        mock.ANY,
        output,
        ibc,
        transport_state=model.initial_state(runtime_params),
    )
    np.testing.assert_allclose(
        coeffs.core.chi_face_ion,
        np.where(ped_mask, expected_core_in_ped, 2.0),
    )
    np.testing.assert_allclose(
        coeffs.pedestal.chi_face_ion,
        np.where(ped_mask, expected_ped_in_ped, 0.0),
    )

  @parameterized.parameters(50, 200, 500)
  def test_build_smoothing_matrix_fine_grid_is_finite_and_normalized(
      self, n_rho: int
  ):
    matrix, _ = _build_smoothing_matrix_for_n_rho(n_rho)
    with self.subTest('no_nan'):
      self.assertFalse(np.any(np.isnan(matrix)))  # pyrefly: ignore[no-matching-overload]
    with self.subTest('rows_normalized'):
      np.testing.assert_allclose(np.sum(matrix, axis=1), 1.0, atol=1e-6)

  @parameterized.named_parameters(
      dict(testcase_name='n_rho_200', n_rho=200, atol=2e-3),
      dict(testcase_name='n_rho_50', n_rho=50, atol=1e-2),
  )
  def test_build_smoothing_matrix_resolution_invariant(
      self, n_rho: int, atol: float
  ):
    rho_common = np.linspace(0.0, 1.0, 201)

    def _smoothed_on_common_grid(n: int) -> np.ndarray:
      matrix, rho_face_norm = _build_smoothing_matrix_for_n_rho(n)
      smooth_profile = 1.0 + 4.0 * jnp.exp(
          -(((rho_face_norm - 0.5) / 0.15) ** 2)
      )
      return np.interp(
          rho_common, rho_face_norm, jnp.dot(matrix, smooth_profile)
      )

    np.testing.assert_allclose(
        _smoothed_on_common_grid(n_rho),
        _smoothed_on_common_grid(500),
        atol=atol,
    )

  def test_add_mode_nan_outside_active_region_does_not_contaminate_accumulators(
      self,
  ):
    """Tests that in ADD mode, NaNs do not contaminate accumulators."""
    geo = mock.Mock(spec=geometry.Geometry)
    geo.rho_face_norm = jnp.linspace(0.0, 1.0, 11, dtype=jax_utils.get_dtype())

    # Model 1: OVERWRITE mode on outer half (rho > 0.5), sets values and locks
    # all channels on rho > 0.5.
    model_1 = mock.MagicMock(spec=component.ComponentTransportModel)
    model_1_coeffs = transport_coeffs.TransportCoeffs(
        chi_face_ion=jnp.full_like(geo.rho_face_norm, 10.0),
        chi_face_el=jnp.full_like(geo.rho_face_norm, 1.0),
        d_face_el=jnp.full_like(geo.rho_face_norm, 1.0),
        v_face_el=jnp.full_like(geo.rho_face_norm, -1.0),
    )
    model_1.return_value = (model_1_coeffs, mock.Mock())
    params_1 = mock.Mock()
    params_1.disable_chi_i = False
    params_1.disable_chi_e = False
    params_1.disable_D_e = False
    params_1.disable_V_e = False
    params_1.merge_mode = enums.MergeMode.OVERWRITE
    params_1.rho_min = 0.5
    params_1.rho_max = 1.0

    # Model 2: ADD mode.
    # - Active on inner region: rho_min = 0.0, rho_max = 0.4.
    # - NaNs outside [rho_min, rho_max] (rho > 0.4) for chi_e and d_e.
    # - disable_V_e = True, with NaNs everywhere in v_face_el
    #   (disabled channel).
    model_2 = mock.MagicMock(spec=component.ComponentTransportModel)
    nan_outside_domain = jnp.where(geo.rho_face_norm <= 0.4, 2.0, jnp.nan)
    model_2_coeffs = transport_coeffs.TransportCoeffs(
        chi_face_ion=jnp.zeros_like(geo.rho_face_norm),
        chi_face_el=nan_outside_domain,
        d_face_el=nan_outside_domain,
        v_face_el=jnp.full_like(geo.rho_face_norm, jnp.nan),
    )
    model_2.return_value = (model_2_coeffs, mock.Mock())
    params_2 = mock.Mock()
    params_2.disable_chi_i = True
    params_2.disable_chi_e = False
    params_2.disable_D_e = False
    params_2.disable_V_e = True
    params_2.merge_mode = enums.MergeMode.ADD
    params_2.rho_min = 0.0
    params_2.rho_max = 0.4

    # Model 3: ADD mode across entire domain [0.0, 1.0].
    # - NaNs on rho > 0.5 for chi_i, where channel is active for Model 3 but
    #   locked by Model 1 (locked channel).
    model_3 = mock.MagicMock(spec=component.ComponentTransportModel)
    nan_in_locked_region = jnp.where(geo.rho_face_norm <= 0.5, 2.0, jnp.nan)
    model_3_coeffs = transport_coeffs.TransportCoeffs(
        chi_face_ion=nan_in_locked_region,
        chi_face_el=jnp.zeros_like(geo.rho_face_norm),
        d_face_el=jnp.zeros_like(geo.rho_face_norm),
        v_face_el=jnp.zeros_like(geo.rho_face_norm),
    )
    model_3.return_value = (model_3_coeffs, mock.Mock())
    params_3 = mock.Mock()
    params_3.disable_chi_i = False
    params_3.disable_chi_e = True
    params_3.disable_D_e = True
    params_3.disable_V_e = True
    params_3.merge_mode = enums.MergeMode.ADD
    params_3.rho_min = 0.0
    params_3.rho_max = 1.0

    combined_model = transport_model.TransportModel(
        core_transport_models={
            'model_1': model_1,
            'model_2': model_2,
            'model_3': model_3,
        },
        pedestal_transport_models={},
    )
    combined_params = mock.create_autospec(
        transport_runtime_params_lib.RuntimeParams, instance=True
    )
    combined_params.core_transport_model_params = {
        'model_1': params_1,
        'model_2': params_2,
        'model_3': params_3,
    }
    combined_params.pedestal_transport_model_params = {}
    combined_params.chi_min = 0.0
    combined_params.chi_max = 100.0
    combined_params.D_e_min = 0.0
    combined_params.D_e_max = 100.0
    combined_params.V_e_min = -100.0
    combined_params.V_e_max = 100.0
    combined_params.V_heat_min = -100.0
    combined_params.V_heat_max = 100.0
    combined_params.smoothing_width = 0.0
    combined_params.pedestal_smoothing_width = 0.0
    combined_params.smoothing_zones = ()

    runtime_params = mock.Mock()
    runtime_params.transport = combined_params
    two_point_mask = np.zeros_like(geo.rho_face_norm, dtype=bool)
    core_profiles = mock.Mock()

    accumulated_coeffs, _, _ = combined_model._combine(
        models=combined_model.core_transport_models,
        params_map=combined_params.core_transport_model_params,
        runtime_params=runtime_params,
        geo=geo,
        core_profiles=core_profiles,
        two_point_mask=two_point_mask,
        component_states={
            'model_1': mock.Mock(),
            'model_2': mock.Mock(),
            'model_3': mock.Mock(),
        },
    )

    # Verify no NaNs in any accumulated channel.
    self.assertFalse(jnp.any(jnp.isnan(accumulated_coeffs.chi_face_ion)))
    self.assertFalse(jnp.any(jnp.isnan(accumulated_coeffs.chi_face_el)))
    self.assertFalse(jnp.any(jnp.isnan(accumulated_coeffs.d_face_el)))
    self.assertFalse(jnp.any(jnp.isnan(accumulated_coeffs.v_face_el)))

    # Verify exact values:
    # 1. chi_face_ion: Model 3 adds 2.0 for rho <= 0.5. Model 1 overwrote and
    # locked rho > 0.5 to 10.0; NaNs in Model 3 for rho > 0.5 are locked out.
    expected_chi_i = jnp.where(geo.rho_face_norm <= 0.5, 2.0, 10.0)
    np.testing.assert_allclose(accumulated_coeffs.chi_face_ion, expected_chi_i)

    # 2. chi_face_el & d_face_el: Model 2 adds 2.0 for rho <= 0.4.
    # NaNs in Model 2 for rho > 0.4 are outside [rho_min, rho_max].
    # Model 1 sets 1.0 for rho > 0.5. Region 0.4 < rho <= 0.5 has 0.0.
    expected_chi_e = jnp.where(
        geo.rho_face_norm <= 0.4,
        2.0,
        jnp.where(geo.rho_face_norm > 0.5, 1.0, 0.0),
    )
    np.testing.assert_allclose(accumulated_coeffs.chi_face_el, expected_chi_e)
    np.testing.assert_allclose(accumulated_coeffs.d_face_el, expected_chi_e)

    # 3. v_face_el: Model 2 has disable_V_e = True (disabled channel) with NaNs.
    # Model 1 sets -1.0 for rho > 0.5.
    expected_v_e = jnp.where(geo.rho_face_norm > 0.5, -1.0, 0.0)
    np.testing.assert_allclose(accumulated_coeffs.v_face_el, expected_v_e)

  def test_ibc_edge_band_isolates_smoothing_and_masks_ibc_only_faces(self):
    model, runtime_params, geo = self._build_model_and_params(
        {
            'smoothing_width': 0.15,
            'chi_min': 0.0,
            'core_transport_models': {
                'core': {
                    'model_name': 'prescribed',
                    'rho_max': 0.8,
                    'chi_i': 1.0,
                },
                'edge': {
                    'model_name': 'prescribed',
                    'rho_min': 0.8,
                    'chi_i': 100.0,
                },
            },
        },
        n_rho=25,
    )
    # n_rho = 25 uniform grid: IBC active on cells with rho_norm >= 0.80
    # (cells 20..24). Face 20 (0.80) borders evolved cell 19 and stays active;
    # faces 21..25 (0.84..1.00) touch only IBC cells and are zeroed and
    # excluded from core smoothing.
    edge_val = jnp.where(geo.rho_norm >= 0.8, 1.0, 0.0)
    ibc = internal_boundary_conditions_lib.InternalBoundaryConditions(
        T_i=edge_val,
        T_e=edge_val,
        n_e=edge_val,
    )
    coeffs, _ = model(
        runtime_params,
        geo,
        mock.ANY,
        pedestal_model_output_lib.IBCPedestalModelOutput.empty(),
        ibc,
        transport_state=model.initial_state(runtime_params),
    )
    core_faces = geo.rho_face_norm <= 0.8 + 1e-12
    edge_faces = ~core_faces
    with self.subTest('core_uncontaminated_by_edge_spike_or_zeros'):
      np.testing.assert_allclose(
          coeffs.core.chi_face_ion[core_faces], 1.0, atol=1e-12
      )
    with self.subTest('ibc_only_faces_zeroed'):
      np.testing.assert_array_equal(coeffs.core.chi_face_ion[edge_faces], 0.0)
    with self.subTest('raw_component_outputs_preserved'):
      np.testing.assert_allclose(
          coeffs.core_components['edge'].chi_face_ion[edge_faces], 100.0
      )

  def test_heat_convection_channels_clipped_to_bounds(self):
    model, runtime_params, geo = self._build_model_and_params({
        'smoothing_width': 0.0,
        'V_heat_min': -1.0,
        'V_heat_max': 1.5,
        'core_transport_models': {
            'prescribed': {'model_name': 'prescribed', 'chi_i': 1.0}
        },
    })
    v_heat = jnp.linspace(0.0, 3.0, len(geo.rho_face_norm))
    raw = dataclasses.replace(
        transport_coeffs.TransportCoeffs.zeros(geo),
        v_heat_face_ion=v_heat,
        v_heat_face_el=-v_heat,
    )
    clipped = model._apply_clipping(runtime_params.transport, raw)
    self.assertIsNotNone(clipped.v_heat_face_ion)
    self.assertIsNotNone(clipped.v_heat_face_el)
    np.testing.assert_allclose(
        clipped.v_heat_face_ion, jnp.clip(v_heat, -1.0, 1.5)
    )
    np.testing.assert_allclose(
        clipped.v_heat_face_el, jnp.clip(-v_heat, -1.0, 1.5)
    )

  def test_invalid_v_heat_bounds_raise(self):
    with self.assertRaisesRegex(ValueError, 'V_heat_min'):
      self._build_model_and_params({'V_heat_min': 5.0, 'V_heat_max': 5.0})

  def test_overwrite_with_none_v_heat_zeros_prior_add_v_heat(self):
    model, runtime_params, geo = self._build_model_and_params({
        'smoothing_width': 0.0,
        'core_transport_models': {
            'add': {'model_name': 'fixed'},
            'overwrite': {
                'model_name': 'prescribed',
                'merge_mode': 'overwrite',
                'rho_min': 0.5,
            },
        },
    })
    coeffs, _ = model(
        runtime_params,
        geo,
        mock.ANY,
        _make_pedestal_output(rho_norm_top=1.0),
        internal_boundary_conditions_lib.InternalBoundaryConditions.empty(geo),
        transport_state=model.initial_state(runtime_params),
    )
    expected_mask = geo.rho_face_norm <= 0.5
    add_coeffs = coeffs.core_components['add']
    self.assertIsNotNone(coeffs.total.v_heat_face_ion)
    self.assertIsNotNone(coeffs.total.v_heat_face_el)
    self.assertIsNotNone(add_coeffs.v_heat_face_ion)
    self.assertIsNotNone(add_coeffs.v_heat_face_el)
    np.testing.assert_allclose(
        coeffs.total.v_heat_face_ion,
        jnp.where(expected_mask, add_coeffs.v_heat_face_ion, 0.0),
    )
    np.testing.assert_allclose(
        coeffs.total.v_heat_face_el,
        jnp.where(expected_mask, add_coeffs.v_heat_face_el, 0.0),
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='l_mode_empty_ibc',
          confinement_mode=pedestal_runtime_params_lib.ConfinementMode.L_MODE,
          rho_norm_top=0.5,
          ibc_cells=[0.0, 0.0, 0.0, 0.0],
          expected=[False, False, False, False, False],
      ),
      dict(
          testcase_name='l_mode_edge_ibc',
          confinement_mode=pedestal_runtime_params_lib.ConfinementMode.L_MODE,
          rho_norm_top=0.5,
          ibc_cells=[0.0, 0.0, 1.0, 1.0],
          expected=[False, False, False, True, True],
      ),
      dict(
          testcase_name='h_mode_single_cell_ibc',
          confinement_mode=pedestal_runtime_params_lib.ConfinementMode.H_MODE,
          rho_norm_top=0.5,
          ibc_cells=[0.0, 0.0, 1.0, 0.0],
          expected=[False, False, True, True, True],
      ),
      dict(
          testcase_name='h_mode_with_wider_edge_ibc',
          confinement_mode=pedestal_runtime_params_lib.ConfinementMode.H_MODE,
          rho_norm_top=0.75,
          ibc_cells=[0.0, 1.0, 1.0, 1.0],
          expected=[False, False, True, True, True],
      ),
  )
  def test_get_combined_ibc_face_mask(
      self, confinement_mode, rho_norm_top, ibc_cells, expected
  ):
    geo = mock.Mock(spec=geometry.Geometry)
    geo.rho_face_norm = jnp.array([0.0, 0.25, 0.5, 0.75, 1.0])
    pedestal_output = pedestal_model_output_lib.IBCPedestalModelOutput(
        structure=pedestal_structure.PedestalStructure(
            rho_norm_top=jnp.asarray(rho_norm_top),
            T_i_top=jnp.asarray(4.0),
            T_e_top=jnp.asarray(4.0),
            n_e_top=jnp.asarray(0.6e20),
        ),
        confinement_mode=jnp.asarray(confinement_mode),
    )
    vals = jnp.array(ibc_cells)
    ibc = internal_boundary_conditions_lib.InternalBoundaryConditions(
        T_i=vals, T_e=vals, n_e=vals
    )
    np.testing.assert_array_equal(
        transport_model.get_combined_ibc_face_mask(geo, pedestal_output, ibc),
        expected,
    )


if __name__ == '__main__':
  absltest.main()
