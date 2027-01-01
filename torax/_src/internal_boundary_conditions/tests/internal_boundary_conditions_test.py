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

"""Unit tests for internal boundary conditions."""

from unittest import mock
from absl.testing import absltest
from absl.testing import parameterized
import jax.numpy as jnp
import numpy as np
import pydantic
from torax._src.config import runtime_params as runtime_params_lib
from torax._src.core_profiles import core_profiles as core_profiles_lib
from torax._src.core_profiles import runtime_params as core_profile_runtime_params
from torax._src.geometry import circular_geometry
from torax._src.internal_boundary_conditions import config as ibc_config_lib
from torax._src.internal_boundary_conditions import internal_boundary_conditions
from torax._src.internal_boundary_conditions import no_ibc
from torax._src.internal_boundary_conditions import prescribed
from torax._src.internal_boundary_conditions import runtime_params as ibc_runtime_params
from torax._src.orchestration import run_simulation
from torax._src.orchestration import sim_error
from torax._src.sources import core_sources as core_sources_lib
from torax._src.test_utils import default_configs
from torax._src.torax_pydantic import config
from torax._src.torax_pydantic import interpolated_param_2d
from torax._src.torax_pydantic import torax_pydantic

# pylint: disable=invalid-name


class PrescribedIBCTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('initial_time', 0.0, np.array([1.0, 0.0, 0.0, 2.0])),
      ('intermediate_time', 0.5, np.array([2.0, 0.0, 0.0, 3.0])),
      ('final_time', 1.0, np.array([3.0, 0.0, 0.0, 4.0])),
      ('after_final_time', 1.5, np.array([3.0, 0.0, 0.0, 4.0])),
  )
  def test_prescribed_ibc_config_build_runtime_params(self, t, expected_T_i):
    ibc_config = ibc_config_lib.PrescribedIBCConfig(
        T_i={
            0.0: {0: 1.0, 1: 2.0},
            1.0: {0: 3.0, 1: 4.0},
        }
    )
    grid = interpolated_param_2d.Grid1D.uniform_from_n_rho(4)
    interpolated_param_2d.set_grid(ibc_config, grid=grid)

    runtime_params = ibc_config.build_runtime_params(t)

    np.testing.assert_allclose(runtime_params.T_i, expected_T_i)
    np.testing.assert_allclose(
        runtime_params.T_e,
        np.array([0.0, 0.0, 0.0, 0.0]),
    )
    np.testing.assert_allclose(
        runtime_params.n_e,
        np.array([0.0, 0.0, 0.0, 0.0]),
    )

  def test_from_config(self):
    config_dict = {
        'model_name': 'prescribed',
        'T_e': {
            0.0: {
                0.2: 10.0,
                (0.5, 0.9): 20.0,
            }
        },
    }
    ibc = ibc_config_lib.PrescribedIBCConfig.model_validate(config_dict)

    grid = interpolated_param_2d.Grid1D.uniform_from_n_rho(4)
    interpolated_param_2d.set_grid(ibc, grid=grid)

    runtime_params = ibc.build_runtime_params(0.0)

    # Cell centers: [0.125, 0.375, 0.625, 0.875]
    # 0.2 is closest to 0.125 (cell 0). Value is 10.0.
    # (0.5, 0.9) covers cell 2 (0.625) and cell 3 (0.875).
    expected_T_e = np.array([10.0, 0.0, 20.0, 20.0])
    np.testing.assert_allclose(runtime_params.T_e, expected_T_e)

  def test_prescribed_ibc_build_runtime_params(self):
    ibc = ibc_config_lib.PrescribedIBCConfig()
    torax_pydantic.set_grid(ibc, torax_pydantic.Grid1D.uniform_from_n_rho(5))
    runtime_params = ibc.build_runtime_params(0.0)
    self.assertIsInstance(runtime_params, prescribed.RuntimeParams)

  def test_prescribed_ibc_model(self):
    geo = (
        circular_geometry.CircularConfig(n_rho=5)
        .build_runtime_params(0.0)
        .geometry
    )
    ibc_params = prescribed.RuntimeParams(
        T_i=jnp.array([0.0, 5.0, 0.0, 0.0, 0.0]),
        T_e=jnp.array([0.0, 0.0, 0.0, 10.0, 0.0]),
        n_e=jnp.zeros(5),
    )
    profile_conditions = mock.create_autospec(
        core_profile_runtime_params.RuntimeParams,
        instance=True,
        internal_boundary_conditions=ibc_params,
    )
    runtime_params = mock.create_autospec(
        runtime_params_lib.RuntimeParams,
        instance=True,
        profile_conditions=profile_conditions,
    )

    model = prescribed.PrescribedIBCModel()
    res = model(
        runtime_params=runtime_params,
        geo=geo,
        core_profiles=mock.create_autospec(
            core_profiles_lib.CoreProfiles, instance=True
        ),
        source_profiles=mock.create_autospec(
            core_sources_lib.CoreSources, instance=True
        ),
    )
    self.assertIsInstance(
        res, internal_boundary_conditions.InternalBoundaryConditions
    )
    np.testing.assert_array_equal(res.T_i, ibc_params.T_i)
    np.testing.assert_array_equal(res.T_e, ibc_params.T_e)
    np.testing.assert_array_equal(res.n_e, ibc_params.n_e)

  @parameterized.named_parameters(
      ('before_step_off', 0.01, True, np.array([0.0, 0.0, 0.0, 1.5])),
      ('at_step_off', 0.02, False, np.array([0.0, 0.0, 0.0, 1.0])),
      ('after_step_off', 0.03, False, np.array([0.0, 0.0, 0.0, 1.0])),
  )
  def test_prescribed_ibc_active_step_with_linear_values(
      self, t, expected_active, expected_T_i
  ):
    ibc_config = ibc_config_lib.PrescribedIBCConfig(
        active={0.0: True, 0.02: False},
        T_i={0.0: {0.9: 2.0}, 0.02: {0.9: 1.0}},
    )
    grid = interpolated_param_2d.Grid1D.uniform_from_n_rho(4)
    interpolated_param_2d.set_grid(ibc_config, grid=grid)

    runtime_params = ibc_config.build_runtime_params(t)
    self.assertEqual(bool(runtime_params.active), expected_active)
    np.testing.assert_allclose(runtime_params.T_i, expected_T_i)

  def test_prescribed_ibc_model_inactive_returns_zeros(self):
    geo = (
        circular_geometry.CircularConfig(n_rho=5)
        .build_runtime_params(0.0)
        .geometry
    )
    ibc_params = prescribed.RuntimeParams(
        T_i=jnp.array([0.0, 5.0, 0.0, 0.0, 0.0]),
        T_e=jnp.array([0.0, 0.0, 0.0, 10.0, 0.0]),
        n_e=jnp.array([0.0, 0.0, 0.0, 0.0, 1e20]),
        active=jnp.asarray(False),
    )
    profile_conditions = mock.create_autospec(
        core_profile_runtime_params.RuntimeParams,
        instance=True,
        internal_boundary_conditions=ibc_params,
    )
    runtime_params = mock.create_autospec(
        runtime_params_lib.RuntimeParams,
        instance=True,
        profile_conditions=profile_conditions,
    )

    model = prescribed.PrescribedIBCModel()
    res = model(
        runtime_params=runtime_params,
        geo=geo,
        core_profiles=mock.create_autospec(
            core_profiles_lib.CoreProfiles, instance=True
        ),
        source_profiles=mock.create_autospec(
            core_sources_lib.CoreSources, instance=True
        ),
    )
    np.testing.assert_array_equal(res.T_i, jnp.zeros(5))
    np.testing.assert_array_equal(res.T_e, jnp.zeros(5))
    np.testing.assert_array_equal(res.n_e, jnp.zeros(5))

  def test_prescribed_ibc_linear_ramp_to_active_step_off_simulation(self):
    config_dict = default_configs.get_default_config_dict()
    config_dict['geometry'] = {'model_name': 'circular', 'n_rho': 10}
    config_dict['time_step_calculator'] = {
        'calculator_type': 'fixed',
        't_final': 0.04,
        'dt': 0.005,
    }
    config_dict['numerics'].update({
        'evolve_ion_heat': True,
        'evolve_electron_heat': True,
        'evolve_density': True,
    })
    config_dict['solver'] = {'solver_type': 'newton_raphson'}
    config_dict['profile_conditions'].update({
        'T_i_right_bc': {0.0: 1.0, 0.02: 0.2},
        'T_e_right_bc': {0.0: 1.0, 0.02: 0.2},
        'n_e_right_bc': {0.0: 0.5e20, 0.02: 0.2e20},
        'n_e_right_bc_is_f_GW': False,
        'internal_boundary_conditions': {
            'model_name': 'prescribed',
            'active': {0.0: True, 0.02: False},
            'T_i': {0.0: {(0.8, 1.0): 1.2}, 0.02: {(0.8, 1.0): 0.3}},
            'T_e': {0.0: {(0.8, 1.0): 1.2}, 0.02: {(0.8, 1.0): 0.3}},
            'n_e': {
                0.0: {(0.8, 1.0): 0.6e20},
                0.02: {(0.8, 1.0): 0.25e20},
            },
        },
    })
    torax_config = config.ToraxConfig.from_dict(config_dict)
    state_history = run_simulation.run_simulation(torax_config)
    self.assertEqual(state_history.sim_error, sim_error.SimError.NO_ERROR)

  @parameterized.named_parameters(
      ('active', True, [False, True, False, True, False]),
      ('inactive', False, [False] * 5),
  )
  def test_get_active_cell_mask(self, active, expected):
    geo = (
        circular_geometry.CircularConfig(n_rho=5)
        .build_runtime_params(0.0)
        .geometry
    )
    ibc_params = prescribed.RuntimeParams(
        T_i=jnp.array([0.0, 2.0, 0.0, 0.0, 0.0]),
        T_e=jnp.array([0.0, 0.0, 0.0, 3.0, 0.0]),
        n_e=jnp.zeros(5),
        active=active,
    )
    runtime_params = mock.create_autospec(
        runtime_params_lib.RuntimeParams,
        instance=True,
        profile_conditions=mock.create_autospec(
            core_profile_runtime_params.RuntimeParams,
            instance=True,
            internal_boundary_conditions=ibc_params,
        ),
    )
    mask = prescribed.PrescribedIBCModel().get_active_cell_mask(
        runtime_params, geo
    )
    np.testing.assert_array_equal(mask, expected)


class NoIBCTest(absltest.TestCase):

  def test_no_ibc_build_runtime_params(self):
    ibc = ibc_config_lib.NoIBCConfig()
    runtime_params = ibc.build_runtime_params(0.0)
    self.assertIsInstance(runtime_params, ibc_runtime_params.RuntimeParams)

  def test_no_ibc_model_returns_empty(self):
    geo = (
        circular_geometry.CircularConfig(n_rho=5)
        .build_runtime_params(0.0)
        .geometry
    )
    model = no_ibc.NoIBCModel()
    res = model(
        runtime_params=mock.create_autospec(
            runtime_params_lib.RuntimeParams, instance=True
        ),
        geo=geo,
        core_profiles=mock.create_autospec(
            core_profiles_lib.CoreProfiles, instance=True
        ),
        source_profiles=mock.create_autospec(
            core_sources_lib.CoreSources, instance=True
        ),
    )
    np.testing.assert_array_equal(res.T_i, jnp.zeros(5))
    np.testing.assert_array_equal(res.T_e, jnp.zeros(5))
    np.testing.assert_array_equal(res.n_e, jnp.zeros(5))


class InternalBoundaryConditionsTest(parameterized.TestCase):

  def test_merge(self):
    ibc1 = internal_boundary_conditions.InternalBoundaryConditions(
        T_i=jnp.array([1.0, 0.0, 0.0]),
        T_e=jnp.array([0.0, 2.0, 0.0]),
        n_e=jnp.array([0.0, 0.0, 3.0]),
    )
    ibc2 = internal_boundary_conditions.InternalBoundaryConditions(
        T_i=jnp.array([1.1, 1.1, 0.0]),
        T_e=jnp.array([0.0, 0.0, 2.2]),
        n_e=jnp.array([3.3, 0.0, 0.0]),
    )

    updated_ibc = ibc1.merge(ibc2)

    np.testing.assert_allclose(updated_ibc.T_i, jnp.array([1.1, 1.1, 0.0]))
    np.testing.assert_allclose(updated_ibc.T_e, jnp.array([0.0, 2.0, 2.2]))
    np.testing.assert_allclose(updated_ibc.n_e, jnp.array([3.3, 0.0, 3.0]))

  def test_get_two_point_face_mask(self):
    ibc = internal_boundary_conditions.InternalBoundaryConditions(
        T_i=jnp.array([0.0, 5.0, 0.0, 0.0, 0.0]),
        T_e=jnp.array([0.0, 0.0, 0.0, 10.0, 0.0]),
        n_e=jnp.zeros(5),
    )
    mask = ibc.get_two_point_face_mask()
    # Pinned cells are cell 1 (T_i=5) and cell 3 (T_e=10).
    expected = np.array([False, True, False, True, False, False])
    np.testing.assert_array_equal(mask, expected)

  @parameterized.named_parameters(
      dict(
          testcase_name='empty',
          cells=[0.0, 0.0, 0.0, 0.0, 0.0],
          expected=[False, False, False, False, False, False],
      ),
      dict(
          testcase_name='edge_band',
          cells=[0.0, 0.0, 1.0, 1.0, 1.0],
          expected=[False, False, False, True, True, True],
      ),
      dict(
          testcase_name='single_first_cell',
          cells=[1.0, 0.0, 0.0, 0.0, 0.0],
          expected=[True, False, False, False, False, False],
      ),
      dict(
          testcase_name='single_interior_cell',
          cells=[0.0, 0.0, 1.0, 0.0, 0.0],
          expected=[False, False, False, False, False, False],
      ),
      dict(
          testcase_name='interior_band',
          cells=[0.0, 1.0, 1.0, 0.0, 0.0],
          expected=[False, False, True, False, False, False],
      ),
      dict(
          testcase_name='mixed_cells',
          cells=[1.0, 1.0, 0.0, 1.0, 0.0],
          expected=[True, True, False, False, False, False],
      ),
  )
  def test_get_ibc_only_face_mask(self, cells, expected):
    ibc_values = jnp.array(cells)
    ibc = internal_boundary_conditions.InternalBoundaryConditions(
        T_i=ibc_values, T_e=ibc_values, n_e=ibc_values
    )
    np.testing.assert_array_equal(ibc.get_ibc_only_face_mask(), expected)

  def test_from_config_defaults_to_no_ibc(self):
    config_dict = default_configs.get_default_config_dict()
    torax_config = config.ToraxConfig.model_validate(config_dict)
    self.assertEqual(
        torax_config.profile_conditions.internal_boundary_conditions.model_name,
        'no_ibc',
    )

  def test_from_config_requires_explicit_model_name(self):
    config_dict = default_configs.get_default_config_dict()
    config_dict['profile_conditions']['internal_boundary_conditions'] = {
        'T_e': {0.0: {0.8: 1.0}},
    }
    with self.assertRaises(pydantic.ValidationError):
      config.ToraxConfig.model_validate(config_dict)

  @parameterized.named_parameters(
      dict(
          testcase_name='different_points',
          T_i={0.0: {0.5: 5.0}},
          T_e={0.0: {0.7: 3.0}},
      ),
      dict(
          testcase_name='zero_at_different_time',
          T_i={0.0: {0.5: 5.0}, 1.0: {0.5: 0.0}},
          T_e={0.0: {0.5: 5.0}, 1.0: {0.5: 4.0}},
      ),
  )
  def test_prescribed_ibc_rejects_mismatched_locations(self, T_i, T_e):
    with self.assertRaisesRegex(
        pydantic.ValidationError, 'same radial locations'
    ):
      ibc_config_lib.PrescribedIBCConfig(T_i=T_i, T_e=T_e)

  @parameterized.named_parameters(
      dict(
          testcase_name='missing_evolved_T_e',
          numerics={'evolve_ion_heat': True, 'evolve_electron_heat': True},
          ibc={'model_name': 'prescribed', 'T_i': {0.0: {0.5: 5.0}}},
      ),
      dict(
          testcase_name='missing_evolved_n_e',
          numerics={
              'evolve_ion_heat': True,
              'evolve_electron_heat': True,
              'evolve_density': True,
          },
          ibc={
              'model_name': 'prescribed',
              'T_i': {0.0: {0.5: 5.0}},
              'T_e': {0.0: {0.5: 5.0}},
          },
      ),
  )
  def test_torax_config_rejects_missing_evolving_prescribed_ibc(
      self, numerics, ibc
  ):
    config_dict = default_configs.get_default_config_dict()
    config_dict['numerics'].update(numerics)
    config_dict['profile_conditions']['internal_boundary_conditions'] = ibc
    with self.assertRaisesRegex(
        pydantic.ValidationError, 'Prescribed internal boundary conditions'
    ):
      config.ToraxConfig.model_validate(config_dict)

  def test_torax_config_allows_matching_prescribed_ibc_omitting_unevolved(self):
    config_dict = default_configs.get_default_config_dict()
    config_dict['numerics'].update({
        'evolve_ion_heat': True,
        'evolve_electron_heat': True,
        'evolve_density': False,
    })
    config_dict['profile_conditions']['internal_boundary_conditions'] = {
        'model_name': 'prescribed',
        'T_i': {0.0: {0.5: 5.0}},
        'T_e': {0.0: {0.5: 3.0}, 1.0: {0.5: 4.0}},
    }
    torax_config = config.ToraxConfig.model_validate(config_dict)
    self.assertEqual(
        torax_config.profile_conditions.internal_boundary_conditions.model_name,
        'prescribed',
    )


if __name__ == '__main__':
  absltest.main()
