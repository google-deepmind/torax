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

import logging

from absl.testing import absltest
from absl.testing import parameterized
import chex
import jax
import numpy as np
import pydantic
from torax._src import interpolated_param
from torax._src import jax_utils
from torax._src.config import build_runtime_params
from torax._src.core_profiles import profile_conditions
from torax._src.core_profiles import runtime_params as core_profile_runtime_params
from torax._src.fvm import cell_variable
from torax._src.geometry import circular_geometry
from torax._src.physics import fast_ion as fast_ion_lib
from torax._src.test_utils import default_configs
from torax._src.torax_pydantic import config
from torax._src.torax_pydantic import torax_pydantic
import xarray as xr


# pylint: disable=invalid-name
class ProfileConditionsTest(parameterized.TestCase):

  def test_missing_psi_source_raises_error(self):
    with self.assertRaisesRegex(pydantic.ValidationError, 'psi_source'):
      profile_conditions.ProfileConditions.from_dict(
          {'I_p_source': 'profile_conditions'}
      )

  def test_I_p_and_I_p_source_defaults(self):
    pc = profile_conditions.ProfileConditions.from_dict(
        {'I_p': 15e6, 'psi_source': 'j'}
    )
    self.assertEqual(
        pc.I_p_source, core_profile_runtime_params.IpSource.PROFILE_CONDITIONS
    )
    pc_geo = profile_conditions.ProfileConditions.from_dict(
        {'I_p_source': 'geometry', 'psi_source': 'j'}
    )
    self.assertIsNone(pc_geo.I_p)

  def test_missing_I_p_with_profile_conditions_source_raises_error(self):
    with self.assertRaisesRegex(
        pydantic.ValidationError,
        "I_p must be provided when I_p_source is 'profile_conditions'.",
    ):
      profile_conditions.ProfileConditions.from_dict(
          {'psi_source': 'j'}
      )

  def test_build_runtime_params_with_I_p_none_and_geometry_source(self):
    pc = profile_conditions.ProfileConditions.from_dict(
        {'I_p_source': 'geometry', 'psi_source': 'j'}
    )
    torax_pydantic.set_grid(pc, torax_pydantic.Grid1D.uniform_from_n_rho(25))
    rp = pc.build_runtime_params(t=0.0)
    self.assertEqual(rp.I_p, 0.0)
    self.assertEqual(
        rp.I_p_source, core_profile_runtime_params.IpSource.GEOMETRY
    )

  def test_profile_conditions_build_runtime_params_smoke_test(self):
    pc = profile_conditions.ProfileConditions(
        I_p=15e6, I_p_source='profile_conditions', psi_source='j'
    )
    torax_pydantic.set_grid(pc, torax_pydantic.Grid1D.uniform_from_n_rho(25))
    pc.build_runtime_params(t=0.0)

  def test_profile_conditions_under_jit(self):
    initial_I_p = 1e6
    updated_I_p = 2e6
    pc = profile_conditions.ProfileConditions(
        I_p=initial_I_p, I_p_source='profile_conditions', psi_source='j'
    )
    torax_pydantic.set_grid(pc, torax_pydantic.Grid1D.uniform_from_n_rho(25))

    @jax.jit
    def f(pc_model: profile_conditions.ProfileConditions):
      return pc_model.build_runtime_params(t=0.0)

    with self.subTest('first_jit_compiles_and_returns_expected_value'):
      output = f(pc)
      chex.assert_trees_all_close(output.I_p, initial_I_p)
      self.assertEqual(jax_utils.get_number_of_compiles(f), 1)

    with self.subTest('second_jit_updates_value_without_recompile'):
      pc._update_fields({'I_p': updated_I_p})
      output = f(pc)
      chex.assert_trees_all_close(output.I_p, updated_I_p)
      self.assertEqual(jax_utils.get_number_of_compiles(f), 1)

  @parameterized.named_parameters(
      ('no boundary condition', None, 2.0, 200.0),
      ('boundary condition provided', 3.0, 3.0, 3.0),
  )
  def test_profile_conditions_sets_T_e_right_bc_correctly(
      self, T_e_right_bc, expected_initial_value, expected_second_value
  ):
    """Tests that T_e_right_bc is set correctly."""
    pc = profile_conditions.ProfileConditions(
        I_p=15e6,
        I_p_source='profile_conditions',
        psi_source='j',
        T_e={0: {0: 1.0, 1: 2.0}, 1.5: {0: 100.0, 1: 200.0}},
        T_e_right_bc=T_e_right_bc,
    )
    torax_pydantic.set_grid(pc, torax_pydantic.Grid1D.uniform_from_n_rho(25))
    dcs = pc.build_runtime_params(t=0.0)
    self.assertEqual(dcs.T_e_right_bc, expected_initial_value)
    dcs = pc.build_runtime_params(t=1.5)
    self.assertEqual(dcs.T_e_right_bc, expected_second_value)

  @parameterized.named_parameters(
      ('no boundary condition', None, 2.0, 200.0),
      ('boundary condition provided', 3, 3, 3),
  )
  def test_profile_conditions_sets_T_i_right_bc_correctly(
      self, T_i_right_bc, expected_initial_value, expected_second_value
  ):
    """Tests that T_i_right_bc is set correctly."""
    pc = profile_conditions.ProfileConditions(
        I_p=15e6,
        I_p_source='profile_conditions',
        psi_source='j',
        T_i={0: {0: 1.0, 1: 2.0}, 1.5: {0: 100.0, 1: 200.0}},
        T_i_right_bc=T_i_right_bc,
    )
    torax_pydantic.set_grid(pc, torax_pydantic.Grid1D.uniform_from_n_rho(25))
    dcs = pc.build_runtime_params(t=0.0)
    self.assertEqual(dcs.T_i_right_bc, expected_initial_value)
    dcs = pc.build_runtime_params(t=1.5)
    self.assertEqual(dcs.T_i_right_bc, expected_second_value)

  @parameterized.named_parameters(
      ('no boundary condition', None, 2.0e20, 200.0e20),
      ('boundary condition provided', 3.0e20, 3.0e20, 3.0e20),
  )
  def test_profile_conditions_sets_n_e_right_bc_correctly(
      self, n_e_right_bc, expected_initial_value, expected_second_value
  ):
    """Tests that n_e_right_bc is set correctly."""

    config_dict = default_configs.get_default_config_dict()
    config_dict['profile_conditions'] = {
        'I_p': 15e6,
        'I_p_source': 'profile_conditions',
        'psi_source': 'j',
        'n_e': {0: {0: 1.0e20, 1: 2.0e20}, 1.5: {0: 100.0e20, 1: 200.0e20}},
        'n_e_right_bc': n_e_right_bc,
    }
    torax_config = config.ToraxConfig.from_dict(config_dict)
    dcs_provider = build_runtime_params.RuntimeParamsProvider.from_config(
        torax_config
    )
    dcs = dcs_provider(t=0.0).profile_conditions
    self.assertEqual(dcs.n_e_right_bc, expected_initial_value)
    if n_e_right_bc is None:
      self.assertEqual(dcs.n_e_right_bc_is_f_GW, dcs.n_e_bar_is_f_GW)
      self.assertFalse(dcs.n_e_right_bc_is_absolute)
    else:
      self.assertTrue(dcs.n_e_right_bc_is_absolute)
    dcs = dcs_provider(t=1.5).profile_conditions
    self.assertEqual(dcs.n_e_right_bc, expected_second_value)
    if n_e_right_bc is None:
      self.assertEqual(dcs.n_e_right_bc_is_f_GW, dcs.n_e_bar_is_f_GW)
      self.assertFalse(dcs.n_e_right_bc_is_absolute)
    else:
      self.assertTrue(dcs.n_e_right_bc_is_absolute)

  @parameterized.named_parameters(
      ('no psi provided', None, None, None),
      (
          'constant psi provided',
          3.0,
          np.array([3.0, 3.0, 3.0, 3.0]),
          np.array([3.0, 3.0, 3.0, 3.0]),
      ),
      (
          'rho dependent, time independent psi provided',
          {0: 1.0, 1: 2.0},
          np.array([1.125, 1.375, 1.625, 1.875]),
          np.array([1.125, 1.375, 1.625, 1.875]),
      ),
      (
          'rho dependent, time dependent psi provided',
          {0: {0: 1.0, 1: 2.0}, 1.5: {0: 100.0, 1: 200.0}},
          np.array([1.125, 1.375, 1.625, 1.875]),
          np.array([112.5, 137.5, 162.5, 187.5]),
      ),
  )
  def test_profile_conditions_sets_psi_correctly(
      self, psi, expected_initial_value, expected_second_value
  ):
    """Tests that psi is set correctly."""
    pc = profile_conditions.ProfileConditions(
        I_p=15e6,
        I_p_source='profile_conditions',
        psi_source='profile_conditions' if psi is not None else 'j',
        psi=psi,
    )
    torax_pydantic.set_grid(pc, torax_pydantic.Grid1D.uniform_from_n_rho(4))
    dcs = pc.build_runtime_params(t=0.0)
    if psi is None:
      self.assertIsNone(dcs.psi)
    else:
      np.testing.assert_allclose(dcs.psi, expected_initial_value)  # pyrefly: ignore[no-matching-overload]
    dcs = pc.build_runtime_params(t=1.5)
    if psi is None:
      self.assertIsNone(dcs.psi)
    else:
      np.testing.assert_allclose(dcs.psi, expected_second_value)  # pyrefly: ignore[no-matching-overload]

  @parameterized.named_parameters(
      dict(testcase_name='float', values=1.0, raises=True),
      dict(testcase_name='int', values=1, raises=True),
      dict(
          testcase_name='invalid dict shortcut',
          values={0.0: 0.1, 0.9: 1.0},
          raises=True,
      ),
      dict(
          testcase_name='valid dict shortcut',
          values={0.0: 0.1, 1.0: 1.0},
          raises=False,
      ),
      dict(
          testcase_name='invalid dict',
          values={0.0: {0.1: 0.1, 0.9: 1.0}},
          raises=True,
      ),
      dict(
          testcase_name='valid dict',
          values={0.0: {0.1: 0.1, 1.0: 1.0}},
          raises=False,
      ),
      dict(
          testcase_name='invalid numpy shortcut',
          values=(np.array([0.1, 0.9]), np.array([0.1, 1.0])),
          raises=True,
      ),
      dict(
          testcase_name='valid numpy shortcut',
          values=(np.array([0.0, 1.0]), np.array([0.1, 1.0])),
          raises=False,
      ),
      dict(
          testcase_name='invalid numpy',
          values=(
              np.array([0.0]),
              np.array([0.0, 0.9]),
              np.array([[0.1, 1.0]]),
          ),
          raises=True,
      ),
      dict(
          testcase_name='valid numpy',
          values=(
              np.array([0.0]),
              np.array([0.0, 1.0]),
              np.array([[1.0, 1.0]]),
          ),
          raises=False,
      ),
      dict(
          testcase_name='invalid xarray',
          values=xr.DataArray(
              data=np.array([[0.1, 1.0]]),
              dims=['time', interpolated_param.RHO_NORM],
              coords={interpolated_param.RHO_NORM: [0.0, 0.9], 'time': [0.0]},
          ),
          raises=True,
      ),
      dict(
          testcase_name='valid xarray',
          values=xr.DataArray(
              data=np.array([[0.1, 1.0]]),
              dims=['time', interpolated_param.RHO_NORM],
              coords={interpolated_param.RHO_NORM: [0.0, 1.0], 'time': [0.0]},
          ),
          raises=False,
      ),
  )
  def test_profile_conditions_raises_error_if_boundary_condition_not_defined(
      self,
      values,
      raises,
  ):
    if raises:
      with self.assertRaisesRegex(
          pydantic.ValidationError, 'must include a rho=1.0 boundary'
      ):
        profile_conditions.ProfileConditions(
            I_p_source='profile_conditions',
            psi_source='j',
            T_i=values,
            T_i_right_bc=None,
        )
    else:
      profile_conditions.ProfileConditions(
          I_p=15e6,
          I_p_source='profile_conditions',
          psi_source='j',
          T_i=values,
          T_i_right_bc=None,
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='valid_I_p',
          config_overrides={'I_p': 1e4},
      ),
      dict(
          testcase_name='invalid_I_p_too_low',
          config_overrides={'I_p': 1e2},
          expected_error_msg='below the minimum threshold',
      ),
      dict(
          testcase_name='invalid_I_p_time_varying_too_low',
          config_overrides={'I_p': {0.0: 5e3, 1.0: 1e2}},
          expected_error_msg='below the minimum threshold',
      ),
      dict(
          testcase_name='valid_I_p_none_with_geometry_source',
          config_overrides={'I_p': None, 'I_p_source': 'geometry'},
      ),
  )
  def test_I_p_order_of_magnitude_validation(
      self, config_overrides, expected_error_msg=None
  ):
    config_overrides = {
        'I_p': 15e6,
        'I_p_source': 'profile_conditions',
        'psi_source': 'j',
        **config_overrides,
    }
    if expected_error_msg:
      with self.assertRaisesRegex(ValueError, expected_error_msg):
        profile_conditions.ProfileConditions.from_dict(config_overrides)
    else:
      profile_conditions.ProfileConditions.from_dict(config_overrides)

  @parameterized.named_parameters(
      dict(
          testcase_name='valid_n_e_bar_m3',
          config_overrides={
              'n_e_bar': 1e20,
              'normalize_n_e': True,
              'n_e_bar_is_f_GW': False,
          },
      ),
      dict(
          testcase_name='invalid_n_e_bar_m3_too_low',
          config_overrides={
              'n_e_bar': 1e9,
              'normalize_n_e': True,
              'n_e_bar_is_f_GW': False,
          },
          expected_error_msg='below the minimum threshold',
      ),
      dict(
          testcase_name='n_e_bar_m3_not_normalized_no_error',
          config_overrides={
              'n_e_bar': 1e9,
              'normalize_n_e': False,
              'n_e_bar_is_f_GW': False,
          },
      ),
      dict(
          testcase_name='valid_n_e_bar_f_GW',
          config_overrides={
              'n_e_bar': 0.5,
              'normalize_n_e': True,
              'n_e_bar_is_f_GW': True,
          },
      ),
      dict(
          testcase_name='invalid_n_e_bar_f_GW_too_high',
          config_overrides={
              'n_e_bar': 1.1e2,
              'normalize_n_e': True,
              'n_e_bar_is_f_GW': True,
          },
          expected_error_msg='above the maximum threshold',
      ),
      dict(
          testcase_name='n_e_bar_f_GW_too_low_but_not_used_so_no_error',
          config_overrides={
              'n_e_bar': 1.1e2,
              'n_e': {0: {0: 0.85, 1: 0.85}},
              'normalize_n_e': False,
              'n_e_bar_is_f_GW': True,
          },
      ),
      dict(
          testcase_name='invalid_n_e_bar_m3_time_varying_too_low',
          config_overrides={
              'n_e_bar': {0: 1e20, 1: 1e9},
              'normalize_n_e': True,
              'n_e_bar_is_f_GW': False,
          },
          expected_error_msg='below the minimum threshold',
      ),
  )
  def test_n_e_bar_order_of_magnitude_validation(
      self, config_overrides, expected_error_msg=None
  ):
    config_overrides = {
        'I_p': 15e6,
        'I_p_source': 'profile_conditions',
        'psi_source': 'j',
        **config_overrides,
    }
    if expected_error_msg:
      with self.assertRaisesRegex(ValueError, expected_error_msg):
        profile_conditions.ProfileConditions.from_dict(config_overrides)
    else:
      profile_conditions.ProfileConditions.from_dict(config_overrides)

  @parameterized.named_parameters(
      dict(
          testcase_name='valid_ne_m3',
          config_overrides={
              'n_e': {0: {0: 1e20, 1: 1e20}},
              'normalize_n_e': False,
              'n_e_bar_is_f_GW': False,
          },
      ),
      dict(
          testcase_name='invalid_ne_m3_too_low',
          config_overrides={
              'n_e': {0: {0: 1e11, 0.5: 1e9, 1: 1e11}},
              'normalize_n_e': False,
              'n_e_bar_is_f_GW': False,
          },
          expected_error_msg='below the minimum threshold',
      ),
      dict(
          testcase_name='valid_ne_m3_normalized_to_n_e_bar',
          config_overrides={
              'n_e': {0: {0: 1e9, 1: 1e9}},
              'normalize_n_e': True,
              'n_e_bar_is_f_GW': False,
          },
      ),
      dict(
          testcase_name='valid_ne_f_GW',
          config_overrides={
              'n_e': {0: {0: 0.5, 1: 0.5}},
              'normalize_n_e': False,
              'n_e_bar_is_f_GW': True,
          },
      ),
      dict(
          testcase_name='invalid_ne_f_GW_too_high',
          config_overrides={
              'n_e': {0: {0: 0.5, 0.5: 1.1e2, 1: 0.5}},
              'normalize_n_e': False,
              'n_e_bar_is_f_GW': True,
          },
          expected_error_msg='above the maximum threshold',
      ),
  )
  def test_ne_profile_order_of_magnitude_validation(
      self, config_overrides, expected_error_msg=None
  ):
    config_overrides = {
        'I_p': 15e6,
        'I_p_source': 'profile_conditions',
        'psi_source': 'j',
        **config_overrides,
    }
    if expected_error_msg:
      with self.assertRaisesRegex(ValueError, expected_error_msg):
        profile_conditions.ProfileConditions.from_dict(config_overrides)
    else:
      profile_conditions.ProfileConditions.from_dict(config_overrides)

  @parameterized.named_parameters(
      dict(
          testcase_name='valid_ne_right_bc_m3',
          config_overrides={
              'n_e_right_bc': 1e20,
              'n_e_right_bc_is_f_GW': False,
          },
      ),
      dict(
          testcase_name='invalid_ne_right_bc_m3_too_low',
          config_overrides={'n_e_right_bc': 1e9, 'n_e_right_bc_is_f_GW': False},
          expected_error_msg='below the minimum threshold',
      ),
      dict(
          testcase_name='valid_ne_right_bc_f_GW',
          config_overrides={'n_e_right_bc': 0.5, 'n_e_right_bc_is_f_GW': True},
      ),
      dict(
          testcase_name='invalid_ne_right_bc_f_GW_too_high',
          config_overrides={
              'n_e_right_bc': 1.1e2,
              'n_e_right_bc_is_f_GW': True,
          },
          expected_error_msg='above the maximum threshold',
      ),
  )
  def test_ne_right_bc_order_of_magnitude_validation(
      self, config_overrides, expected_error_msg=None
  ):
    config_overrides = {
        'I_p': 15e6,
        'I_p_source': 'profile_conditions',
        'psi_source': 'j',
        **config_overrides,
    }
    if expected_error_msg:
      with self.assertRaisesRegex(ValueError, expected_error_msg):
        profile_conditions.ProfileConditions.from_dict(config_overrides)
    else:
      profile_conditions.ProfileConditions.from_dict(config_overrides)

  @parameterized.named_parameters(
      dict(
          testcase_name='valid_Te',
          config_overrides={'T_e': {0: {0: 10.0, 1: 1.0}}},
      ),
      dict(
          testcase_name='invalid_Te_too_high',
          config_overrides={'T_e': {0: {0: 1.1e3, 1: 1.0}}},
          expected_error_msg='above the maximum threshold',
      ),
      dict(
          testcase_name='invalid_Te_time_varying_too_high',
          config_overrides={
              'T_e': {0: {0: 10.0, 1: 1.0}, 1.0: {0: 1.1e3, 1: 1.0}}
          },
          expected_error_msg='above the maximum threshold',
      ),
      dict(
          testcase_name='valid_Ti',
          config_overrides={'T_i': {0: {0: 10.0, 1: 1.0}}},
      ),
      dict(
          testcase_name='invalid_Ti_too_high',
          config_overrides={'T_i': {0: {0: 1.1e3, 1: 1.0}}},
          expected_error_msg='above the maximum threshold',
      ),
  )
  def test_temperature_profile_order_of_magnitude_validation(
      self, config_overrides, expected_error_msg=None
  ):
    config_overrides = {
        'I_p': 15e6,
        'I_p_source': 'profile_conditions',
        'psi_source': 'j',
        **config_overrides,
    }
    if expected_error_msg:
      with self.assertRaisesRegex(ValueError, expected_error_msg):
        profile_conditions.ProfileConditions.from_dict(config_overrides)
    else:
      profile_conditions.ProfileConditions.from_dict(config_overrides)

  @parameterized.named_parameters(
      dict(
          testcase_name='valid_Te_right_bc',
          config_overrides={'T_e_right_bc': 0.1},
      ),
      dict(
          testcase_name='invalid_Te_right_bc_too_high',
          config_overrides={'T_e_right_bc': 1e2},
          expected_error_msg='above the maximum threshold',
      ),
      dict(
          testcase_name='valid_Ti_right_bc',
          config_overrides={'T_i_right_bc': 0.1},
      ),
      dict(
          testcase_name='invalid_Ti_right_bc_too_high',
          config_overrides={'T_i_right_bc': 1e2},
          expected_error_msg='above the maximum threshold',
      ),
      dict(
          testcase_name='invalid_Ti_right_bc_time_varying_too_high',
          config_overrides={'T_i_right_bc': {0: 10.0, 1: 1.1e2}},
          expected_error_msg='above the maximum threshold',
      ),
  )
  def test_temperature_bc_order_of_magnitude_validation(
      self, config_overrides, expected_error_msg=None
  ):
    config_overrides = {
        'I_p': 15e6,
        'I_p_source': 'profile_conditions',
        'psi_source': 'j',
        **config_overrides,
    }
    if expected_error_msg:
      with self.assertRaisesRegex(ValueError, expected_error_msg):
        profile_conditions.ProfileConditions.from_dict(config_overrides)
    else:
      profile_conditions.ProfileConditions.from_dict(config_overrides)

  def test_multiple_validation_errors(self):
    config_overrides = {
        'I_p_source': 'profile_conditions',
        'psi_source': 'j',
        'I_p': 1e2,
        'T_e': {0: {0: 2e3, 1: 1.0}, 1.0: {0: 1e6, 1: 1e10}},
        'T_i_right_bc': 1e2,
    }
    with self.assertRaisesRegex(ValueError, '3 errors were found'):
      profile_conditions.ProfileConditions(**config_overrides)

  def test_ne_bc_mode_defaults_to_prescribed(self):
    pc = profile_conditions.ProfileConditions(
        I_p=15e6, I_p_source='profile_conditions', psi_source='j'
    )
    self.assertEqual(
        pc.n_e_right_bc_mode,
        core_profile_runtime_params.NeBoundaryConditionMode.PRESCRIBED,
    )
    self.assertIsNone(pc.n_e_right_bc_reference_rho)
    self.assertIsNone(pc.n_e_right_bc_multiplier)

  @parameterized.named_parameters(
      dict(
          testcase_name='both_set',
          reference_rho=0.85,
          multiplier=1.2,
          should_raise=False,
      ),
      dict(
          testcase_name='reference_rho_missing',
          reference_rho=None,
          multiplier=1.2,
          should_raise=True,
          expected_error_msg='n_e_right_bc_reference_rho must be set',
      ),
      dict(
          testcase_name='multiplier_missing',
          reference_rho=0.85,
          multiplier=None,
          should_raise=True,
          expected_error_msg='n_e_right_bc_multiplier must be set',
      ),
      dict(
          testcase_name='both_missing',
          reference_rho=None,
          multiplier=None,
          should_raise=True,
          expected_error_msg='2 errors were found',
      ),
  )
  def test_ne_bc_density_fraction_requires_reference_rho_and_multiplier(
      self, reference_rho, multiplier, should_raise, expected_error_msg=None
  ):
    config_overrides = {
        'I_p': 15e6,
        'I_p_source': 'profile_conditions',
        'psi_source': 'j',
        'n_e_right_bc_mode': 'density_fraction',
        'n_e_right_bc_reference_rho': reference_rho,
        'n_e_right_bc_multiplier': multiplier,
    }
    if should_raise:
      with self.assertRaisesRegex(ValueError, expected_error_msg):  # pyrefly: ignore[bad-argument-type]
        profile_conditions.ProfileConditions(**config_overrides)
    else:
      profile_conditions.ProfileConditions(**config_overrides)

  def test_ne_bc_prescribed_warns_on_unused_attrs(self):
    with self.assertLogs(level=logging.WARNING) as cm:
      profile_conditions.ProfileConditions(
          I_p=15e6,
          I_p_source='profile_conditions',
          psi_source='j',
          n_e_right_bc_mode='prescribed',
          n_e_right_bc_reference_rho=0.85,
          n_e_right_bc_multiplier=1.2,
      )
    log_output = '\n'.join(cm.output)
    self.assertIn(
        'n_e_right_bc_reference_rho is set but will be ignored', log_output
    )
    self.assertIn(
        'n_e_right_bc_multiplier is set but will be ignored', log_output
    )

  def test_ne_bc_density_fraction_warns_on_explicit_n_e_right_bc(self):
    with self.assertLogs(level=logging.WARNING) as cm:
      profile_conditions.ProfileConditions(
          I_p=15e6,
          I_p_source='profile_conditions',
          psi_source='j',
          n_e_right_bc_mode='density_fraction',
          n_e_right_bc_reference_rho=0.85,
          n_e_right_bc_multiplier=1.2,
          n_e_right_bc=1e20,
      )
    log_output = '\n'.join(cm.output)
    self.assertIn('n_e_right_bc is set but will be ignored', log_output)

  def test_fast_ions_default_is_none(self):
    pc = profile_conditions.ProfileConditions(
        I_p=15e6, I_p_source='profile_conditions', psi_source='j'
    )
    self.assertIsNone(pc.fast_ions)

  def test_fast_ions_invalid_species_raises(self):
    with self.assertRaisesRegex(ValueError, 'not a supported species'):
      profile_conditions.ProfileConditions(
          I_p=15e6,
          I_p_source='profile_conditions',
          psi_source='j',
          fast_ions=[
              {
                  'source': 'icrh',
                  'species': 'UNKNOWN',
                  'n': {0.0: 1e19},
                  'n_right_bc': 0.0,
                  'T': {0.0: 100.0},
                  'T_right_bc': 0.0,
              },
          ],
      )

  def test_fast_ions_valid_species_accepted(self):
    pc = profile_conditions.ProfileConditions(
        I_p=15e6,
        I_p_source='profile_conditions',
        psi_source='j',
        fast_ions=[
            {
                'source': 'icrh',
                'species': 'He3',
                'n': {0.0: 1e19},
                'n_right_bc': 0.0,
                'T': {0.0: 100.0},
                'T_right_bc': 0.0,
            },
        ],
    )
    self.assertIsNotNone(pc.fast_ions)
    self.assertLen(pc.fast_ions, 1)
    self.assertEqual(pc.fast_ions[0].source, 'icrh')
    self.assertEqual(pc.fast_ions[0].species, 'He3')

  def test_fast_ions_distinct_source_species_accepted(self):
    pc = profile_conditions.ProfileConditions(
        I_p=15e6,
        I_p_source='profile_conditions',
        psi_source='j',
        fast_ions=[
            {
                'source': 'icrh',
                'species': 'He3',
                'n': {0.0: 1e19},
                'n_right_bc': 0.0,
                'T': {0.0: 100.0},
                'T_right_bc': 0.0,
            },
            {
                'source': 'nbi',
                'species': 'He3',
                'n': {0.0: 2e19},
                'n_right_bc': 0.0,
                'T': {0.0: 200.0},
                'T_right_bc': 0.0,
            },
            {
                'source': 'icrh',
                'species': 'D',
                'n': {0.0: 3e19},
                'n_right_bc': 0.0,
                'T': {0.0: 300.0},
                'T_right_bc': 0.0,
            },
        ],
    )
    self.assertIsNotNone(pc.fast_ions)
    self.assertLen(pc.fast_ions, 3)

  def test_build_runtime_params_evaluates_fast_ions(self):
    pc = profile_conditions.ProfileConditions(
        I_p=15e6,
        I_p_source='profile_conditions',
        psi_source='j',
        fast_ions=[
            {
                'source': 'icrh',
                'species': 'He3',
                'n': {0.0: {0.0: 1e19, 1.0: 1e19}},
                'n_right_bc': {0.0: 0.0},
                'T': {0.0: {0.0: 100.0, 1.0: 50.0}},
                'T_right_bc': {0.0: 0.0},
            },
        ],
    )
    torax_pydantic.set_grid(pc, torax_pydantic.Grid1D.uniform_from_n_rho(25))
    rp = pc.build_runtime_params(t=0.0)
    self.assertLen(rp.prescribed_fast_ions, 1)
    pfi = rp.prescribed_fast_ions[0]
    self.assertEqual(pfi.source, 'icrh')
    self.assertEqual(pfi.species, 'He3')
    np.testing.assert_allclose(pfi.n_right_bc, 0.0, atol=1e-9)
    np.testing.assert_allclose(pfi.T_right_bc, 0.0, atol=1e-9)

  def test_build_runtime_params_no_fast_ions_produces_empty_tuple(self):
    pc = profile_conditions.ProfileConditions(
        I_p=15e6, I_p_source='profile_conditions', psi_source='j'
    )
    torax_pydantic.set_grid(pc, torax_pydantic.Grid1D.uniform_from_n_rho(25))
    rp = pc.build_runtime_params(t=0.0)
    self.assertEmpty(rp.prescribed_fast_ions)

  def test_apply_prescribed_fast_ions_overwrites_matching(self):

    geo = (
        circular_geometry.CircularConfig(n_rho=4)
        .build_runtime_params(0.0)
        .geometry
    )
    zeros = np.zeros(4)
    zero_n = cell_variable.CellVariable(
        value=zeros,
        face_centers=geo.rho_face_norm,
        right_face_grad_constraint=None,
        right_face_constraint=np.float64(0.0),
    )
    zero_t = cell_variable.CellVariable(
        value=zeros,
        face_centers=geo.rho_face_norm,
        right_face_grad_constraint=None,
        right_face_constraint=np.float64(0.0),
    )
    fi_list = [
        fast_ion_lib.FastIon(species='He3', source='icrh', n=zero_n, T=zero_t),
        fast_ion_lib.FastIon(species='D', source='icrh', n=zero_n, T=zero_t),
    ]
    prescribed = (
        core_profile_runtime_params.PrescribedFastIonData(
            source='icrh',
            species='He3',
            n=np.full(4, 1e19),
            n_right_bc=np.float64(0.0),
            T=np.full(4, 100.0),
            T_right_bc=np.float64(0.0),
        ),
    )
    result = profile_conditions.apply_prescribed_fast_ions(
        fi_list,
        prescribed,
        geo.rho_face_norm,
        enable_fast_ions=True,
    )
    self.assertLen(result, 2)
    # He3 should be overridden
    np.testing.assert_allclose(result[0].n.value, 1e19, atol=1e-9)
    np.testing.assert_allclose(result[0].T.value, 100.0, atol=1e-9)
    # D should remain zero
    np.testing.assert_allclose(result[1].n.value, 0.0, atol=1e-9)
    np.testing.assert_allclose(result[1].T.value, 0.0, atol=1e-9)

  def test_apply_prescribed_fast_ions_no_prescribed_returns_unchanged(self):

    geo = (
        circular_geometry.CircularConfig(n_rho=4)
        .build_runtime_params(0.0)
        .geometry
    )
    zeros = np.zeros(4)
    zero_cv = cell_variable.CellVariable(
        value=zeros,
        face_centers=geo.rho_face_norm,
        right_face_grad_constraint=None,
        right_face_constraint=np.float64(0.0),
    )
    fi_list = [
        fast_ion_lib.FastIon(
            species='He3', source='icrh', n=zero_cv, T=zero_cv
        ),
    ]
    result = profile_conditions.apply_prescribed_fast_ions(
        fi_list,
        (),
        geo.rho_face_norm,
        enable_fast_ions=True,
    )
    self.assertLen(result, 1)
    np.testing.assert_allclose(result[0].n.value, 0.0, atol=1e-9)

  def test_apply_prescribed_fast_ions_appends_when_empty(self):
    geo = (
        circular_geometry.CircularConfig(n_rho=4)
        .build_runtime_params(0.0)
        .geometry
    )
    prescribed = (
        core_profile_runtime_params.PrescribedFastIonData(
            source='nbi',
            species='D',
            n=np.full(4, 2e19),
            n_right_bc=np.float64(0.0),
            T=np.full(4, 50.0),
            T_right_bc=np.float64(0.0),
        ),
    )
    result = profile_conditions.apply_prescribed_fast_ions(
        (),
        prescribed,
        geo.rho_face_norm,
        enable_fast_ions=True,
    )
    self.assertLen(result, 1)
    self.assertEqual(result[0].source, 'nbi')
    self.assertEqual(result[0].species, 'D')
    np.testing.assert_allclose(result[0].n.value, 2e19, atol=1e-9)
    np.testing.assert_allclose(result[0].T.value, 50.0, atol=1e-9)

  def test_apply_prescribed_fast_ions_overwrites_matching_and_appends_unmatched(
      self,
  ):
    geo = (
        circular_geometry.CircularConfig(n_rho=4)
        .build_runtime_params(0.0)
        .geometry
    )
    zeros = np.zeros(4)
    zero_cv = cell_variable.CellVariable(
        value=zeros,
        face_centers=geo.rho_face_norm,
        right_face_grad_constraint=None,
        right_face_constraint=np.float64(0.0),
    )
    fi_list = [
        fast_ion_lib.FastIon(
            species='He3', source='icrh', n=zero_cv, T=zero_cv
        ),
    ]
    prescribed = (
        core_profile_runtime_params.PrescribedFastIonData(
            source='icrh',
            species='He3',
            n=np.full(4, 1e19),
            n_right_bc=np.float64(0.0),
            T=np.full(4, 100.0),
            T_right_bc=np.float64(0.0),
        ),
        core_profile_runtime_params.PrescribedFastIonData(
            source='nbi',
            species='D',
            n=np.full(4, 2e19),
            n_right_bc=np.float64(0.0),
            T=np.full(4, 50.0),
            T_right_bc=np.float64(0.0),
        ),
    )
    result = profile_conditions.apply_prescribed_fast_ions(
        fi_list,
        prescribed,
        geo.rho_face_norm,
        enable_fast_ions=True,
    )
    self.assertLen(result, 2)
    self.assertEqual(result[0].source, 'icrh')
    self.assertEqual(result[0].species, 'He3')
    np.testing.assert_allclose(result[0].n.value, 1e19, atol=1e-9)
    np.testing.assert_allclose(result[0].T.value, 100.0, atol=1e-9)
    self.assertEqual(result[1].source, 'nbi')
    self.assertEqual(result[1].species, 'D')
    np.testing.assert_allclose(result[1].n.value, 2e19, atol=1e-9)
    np.testing.assert_allclose(result[1].T.value, 50.0, atol=1e-9)

  def test_apply_prescribed_fast_ions_later_duplicate_prescribed_overrides(
      self,
  ):
    geo = (
        circular_geometry.CircularConfig(n_rho=4)
        .build_runtime_params(0.0)
        .geometry
    )
    p1 = core_profile_runtime_params.PrescribedFastIonData(
        source='icrh',
        species='He3',
        n=np.full(4, 1e19),
        n_right_bc=np.float64(0.0),
        T=np.full(4, 100.0),
        T_right_bc=np.float64(0.0),
    )
    p2 = core_profile_runtime_params.PrescribedFastIonData(
        source='icrh',
        species='He3',
        n=np.full(4, 2e19),
        n_right_bc=np.float64(0.0),
        T=np.full(4, 200.0),
        T_right_bc=np.float64(0.0),
    )
    result = profile_conditions.apply_prescribed_fast_ions(
        (),
        (p1, p2),
        geo.rho_face_norm,
        enable_fast_ions=True,
    )
    self.assertLen(result, 1)
    self.assertEqual(result[0].source, 'icrh')
    self.assertEqual(result[0].species, 'He3')
    np.testing.assert_allclose(result[0].n.value, 2e19, atol=1e-9)
    np.testing.assert_allclose(result[0].T.value, 200.0, atol=1e-9)

  def test_apply_prescribed_fast_ions_unsupported_species_raises(self):
    geo = (
        circular_geometry.CircularConfig(n_rho=4)
        .build_runtime_params(0.0)
        .geometry
    )
    p = core_profile_runtime_params.PrescribedFastIonData(
        source='icrh',
        species='UNKNOWN',
        n=np.full(4, 1e19),
        n_right_bc=np.float64(0.0),
        T=np.full(4, 100.0),
        T_right_bc=np.float64(0.0),
    )
    with self.assertRaisesRegex(ValueError, 'not a supported species'):
      profile_conditions.apply_prescribed_fast_ions(
          (),
          (p,),
          geo.rho_face_norm,
          enable_fast_ions=True,
      )

  def test_apply_prescribed_fast_ions_disabled_returns_empty(self):
    geo = (
        circular_geometry.CircularConfig(n_rho=4)
        .build_runtime_params(0.0)
        .geometry
    )
    p = core_profile_runtime_params.PrescribedFastIonData(
        source='nbi',
        species='D',
        n=np.full(4, 2e19),
        n_right_bc=np.float64(0.0),
        T=np.full(4, 50.0),
        T_right_bc=np.float64(0.0),
    )
    result = profile_conditions.apply_prescribed_fast_ions(
        (),
        (p,),
        geo.rho_face_norm,
        enable_fast_ions=False,
    )
    self.assertEmpty(result)

  def test_ne_bc_density_fraction_rejects_is_f_GW(self):
    with self.assertRaisesRegex(
        ValueError, 'n_e_right_bc_is_f_GW must be False'
    ):
      profile_conditions.ProfileConditions(
          I_p=15e6,
          I_p_source='profile_conditions',
          psi_source='j',
          n_e_right_bc_mode='density_fraction',
          n_e_right_bc_reference_rho=0.85,
          n_e_right_bc_multiplier=1.2,
          n_e_right_bc_is_f_GW=True,
      )

  def test_internal_boundary_conditions_set_correctly(self):
    """Tests that internal_boundary_conditions is populated from config."""
    config_dict = default_configs.get_default_config_dict()
    config_dict['profile_conditions'] = {
        'I_p': 15e6,
        'I_p_source': 'profile_conditions',
        'psi_source': 'j',
        'internal_boundary_conditions': {
            'model_name': 'prescribed',
            'T_i': {
                0.0: {0: 1.0, 1: 2.0},
                1.0: {0: 3.0, 1: 4.0},
            },
            'T_e': {
                0.0: {0: 1.0, 1: 2.0},
                1.0: {0: 3.0, 1: 4.0},
            },
        },
    }
    torax_config = config.ToraxConfig.from_dict(config_dict)
    runtime_params_provider = (
        build_runtime_params.RuntimeParamsProvider.from_config(torax_config)
    )

    runtime_params = runtime_params_provider(t=0.0)
    self.assertIsNotNone(
        runtime_params.profile_conditions.internal_boundary_conditions
    )
    # Basic check to ensure the config was actually used.
    np.testing.assert_array_equal(
        runtime_params.profile_conditions.internal_boundary_conditions.T_i,
        np.array([1.0, 0.0, 0.0, 2.0]),
    )

  def test_psi_bc_source_v_loop_without_v_loop_lcfs_raises(self):
    with self.assertRaisesRegex(
        pydantic.ValidationError, 'v_loop_lcfs must be set'
    ):
      profile_conditions.ProfileConditions(
          I_p=15e6,
          psi_source='j',
          psi_bc_source='v_loop',
      )

  def test_psi_bc_source_v_loop_sets_enum(self):
    pc_vloop = profile_conditions.ProfileConditions(
        I_p=15e6,
        psi_source='j',
        psi_bc_source='v_loop',
        v_loop_lcfs=0.5,
    )
    self.assertEqual(
        pc_vloop.psi_bc_source,
        profile_conditions.runtime_params_lib.PsiBoundaryConditionSource.V_LOOP,
    )

  def test_psi_bc_source_ip_with_v_loop_lcfs_logs_warning(self):
    with self.assertLogs(level='WARNING') as cm:
      profile_conditions.ProfileConditions(
          I_p=15e6,
          psi_source='j',
          psi_bc_source='I_p',
          v_loop_lcfs=0.5,
      )
    self.assertIn(
        'v_loop_lcfs is set but will be ignored', '\n'.join(cm.output)
    )


if __name__ == '__main__':
  absltest.main()
