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

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import chex
import jax
from jax import numpy as jnp
import numpy as np
from torax._src import jax_utils
from torax._src.config import build_runtime_params
from torax._src.config import config_loader
from torax._src.config import runtime_params as runtime_params_lib
from torax._src.core_profiles import getters
from torax._src.core_profiles import profile_conditions as profile_conditions_lib
from torax._src.geometry import circular_geometry
from torax._src.geometry import runtime_params as geometry_runtime_params
from torax._src.orchestration import run_simulation
from torax._src.pedestal_model import config as pedestal_config
from torax._src.pedestal_model.formation import prescribed_formation_model
from torax._src.pedestal_model.structure import set_ttop_ntop
from torax._src.test_utils import default_configs
from torax._src.torax_pydantic import config
from torax._src.torax_pydantic import interpolated_param_1d
from torax._src.torax_pydantic import interpolated_param_2d
from torax._src.torax_pydantic import torax_pydantic


class BuildRuntimeParamsTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self._grid = torax_pydantic.Grid1D.uniform_from_n_rho(4)

  def test_time_dependent_provider_is_time_dependent(self):
    """Tests that the runtime_params provider is time dependent."""
    config_dict = default_configs.get_default_config_dict()
    config_dict['profile_conditions'] = {
        'I_p': 15e6,
        'I_p_source': 'profile_conditions',
        'psi_source': 'j',
        'T_i_right_bc': {0.0: 2.0, 4.0: 4.0},
    }
    torax_config = config.ToraxConfig.from_dict(config_dict)
    provider = build_runtime_params.RuntimeParamsProvider.from_config(
        torax_config
    )
    runtime_params = provider(t=1.0)
    np.testing.assert_allclose(
        runtime_params.profile_conditions.T_i_right_bc, 2.5
    )
    runtime_params = provider(t=2.0)
    np.testing.assert_allclose(
        runtime_params.profile_conditions.T_i_right_bc, 3.0
    )

  def test_boundary_conditions_are_time_dependent(self):
    """Tests that the boundary conditions are time dependent params."""
    # All of the following parameters are time-dependent fields, but they can
    # be initialized in different ways.
    profile_conditions = profile_conditions_lib.ProfileConditions(
        I_p=15e6,
        I_p_source='profile_conditions',
        psi_source='j',
        T_i_right_bc={0.0: 2.0, 4.0: 4.0},
        T_e_right_bc=4.5,  # not time-dependent.
        n_e_right_bc=({5.0: 6.0e20, 7.0: 8.0e20}, 'step'),
    )
    torax_pydantic.set_grid(profile_conditions, self._grid)
    np.testing.assert_allclose(
        profile_conditions.build_runtime_params(
            t=2.0,
        ).T_i_right_bc,
        3.0,
    )
    np.testing.assert_allclose(
        profile_conditions.build_runtime_params(
            t=4.0,
        ).T_e_right_bc,
        4.5,
    )
    np.testing.assert_allclose(
        profile_conditions.build_runtime_params(
            t=6.0,
        ).n_e_right_bc,
        6.0e20,
    )

  def test_pedestal_is_time_dependent(self):
    """Tests that the pedestal runtime params are time dependent."""
    pedestal = pedestal_config.PedestalConfig.from_dict(
        dict(
            structure_model=dict(
                model_name='set_T_top_n_top',
                T_i_top={0.0: 0.5, 1.0: 1.0},
                T_e_top={0.0: 1.0, 1.0: 2.0},
                n_e_top={0.0: 2.0e20, 1.0: 3.0e20},
                rho_norm_top={0.0: 0.85, 1.0: 0.95},
            ),
            formation_model=dict(
                model_name='prescribed',
                pedestal_active={0.0: True, 1.0: False},
            ),
        )
    )
    # Check at time 0.

    pedestal_params = pedestal.build_runtime_params(t=0.0)
    assert isinstance(pedestal_params.structure, set_ttop_ntop.RuntimeParams)
    assert isinstance(
        pedestal_params.formation,
        prescribed_formation_model.PrescribedFormationRuntimeParams,
    )
    np.testing.assert_allclose(pedestal_params.formation.pedestal_active, True)
    np.testing.assert_allclose(pedestal_params.structure.T_i_top, 0.5)
    np.testing.assert_allclose(pedestal_params.structure.T_e_top, 1.0)
    np.testing.assert_allclose(pedestal_params.structure.n_e_top, 2.0e20)
    np.testing.assert_allclose(
        pedestal_params.structure.rho_norm_top, 0.85
    )
    # And check after the time limit.
    pedestal_params = pedestal.build_runtime_params(t=1.5)
    assert isinstance(pedestal_params.structure, set_ttop_ntop.RuntimeParams)
    assert isinstance(
        pedestal_params.formation,
        prescribed_formation_model.PrescribedFormationRuntimeParams,
    )
    np.testing.assert_allclose(pedestal_params.formation.pedestal_active, False)
    np.testing.assert_allclose(pedestal_params.structure.T_i_top, 1.0)
    np.testing.assert_allclose(pedestal_params.structure.T_e_top, 2.0)
    np.testing.assert_allclose(pedestal_params.structure.n_e_top, 3.0e20)
    np.testing.assert_allclose(
        pedestal_params.structure.rho_norm_top, 0.95
    )

  @parameterized.parameters(
      (
          {0: {0.0: 1.0, 1.0: 2.0}},
          None,
          np.array([1.125, 1.375, 1.625, 1.875]),
          2.0,
          'T_i',
      ),
      (
          {0: {0.0: 1.0, 1.0: 2.0}},
          3.0,
          np.array([1.125, 1.375, 1.625, 1.875]),
          3.0,
          'T_i',
      ),
      (
          {0: {0.0: 1.0, 1.0: 2.0}},
          None,
          np.array([1.125, 1.375, 1.625, 1.875]),
          2.0,
          'T_e',
      ),
      (
          {0: {0.0: 1.0, 1.0: 2.0}},
          3.0,
          np.array([1.125, 1.375, 1.625, 1.875]),
          3.0,
          'T_e',
      ),
      (
          {0: {0.0: 1.0e20, 1.0: 2.0e20}},
          None,
          np.array([1.125e20, 1.375e20, 1.625e20, 1.875e20]),
          2.0e20,
          'n_e',
      ),
      (
          {0: {0.0: 1.0e20, 1.0: 2.0e20}},
          3.0e20,
          np.array([1.125e20, 1.375e20, 1.625e20, 1.875e20]),
          3.0e20,
          'n_e',
      ),
  )
  def test_profile_conditions_set_electron_temperature_and_boundary_condition(
      self,
      var,
      var_boundary_condition,
      expected_var,
      expected_var_boundary_condition,
      var_name,
  ):
    """Tests that the profile conditions can set the electron temperature."""
    boundary_var_name = var_name + '_right_bc'

    temperatures = {
        'I_p': 15e6,
        'I_p_source': 'profile_conditions',
        'psi_source': 'j',
        var_name: var,
        boundary_var_name: var_boundary_condition,
    }
    profile_conditions = profile_conditions_lib.ProfileConditions.from_dict(
        temperatures
    )
    torax_pydantic.set_grid(profile_conditions, self._grid)
    profile_condition_params = profile_conditions.build_runtime_params(t=0.0)

    np.testing.assert_allclose(
        getattr(profile_condition_params, var_name), expected_var
    )
    self.assertEqual(
        getattr(profile_condition_params, boundary_var_name),
        expected_var_boundary_condition,
    )

  @parameterized.product(
      n_e_right_bc=[
          None,
          1.0,
      ],
      n_e_right_bc_is_f_GW=[
          True,
          False,
      ],
      n_e_bar_is_f_GW=[
          True,
          False,
      ],
  )
  def test_profile_conditions_set_electron_density_and_boundary_condition(
      self,
      n_e_right_bc,
      n_e_right_bc_is_f_GW,  # pylint: disable=invalid-name
      n_e_bar_is_f_GW,  # pylint: disable=invalid-name
  ):
    """Tests that the profile conditions can set the electron density."""

    config_dict = default_configs.get_default_config_dict()

    # Set correct order of magnitudes to pass Pydantic validation.
    if n_e_right_bc is not None:
      n_e_right_bc = 1.0 if n_e_right_bc_is_f_GW else 1.0e20
    n_e_bar = 1.0 if n_e_bar_is_f_GW else 1.0e20
    n_e = (
        {0.0: {0.0: 1.5, 1.0: 1.0}}
        if n_e_bar_is_f_GW
        else {0.0: {0.0: 1.5e20, 1.0: 1.0e20}}
    )

    config_dict = default_configs.get_default_config_dict()
    config_dict['profile_conditions'] = {
        'I_p': 15e6,
        'I_p_source': 'profile_conditions',
        'psi_source': 'j',
        'n_e_right_bc': n_e_right_bc,
        'n_e_right_bc_is_f_GW': n_e_right_bc_is_f_GW,
        'n_e_bar_is_f_GW': n_e_bar_is_f_GW,
        'n_e_bar': n_e_bar,
        'n_e': n_e,
    }
    torax_config = config.ToraxConfig.from_dict(config_dict)
    profile_condition_params = (
        build_runtime_params.RuntimeParamsProvider.from_config(torax_config)(
            t=0.0
        ).profile_conditions
    )

    if n_e_right_bc is None:
      # If the boundary condition was not set, it should inherit the f_GW flag.
      self.assertEqual(
          profile_condition_params.n_e_right_bc_is_f_GW,
          n_e_bar_is_f_GW,
      )
      # If the boundary condition was set check it is not absolute.
      self.assertFalse(profile_condition_params.n_e_right_bc_is_absolute)
    else:
      self.assertEqual(
          profile_condition_params.n_e_right_bc_is_f_GW,
          n_e_right_bc_is_f_GW,
      )
      self.assertTrue(profile_condition_params.n_e_right_bc_is_absolute)

  def test_runtime_params_provider_works_under_jit(self):
    torax_config = config_loader.build_torax_config_from_file(
        'tests/test_data/test_iterhybrid_rampup.py'
    )
    provider = build_runtime_params.RuntimeParamsProvider.from_config(
        torax_config
    )

    @jax.jit
    def f(
        provider: build_runtime_params.RuntimeParamsProvider,
        t: float,
    ):
      return provider(t)

    with self.subTest('jit_compiles_and_returns_expected_value'):
      runtime_params = f(provider, t=0.1)
      # Check to make sure it's a valid object.
      self.assertIsInstance(
          runtime_params,
          runtime_params_lib.RuntimeParams,
      )
      self.assertEqual(jax_utils.get_number_of_compiles(f), 1)

    with self.subTest('jit_updates_value_without_recompile'):
      torax_config.update_fields({'profile_conditions.T_i_right_bc': 0.77})
      provider = build_runtime_params.RuntimeParamsProvider.from_config(
          torax_config
      )
      runtime_params = f(provider, t=0.1)
      self.assertEqual(runtime_params.profile_conditions.T_i_right_bc, 0.77)
      self.assertEqual(jax_utils.get_number_of_compiles(f), 1)


# pylint: disable=invalid-name
class RuntimeParamsProviderUpdateTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    torax_config = config_loader.build_torax_config_from_file(
        'tests/test_data/test_iterhybrid_rampup.py'
    )
    # TODO(b/467305739): Investigate why this cannot be removed and replaced
    # with a call to `build_runtime_params.RuntimeParamsProvider.from_config`.
    (
        _,
        _,
        step_fn,
    ) = run_simulation.prepare_simulation(torax_config)
    self._params_provider = step_fn.runtime_params_provider

  def test_update_runtime_params_provider(self):
    params_provider = self._params_provider
    # Create updates for a `TimeVaryingScalar`, `TimeVaryingArray` and `float`.
    assert params_provider.profile_conditions.I_p is not None
    I_p_value = params_provider.profile_conditions.I_p.value
    I_p_update = interpolated_param_1d.TimeVaryingScalarUpdate(
        value=I_p_value * 2.0,  # pyrefly: ignore[bad-argument-type]
    )
    T_e_cell_value = (
        params_provider.profile_conditions.T_e.get_cached_interpolated_param_cell.ys
    )
    # Needed for pylint.
    assert params_provider.profile_conditions.T_e.grid is not None
    T_e_update = interpolated_param_2d.TimeVaryingArrayUpdate(
        value=T_e_cell_value * 3.0,  # pyrefly: ignore[bad-argument-type]
        rho_norm=params_provider.profile_conditions.T_e.grid.cell_centers,  # pyrefly: ignore[bad-argument-type]
    )
    qei_update = params_provider.sources.ei_exchange.Qei_multiplier * 4.0

    @jax.jit
    def f(I_p_update, T_e_update, qei_update):
      provider_new = params_provider.update_provider(
          lambda x: (  # pyrefly: ignore[bad-argument-type]
              x.profile_conditions.I_p,
              x.profile_conditions.T_e,
              x.sources.ei_exchange.Qei_multiplier,
          ),
          (I_p_update, T_e_update, qei_update),
      )
      assert provider_new.profile_conditions.I_p is not None
      t = jnp.array(1.0)
      return (
          provider_new.profile_conditions.I_p.get_value(t),
          provider_new.profile_conditions.T_e.get_value(t),
          provider_new.sources.ei_exchange.Qei_multiplier,
      )

    original_I_p_value = params_provider.profile_conditions.I_p.get_value(1.0)
    original_T_e_value = params_provider.profile_conditions.T_e.get_value(1.0)
    original_qei_value = params_provider.sources.ei_exchange.Qei_multiplier
    I_p_value_new, T_e_value_new, qei_value_new = f(
        I_p_update, T_e_update, qei_update
    )
    num_compiles1 = jax_utils.get_number_of_compiles(f)
    I_p_update_new = interpolated_param_1d.TimeVaryingScalarUpdate(
        value=I_p_value * 4.0,  # pyrefly: ignore[bad-argument-type]
    )
    I_p_value_2, T_e_value_2, qei_value_2 = f(
        I_p_update_new, T_e_update, qei_update
    )
    num_compiles2 = jax_utils.get_number_of_compiles(f)

    with self.subTest('jit_compiles_and_returns_expected_value'):
      self.assertEqual(num_compiles1, 1)
      np.testing.assert_allclose(I_p_value_new, original_I_p_value * 2.0)
      np.testing.assert_allclose(T_e_value_new, original_T_e_value * 3.0)
      np.testing.assert_allclose(qei_value_new, original_qei_value * 4.0)

    with self.subTest('jit_updates_value_without_recompile'):
      np.testing.assert_allclose(I_p_value_2, original_I_p_value * 4.0)
      np.testing.assert_allclose(T_e_value_2, original_T_e_value * 3.0)
      np.testing.assert_allclose(qei_value_2, original_qei_value * 4.0)
      # Check that the cache is reused.
      self.assertEqual(num_compiles2, 1)

  @parameterized.parameters(
      (
          lambda x: (x.profile_conditions.I_p,),
          (1.0,),
          'To replace a `TimeVaryingScalar` use a `TimeVaryingScalarReplace`',
      ),
      (
          lambda x: (x.profile_conditions.T_e,),
          (interpolated_param_1d.TimeVaryingScalarUpdate(np.array([1.0])),),  # pyrefly: ignore[bad-argument-type]
          'To replace a `TimeVaryingArray` use a `TimeVaryingArrayReplace`',
      ),
      (
          lambda x: (x.sources.ei_exchange.Qei_multiplier,),
          (True,),
          'To replace a scalar or `Array` pass a scalar or `Array`',
      ),
  )
  def test_update_runtime_params_provider_raises_for_invalid_replacements(
      self, get_node, replacement, expected_error_message
  ):
    params_provider = self._params_provider
    with self.assertRaises(
        ValueError,
        msg=expected_error_message,
    ):
      params_provider.update_provider(
          get_node,
          replacement,
      )

  def test_update_runtime_params_provider_raises_for_invalid_node(self):
    params_provider = self._params_provider
    with self.assertRaises(ValueError):
      params_provider.update_provider(
          # Attempt to change a bool field.
          lambda x: (x.profile_conditions.n_e_bar_is_f_GW,),
          (True,),
      )

  def test_update_runtime_params_provider_result_can_be_updated_again(self):
    params_provider = self._params_provider
    assert params_provider.profile_conditions.I_p is not None
    I_p_value = params_provider.profile_conditions.I_p.value
    I_p_update = interpolated_param_1d.TimeVaryingScalarUpdate(
        value=I_p_value * 2.0,  # pyrefly: ignore[bad-argument-type]
    )
    I_p_second_update = interpolated_param_1d.TimeVaryingScalarUpdate(
        value=I_p_value * 4.0,  # pyrefly: ignore[bad-argument-type]
    )
    updated_provider = params_provider.update_provider(
        lambda x: (x.profile_conditions.I_p,),  # pyrefly: ignore[bad-argument-type]
        (I_p_update,),
    )
    re_updated_provider = updated_provider.update_provider(
        lambda x: (x.profile_conditions.I_p,),  # pyrefly: ignore[bad-argument-type]
        (I_p_second_update,),
    )
    assert re_updated_provider.profile_conditions.I_p is not None
    final_I_p = re_updated_provider.profile_conditions.I_p.get_value(0.0)
    original_I_p = params_provider.profile_conditions.I_p.get_value(0.0)
    np.testing.assert_allclose(final_I_p, original_I_p * 4.0)

  def test_update_runtime_params_provider_mapping(self):
    params_provider = self._params_provider
    assert params_provider.profile_conditions.I_p is not None
    I_p_value = params_provider.profile_conditions.I_p.value
    I_p_update = interpolated_param_1d.TimeVaryingScalarUpdate(
        value=I_p_value * 2.0,  # pyrefly: ignore[bad-argument-type]
    )
    T_e_value = (
        params_provider.profile_conditions.T_e.get_cached_interpolated_param_cell.ys
    )
    assert params_provider.profile_conditions.T_e.grid is not None
    T_e_update = interpolated_param_2d.TimeVaryingArrayUpdate(
        value=T_e_value * 3.0,  # pyrefly: ignore[bad-argument-type]
        rho_norm=params_provider.profile_conditions.T_e.grid.cell_centers,  # pyrefly: ignore[bad-argument-type]
    )
    value_Qei_multiplier = params_provider.sources.ei_exchange.Qei_multiplier
    Qei_multiplier_update = value_Qei_multiplier * 4.0

    # when
    @jax.jit
    def f(I_p_update, T_e_update, Qei_multiplier_update):
      # update the provider
      provider_new = self._params_provider.update_provider_from_mapping(
          {
              'profile_conditions.I_p': I_p_update,
              'profile_conditions.T_e': T_e_update,
              'sources.ei_exchange.Qei_multiplier': Qei_multiplier_update,
          },
      )
      assert provider_new.profile_conditions.I_p is not None
      # this provider can then be used as overrides for the step function.
      t = jnp.array(0.0)
      return (
          provider_new.profile_conditions.I_p.get_value(t),
          provider_new.profile_conditions.T_e.get_value(t),
          provider_new.sources.ei_exchange.Qei_multiplier,
      )

    I_p_value_new, T_e_value_new, Qei_multiplier_new = f(
        I_p_update, T_e_update, Qei_multiplier_update
    )

    # then
    self.assertEqual(jax_utils.get_number_of_compiles(f), 1)
    assert self._params_provider.profile_conditions.I_p is not None
    original_I_p_value = self._params_provider.profile_conditions.I_p.get_value(
        0.0
    )
    np.testing.assert_allclose(I_p_value_new, original_I_p_value * 2.0)
    original_T_e_value = self._params_provider.profile_conditions.T_e.get_value(
        0.0
    )
    np.testing.assert_allclose(T_e_value_new, original_T_e_value * 3.0)
    original_Qei_multiplier = (
        self._params_provider.sources.ei_exchange.Qei_multiplier
    )
    np.testing.assert_allclose(
        Qei_multiplier_new, original_Qei_multiplier * 4.0
    )

    I_p_update_new = interpolated_param_1d.TimeVaryingScalarUpdate(
        value=I_p_value * 4.0,  # pyrefly: ignore[bad-argument-type]
    )
    I_p_value_new, T_e_value_new, Qei_multiplier_new = f(
        I_p_update_new, T_e_update, Qei_multiplier_update
    )
    np.testing.assert_allclose(I_p_value_new, original_I_p_value * 4.0)
    np.testing.assert_allclose(T_e_value_new, original_T_e_value * 3.0)
    np.testing.assert_allclose(
        Qei_multiplier_new, original_Qei_multiplier * 4.0
    )
    self.assertEqual(jax_utils.get_number_of_compiles(f), 1)

  def test_update_runtime_params_provider_mapping_raises_for_invalid_key(self):
    assert self._params_provider.profile_conditions.I_p is not None
    value = self._params_provider.profile_conditions.I_p.value
    I_p_update = interpolated_param_1d.TimeVaryingScalarUpdate(
        value=value * 2.0,  # pyrefly: ignore[bad-argument-type]
    )

    @jax.jit
    def f(I_p_update):
      # update the provider
      provider_new = self._params_provider.update_provider_from_mapping(
          # incorrectly spelt key for I_p.
          {'profile_conditions.I_P': I_p_update},
      )
      return provider_new

    with self.assertRaises(ValueError, msg='Attribute I_P not found.'):
      f(I_p_update)

  def test_ne_bc_density_fraction_from_runtime_params(self):
    """Tests density_fraction mode with core_profiles=None (init fallback)."""
    config_dict = default_configs.get_default_config_dict()
    config_dict['profile_conditions'] = {
        'I_p': 15e6,
        'I_p_source': 'profile_conditions',
        'psi_source': 'j',
        'n_e': {0: {0.0: 1.5e20, 1.0: 1.0e20}},
        'n_e_bar_is_f_GW': False,
        'normalize_n_e': False,
        'n_e_right_bc_mode': 'density_fraction',
        'n_e_right_bc_reference_rho': 0.5,
        'n_e_right_bc_multiplier': 0.8,
    }
    torax_config = config.ToraxConfig.from_dict(config_dict)
    dcs_provider = build_runtime_params.RuntimeParamsProvider.from_config(
        torax_config
    )
    geo_model = torax_config.geometry.build_geometry_model()
    geo = torax_config.geometry.build_runtime_params(0.0).geometry

    # Call without core_profiles → fallback to prescribed n_e.
    runtime_params, _ = (
        build_runtime_params.get_consistent_runtime_params_and_geometry(
            t=0.0,
            runtime_params_provider=dcs_provider,
            geometry_model=geo_model,
            is_initialization=True,
        )
    )

    n_e_cell_variable = getters.get_updated_electron_density(
        dcs_provider(t=0.0).profile_conditions, geo
    )
    expected_n_e_at_ref = jax.numpy.interp(
        0.5, geo.rho_face_norm, n_e_cell_variable.face_value()
    )
    expected_bc = expected_n_e_at_ref * 0.8

    np.testing.assert_allclose(
        runtime_params.profile_conditions.n_e_right_bc,
        expected_bc,
        rtol=1e-6,
    )
    self.assertTrue(runtime_params.profile_conditions.n_e_right_bc_is_absolute)
    self.assertFalse(runtime_params.profile_conditions.n_e_right_bc_is_f_GW)

  def test_ne_bc_density_fraction_from_core_profiles(self):
    """Tests density_fraction mode with a mock CoreProfiles."""
    config_dict = default_configs.get_default_config_dict()
    config_dict['profile_conditions'] = {
        'I_p': 15e6,
        'I_p_source': 'profile_conditions',
        'psi_source': 'j',
        'n_e_right_bc_mode': 'density_fraction',
        'n_e_right_bc_reference_rho': 0.5,
        'n_e_right_bc_multiplier': 0.8,
    }
    torax_config = config.ToraxConfig.from_dict(config_dict)
    dcs_provider = build_runtime_params.RuntimeParamsProvider.from_config(
        torax_config
    )
    geo_model = torax_config.geometry.build_geometry_model()
    geo = torax_config.geometry.build_runtime_params(0.0).geometry

    # Create a mock CoreProfiles with known n_e face values.
    n_e_face_profile = jax.numpy.linspace(
        2.0e20, 1.0e20, geo.rho_face_norm.shape[0]
    )
    mock_core_profiles = mock.MagicMock()
    mock_core_profiles.kinetic.n_e.face_value.return_value = n_e_face_profile

    runtime_params, _ = (
        build_runtime_params.get_consistent_runtime_params_and_geometry(
            t=0.0,
            runtime_params_provider=dcs_provider,
            geometry_model=geo_model,
            core_profiles=mock_core_profiles,
        )
    )

    expected_n_e_at_ref = jax.numpy.interp(
        0.5, geo.rho_face_norm, n_e_face_profile
    )
    expected_bc = expected_n_e_at_ref * 0.8

    np.testing.assert_allclose(
        runtime_params.profile_conditions.n_e_right_bc,
        expected_bc,
        rtol=1e-6,
    )
    self.assertTrue(runtime_params.profile_conditions.n_e_right_bc_is_absolute)
    self.assertFalse(runtime_params.profile_conditions.n_e_right_bc_is_f_GW)

  def test_get_consistent_runtime_params_and_geometry_with_I_p_none(self):
    """Tests that I_p is populated from geometry before density_fraction BC."""
    config_dict = default_configs.get_default_config_dict()
    config_dict['geometry'] = {
        'model_name': 'chease',
        'geometry_file': 'iterhybrid.mat2cols',
    }
    del config_dict['profile_conditions']['I_p']
    config_dict['profile_conditions']['I_p_source'] = 'geometry'
    config_dict['profile_conditions']['n_e'] = {0.0: {0.0: 1.5, 1.0: 1.0}}
    config_dict['profile_conditions']['n_e_bar'] = 1.0
    config_dict['profile_conditions']['n_e_bar_is_f_GW'] = True
    config_dict['profile_conditions']['normalize_n_e'] = True
    config_dict['profile_conditions']['n_e_right_bc_mode'] = 'density_fraction'
    config_dict['profile_conditions']['n_e_right_bc_reference_rho'] = 0.5
    config_dict['profile_conditions']['n_e_right_bc_multiplier'] = 0.8

    torax_config = config.ToraxConfig.from_dict(config_dict)
    self.assertIsNone(torax_config.profile_conditions.I_p)
    dcs_provider = build_runtime_params.RuntimeParamsProvider.from_config(
        torax_config
    )
    geo_model = torax_config.geometry.build_geometry_model()
    geo = torax_config.geometry.build_runtime_params(0.0).geometry

    runtime_params, _ = (
        build_runtime_params.get_consistent_runtime_params_and_geometry(
            t=0.0,
            runtime_params_provider=dcs_provider,
            geometry_model=geo_model,
            is_initialization=True,
        )
    )
    np.testing.assert_allclose(
        runtime_params.profile_conditions.I_p,
        geo.I_p_profile_face[-1],  # pyrefly: ignore[missing-attribute]
    )
    self.assertGreater(runtime_params.profile_conditions.n_e_right_bc, 0.0)

  def test_consistent_geometry_forwards_geometry_state(self):
    """The carried GeometryState reaches GeometryModel.initialize."""
    torax_config = config.ToraxConfig.from_dict(
        default_configs.get_default_config_dict()
    )
    provider = build_runtime_params.RuntimeParamsProvider.from_config(
        torax_config
    )
    model = torax_config.geometry.build_geometry_model()
    _, geometry_state = model.initialize(provider(t=jnp.array(0.0)))

    with mock.patch.object(
        type(model),
        'initialize',
        autospec=True,
        side_effect=type(model).initialize,
    ) as initialize:
      build_runtime_params.get_consistent_runtime_params_and_geometry(
          t=jnp.array(0.0),
          runtime_params_provider=provider,
          geometry_model=model,
          geometry_state=geometry_state,
          is_initialization=True,
      )
    self.assertIs(initialize.call_args.kwargs['geometry_state'], geometry_state)

  def test_runtime_params_provider_geometry(self):
    """Tests geometry in RuntimeParamsProvider and updating it under jit."""
    config_dict = default_configs.get_default_config_dict()
    torax_config = config.ToraxConfig.from_dict(config_dict)
    provider = build_runtime_params.RuntimeParamsProvider.from_config(
        torax_config
    )
    t = jnp.array(0.0)
    runtime_params = provider(t)
    self.assertIsInstance(
        runtime_params.geometry,
        geometry_runtime_params.PrescribedGeometryRuntimeParams,
    )
    model = torax_config.geometry.build_geometry_model()
    geo, _ = model.initialize(runtime_params)
    chex.assert_trees_all_close(
        geo.R_major,
        torax_config.geometry.build_runtime_params(0.0).geometry.R_major,
    )

    # Test update_provider under jit with new GeometryConfigBase
    new_geo_config = circular_geometry.CircularConfig(
        B_0=6.0, n_rho=torax_config.geometry.n_rho
    )

    @jax.jit
    def _jit_update(p, new_g):
      return p.update_provider(
          get_nodes_to_replace=lambda p: (p.geometry,),
          replacement_values=(new_g,),
      )

    updated_provider = _jit_update(provider, new_geo_config)
    updated_params = updated_provider(t)
    self.assertIsInstance(
        updated_params.geometry,
        geometry_runtime_params.PrescribedGeometryRuntimeParams,
    )

    # Test update_provider_from_mapping under jit
    @jax.jit
    def _jit_update_mapping(p, new_g):
      return p.update_provider_from_mapping({'geometry': new_g})

    updated_provider_mapping = _jit_update_mapping(provider, new_geo_config)
    updated_params_mapping = updated_provider_mapping(t)
    self.assertIsInstance(
        updated_params_mapping.geometry,
        geometry_runtime_params.PrescribedGeometryRuntimeParams,
    )


if __name__ == '__main__':
  absltest.main()
