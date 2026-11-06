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
import functools
import logging
import os
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import equinox as eqx
import jax
from jax import numpy as jnp
import numpy as np
from torax._src import jax_utils
from torax._src.orchestration import jit_run_loop
from torax._src.orchestration import run_simulation
from torax._src.orchestration import sim_error
from torax._src.output_tools import output
from torax._src.test_utils import default_configs
from torax._src.test_utils import sim_test_case
from torax._src.torax_pydantic import config as config_lib
from torax._src.torax_pydantic import interpolated_param_1d
from torax._src.torax_pydantic import interpolated_param_2d
import tqdm
import xarray as xr

_ALL_PROFILES = ('T_i', 'T_e', 'psi', 'q_face', 's_face', 'n_e')


def _get_fixed_step_config(**numerics: float) -> config_lib.ToraxConfig:
  """Returns a config that reaches `t_final` after two fixed time steps."""
  config_dict = default_configs.get_default_config_dict()
  config_dict['numerics'] = numerics
  # A geometry that varies in time.
  config_dict['geometry']['R_major'] = {0.0: 6.2, 0.2: 6.4}
  config_dict['time_step_calculator'] = {
      'calculator_type': 'fixed',
      't_final': 0.2,
      'dt': 0.1,
      'allow_backtracking': False,
  }
  return config_lib.ToraxConfig.from_dict(config_dict)


class RunSimulationTest(sim_test_case.SimTestCase):

  def test_change_config(self):
    torax_config = self._get_torax_config('test_iterhybrid_mockup.py')
    simulation_xr = run_simulation.run_simulation(
        torax_config, max_steps=100
    ).simulation_output_to_xr()

    original_value = torax_config.profile_conditions.n_e_bar
    new_value = original_value.value * 1.1

    torax_config.update_fields({'profile_conditions.n_e_bar': new_value})
    new_simulation_xr = run_simulation.run_simulation(
        torax_config, max_steps=100
    ).simulation_output_to_xr()

    self.assertFalse(
        np.array_equal(
            simulation_xr.profiles.n_e.values[-1],
            new_simulation_xr.profiles.n_e.values[-1],
        )
    )

  def test_restart(self):
    test_config_state_file = 'test_iterhybrid_rampup.nc'
    restart_config = 'test_iterhybrid_rampup_restart.py'

    torax_config = self._get_torax_config(restart_config)
    data_tree_restart = run_simulation.run_simulation(
        torax_config
    ).simulation_output_to_xr()

    # Load the reference dataset.
    datatree_ref = output.load_state_file(
        os.path.join(self.test_data_dir, test_config_state_file)
    )

    # Stitch the restart state file to the beginning of the reference dataset.
    datatree_new = output.stitch_state_files(
        torax_config.restart, data_tree_restart  # pyrefly: ignore[bad-argument-type]
    )

    # Check that time coordinates agree.
    with self.subTest(var_name='time'):
      np.testing.assert_allclose(
          datatree_new.time.values,
          datatree_ref.time.values,
          err_msg='Time coordinates do not agree',
          rtol=1e-6,
      )

    # Check equality for all time-dependent variables.
    def check_equality(actual: xr.Dataset, desired: xr.Dataset):
      for var_name in actual.data_vars:
        if 'time' in actual[var_name].dims:
          with self.subTest(var_name=var_name):
            np.testing.assert_allclose(
                actual[var_name].values,
                desired[var_name].values,
                err_msg=f'Mismatch for {var_name} in restart test',
                rtol=1e-5,
                atol=1e-5,
            )

    xr.map_over_datasets(check_equality, datatree_new, datatree_ref)

  @parameterized.named_parameters(
      ('static_geometry_QLKNN', 'test_iterhybrid_rampup.py'),
  )
  def test_no_compile_for_second_run(self, config_name: str):
    # Access the jax logger and set its level to DEBUG.
    jax_logger = logging.getLogger('jax')
    jax_logger.setLevel(logging.DEBUG)
    with self.assertLogs(logger=jax_logger, level=logging.DEBUG) as l:
      torax_config = self._get_torax_config(config_name)
      run_simulation.run_simulation(torax_config)
      # Check that the messages we expect to see for tracing and compilation
      # are present in the first run.
      self.assertTrue(any('Finished tracing' in line for line in l.output))
      self.assertTrue(any('Compiling' in line for line in l.output))
      self.assertTrue(
          any('Finished XLA compilation' in line for line in l.output)
      )
    with self.assertLogs(jax_logger, level=logging.DEBUG) as l:
      jax_logger.debug('Second run')
      torax_config = self._get_torax_config(config_name)
      run_simulation.run_simulation(torax_config)
      # Check that the same messages are not present in the second run.
      self.assertFalse(
          any('Finished tracing' in line for line in l.output), msg=l
      )
      self.assertFalse(any('Compiling f' in line for line in l.output), msg=l)
      self.assertFalse(
          any('Finished XLA compilation' in line for line in l.output),
          msg=l,
      )

  def test_did_not_reach_t_final_error_when_max_steps_too_low(self):
    torax_config = self._get_torax_config('test_implicit.py')

    # Use max_steps=1 which is far too few to reach t_final=1.
    state_history = run_simulation.run_simulation(torax_config, max_steps=1)

    self.assertEqual(
        state_history.sim_error, sim_error.SimError.DID_NOT_REACH_T_FINAL
    )

  @parameterized.parameters('chi', 'from_previous_dt')
  def test_non_fixed_without_max_steps_raises_error(self, calculator_type):
    torax_config = self._get_torax_config('test_implicit.py')
    torax_config.update_fields(
        {'time_step_calculator': {'calculator_type': calculator_type}}
    )

    with self.assertRaisesRegex(
        NotImplementedError, 'max_steps must be specified when using'
    ):
      run_simulation.run_simulation(torax_config, progress_bar=False)

  @parameterized.named_parameters(
      ('with_progress_bar', True),
      ('without_progress_bar', False),
  )
  def test_jitted_run_loop_with_logging(self, progress_bar: bool):
    torax_config = self._get_torax_config('test_iterhybrid_mockup.py')
    state_history = run_simulation.run_simulation(
        torax_config,
        log_timestep_info=True,
        progress_bar=progress_bar,
        log_n_steps=5,
        max_steps=100,
    )
    self.assertIsInstance(state_history.simulation_output_to_xr(), xr.DataTree)
    self.assertIsInstance(state_history, output.StateHistory)
    self.assertEqual(state_history.sim_error, sim_error.SimError.NO_ERROR)
    with jit_run_loop._LOCK:
      self.assertEmpty(jit_run_loop._TQDM_REF)

  def test_jit_matches_eager(self):
    # T_e is not evolved, so the simulation stops with an error as soon as the
    # prescribed T_e is below `T_min_eV`.
    torax_config = _get_fixed_step_config(
        evolve_ion_heat=False, evolve_electron_heat=False, T_min_eV=500.0
    )
    max_steps = 3
    jitted_run_simulation = jax.jit(
        run_simulation.run_simulation, static_argnames='max_steps'
    )
    # The compilation cache is shared with the other tests in this process.
    num_compiles = jax_utils.get_number_of_compiles(jitted_run_simulation)

    for t_e, t_final, expected_error, expected_num_states in (
        # T_e [keV] at t = (0.0, 0.1, 0.2), t_final, error, valid states.
        ((2.0, 2.0, 2.0), 0.2, sim_error.SimError.NO_ERROR, 3),
        ((2.0, 2.0, 0.1), 0.3, sim_error.SimError.LOW_TEMPERATURE_COLLAPSE, 2),
        ((0.1, 0.1, 0.1), 0.3, sim_error.SimError.LOW_TEMPERATURE_COLLAPSE, 1),
        ((2.0, 2.0, 2.0), 0.5, sim_error.SimError.DID_NOT_REACH_T_FINAL, 4),
    ):
      with self.subTest(t_e=t_e, t_final=t_final):
        torax_config.update_fields({
            'profile_conditions.T_e': {
                t: {0.0: value, 1.0: value}
                for t, value in zip((0.0, 0.1, 0.2), t_e, strict=True)
            },
            'time_step_calculator.t_final': t_final,
        })
        eager_history = run_simulation.run_simulation(
            torax_config, progress_bar=False, max_steps=max_steps
        )
        jit_history = jitted_run_simulation(torax_config, max_steps=max_steps)

        self.assertIs(jit_history.sim_error, expected_error)
        # Under `jax.jit` the invalid steps are padded rather than removed.
        self.assertLen(jit_history.times, max_steps + 1)
        self.assertLen(eager_history.times, expected_num_states)
        jit_xr = jit_history.simulation_output_to_xr()
        eager_xr = eager_history.simulation_output_to_xr()
        xr.testing.assert_allclose(jit_xr, eager_xr)
        # The attributes contain the config.
        self.assertEqual(jit_xr.attrs, eager_xr.attrs)

    # Changing the values of the config does not recompile.
    self.assertLessEqual(
        jax_utils.get_number_of_compiles(jitted_run_simulation),
        num_compiles + 1,
    )

  def test_jit_with_default_max_steps(self):
    torax_config = _get_fixed_step_config()
    # A config that is closed over is not traced, so `max_steps` can be derived
    # from it, but the progress bar that is requested by default is not shown.
    with mock.patch.object(tqdm, 'tqdm', autospec=True) as mock_tqdm:
      times = jax.jit(
          lambda: run_simulation.run_simulation(torax_config).times
      )()
    np.testing.assert_allclose(times, [0.0, 0.1, 0.2])
    mock_tqdm.assert_not_called()

    # `max_steps` sets the array shapes, so cannot depend on a traced config.
    with self.assertRaisesRegex(ValueError, '`max_steps` cannot be computed'):
      jax.jit(run_simulation.run_simulation)(torax_config)

  def test_grad_and_vmap(self):
    torax_config = _get_fixed_step_config()
    assert torax_config.profile_conditions.I_p is not None
    ip = torax_config.profile_conditions.I_p.value

    def run_scaled(ip_scale: jax.Array | float) -> output.StateHistory:
      scaled_config = eqx.tree_at(
          lambda c: c.profile_conditions.I_p.value,  # pyrefly: ignore[missing-attribute]
          torax_config,
          ip * ip_scale,
      )
      # `max_steps=5` exceeds the 2 executed steps, so trailing steps are NaN.
      return run_simulation.run_simulation(
          scaled_config, progress_bar=False, max_steps=5
      )

    def final_objective(ip_scale: jax.Array | float) -> jax.Array:
      history = run_scaled(ip_scale)
      return (
          jnp.sum(history.final_state.core_profiles.poloidal_flux.psi.value)
          + history.final_post_processed_outputs.f_GW_n_e_volume_avg
      )

    ip_scales = np.array([0.9, 1.1])
    values, grads = jax.vmap(jax.value_and_grad(final_objective))(ip_scales)

    # Forward-mode `jvp` returns a tangent `StateHistory` (with `float0`
    # `sim_error` leaf).
    primal_history, tangent_history = jax.jvp(
        run_scaled, (ip_scales[0],), (1.0,)
    )
    self.assertIs(primal_history.sim_error, sim_error.SimError.NO_ERROR)
    self.assertEqual(tangent_history.sim_error.dtype, jax.dtypes.float0)  # pyrefly: ignore[missing-attribute]

    # Compare against the simulation without any JAX transformations.
    eps = 1e-4
    for ip_scale, value, grad in zip(ip_scales, values, grads, strict=True):
      np.testing.assert_allclose(value, final_objective(ip_scale), rtol=1e-6)
      finite_difference = (
          final_objective(ip_scale + eps) - final_objective(ip_scale - eps)
      ) / (2 * eps)
      np.testing.assert_allclose(grad, finite_difference, rtol=1e-4)
    self.assertNotAlmostEqual(float(values[0]), float(values[1]))

  def test_grad_with_dropped_error_step(self):
    # Differentiate through `final_state` when a step fails and is padded out
    # at `final_i` (`drop_final=True` in `_pad_invalid_steps`).
    collapse_config = _get_fixed_step_config(
        evolve_ion_heat=False,
        evolve_electron_heat=False,
        evolve_current=True,
        T_min_eV=500.0,
    )
    collapse_config.update_fields({
        'profile_conditions.T_e': {
            0.0: {0.0: 2.0, 1.0: 2.0},
            0.1: {0.0: 2.0, 1.0: 2.0},
            0.2: {0.0: 0.1, 1.0: 0.1},
        },
        'time_step_calculator.t_final': 0.3,
    })
    assert collapse_config.profile_conditions.I_p is not None
    collapse_ip = collapse_config.profile_conditions.I_p.value

    def collapse_objective(ip_scale: jax.Array | float) -> jax.Array:
      cfg = eqx.tree_at(
          lambda c: c.profile_conditions.I_p.value,  # pyrefly: ignore[missing-attribute]
          collapse_config,
          collapse_ip * ip_scale,
      )
      h = run_simulation.run_simulation(cfg, progress_bar=False, max_steps=4)
      return jnp.sum(h.final_state.core_profiles.poloidal_flux.psi.value)

    eps = 1e-4
    collapse_grad = jax.grad(collapse_objective)(1.0)
    collapse_fd = (
        collapse_objective(1.0 + eps) - collapse_objective(1.0 - eps)
    ) / (2 * eps)
    np.testing.assert_allclose(collapse_grad, collapse_fd, rtol=1e-4)

  def test_jit_logging_and_progress_bar_args(self):
    torax_config = _get_fixed_step_config()
    jitted_run = jax.jit(
        run_simulation.run_simulation, static_argnames='max_steps'
    )
    with mock.patch.object(tqdm, 'tqdm', autospec=True) as mock_tqdm:
      # Passing `progress_bar` and `log_timestep_info` as non-static traced
      # arguments must not fail or emit callbacks.
      history = jitted_run(
          torax_config,
          log_timestep_info=True,
          progress_bar=True,
          max_steps=3,
      )
      np.testing.assert_allclose(history.times[:3], [0.0, 0.1, 0.2])

      # `log_timestep_info=True` must also be suppressed under `vmap` and
      # `grad`.
      assert torax_config.profile_conditions.I_p is not None
      ip = torax_config.profile_conditions.I_p.value

      def loss(scale: jax.Array) -> jax.Array:
        cfg = eqx.tree_at(
            lambda c: c.profile_conditions.I_p.value,  # pyrefly: ignore[missing-attribute]
            torax_config,
            ip * scale,
        )
        h = run_simulation.run_simulation(
            cfg, log_timestep_info=True, progress_bar=True, max_steps=3
        )
        return jnp.sum(h.final_state.core_profiles.poloidal_flux.psi.value)

      grads = jax.vmap(jax.grad(loss))(jnp.asarray([0.9, 1.1]))
      self.assertTrue(bool(jnp.all(jnp.isfinite(grads))))
      mock_tqdm.assert_not_called()
      mock_tqdm.write.assert_not_called()

  def test_jit_tglfnn_ukaea(self):
    torax_config = self._get_torax_config(
        'test_iterhybrid_predictor_corrector_tglfnn_ukaea.py'
    )
    eager_xr = run_simulation.run_simulation(
        torax_config, progress_bar=False, max_steps=1
    ).simulation_output_to_xr()
    jit_xr = jax.jit(
        run_simulation.run_simulation, static_argnames='max_steps'
    )(torax_config, max_steps=1).simulation_output_to_xr()
    xr.testing.assert_allclose(jit_xr, eager_xr)

  def test_jit_with_file_restart(self):
    torax_config = self._get_torax_config('test_iterhybrid_rampup_restart.py')
    torax_config.update_fields({'time_step_calculator.t_final': 44.0})
    # Run the closed-over JIT trace first on a cold `torax_config` so any
    # leaked tracers cached on `torax_config` would fail the eager run below.
    closed_over_xr = jax.jit(
        lambda: run_simulation.run_simulation(torax_config, max_steps=5)
    )().simulation_output_to_xr()
    eager_xr = run_simulation.run_simulation(
        torax_config, progress_bar=False, max_steps=5
    ).simulation_output_to_xr()
    traced_xr = jax.jit(
        run_simulation.run_simulation, static_argnames='max_steps'
    )(torax_config, max_steps=5).simulation_output_to_xr()
    xr.testing.assert_allclose(closed_over_xr, eager_xr)
    xr.testing.assert_allclose(traced_xr, eager_xr)
    self.assertEqual(closed_over_xr.attrs, eager_xr.attrs)
    self.assertEqual(traced_xr.attrs, eager_xr.attrs)

  def test_jit_closed_over_step_interpolated_time_varying_array(self):
    config_dict = default_configs.get_default_config_dict()
    config_dict['profile_conditions']['T_e'] = (
        {0.0: {0.0: 2.0, 1.0: 1.0}, 0.1: {0.0: 3.0, 1.0: 1.5}},
        {'time_interpolation_mode': 'step', 'rho_interpolation_mode': 'step'},
    )
    config_dict['time_step_calculator'] = {
        'calculator_type': 'fixed',
        't_final': 0.2,
        'dt': 0.1,
        'allow_backtracking': False,
    }
    torax_config = config_lib.ToraxConfig.from_dict(config_dict)
    jit_history = jax.jit(
        lambda: run_simulation.run_simulation(torax_config)
    )()
    # Running eagerly afterwards also verifies no tracers were cached on
    # `torax_config` during the closed-over JIT trace.
    eager_history = run_simulation.run_simulation(
        torax_config, progress_bar=False
    )
    xr.testing.assert_allclose(
        jit_history.simulation_output_to_xr(),
        eager_history.simulation_output_to_xr(),
    )

  def test_eval_shape(self):
    torax_config = _get_fixed_step_config()
    shape_history = jax.eval_shape(
        functools.partial(run_simulation.run_simulation, max_steps=4),
        torax_config,
    )
    self.assertEqual(shape_history.times.shape, (5,))
    self.assertEqual(shape_history.sim_error.shape, ())

  def test_vmap_over_torax_config_parameters(self):
    torax_config = _get_fixed_step_config()
    assert torax_config.profile_conditions.I_p is not None
    ip_times = jnp.asarray(torax_config.profile_conditions.I_p.time)
    base_ip = jnp.asarray(torax_config.profile_conditions.I_p.value)
    t_e_rho = jnp.asarray([0.0, 1.0])
    t_e_times = jnp.asarray([0.0])

    def run_single(
        ip_value: jax.Array,
        t_e_value: jax.Array,
        t_final: jax.Array,
    ) -> output.StateHistory:
      assert torax_config.profile_conditions.I_p is not None
      updated_config = eqx.tree_at(
          lambda c: (
              c.profile_conditions.I_p,
              c.profile_conditions.T_e,
              c.time_step_calculator.t_final,
          ),
          torax_config,
          (
              torax_config.profile_conditions.I_p.update(
                  interpolated_param_1d.TimeVaryingScalarUpdate(
                      time=ip_times,
                      value=ip_value,
                  )
              ),
              torax_config.profile_conditions.T_e.update(
                  interpolated_param_2d.TimeVaryingArrayUpdate(
                      time=t_e_times,
                      rho_norm=t_e_rho,
                      value=t_e_value,
                  )
              ),
              t_final,
          ),
      )
      return run_simulation.run_simulation(
          updated_config, progress_bar=False, max_steps=4
      )

    batched_run = jax.jit(jax.vmap(run_single))
    ip_scales = (0.9, 1.0, 1.1)
    t_e_cores = (12.0, 15.0, 18.0)
    t_finals = (0.1, 0.2, 0.3)

    batched_ip = jnp.stack([base_ip * scale for scale in ip_scales])
    batched_t_e = jnp.stack([jnp.asarray([[core, 1.0]]) for core in t_e_cores])
    batched_t_final = jnp.asarray(t_finals)

    batched_history = batched_run(batched_ip, batched_t_e, batched_t_final)

    self.assertEqual(batched_history.times.shape, (3, 5))
    np.testing.assert_array_equal(
        batched_history.sim_error,
        [sim_error.SimError.NO_ERROR.value] * 3,
    )
    np.testing.assert_allclose(batched_history.final_state.t, t_finals)
    psi_final = batched_history.final_state.core_profiles.poloidal_flux.psi
    self.assertFalse(np.allclose(psi_final.value[0], psi_final.value[2]))

    for i, (scale, t_e_core, t_final) in enumerate(
        zip(ip_scales, t_e_cores, t_finals, strict=True)
    ):
      ref_config = _get_fixed_step_config()
      ref_config.update_fields({
          'profile_conditions.I_p': float(base_ip[0] * scale),
          'profile_conditions.T_e': {0.0: {0.0: t_e_core, 1.0: 1.0}},
          'time_step_calculator.t_final': t_final,
      })
      eager_xr = run_simulation.run_simulation(
          ref_config, progress_bar=False, max_steps=4
      ).simulation_output_to_xr()
      slice_history = jax.tree.map(lambda x, idx=i: x[idx], batched_history)
      self.assertIs(slice_history.sim_error, sim_error.SimError.NO_ERROR)
      xr.testing.assert_allclose(
          slice_history.simulation_output_to_xr(), eager_xr
      )

  def test_vmap_over_batched_torax_config(self):
    cfg_0 = _get_fixed_step_config()
    cfg_0.update_fields({
        'profile_conditions.I_p': 12.0e6,
        'geometry.R_major': {0.0: 6.0, 0.2: 6.2},
        'time_step_calculator.t_final': 0.1,
    })
    cfg_1 = _get_fixed_step_config()
    cfg_1.update_fields({
        'profile_conditions.I_p': 15.0e6,
        'geometry.R_major': {0.0: 6.4, 0.2: 6.6},
        'time_step_calculator.t_final': 0.2,
    })

    # Direct vmap over a stacked ToraxConfig PyTree (including distinct
    # precomputed time-varying geometries and step counts).
    batched_cfg = jax.tree.map(lambda *xs: jnp.stack(xs), cfg_0, cfg_1)
    batched_run = jax.jit(
        jax.vmap(functools.partial(run_simulation.run_simulation, max_steps=4))
    )
    batched_history = batched_run(batched_cfg)

    self.assertEqual(batched_history.times.shape, (2, 5))
    np.testing.assert_allclose(batched_history.final_state.t, [0.1, 0.2])
    for i, ref_cfg in enumerate((cfg_0, cfg_1)):
      eager_xr = run_simulation.run_simulation(
          ref_cfg, progress_bar=False, max_steps=4
      ).simulation_output_to_xr()
      slice_xr = jax.tree.map(
          lambda x, idx=i: x[idx], batched_history
      ).simulation_output_to_xr()
      xr.testing.assert_allclose(slice_xr, eager_xr)
      self.assertEqual(slice_xr.attrs, eager_xr.attrs)

    # Selective vmap via a PyTree `in_axes` spec over specific ToraxConfig
    # leaves without stacking the rest of the config.
    base_cfg = _get_fixed_step_config()
    assert base_cfg.profile_conditions.I_p is not None
    base_ip = jnp.asarray(base_cfg.profile_conditions.I_p.value)
    unmapped = object()
    in_axes = jax.tree.map(
        lambda x: None if x is unmapped else x,
        eqx.tree_at(
            lambda c: (
                c.profile_conditions.I_p.value,  # pyrefly: ignore[missing-attribute]
                c.time_step_calculator.t_final,
            ),
            jax.tree.map(lambda _: unmapped, base_cfg),
            (0, 0),
        ),
    )
    selective_cfg = eqx.tree_at(
        lambda c: (
            c.profile_conditions.I_p.value,  # pyrefly: ignore[missing-attribute]
            c.time_step_calculator.t_final,
        ),
        base_cfg,
        (
            jnp.stack(
                [jnp.full_like(base_ip, 12.0e6), jnp.full_like(base_ip, 15.0e6)]
            ),
            jnp.asarray([0.1, 0.2]),
        ),
    )
    selective_history = jax.jit(
        jax.vmap(
            functools.partial(run_simulation.run_simulation, max_steps=4),
            in_axes=(in_axes,),
        )
    )(selective_cfg)
    self.assertEqual(selective_history.times.shape, (2, 5))
    np.testing.assert_allclose(selective_history.final_state.t, [0.1, 0.2])
    psi_final = selective_history.final_state.core_profiles.poloidal_flux.psi
    self.assertFalse(np.allclose(psi_final.value[0], psi_final.value[1]))


if __name__ == '__main__':
  absltest.main()
