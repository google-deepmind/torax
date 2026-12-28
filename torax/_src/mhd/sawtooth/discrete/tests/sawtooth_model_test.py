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

"""Sawtooth model integration tests."""

from collections.abc import Sequence
import dataclasses
import json
import pathlib
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import jax
import numpy as np
from torax._src.config import build_runtime_params
from torax._src.orchestration import initial_state as initial_state_lib
from torax._src.orchestration import run_simulation
from torax._src.orchestration import sim_error as sim_error_lib
from torax._src.orchestration import step_function
from torax._src.solver import solver_numeric_outputs
from torax._src.torax_pydantic import config
from torax.tests.scripts import regenerate_sawtooth_refs

# Internal import.

# Import shared constants from the regeneration script
_NRHO = regenerate_sawtooth_refs.NRHO
_CRASH_STEP_DURATION = regenerate_sawtooth_refs.CRASH_STEP_DURATION
_FIXED_DT = regenerate_sawtooth_refs.FIXED_DT

# Needed since we do not call torax.__init__ in this test, which normally sets
# this.
jax.config.update('jax_enable_x64', True)


def _load_sawtooth_references() -> dict[str, np.ndarray]:
  """Loads sawtooth reference values from the local JSON file."""
  json_path = (
      pathlib.Path(__file__).parent / regenerate_sawtooth_refs.REFERENCES_FILE
  )
  with open(str(json_path), 'r') as f:
    raw = json.load(f)
  return {k: np.array(v) for k, v in raw.items()}


class SawtoothModelTest(parameterized.TestCase):
  """Sawtooth model integration tests by running the SimulationStepFn."""

  def setUp(self):
    super().setUp()
    # Use the shared test configuration from the regeneration script
    test_config_dict = regenerate_sawtooth_refs.get_sawtooth_test_config_dict()
    torax_config = config.ToraxConfig.from_dict(test_config_dict)
    self._torax_config = torax_config

    solver = torax_config.solver.build_solver(
        models=torax_config.build_models(),
    )

    self.runtime_params_provider = (
        build_runtime_params.RuntimeParamsProvider.from_config(torax_config)
    )

    self.step_fn = step_function.SimulationStepFn(
        solver=solver,
        time_step_calculator=torax_config.time_step_calculator.build_time_step_calculator(),
        runtime_params_provider=self.runtime_params_provider,
    )

    self.initial_state, self.initial_post_processed_outputs = (
        initial_state_lib.get_initial_state_and_post_processed_outputs(
            step_fn=self.step_fn,
        )
    )

    sawtooth_refs = _load_sawtooth_references()
    self._post_crash_temperature = sawtooth_refs['post_crash_temperature']
    self._post_crash_n = sawtooth_refs['post_crash_n']
    self._post_crash_psi = sawtooth_refs['post_crash_psi']

  def test_sawtooth_crash(self):
    """Tests that default values lead to crash and compares post-crash to ref."""
    output_state, _ = self.step_fn(
        input_state=self.initial_state,
        previous_post_processed_outputs=self.initial_post_processed_outputs,
    )
    sim_error = self.step_fn.check_for_errors(
        output_state,
        self.initial_post_processed_outputs,
    )

    np.testing.assert_equal(sim_error, sim_error_lib.SimError.NO_ERROR)
    np.testing.assert_equal(
        output_state.solver_numeric_outputs.sawtooth_crash, np.array(True)
    )
    np.testing.assert_equal(output_state.dt, np.array(_CRASH_STEP_DURATION))
    np.testing.assert_array_equal(
        output_state.t, self.initial_state.t + np.array(_CRASH_STEP_DURATION)
    )

    np.testing.assert_allclose(
        output_state.core_profiles.kinetic.T_e.value,
        self._post_crash_temperature,
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        output_state.core_profiles.kinetic.n_e.value,
        self._post_crash_n,
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        output_state.core_profiles.poloidal_flux.psi.value,
        self._post_crash_psi,
        rtol=1e-6,
    )

  def test_no_sawtooth_crash(self):
    """Tests that if q>1, no crash occurs."""
    raised_q_face = self.initial_state.core_profiles.poloidal_flux.q_face * 2
    initial_state = dataclasses.replace(
        self.initial_state,
        core_profiles=dataclasses.replace(
            self.initial_state.core_profiles,
            poloidal_flux=dataclasses.replace(
                self.initial_state.core_profiles.poloidal_flux,
                q_face=raised_q_face,
            ),
        ),
    )
    output_state, _ = self.step_fn(
        input_state=initial_state,
        previous_post_processed_outputs=self.initial_post_processed_outputs,
    )
    sim_error = self.step_fn.check_for_errors(
        output_state,
        self.initial_post_processed_outputs,
    )
    np.testing.assert_equal(sim_error, sim_error_lib.SimError.NO_ERROR)
    np.testing.assert_equal(
        output_state.solver_numeric_outputs.sawtooth_crash, np.array(False)
    )
    np.testing.assert_equal(output_state.dt, np.array(_FIXED_DT))
    np.testing.assert_equal(
        output_state.t, np.array(self.initial_state.t + _FIXED_DT)
    )

  def test_no_subsequent_sawtooth_crashes(self):
    """Tests for no subsequent sawtooth crashes even if q in trigger condition."""
    # This crashes
    output_state0, post_processed_outputs0 = self.step_fn(
        input_state=self.initial_state,
        previous_post_processed_outputs=self.initial_post_processed_outputs,
    )

    # q is in trigger condition, but sawtooth_crash is True so no crash.
    new_input_state_should_not_crash = dataclasses.replace(
        output_state0,
        core_profiles=self.initial_state.core_profiles,
    )

    # Check that the sawtooth is indeed triggered if sawtooth_crash is
    # set to False.
    new_input_state_should_crash = dataclasses.replace(
        output_state0,
        core_profiles=self.initial_state.core_profiles,
        solver_numeric_outputs=solver_numeric_outputs.SolverNumericOutputs(
            inner_solver_iterations=np.array(0, np.int64),
            outer_solver_iterations=np.array(0, np.int64),
            solver_error_state=np.array(0, np.int64),
            sawtooth_crash=False,
        ),
    )

    with self.subTest('no_subsequent_sawtooth_crashes'):
      output_state_should_not_crash, _ = self.step_fn(
          input_state=new_input_state_should_not_crash,
          previous_post_processed_outputs=post_processed_outputs0,
      )
      sim_error = self.step_fn.check_for_errors(
          output_state_should_not_crash,
          post_processed_outputs0,
      )
      np.testing.assert_equal(sim_error, sim_error_lib.SimError.NO_ERROR)
      np.testing.assert_equal(
          output_state_should_not_crash.solver_numeric_outputs.sawtooth_crash,
          np.array(False),
      )
      np.testing.assert_equal(
          output_state_should_not_crash.dt, np.array(_FIXED_DT)
      )
      np.testing.assert_array_equal(
          output_state_should_not_crash.t,
          self.initial_state.t + np.array(_CRASH_STEP_DURATION + _FIXED_DT),
      )

    with self.subTest('crashes_if_sawtooth_crash_is_false'):
      output_state_should_crash, _ = self.step_fn(
          input_state=new_input_state_should_crash,
          previous_post_processed_outputs=post_processed_outputs0,
      )
      np.testing.assert_equal(sim_error, sim_error_lib.SimError.NO_ERROR)
      np.testing.assert_equal(
          output_state_should_crash.solver_numeric_outputs.sawtooth_crash,
          np.array(True),
      )
      np.testing.assert_equal(
          output_state_should_crash.dt, np.array(_CRASH_STEP_DURATION)
      )
      np.testing.assert_array_equal(
          output_state_should_crash.t,
          self.initial_state.t + np.array(2 * _CRASH_STEP_DURATION),
      )

  def test_no_sawtooth_crash_when_max_dt_less_than_crash_step_duration(self):
    short_dt = 0.5 * _CRASH_STEP_DURATION
    output_state, _ = self.step_fn(
        input_state=self.initial_state,
        previous_post_processed_outputs=self.initial_post_processed_outputs,
        max_dt=np.array(short_dt),
    )
    sim_error = self.step_fn.check_for_errors(
        output_state,
        self.initial_post_processed_outputs,
    )
    np.testing.assert_equal(sim_error, sim_error_lib.SimError.NO_ERROR)
    np.testing.assert_equal(
        output_state.solver_numeric_outputs.sawtooth_crash, np.array(False)
    )
    np.testing.assert_allclose(output_state.dt, short_dt)

  def test_sawtooth_crash_allowed_when_max_dt_equals_crash_step_duration(self):
    output_state, _ = self.step_fn(
        input_state=self.initial_state,
        previous_post_processed_outputs=self.initial_post_processed_outputs,
        max_dt=np.array(_CRASH_STEP_DURATION),
    )
    sim_error = self.step_fn.check_for_errors(
        output_state,
        self.initial_post_processed_outputs,
    )
    np.testing.assert_equal(sim_error, sim_error_lib.SimError.NO_ERROR)
    np.testing.assert_equal(
        output_state.solver_numeric_outputs.sawtooth_crash, np.array(True)
    )
    np.testing.assert_allclose(output_state.dt, _CRASH_STEP_DURATION)


class PrescribedSawtoothModelTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name='lookahead_splitting',
          # With dt=0.1, 0.1 < 0.105 <= 0.15 splits the approach into two
          # 0.0525 s half-steps instead of taking 0.1 s + a 0.005 s sliver.
          crash_times=[0.105],
          expected_times=[
              0.0,
              0.0525,
              0.105,
              0.105 + _CRASH_STEP_DURATION,
              0.205 + _CRASH_STEP_DURATION,
              0.3,
          ],
          expected_crashes=[False, False, False, True, False, False],
      ),
      dict(
          testcase_name='direct_capping',
          # With dt=0.1, 0.17 > 0.15 takes a full 0.1 s step first, then caps
          # directly to 0.07 s to land on 0.17.
          crash_times=[0.17],
          expected_times=[
              0.0,
              0.1,
              0.17,
              0.17 + _CRASH_STEP_DURATION,
              0.27 + _CRASH_STEP_DURATION,
              0.3,
          ],
          expected_crashes=[False, False, False, True, False, False],
      ),
  )
  def test_run_simulation_lands_on_prescribed_crash_time(
      self,
      crash_times: Sequence[float],
      expected_times: Sequence[float],
      expected_crashes: Sequence[bool],
  ):
    cfg_dict: dict[str, Any] = dict(
        regenerate_sawtooth_refs.get_sawtooth_test_config_dict()
    )
    cfg_dict['mhd']['sawtooth']['trigger_model'] = {
        'model_name': 'prescribed',
        'crash_times': crash_times,
    }
    cfg_dict['time_step_calculator'] = {
        'calculator_type': 'fixed',
        't_initial': 0.0,
        't_final': 0.3,
        'dt': 0.1,
        'allow_backtracking': False,
        'exact_t_final': True,
    }
    history = run_simulation.run_simulation(
        config.ToraxConfig.from_dict(cfg_dict), progress_bar=False
    )
    self.assertEqual(history.sim_error, sim_error_lib.SimError.NO_ERROR)
    np.testing.assert_allclose(history.times, expected_times, atol=1e-7)
    # solver_numeric_outputs[k] records the step ending at times[k], so
    # sawtooth_crash is True at the post-crash state.
    crashes = [bool(s.sawtooth_crash) for s in history.solver_numeric_outputs]
    self.assertSequenceEqual(crashes, expected_crashes)


if __name__ == '__main__':
  absltest.main()
