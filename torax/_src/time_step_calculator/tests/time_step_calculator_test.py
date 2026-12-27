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
from absl.testing import absltest
from absl.testing import parameterized
import jax.numpy as jnp
from torax._src.orchestration import run_simulation
from torax._src.test_utils import default_configs
from torax._src.time_step_calculator import chi_time_step_calculator
from torax._src.time_step_calculator import fixed_time_step_calculator
from torax._src.time_step_calculator import from_previous_time_step_calculator
from torax._src.time_step_calculator import runtime_params as time_step_calculator_params
from torax._src.time_step_calculator import time_step_constraint
from torax._src.torax_pydantic import config


class TimeStepCalculatorTest(parameterized.TestCase):

  @parameterized.parameters(
      (0.0, True, 2.0), (4.0, True, 1.0), (4.0, False, 2.0)
  )
  def test_compute_dt_constant(self, t, exact_t_final, expected_dt):
    time_step_calculator_instance = (
        fixed_time_step_calculator.FixedTimeStepCalculator()
    )
    config_dict = default_configs.get_default_config_dict()
    config_dict['time_step_calculator'] = {
        'calculator_type': 'fixed',
        't_initial': t,
        't_final': 5.0,
        'dt': 2.0,
        'exact_t_final': exact_t_final,
    }
    torax_config = config.ToraxConfig.from_dict(config_dict)
    sim_state, _, step_fn = run_simulation.prepare_simulation(torax_config)

    runtime_params_t = step_fn.runtime_params_provider(t=t)
    dt, _ = time_step_calculator_instance.compute_dt(
        runtime_params=runtime_params_t.time_step_calculator,
        sim_state=sim_state,
    )
    self.assertEqual(dt, expected_dt)

  @parameterized.parameters(
      (0.0, True, 2.0),
      (2.0, True, 1.0),
      (3.0, True, 1.0),
      (4.0, True, 1.0),
      (4.0, False, 2.0),
  )
  def test_compute_dt_time_dependent(self, t, exact_t_final, expected_dt):
    time_step_calculator_instance = (
        fixed_time_step_calculator.FixedTimeStepCalculator()
    )
    config_dict = default_configs.get_default_config_dict()
    config_dict['time_step_calculator'] = {
        'calculator_type': 'fixed',
        't_initial': t,
        't_final': 5.0,
        'dt': {
            0.0: 2.0,
            2.0: 1.0,
            4.0: 2.0,
        },
        'exact_t_final': exact_t_final,
    }
    torax_config = config.ToraxConfig.from_dict(config_dict)
    sim_state, _, step_fn = run_simulation.prepare_simulation(torax_config)

    runtime_params_t = step_fn.runtime_params_provider(t=t)
    dt, _ = time_step_calculator_instance.compute_dt(
        runtime_params=runtime_params_t.time_step_calculator,
        sim_state=sim_state,
    )
    self.assertEqual(dt, expected_dt)

  @parameterized.parameters(
      (2.0, 1.0, 0.375),
      (2.0, 0.1, 0.1),
  )
  def test_chi_time_step_calculator(
      self, chi_timestep_prefactor, max_dt, expected_dt
  ):
    calculator = chi_time_step_calculator.ChiTimeStepCalculator()
    config_dict = default_configs.get_default_config_dict()
    config_dict['time_step_calculator'] = {
        'calculator_type': 'chi',
        'chi_timestep_prefactor': chi_timestep_prefactor,
        'max_dt': max_dt,
    }
    torax_config = config.ToraxConfig.from_dict(config_dict)
    sim_state, _, step_fn = run_simulation.prepare_simulation(torax_config)
    runtime_params_t = step_fn.runtime_params_provider(t=0.0)
    dt, _ = calculator.compute_dt(
        runtime_params=runtime_params_t.time_step_calculator,
        sim_state=sim_state,
    )
    self.assertAlmostEqual(float(dt), expected_dt)

  @parameterized.parameters(
      (None, 0.25),
      (0.2, 0.6),
      (0.5, 1.0),
  )
  def test_from_previous_time_step_calculator(self, prev_dt, expected_dt):
    calculator = (
        from_previous_time_step_calculator.FromPreviousTimeStepCalculator()
    )
    config_dict = default_configs.get_default_config_dict()
    config_dict['time_step_calculator'] = {
        'calculator_type': 'from_previous_dt',
        't_initial': 0.0,
        't_final': 5.0,
        'initial_dt': 0.25,
        'max_dt': 1.0,
        'dt_backtracking_factor': 3.0,
    }
    torax_config = config.ToraxConfig.from_dict(config_dict)
    sim_state, _, step_fn = run_simulation.prepare_simulation(torax_config)
    if prev_dt is not None:
      sim_state = dataclasses.replace(sim_state, dt=jnp.asarray(prev_dt))
      sim_state = dataclasses.replace(
          sim_state,
          time_step_calculator_state=calculator.get_updated_state(sim_state),
      )
    runtime_params_t = step_fn.runtime_params_provider(t=0.0)
    dt, _ = calculator.compute_dt(
        runtime_params=runtime_params_t.time_step_calculator,
        sim_state=sim_state,
    )
    self.assertAlmostEqual(float(dt), expected_dt)

  def test_from_previous_time_step_calculator_sawtooth_crash(self):
    calculator = (
        from_previous_time_step_calculator.FromPreviousTimeStepCalculator()
    )
    config_dict = default_configs.get_default_config_dict()
    config_dict['time_step_calculator'] = {
        'calculator_type': 'from_previous_dt',
        'initial_dt': 0.25,
        'max_dt': 1.0,
        'dt_backtracking_factor': 3.0,
    }
    torax_config = config.ToraxConfig.from_dict(config_dict)
    sim_state, _, step_fn = run_simulation.prepare_simulation(torax_config)
    runtime_params_t = step_fn.runtime_params_provider(t=0.0)

    # A sawtooth crash on the first step preserves `initial_dt` for the first
    # non-sawtooth step without multiplying by `dt_backtracking_factor`.
    sim_state = dataclasses.replace(
        sim_state,
        dt=jnp.asarray(1e-3),
        solver_numeric_outputs=dataclasses.replace(
            sim_state.solver_numeric_outputs, sawtooth_crash=True
        ),
    )
    sim_state = dataclasses.replace(
        sim_state,
        time_step_calculator_state=calculator.get_updated_state(sim_state),
    )
    dt_after_initial_crash, _ = calculator.compute_dt(
        runtime_params=runtime_params_t.time_step_calculator,
        sim_state=sim_state,
    )
    self.assertAlmostEqual(float(dt_after_initial_crash), 0.25)

    # After a non-sawtooth step completes, subsequent steps scale by
    # `dt_backtracking_factor`, and later sawtooth crashes preserve that dt.
    sim_state = dataclasses.replace(
        sim_state,
        dt=jnp.asarray(0.25),
        solver_numeric_outputs=dataclasses.replace(
            sim_state.solver_numeric_outputs, sawtooth_crash=False
        ),
    )
    sim_state = dataclasses.replace(
        sim_state,
        time_step_calculator_state=calculator.get_updated_state(sim_state),
    )
    dt_after_normal_step, _ = calculator.compute_dt(
        runtime_params=runtime_params_t.time_step_calculator,
        sim_state=sim_state,
    )
    self.assertAlmostEqual(float(dt_after_normal_step), 0.75)

    sim_state = dataclasses.replace(
        sim_state,
        dt=jnp.asarray(1e-3),
        solver_numeric_outputs=dataclasses.replace(
            sim_state.solver_numeric_outputs, sawtooth_crash=True
        ),
    )
    sim_state = dataclasses.replace(
        sim_state,
        time_step_calculator_state=calculator.get_updated_state(sim_state),
    )
    dt_after_later_crash, _ = calculator.compute_dt(
        runtime_params=runtime_params_t.time_step_calculator,
        sim_state=sim_state,
    )
    self.assertAlmostEqual(float(dt_after_later_crash), 0.75)

  @parameterized.parameters(
      fixed_time_step_calculator.FixedTimeStepCalculator,
      chi_time_step_calculator.ChiTimeStepCalculator,
      from_previous_time_step_calculator.FromPreviousTimeStepCalculator,
  )
  def test_equality_and_hashing_same_type(self, calculator_cls):
    calc_a = calculator_cls()
    calc_b = calculator_cls()
    self.assertEqual(calc_a, calc_b)
    self.assertEqual(hash(calc_a), hash(calc_b))

  def test_inequality_across_types(self):
    self.assertNotEqual(
        fixed_time_step_calculator.FixedTimeStepCalculator(),
        chi_time_step_calculator.ChiTimeStepCalculator(),
    )

  def test_parameterized_subclass_hashes_by_field_value(self):
    @dataclasses.dataclass(frozen=True, eq=False)
    class ParameterizedCalculator(
        fixed_time_step_calculator.FixedTimeStepCalculator
    ):
      scale: float = 1.0

    self.assertEqual(
        ParameterizedCalculator(scale=1.0),
        ParameterizedCalculator(scale=1.0),
    )
    self.assertEqual(
        hash(ParameterizedCalculator(scale=1.0)),
        hash(ParameterizedCalculator(scale=1.0)),
    )
    self.assertNotEqual(
        ParameterizedCalculator(scale=1.0),
        ParameterizedCalculator(scale=2.0),
    )

  def test_backtrack_dt(self):
    calculator = fixed_time_step_calculator.FixedTimeStepCalculator()
    config_dict = default_configs.get_default_config_dict()
    config_dict['time_step_calculator'] = {
        'calculator_type': 'fixed',
        'dt_backtracking_factor': 2.0,
    }
    torax_config = config.ToraxConfig.from_dict(config_dict)
    _, _, step_fn = run_simulation.prepare_simulation(torax_config)
    runtime_params_t = step_fn.runtime_params_provider(t=0.0)
    dt = calculator.backtrack_dt(
        initial_dt=0.4,
        attempt=2,
        runtime_params=runtime_params_t,
    )
    self.assertAlmostEqual(float(dt), 0.1)


class TimeStepConstraintTest(parameterized.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.calculator = fixed_time_step_calculator.FixedTimeStepCalculator()
    config_dict = default_configs.get_default_config_dict()
    config_dict['time_step_calculator'] = {
        'calculator_type': 'fixed',
        't_initial': 0.0,
        't_final': 1.0,
        'dt': 0.1,
        'exact_t_final': False,
    }
    torax_config = config.ToraxConfig.from_dict(config_dict)
    cls.sim_state, _, step_fn = run_simulation.prepare_simulation(torax_config)
    cls.runtime_params = step_fn.runtime_params_provider(
        t=0.0
    ).time_step_calculator

  @parameterized.named_parameters(
      dict(
          testcase_name='direct_cap_within_base_dt',
          dt_constraint=time_step_constraint.TimeStepConstraint(
              next_event_dt=0.07
          ),
          expected_dt=0.07,
      ),
      dict(
          testcase_name='lookahead_split_between_1x_and_1p5x',
          dt_constraint=time_step_constraint.TimeStepConstraint(
              next_event_dt=0.12
          ),
          expected_dt=0.06,
      ),
      dict(
          testcase_name='split_at_1p5x_boundary',
          dt_constraint=time_step_constraint.TimeStepConstraint(
              next_event_dt=0.15
          ),
          expected_dt=0.075,
      ),
      dict(
          testcase_name='no_split_beyond_1p5x',
          dt_constraint=time_step_constraint.TimeStepConstraint(
              next_event_dt=0.16
          ),
          expected_dt=0.1,
      ),
      dict(
          testcase_name='ignores_event_at_or_past_t_final',
          dt_constraint=time_step_constraint.TimeStepConstraint(
              next_event_dt=0.12
          ),
          t=0.9,
          expected_dt=0.1,
      ),
      dict(
          testcase_name='transient_dt_cap_caps_base_dt',
          dt_constraint=time_step_constraint.TimeStepConstraint(
              transient_dt_cap=0.02
          ),
          expected_dt=0.02,
      ),
      dict(
          testcase_name='transient_dt_cap_applied_before_lookahead_split',
          # Base dt=0.1 capped to transient_dt_cap=0.01; event at 0.012 lies in
          # (0.01, 0.015] so it splits to 0.006 rather than taking 0.012.
          dt_constraint=time_step_constraint.TimeStepConstraint(
              next_event_dt=0.012,
              transient_dt_cap=0.01,
          ),
          expected_dt=0.006,
      ),
  )
  def test_compute_dt_with_constraint(
      self,
      dt_constraint: time_step_constraint.TimeStepConstraint,
      expected_dt: float,
      t: float = 0.0,
  ):
    sim_state = dataclasses.replace(
        self.sim_state,
        t=jnp.asarray(t, dtype=jnp.asarray(self.sim_state.t).dtype),
    )
    dt, _ = self.calculator.compute_dt(
        runtime_params=self.runtime_params,
        sim_state=sim_state,
        dt_constraint=dt_constraint,
    )
    self.assertAlmostEqual(float(dt), expected_dt, places=6)

  @parameterized.named_parameters(
      dict(
          testcase_name='no_constraint',
          base_dt=0.1,
          min_dt=0.08,
          dt_constraint=None,
          expected_dt=0.1,
          expected_clipped=False,
      ),
      dict(
          testcase_name='constraint_shortens_above_min_dt',
          base_dt=0.1,
          min_dt=0.05,
          dt_constraint=time_step_constraint.TimeStepConstraint(
              next_event_dt=0.07
          ),
          expected_dt=0.07,
          expected_clipped=False,
      ),
      dict(
          testcase_name='constraint_shortens_below_min_dt',
          base_dt=0.1,
          min_dt=0.08,
          dt_constraint=time_step_constraint.TimeStepConstraint(
              next_event_dt=0.02
          ),
          expected_dt=0.02,
          expected_clipped=True,
      ),
      dict(
          testcase_name='exact_t_final_shortens_below_min_dt',
          base_dt=0.1,
          min_dt=0.08,
          t=0.99,
          exact_t_final=True,
          dt_constraint=None,
          expected_dt=0.01,
          expected_clipped=True,
      ),
      dict(
          testcase_name='event_inside_short_exact_t_final_step',
          base_dt=0.1,
          min_dt=0.08,
          t=0.99,
          exact_t_final=True,
          dt_constraint=time_step_constraint.TimeStepConstraint(
              next_event_dt=0.005
          ),
          expected_dt=0.005,
          expected_clipped=True,
      ),
      dict(
          testcase_name='base_dt_already_below_min_dt',
          base_dt=0.05,
          min_dt=0.08,
          dt_constraint=time_step_constraint.TimeStepConstraint(
              next_event_dt=0.02
          ),
          expected_dt=0.02,
          expected_clipped=False,
      ),
  )
  def test_compute_dt_clipped_below_min_dt(
      self,
      base_dt: float,
      min_dt: float,
      dt_constraint: time_step_constraint.TimeStepConstraint | None,
      expected_dt: float,
      expected_clipped: bool,
      t: float = 0.0,
      exact_t_final: bool = False,
  ):
    runtime_params = self.runtime_params
    self.assertIsInstance(
        runtime_params, time_step_calculator_params.FixedRuntimeParams
    )
    runtime_params = dataclasses.replace(
        runtime_params, dt=base_dt, min_dt=min_dt, exact_t_final=exact_t_final
    )
    sim_state = dataclasses.replace(
        self.sim_state,
        t=jnp.asarray(t, dtype=jnp.asarray(self.sim_state.t).dtype),
    )
    dt, clipped_below_min_dt = self.calculator.compute_dt(
        runtime_params=runtime_params,
        sim_state=sim_state,
        dt_constraint=dt_constraint,
    )
    self.assertAlmostEqual(float(dt), expected_dt, places=6)
    self.assertEqual(bool(clipped_below_min_dt), expected_clipped)


if __name__ == '__main__':
  absltest.main()
