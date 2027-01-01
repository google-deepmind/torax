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
from absl.testing import absltest
from absl.testing import parameterized
import jax
import pydantic
from torax._src import jax_utils
from torax._src.solver import config as solver_config
from torax._src.solver import linear_theta_method
from torax._src.solver import nonlinear_theta_method
from torax._src.test_utils import default_configs
from torax._src.torax_pydantic import config


class ConfigTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name='linear',
          solver_type='linear',
          expected_type=linear_theta_method.LinearThetaMethod,
      ),
      dict(
          testcase_name='newton_raphson',
          solver_type='newton_raphson',
          expected_type=nonlinear_theta_method.NewtonRaphsonThetaMethod,
      ),
      dict(
          testcase_name='optimizer',
          solver_type='optimizer',
          expected_type=nonlinear_theta_method.OptimizerThetaMethod,
      ),
  )
  def test_build_solver_from_config(self, solver_type, expected_type):
    """Builds a solver from the config."""
    config_dict = default_configs.get_default_config_dict()
    config_dict['solver'] = {
        'solver_type': solver_type,
        'theta_implicit': 0.5,
    }
    torax_config = config.ToraxConfig.from_dict(config_dict)

    solver = torax_config.solver.build_solver(
        models=torax_config.build_models(),
    )
    self.assertIsInstance(solver, expected_type)
    self.assertEqual(torax_config.solver.theta_implicit, 0.5)

  @parameterized.parameters('linear', 'newton_raphson', 'optimizer')
  def test_solver_under_jit(self, solver_type):
    config_dict = default_configs.get_default_config_dict()
    config_dict['solver'] = {
        'solver_type': solver_type,
        'D_pereverzev': 0.5,
    }
    torax_config = config.ToraxConfig.from_dict(config_dict)

    solver = torax_config.solver

    @jax.jit
    def f(solver: solver_config.SolverConfig):
      return solver.build_runtime_params

    with self.subTest('first_jit_compiles_and_returns_expected_value'):
      output = f(solver)
      self.assertIsInstance(output, solver_config.runtime_params.RuntimeParams)
      self.assertEqual(output.D_pereverzev, 0.5)
      self.assertEqual(jax_utils.get_number_of_compiles(f), 1)

    with self.subTest('second_jit_updates_value_without_recompile'):
      solver._update_fields({'D_pereverzev': 0.6})
      output = f(solver)
      self.assertEqual(output.D_pereverzev, 0.6)
      self.assertEqual(jax_utils.get_number_of_compiles(f), 1)

  def test_solver_discriminator(self):
    config_dict = default_configs.get_default_config_dict()
    config_dict['solver'] = {
        'solver_type': 'unknown_solver',
    }
    with self.assertRaises(pydantic.ValidationError) as cm:
      config.ToraxConfig.from_dict(config_dict)
    self.assertIn(
        "Input tag 'unknown_solver' found using 'solver_type'",
        str(cm.exception),
    )

  def test_solver_build_runtime_params_supports_jvp_and_grad(self):
    config_dict = default_configs.get_default_config_dict()
    config_dict['solver'] = {
        'solver_type': 'newton_raphson',
        'D_pereverzev': 0.5,
    }
    solver_cfg = config.ToraxConfig.from_dict(config_dict).solver
    # Warm before AD to ensure no stale cached value or tracer leak.
    _ = solver_cfg.build_runtime_params

    def extract_d_pereverzev(d_val):
      updated = solver_cfg.model_copy(update={'D_pereverzev': d_val})
      return updated.build_runtime_params.D_pereverzev

    with self.subTest('jvp'):
      _, tangent = jax.jvp(extract_d_pereverzev, (0.5,), (1.0,))
      self.assertAlmostEqual(float(tangent), 1.0)
    with self.subTest('grad'):
      grad_val = jax.grad(extract_d_pereverzev)(0.5)
      self.assertAlmostEqual(float(grad_val), 1.0)

  @parameterized.named_parameters(
      dict(
          testcase_name='negative_residual_rtol',
          field='residual_rtol',
          value=-0.1,
      ),
      dict(
          testcase_name='zero_residual_rtol',
          field='residual_rtol',
          value=0.0,
      ),
      dict(
          testcase_name='residual_rtol_above_one',
          field='residual_rtol',
          value=1.1,
      ),
      dict(
          testcase_name='infinite_residual_rtol',
          field='residual_rtol',
          value=float('inf'),
      ),
      dict(
          testcase_name='nan_residual_rtol',
          field='residual_rtol',
          value=float('nan'),
      ),
      dict(
          testcase_name='negative_step_tol',
          field='step_tol',
          value=-1e-6,
      ),
      dict(
          testcase_name='infinite_step_tol',
          field='step_tol',
          value=float('inf'),
      ),
      dict(
          testcase_name='nan_step_tol',
          field='step_tol',
          value=float('nan'),
      ),
  )
  def test_newton_raphson_rejects_invalid_tolerances(
      self, field: str, value: float
  ):
    with self.assertRaisesRegex(pydantic.ValidationError, field):
      solver_config.NewtonRaphsonThetaMethodConfig.model_validate(
          {field: value}
      )


if __name__ == '__main__':
  absltest.main()
