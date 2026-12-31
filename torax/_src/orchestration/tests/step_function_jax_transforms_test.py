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
from jax import numpy as jnp
import jax.test_util as jtu
from torax._src.config import config_loader
from torax._src.orchestration import run_simulation
from torax._src.torax_pydantic import interpolated_param_1d


class StepFunctionTest(parameterized.TestCase):

  @parameterized.parameters([
      ('basic_config', 'rev', 1e-4, 1e-5),
      ('basic_config', 'fwd', 1e-4, 1e-5),
      # iterhybrid_extended_physics uses Newton-Raphson (residual_tol=1e-5) with
      # float32 QLKNN (~1e-7 rounding), so finite differences need a larger
      # relative step and looser rtol to stay above solver noise.
      ('iterhybrid_extended_physics', 'rev', 1e-3, 1e-2),
      ('iterhybrid_extended_physics', 'fwd', 1e-3, 1e-2),
  ])
  def test_step_function_grad(
      self,
      config_name_no_py: config_loader.ExampleConfig,
      mode: str,
      rel_eps: float,
      rtol: float,
  ):
    example_config_paths = config_loader.example_config_paths()
    example_config_path = example_config_paths[config_name_no_py]
    torax_config = config_loader.build_torax_config_from_file(
        example_config_path
    )
    if config_name_no_py == 'iterhybrid_extended_physics':
      torax_config.update_fields({
          'geometry.n_rho': 10,
          'time_step_calculator.allow_backtracking': False,
      })
    (
        sim_state,
        post_processed_outputs,
        step_fn,
    ) = run_simulation.prepare_simulation(torax_config)
    params_provider = step_fn.runtime_params_provider
    assert params_provider.profile_conditions.I_p is not None
    input_value = params_provider.profile_conditions.I_p.value

    @jax.jit
    def f(override_value):
      ip_update = interpolated_param_1d.TimeVaryingScalarUpdate(
          value=override_value
      )
      runtime_params_overrides = params_provider.update_provider_from_mapping(
          {'profile_conditions.I_p': ip_update}
      )
      _, new_post_processed_outputs = step_fn(
          sim_state,
          post_processed_outputs,
          runtime_params_overrides=runtime_params_overrides,
      )
      return new_post_processed_outputs.Q_fusion

    # Scale eps to I_p (~1e7 A) and set atol=0.0 to check relative accuracy on
    # the O(1e-8) A^-1 derivative.
    jtu.check_grads(
        f,
        (input_value,),
        order=1,
        modes=(mode,),
        eps=rel_eps * float(jnp.max(jnp.abs(input_value))),
        rtol=rtol,
        atol=0.0,
    )


if __name__ == '__main__':
  absltest.main()
