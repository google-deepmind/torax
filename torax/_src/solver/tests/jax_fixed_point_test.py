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

import re
from absl.testing import absltest
from absl.testing import parameterized
import chex
import jax
import jax.numpy as jnp
import numpy as np
from scipy import optimize
from torax._src.solver import jax_fixed_point


def _func_np(x, c1, c2):
  return np.sqrt(c1 / (x + c2))


def _func_jnp(x, c1, c2):
  return jnp.sqrt(c1 / (x + c2))


class FixedPointTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    jax.config.update('jax_enable_x64', True)

  @parameterized.named_parameters(
      dict(
          testcase_name='maxiter',
          maxiter=2,
          atol=0.0,
          rtol=0.0,
      ),
      dict(
          testcase_name='atol',
          maxiter=500,
          atol=1e-8,
          rtol=0.0,
      ),
      dict(
          testcase_name='rtol',
          maxiter=500,
          atol=0.0,
          rtol=1e-5,
      ),
  )
  def test_fixed_point_convergence(self, maxiter, atol, rtol):
    c1 = np.array([10, 12.0])
    c2 = np.array([3, 5.0])
    x = np.array([1.2, 1.3])

    out_jnp, iterations = jax_fixed_point.fixed_point(
        _func_jnp,
        x,
        args=(c1, c2),
        maxiter=maxiter,
        atol=atol,
        rtol=rtol,
    )

    # Scipy's fixed_point raises a RuntimeError if the maximum number of
    # iterations is reached. As a fallback, we can extract the expected output
    # from the error message.
    try:
      out_expected = optimize.fixed_point(
          _func_np,
          x,
          args=(c1, c2),
          maxiter=maxiter,
          method='iteration',
      )
    except RuntimeError as e:
      out_expected = np.array(
          [float(f) for f in re.split(r'\[|]|\s+', e.args[0])[-3:-1]]
      )

    chex.assert_trees_all_close(out_expected, out_jnp)
    self.assertLessEqual(int(iterations), maxiter)
    self.assertGreater(int(iterations), 0)

  def test_fixed_point_backtracking(self):
    c1 = np.array([10, 12.0])
    c2 = np.array([3, 5.0])
    x = np.array([1.2, 1.3])

    out_with_backtracking, bt_iters = jax_fixed_point.fixed_point(
        _func_jnp,
        x,
        args=(c1, c2),
        maxiter=500,
        use_backtracking=True,
        step_size_reduction_factor=0.5,
        max_backtrack_steps=5,
        atol=1e-5,
    )

    out_without_backtracking, no_bt_iters = jax_fixed_point.fixed_point(
        _func_jnp,
        x,
        args=(c1, c2),
        maxiter=500,
        use_backtracking=False,
        atol=1e-5,
    )
    chex.assert_trees_all_close(
        out_with_backtracking, out_without_backtracking, atol=1e-5
    )
    self.assertLess(int(bt_iters), 500)
    self.assertLess(int(no_bt_iters), 500)

  @parameterized.named_parameters(
      dict(
          testcase_name='stiff_oscillating_minus_2',
          slope=-2.0,
      ),
      dict(
          testcase_name='stiff_oscillating_minus_2_5',
          slope=-2.5,
      ),
      dict(
          testcase_name='slow_contracting_0_7',
          slope=0.7,
      ),
  )
  def test_fixed_point_backtracking_tolerance_converges_early(self, slope):
    x0 = jnp.array([1.0, -2.0])
    out, iterations = jax_fixed_point.fixed_point(
        lambda x: slope * x,
        x0,
        maxiter=100,
        atol=1e-8,
        rtol=1e-8,
        termination_criterion='tolerance',
        use_backtracking=True,
    )
    chex.assert_trees_all_close(out, jnp.zeros_like(x0), atol=1e-7)
    self.assertLess(int(iterations), 100)

  def test_fixed_point_backtracking_max_iterations_runs_all_steps(self):
    x0 = jnp.array([1.0, -2.0])
    out, iterations = jax_fixed_point.fixed_point(
        lambda x: -2.5 * x,
        x0,
        maxiter=100,
        atol=1e-8,
        rtol=1e-8,
        termination_criterion='max_iterations',
        use_backtracking=True,
    )
    chex.assert_trees_all_close(out, jnp.zeros_like(x0), atol=1e-7)
    self.assertEqual(int(iterations), 100)

  @parameterized.parameters('tolerance', 'max_iterations')
  def test_fixed_point_backtracking_applies_on_first_step(
      self, termination_criterion
  ):
    # For f(x) = -2x at x0 = 1, undamped step gives -2 (|R| = 6 > |R(x0)| = 3),
    # while alpha = 0.5 gives -0.5 (|R| = 1.5 <= (1 - 0.5e-4) * 3).
    out, iterations = jax_fixed_point.fixed_point(
        lambda x: -2.0 * x,
        jnp.array([1.0]),
        maxiter=1,
        atol=1e-8,
        rtol=1e-8,
        termination_criterion=termination_criterion,
        use_backtracking=True,
    )
    chex.assert_trees_all_close(out, jnp.array([-0.5]))
    self.assertEqual(int(iterations), 1)


if __name__ == '__main__':
  absltest.main()
