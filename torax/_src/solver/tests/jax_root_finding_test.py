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

from absl.testing import absltest
from absl.testing import parameterized
import chex
import jax
import jax.numpy as jnp
import numpy as np
from scipy import optimize
from torax._src.solver import jax_root_finding


# Adapted from the example in:
# https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.root.html
def function_to_find_root(x, a, b):
  array_construct = jnp.array if isinstance(x, jax.Array) else np.array
  return array_construct(
      [
          x[0] + 0.5 * (x[0] - b * x[1]) ** 3.0 - 1.0,
          a * (x[1] - b * x[0]) ** 3.0 + x[1],
      ],
      dtype=x.dtype,
  )


def _noisy_linear(x: jax.Array, *, scale: float, offset: float) -> jax.Array:
  # Linear residual with a +/-offset jump at x = 0, so |r(x)| >= offset
  # everywhere and J = scale is constant. The undamped Newton step
  # delta_x = -r / scale overshoots zero to -/+offset / scale and flips the
  # jump to |r| = 2 * offset.
  return scale * x + jnp.where(x >= 0, offset, -offset)


class NewtonRaphsonSolveBlockTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    jax.config.update('jax_enable_x64', True)

  @parameterized.named_parameters(
      # All search directions are positive.
      ('positive_search', 0.5, 0.1, (0.0, 0.0)),
      # Assume find the root even with a negative search direction.
      ('negative_search', 1.0, 1.0, (2.0, 1.0)),
  )
  def test_root_newton_raphson_basic(
      self, a: float, b: float, x0: tuple[float, float]
  ):
    dtype = np.float64
    tol = 1e-9
    f_closed = functools.partial(function_to_find_root, a=a, b=b)

    x_init = np.array(x0, dtype=dtype)
    sol_np = optimize.root(f_closed, x0, tol=tol)

    @jax.jit(static_argnames=['atol', 'maxiter'])
    def root_jax(x, atol, maxiter):
      return jax_root_finding.root_newton_raphson(
          f_closed, x, atol=atol, maxiter=maxiter
      )

    sol_jax, metadata = root_jax(x_init, atol=tol, maxiter=100)

    with self.subTest('solver_correctness_against_scipy'):
      chex.assert_trees_all_close(sol_np.x, sol_jax, atol=tol)
      self.assertFalse(bool(metadata.error))

    with self.subTest('auxiliary_data'):
      self.assertGreater(int(metadata.iterations), 0)
      self.assertEqual(int(metadata.error), 0)

    with self.subTest('maxiter'):
      _, metadata = root_jax(x_init, atol=tol, maxiter=1)
      self.assertEqual(int(metadata.iterations), 1)
      self.assertEqual(int(metadata.error), 1)
      self.assertTrue(jnp.isdtype(metadata.iterations.dtype, 'integral'))

    def loss(x, a, b):
      root = jax_root_finding.root_newton_raphson(
          functools.partial(function_to_find_root, a=a, b=b), x, atol=tol
      )[0]
      return jnp.sum(root**2)

    eps = 1e-4
    a_grad_diff = (loss(x_init, a + eps, b) - loss(sol_np.x, a - eps, b)) / (
        2 * eps
    )
    b_grad_diff = (loss(x_init, a, b + eps) - loss(sol_np.x, a, b - eps)) / (
        2 * eps
    )
    x_grad, a_grad, b_grad = jax.grad(loss, argnums=(0, 1, 2))(x_init, a, b)

    with self.subTest('gradient_correctness'):
      chex.assert_trees_all_equal(x_grad, jnp.array([0.0, 0.0], dtype=dtype))
      chex.assert_trees_all_close(a_grad, a_grad_diff, atol=1e-4)
      chex.assert_trees_all_close(b_grad, b_grad_diff, atol=1e-4)

  def test_root_newton_raphson_separate_norms(self):
    f_closed = functools.partial(function_to_find_root, a=0.5, b=0.1)
    x_init = np.array((0.0, 0.0), dtype=np.float64)
    sol_np = optimize.root(f_closed, x_init, tol=1e-9)

    # Use RMS norm for linesearch and Linf norm for convergence.
    linesearch_norm = lambda x: jnp.sqrt(jnp.sum(x**2))
    convergence_norm = lambda x: jnp.max(jnp.abs(x))

    sol_jax, metadata = jax_root_finding.root_newton_raphson(
        f_closed,
        x_init,
        atol=1e-9,
        maxiter=100,
        linesearch_norm=linesearch_norm,
        convergence_norm=convergence_norm,
    )
    chex.assert_trees_all_close(sol_np.x, sol_jax, atol=1e-9)
    self.assertEqual(int(metadata.error), 0)

  def test_make_scaled_norm_math(self):
    res = jnp.array([2.0, -6.0])
    scales = jnp.array([1.0, 2.0])

    rms_norm_fn = lambda x: jax_root_finding.rms_norm(x, scales)
    linf_norm_fn = lambda x: jax_root_finding.max_abs_norm(x, scales)

    # scaled = [2.0, -3.0]
    # RMS: sqrt(mean([4.0, 9.0])) = sqrt(6.5)
    np.testing.assert_allclose(rms_norm_fn(res), np.sqrt(6.5))
    # Linf: max(|2.0|, |-3.0|) = 3.0
    np.testing.assert_allclose(linf_norm_fn(res), 3.0)

  def test_root_newton_raphson_scaled_norms(self):
    f_closed = functools.partial(function_to_find_root, a=0.5, b=0.1)
    x_init = np.array((0.0, 0.0), dtype=np.float64)
    sol_np = optimize.root(f_closed, x_init, tol=1e-9)

    scales = jnp.array([2.0, 5.0], dtype=np.float64)
    rms_norm_fn = lambda x: jax_root_finding.rms_norm(x, scales)
    linf_norm_fn = lambda x: jax_root_finding.max_abs_norm(x, scales)

    sol_jax, metadata = jax_root_finding.root_newton_raphson(
        f_closed,
        x_init,
        atol=1e-9,
        maxiter=100,
        linesearch_norm=rms_norm_fn,
        convergence_norm=linf_norm_fn,
    )
    chex.assert_trees_all_close(sol_np.x, sol_jax, atol=1e-9)
    self.assertEqual(int(metadata.error), 0)

  @parameterized.named_parameters(
      dict(
          testcase_name='stalled_without_sufficient_reduction_returns_error_1',
          x0=0.02,
          offset=2e-4,
          expected_error=1,
      ),
      dict(
          testcase_name='stalled_with_sufficient_reduction_returns_error_2',
          x0=0.1,
          offset=2e-4,
          expected_error=2,
      ),
      dict(
          testcase_name='already_within_fine_tol_returns_error_0',
          x0=1e-3,
          offset=0.0,
          expected_error=0,
      ),
  )
  def test_coarse_atol_requires_relative_reduction(
      self, x0: float, offset: float, expected_error: int
  ):
    _, metadata = jax_root_finding.root_newton_raphson(
        lambda x: x**2 + offset,
        jnp.array([x0], dtype=jnp.float64),
        atol=1e-5,
        coarse_atol=1e-2,
        rtol=0.1,
    )
    self.assertEqual(int(metadata.error), expected_error)

  def test_fine_reduction_requires_rtol(self):
    # Each Newton step on x**2 quarters the residual (r_0 = 1e-6 <= atol,
    # r_1 = 0.25 * r_0 > 0.1 * r_0, r_2 = 0.0625 * r_0 <= 0.1 * r_0).
    x_root, metadata = jax_root_finding.root_newton_raphson(
        lambda x: x**2,
        jnp.array([1e-3], dtype=jnp.float64),
        atol=1e-4,
        rtol=0.1,
    )
    self.assertEqual(int(metadata.error), 0)
    self.assertEqual(int(metadata.iterations), 2)
    np.testing.assert_allclose(x_root, [2.5e-4], rtol=1e-12)

  def test_steady_state_floor_does_not_override_tighter_atol(self):
    # target = 1e-13 is below the float64 steady-state floor (~2.2e-13) but
    # above atol = 1e-14, so the solver must still iterate to target.
    x_root, metadata = jax_root_finding.root_newton_raphson(
        lambda x: x - 1e-13,
        jnp.array([0.0], dtype=jnp.float64),
        atol=1e-14,
        rtol=0.1,
    )
    self.assertEqual(int(metadata.error), 0)
    self.assertGreaterEqual(int(metadata.iterations), 1)
    np.testing.assert_allclose(x_root, [1e-13], atol=1e-15)

  @parameterized.named_parameters(
      dict(
          testcase_name='float64_below_floor',
          x0=1e-13,
          dtype=jnp.float64,
      ),
      dict(
          testcase_name='float32_below_eps_floor',
          x0=5e-7,
          dtype=jnp.float32,
      ),
  )
  def test_steady_state_exits_in_zero_iterations(self, x0: float, dtype):
    _, metadata = jax_root_finding.root_newton_raphson(
        lambda x: x,
        jnp.array([x0], dtype=dtype),
        atol=1e-5,
        rtol=0.1,
    )
    self.assertEqual(int(metadata.error), 0)
    self.assertEqual(int(metadata.iterations), 0)

  def test_default_rtol_allows_zero_iteration_exit(self):
    # root_newton_raphson defaults to rtol=1.0, so an initial residual below
    # atol exits without iterating.
    _, metadata = jax_root_finding.root_newton_raphson(
        lambda x: x,
        jnp.array([1e-6], dtype=jnp.float64),
        atol=1e-5,
    )
    self.assertEqual(int(metadata.error), 0)
    self.assertEqual(int(metadata.iterations), 0)

  def test_nan_initial_residual_exits_in_zero_iterations(self):
    x_root, metadata = jax_root_finding.root_newton_raphson(
        lambda x: jnp.full_like(x, jnp.nan),
        jnp.array([1.0], dtype=jnp.float64),
    )
    self.assertEqual(int(metadata.error), 1)
    self.assertEqual(int(metadata.iterations), 0)
    np.testing.assert_array_equal(x_root, [1.0])

  def test_mixed_float64_x0_and_float32_residual(self):
    x_root, metadata = jax_root_finding.root_newton_raphson(
        lambda x: (x - 1.0).astype(jnp.float32),
        jnp.array([0.0], dtype=jnp.float64),
    )
    self.assertEqual(int(metadata.error), 0)
    np.testing.assert_allclose(x_root, [1.0], atol=1e-6)

  # On _noisy_linear, J = scale, so the undamped Newton step is
  # delta_x = -r / scale.
  @parameterized.named_parameters(
      dict(
          testcase_name='within_coarse_tol',
          # Iter 0: r = 1.00005 (rel_atol = 0.1).
          # Iter 1: delta_x = -1.00005e-3 (>= step_tol) lands at x = -5e-8 with
          # r = -1e-4, so coarse_converged (< 1e-3 and < 0.1) holds.
          # Iter 2: delta_x = +1e-7 (< step_tol) triggers step_tol exit with
          # error = 0 instead of bouncing to maxiter (error = 2).
          scale=1e3,
          offset=5e-5,
          x0=1e-3,
          max_expected_iters=3,
      ),
      dict(
          testcase_name='within_atol_without_relative_reduction',
          # Iter 0: r = 3e-6 <= atol (1e-5), but rtol = 0.1 blocks iter-0 exit
          # (needs <= 3e-7, above float64 steady-state floor ~2.2e-13).
          # Iter 1: delta_x = -3e-9 (< step_tol) leaves |r| <= 6e-6 <= atol.
          # No 10x drop occurs, but the (norm <= atol) gate lets step_tol exit
          # in 1 iteration with error = 0.
          scale=1e3,
          offset=3e-6,
          x0=0.0,
          max_expected_iters=1,
      ),
  )
  def test_step_tol_stops_early(
      self,
      scale: float,
      offset: float,
      x0: float,
      max_expected_iters: int,
  ):
    _, metadata = jax_root_finding.root_newton_raphson(
        functools.partial(_noisy_linear, scale=scale, offset=offset),
        jnp.array([x0], dtype=jnp.float64),
        maxiter=10,
        atol=1e-5,
        coarse_atol=1e-3,
        rtol=0.1,
        step_tol=1e-6,
    )
    self.assertEqual(int(metadata.error), 0)
    self.assertBetween(int(metadata.iterations), 1, max_expected_iters)

  @parameterized.named_parameters(
      dict(
          testcase_name='above_coarse_atol',
          # Iter 0: r = 10.002 (rel_atol ~ 1.0).
          # Iter 1: full step lands at x = -2e-7 with r = -4e-3 (> coarse_atol).
          # Iter 2+: delta_x = +/-4e-7 (< step_tol) and norm < rel_atol, but
          # |r| >= 2e-3 exceeds coarse_atol (1e-3), so step_tol stays blocked
          # and Newton returns error = 1.
          scale=1e4,
          offset=2e-3,
          x0=1e-3,
          expected_error=1,
      ),
      dict(
          testcase_name='insufficient_relative_reduction',
          # Iter 0: r = 5e-5 sits in (atol, coarse_atol), so rel_atol = 5e-6.
          # Iter 1+: delta_x = -5e-8 (< step_tol) and |r| < coarse_atol, but
          # |r| >= 5e-5 never drops below rel_atol, so coarse_converged is false
          # and step_tol stays blocked (error = 1).
          scale=1e3,
          offset=5e-5,
          x0=0.0,
          expected_error=1,
      ),
      dict(
          testcase_name='damped_step_below_tol_but_undamped_above',
          # Iter 0: r = 1.00005 (rel_atol ~ 0.1).
          # Iter 1: full step lands at x = -5e-5, r = -1e-4 (coarse_converged).
          # Iter 2: delta_x = +1e-4 backtracks to tau = 0.5, x = 0, r = +5e-5.
          # Iter 3: undamped delta_x = -5e-5 (>= step_tol), while every tau > 0
          # crosses to x < 0 with |r| > 5e-5. Backtracking shrinks tau to
          # 1/512 < tau_min (damped step ~9.8e-8 < step_tol), so checking the
          # undamped step prevents a false error = 0 and exits with error = 2.
          scale=1.0,
          offset=5e-5,
          x0=1.0,
          expected_error=2,
      ),
  )
  def test_step_tol_respects_guards(
      self,
      scale: float,
      offset: float,
      x0: float,
      expected_error: int,
  ):
    _, metadata = jax_root_finding.root_newton_raphson(
        functools.partial(_noisy_linear, scale=scale, offset=offset),
        jnp.array([x0], dtype=jnp.float64),
        maxiter=10,
        atol=1e-5,
        coarse_atol=1e-3,
        rtol=0.1,
        step_tol=1e-6,
    )
    self.assertEqual(int(metadata.error), expected_error)

  @parameterized.parameters(False, True)
  def test_min_delta_rejects_non_decreasing_step(self, vmap_linesearch: bool):
    # Iter 0: x = 0.0, r = +3e-3 (> coarse_atol).
    # Iter 1: delta_x = -3e-7, and every tau > 0 crosses to x < 0 with an
    # uphill residual (|r| = (1 + tau) * 3e-3 > 3e-3). With min_tau =
    # MIN_DELTA / 3e-7 = 1/3, backtracking tries tau = 1.0 and 0.5, then stops
    # before tau = 0.25 with accepted = False, keeping x = 0.0 (r = 3e-3),
    # setting last_tau = 0.0, and exiting in 1 iteration with error = 1.
    x_root, metadata = jax_root_finding.root_newton_raphson(
        functools.partial(_noisy_linear, scale=1e4, offset=3e-3),
        jnp.array([0.0], dtype=jnp.float64),
        maxiter=10,
        atol=1e-5,
        coarse_atol=1e-3,
        rtol=0.1,
        vmap_linesearch=vmap_linesearch,
        max_linesearch_steps=10,
    )
    self.assertEqual(int(metadata.error), 1)
    self.assertEqual(int(metadata.iterations), 1)
    self.assertEqual(float(metadata.last_tau), 0.0)
    np.testing.assert_array_equal(x_root, [0.0])
    np.testing.assert_allclose(metadata.residual, [3e-3])

  def test_min_delta_exits_early_on_coarse_plateau(self):
    # Iter 0: r = 1.00004 (rel_atol ~ 0.1).
    # Iter 1: full step lands at x = -4e-8, r = -8e-5 (coarse_converged).
    # Iter 2: delta_x = +8e-8 <= MIN_DELTA (1e-7), so min_tau = 1.0.
    # Backtracking tries tau = 1.0 (flips to r = +8e-5, rejected) and stops
    # with accepted = False, keeping r = -8e-5, setting last_tau = 0.0, and
    # exiting at iter 2 with error = 2.
    _, metadata = jax_root_finding.root_newton_raphson(
        functools.partial(_noisy_linear, scale=1e3, offset=4e-5),
        jnp.array([1e-3], dtype=jnp.float64),
        maxiter=10,
        atol=1e-5,
        coarse_atol=1e-3,
        rtol=0.1,
        step_tol=0.0,
    )
    self.assertEqual(int(metadata.error), 2)
    self.assertEqual(int(metadata.iterations), 2)
    self.assertEqual(float(metadata.last_tau), 0.0)
    np.testing.assert_allclose(metadata.residual, [-8e-5])

  def test_max_linesearch_steps_rejects_unaccepted_step(self):
    # Iter 0: x = 0.0, r = +3e-3.
    # Iter 1: delta_x = -3e-3, so MIN_DELTA is never reached in 2 trials
    # (tau = 1.0 and 0.5 both cross to x < 0 with |r| > 3e-3). Exhausting
    # max_linesearch_steps returns accepted = False, so the solver keeps
    # x = 0.0 (r = 3e-3), sets last_tau = 0.0, and exits with error = 1.
    x_root, metadata = jax_root_finding.root_newton_raphson(
        functools.partial(_noisy_linear, scale=1.0, offset=3e-3),
        jnp.array([0.0], dtype=jnp.float64),
        maxiter=10,
        atol=1e-5,
        coarse_atol=1e-3,
        rtol=0.1,
        max_linesearch_steps=2,
    )
    self.assertEqual(int(metadata.error), 1)
    self.assertEqual(int(metadata.iterations), 1)
    self.assertEqual(float(metadata.last_tau), 0.0)
    np.testing.assert_array_equal(x_root, [0.0])
    np.testing.assert_allclose(metadata.residual, [3e-3])


if __name__ == '__main__':
  absltest.main()
