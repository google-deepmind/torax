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

"""Tests for linesearch module."""

from absl.testing import absltest
from absl.testing import parameterized
import chex
import jax.numpy as jnp
from torax._src.solver import linesearch


@parameterized.named_parameters(
    {
        'testcase_name': 'sequential',
        'use_vmap': False,
    },
    {
        'testcase_name': 'vmapped',
        'use_vmap': True,
    },
)
class BacktrackingLinesearchTest(absltest.TestCase):

  def test_linesearch_success(self, use_vmap):
    def residual_fn(x):
      return x - 2.0

    x_init = jnp.array(0.0)
    direction = jnp.array(2.0)  # Newton step to root

    def accept_fn(step_size, trial_norm):
      del step_size
      return trial_norm <= 1.0  # Initial is 2.0, so decreasing is good

    def norm_fn(res):
      return jnp.abs(res)

    final = linesearch.backtracking_linesearch(
        residual_fn=residual_fn,
        x_init=x_init,
        direction=direction,
        accept_fn=accept_fn,
        norm_fn=norm_fn,
        initial_residual=x_init - 2.0,
        initial_residual_norm=jnp.array(2.0),
        delta_reduction_factor=0.5,
        max_steps=10,
        vmap=use_vmap,
    )

    self.assertTrue(bool(final.accepted))
    self.assertLessEqual(int(final.iteration), 10)
    chex.assert_trees_all_close(final.x, jnp.array(2.0))

  def test_linesearch_backtracking(self, use_vmap):
    # A function that increases residual if step is too large
    def residual_fn(x):
      # If x > 1.0, return large residual, else return x - 2.0
      return jnp.where(x > 1.0, 10.0, x - 2.0)

    x_init = jnp.array(0.0)
    direction = jnp.array(2.0)

    def accept_fn(step_size, trial_norm):
      del step_size
      return trial_norm <= 1.5  # Initial norm is 2.0. 1.0 is good.

    def norm_fn(res):
      return jnp.abs(res)

    final = linesearch.backtracking_linesearch(
        residual_fn=residual_fn,
        x_init=x_init,
        direction=direction,
        accept_fn=accept_fn,
        norm_fn=norm_fn,
        initial_residual=x_init - 2.0,
        initial_residual_norm=jnp.array(2.0),
        delta_reduction_factor=0.5,
        max_steps=10,
        vmap=use_vmap,
    )

    self.assertTrue(bool(final.accepted))
    self.assertGreater(int(final.iteration), 1)  # Must have backtracked
    chex.assert_trees_all_close(final.x, jnp.array(1.0))

  def test_linesearch_pytree(self, use_vmap):
    def residual_fn(x):
      return {'a': x['a'] - 2.0, 'b': x['b'] - 3.0}

    x_init = {'a': jnp.array(0.0), 'b': jnp.array(0.0)}
    direction = {'a': jnp.array(2.0), 'b': jnp.array(3.0)}

    def accept_fn(step_size, trial_norm):
      del step_size
      return trial_norm <= 1.0

    def norm_fn(res):
      return jnp.sqrt(res['a'] ** 2 + res['b'] ** 2)

    init_res = residual_fn(x_init)
    init_norm = norm_fn(init_res)

    final = linesearch.backtracking_linesearch(
        residual_fn=residual_fn,
        x_init=x_init,
        direction=direction,
        accept_fn=accept_fn,
        norm_fn=norm_fn,
        initial_residual=init_res,
        initial_residual_norm=init_norm,
        delta_reduction_factor=0.5,
        max_steps=10,
        vmap=use_vmap,
    )

    self.assertTrue(bool(final.accepted))
    self.assertEqual(final.step_size.dtype, x_init['a'].dtype)
    chex.assert_trees_all_close(
        final.x, {'a': jnp.array(2.0), 'b': jnp.array(3.0)}
    )

  def test_linesearch_pytree_preserves_leaf_dtype_on_backtrack(self, use_vmap):
    def residual_fn(x):
      return {'a': jnp.where(x['a'] > 0.5, 10.0, x['a'] - 1.0)}

    x_init = {'a': jnp.array(0.0)}
    direction = {'a': jnp.array(1.0)}

    def accept_fn(step_size, trial_norm):
      del step_size
      return trial_norm <= 0.75

    def norm_fn(res):
      return jnp.abs(res['a'])

    init_res = residual_fn(x_init)
    init_norm = norm_fn(init_res)

    final = linesearch.backtracking_linesearch(
        residual_fn=residual_fn,
        x_init=x_init,
        direction=direction,
        accept_fn=accept_fn,
        norm_fn=norm_fn,
        initial_residual=init_res,
        initial_residual_norm=init_norm,
        delta_reduction_factor=0.3,
        max_steps=5,
        vmap=use_vmap,
    )

    self.assertTrue(bool(final.accepted))
    self.assertEqual(final.step_size.dtype, x_init['a'].dtype)
    chex.assert_trees_all_close(
        final.step_size, jnp.array(0.3, dtype=x_init['a'].dtype)
    )

  def test_linesearch_stops_at_min_step_size(self, use_vmap):
    x_init = jnp.array(0.0)
    direction = jnp.array(1.0)
    # Candidate step sizes are 1.0, 0.5, 0.25, ... With min_step_size = 0.25,
    # only 1.0 and 0.5 are allowed. accept_fn would pass at step_size <= 0.25,
    # so this verifies both sequential cutoff and vmap masking stop at 0.5.
    final = linesearch.backtracking_linesearch(
        residual_fn=lambda x: x + 1.0,
        x_init=x_init,
        direction=direction,
        accept_fn=lambda step_size, _: step_size <= 0.25,
        norm_fn=jnp.abs,
        initial_residual=jnp.array(1.0),
        initial_residual_norm=jnp.array(1.0),
        delta_reduction_factor=0.5,
        max_steps=10,
        vmap=use_vmap,
        min_step_size=0.25,
    )
    self.assertFalse(bool(final.accepted))
    self.assertEqual(int(final.iteration), 2)
    chex.assert_trees_all_close(final.step_size, jnp.array(0.5))

  def test_linesearch_always_tries_full_step(self, use_vmap):
    x_init = jnp.array(0.0)
    direction = jnp.array(2.0)
    # Even when min_step_size = 1.0, step_size = 1.0 is tried once and hits
    # the root at x = 2.0 (|r| = 0 <= 1.0).
    final = linesearch.backtracking_linesearch(
        residual_fn=lambda x: x - 2.0,
        x_init=x_init,
        direction=direction,
        accept_fn=lambda _, norm: norm <= 1.0,
        norm_fn=jnp.abs,
        initial_residual=jnp.array(-2.0),
        initial_residual_norm=jnp.array(2.0),
        delta_reduction_factor=0.5,
        max_steps=10,
        vmap=use_vmap,
        min_step_size=1.0,
    )
    self.assertTrue(bool(final.accepted))
    self.assertEqual(int(final.iteration), 1)
    chex.assert_trees_all_close(final.x, jnp.array(2.0))


if __name__ == '__main__':
  absltest.main()
