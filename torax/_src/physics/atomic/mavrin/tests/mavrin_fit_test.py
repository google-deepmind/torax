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

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from torax._src import jax_utils
from torax._src.physics.atomic.mavrin import coronal_charge_states
from torax._src.physics.atomic.mavrin import coronal_cooling_rate
from torax._src.physics.atomic.mavrin import noncoronal_charge_states
from torax._src.physics.atomic.mavrin import noncoronal_cooling_rate

_TABLE_MODULES = (
    ('coronal_cooling_rate', coronal_cooling_rate, 1.0, False),
    ('noncoronal_cooling_rate', noncoronal_cooling_rate, 1.0, True),
    ('coronal_charge_states', coronal_charge_states, 1.0, False),
    ('noncoronal_charge_states', noncoronal_charge_states, 1e-3, True),
)


def _all_table_ion_cases():
  cases = []
  for table_name, module, to_kev, is_noncoronal in _TABLE_MODULES:
    for ion_symbol, knots in module.TEMPERATURE_INTERVALS.items():
      cases.append(
          dict(
              testcase_name=f'{table_name}_{ion_symbol}',
              module=module,
              ion_symbol=ion_symbol,
              knots_kev=np.asarray(knots, dtype=np.float64) * to_kev,
              is_noncoronal=is_noncoronal,
          )
      )
  return cases


class MavrinFitTest(parameterized.TestCase):

  @parameterized.named_parameters(_all_table_ion_cases())
  def test_value_and_gradient_continuous_across_all_knots(
      self,
      module,
      ion_symbol: str,
      knots_kev: np.ndarray,
      is_noncoronal: bool,
  ):
    dtype = jax_utils.get_dtype()

    def _eval(te):
      if is_noncoronal:
        return module.evaluate(
            te, ion_symbol, n_e_tau=jnp.asarray(1e16, dtype=dtype)
        )
      return module.evaluate(te, ion_symbol)

    vg_fn = jax.jit(jax.vmap(jax.value_and_grad(_eval)))
    eps_rel = 1e-9 if dtype == jnp.float64 else 1e-6
    eps = eps_rel * knots_kev
    t_left = jnp.asarray(knots_kev - eps, dtype=dtype)
    t_right = jnp.asarray(knots_kev + eps, dtype=dtype)
    self.assertTrue(np.all(t_left < t_right))
    val_left, grad_left = vg_fn(t_left)
    val_right, grad_right = vg_fn(t_right)

    val_rtol = 1e-6 if dtype == jnp.float64 else 2e-4
    grad_rtol = 1e-5 if dtype == jnp.float64 else 1e-2
    np.testing.assert_allclose(val_left, val_right, rtol=val_rtol, atol=0.0)
    np.testing.assert_allclose(
        grad_left, grad_right, rtol=grad_rtol, atol=1e-35
    )

  @parameterized.named_parameters(
      ('mavrin_2018', lambda te: coronal_charge_states.evaluate(te, 'W')),
      (
          'mavrin_2017',
          lambda te: noncoronal_cooling_rate.evaluate(te, 'Ar', n_e_tau=1e17),
      ),
  )
  def test_integer_temperature_input_matches_float_and_is_finite(self, eval_fn):
    int_out = eval_fn(np.array([0, 1, 200]))
    float_out = eval_fn(np.array([0.0, 1.0, 200.0]))
    self.assertTrue(np.all(np.isfinite(int_out)))
    np.testing.assert_allclose(int_out, float_out, rtol=1e-6)

  def test_coronal_lower_bound_is_c1_continuous(self):
    dtype = jax_utils.get_dtype()
    t_min = coronal_cooling_rate.MIN_TEMPERATURES['Ne']
    eps = (1e-9 if dtype == jnp.float64 else 1e-6) * t_min
    vg_fn = jax.value_and_grad(
        lambda te: coronal_cooling_rate.evaluate(te, 'Ne')
    )
    t_left = jnp.asarray(t_min - eps, dtype=dtype)
    t_right = jnp.asarray(t_min + eps, dtype=dtype)
    self.assertLess(float(t_left), float(t_right))
    val_left, grad_left = vg_fn(t_left)
    val_right, grad_right = vg_fn(t_right)
    rtol = 1e-6 if dtype == jnp.float64 else 1e-4
    np.testing.assert_allclose(val_left, val_right, rtol=rtol)
    np.testing.assert_allclose(grad_left, grad_right, rtol=rtol, atol=1e-35)


if __name__ == '__main__':
  absltest.main()
