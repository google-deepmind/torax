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

from collections.abc import Mapping, Sequence
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import numpy as jnp
import numpy as np
from torax._src import jax_utils
from torax._src.fvm import cell_variable
from torax._src.physics import fusion

# pylint: disable=invalid-name


def _make_uniform_profile(
    value: float, n_cells: int = 4
) -> cell_variable.CellVariable:
  dtype = jax_utils.get_dtype()
  return cell_variable.CellVariable(
      value=jnp.full((n_cells,), value, dtype=dtype),
      face_centers=jnp.linspace(0.0, 1.0, n_cells + 1, dtype=dtype),
      left_face_grad_constraint=jnp.zeros((), dtype=dtype),
      right_face_constraint=jnp.asarray(value, dtype=dtype),
      right_face_grad_constraint=None,
  )


class FusionTest(parameterized.TestCase):

  # Reference values from Bosch & Hale, Nuclear Fusion 32 (1992) 611,
  # Table VIII at T_i = [0.2, 1.0, 5.0, 10.0, 20.0, 50.0] keV (in cm^3/s).
  @parameterized.named_parameters(
      (
          'DT',
          fusion.calculate_DT_fusion_rate_density,
          {'D': 0.4, 'T': 0.6},
          0.4 * 0.6,
          (1.254e-26, 6.857e-21, 1.366e-17, 1.136e-16, 4.330e-16, 8.649e-16),
      ),
      (
          'DD_n',
          fusion.calculate_DD_neutron_rate_density,
          {'D': 0.6, 'T': 0.4},
          0.5 * 0.6**2,
          (4.482e-28, 9.933e-23, 9.128e-20, 6.023e-19, 2.603e-18, 1.133e-17),
      ),
  )
  def test_rate_density_matches_table_viii_on_cell_centers(
      self,
      rate_fn,
      fractions: Mapping[str, float],
      species_factor: float,
      expected_cm3_per_s: Sequence[float],
  ):
    # Non-uniform T_i with a distinct boundary verifies direct cell-center
    # evaluation against Bosch & Hale Table VIII (in cm^3/s, scaled to m^3/s).
    dtype = jax_utils.get_dtype()
    T_i_values = [0.2, 1.0, 5.0, 10.0, 20.0, 50.0]
    T_i = cell_variable.CellVariable(
        value=jnp.asarray(T_i_values, dtype=dtype),
        face_centers=jnp.linspace(0.0, 1.0, len(T_i_values) + 1, dtype=dtype),
        left_face_grad_constraint=jnp.zeros((), dtype=dtype),
        right_face_constraint=jnp.asarray(1.0, dtype=dtype),
        right_face_grad_constraint=None,
    )
    n_i = _make_uniform_profile(1e20, n_cells=len(T_i_values))
    rate = rate_fn(T_i=T_i, n_i=n_i, main_ion_fractions=fractions)
    expected = (
        species_factor * (1e20**2) * (np.asarray(expected_cm3_per_s) * 1e-6)
    )
    np.testing.assert_allclose(rate, expected, rtol=5e-4)

  @parameterized.named_parameters(
      (
          'DT_low_Ti',
          fusion.calculate_DT_fusion_rate_density,
          {'D': 0.5, 'T': 0.5},
      ),
      ('DD_low_Ti', fusion.calculate_DD_neutron_rate_density, {'D': 1.0}),
  )
  def test_rate_density_positive_and_finite_in_float32_at_low_temperature(
      self, rate_fn, fractions: Mapping[str, float]
  ):
    # At T_i = 0.01 keV and n_i = 1e20 m^-3, <sigma*v> underflows to 0 and
    # n_i^2 overflows float32, whereas the log-space rate stays finite and > 0.
    with (
        jax.enable_x64(False),
        mock.patch.object(
            jax_utils, 'get_dtype', return_value=jnp.float32, autospec=True
        ),
    ):
      T_i = _make_uniform_profile(0.01)
      n_i = _make_uniform_profile(1e20)
      rate = rate_fn(T_i=T_i, n_i=n_i, main_ion_fractions=fractions)
    self.assertEqual(rate.dtype, jnp.float32)
    self.assertTrue(bool(jnp.all(jnp.isfinite(rate))))
    self.assertTrue(bool(jnp.all(rate > 0.0)))

  @parameterized.named_parameters(
      ('DT_pure_D', fusion.calculate_DT_fusion_rate_density, {'D': 1.0}),
      ('DT_pure_T', fusion.calculate_DT_fusion_rate_density, {'T': 1.0}),
      ('DD_pure_T', fusion.calculate_DD_neutron_rate_density, {'T': 1.0}),
  )
  def test_rate_density_zero_when_species_missing(
      self, rate_fn, fractions: Mapping[str, float]
  ):
    n_cells = 4
    T_i = _make_uniform_profile(10.0, n_cells=n_cells)
    n_i = _make_uniform_profile(1e20, n_cells=n_cells)
    rate = rate_fn(T_i=T_i, n_i=n_i, main_ion_fractions=fractions)
    np.testing.assert_array_equal(rate, np.zeros(n_cells))

  @parameterized.named_parameters(
      ('DT_zero_D', fusion.calculate_DT_fusion_rate_density, 0.0, 4.0),
      ('DT_zero_T', fusion.calculate_DT_fusion_rate_density, 1.0, -4.0),
      ('DD_zero_D', fusion.calculate_DD_neutron_rate_density, 0.0, 0.0),
  )
  def test_zero_fraction_gradient_matches_exact_derivative(
      self, rate_fn, fraction_D_val: float, expected_scale: float
  ):
    dtype = jax_utils.get_dtype()
    T_i = _make_uniform_profile(10.0)
    n_i = _make_uniform_profile(1e20)

    def rate_sum(fraction_D: jax.Array) -> jax.Array:
      return jnp.sum(
          rate_fn(
              T_i=T_i,
              n_i=n_i,
              main_ion_fractions={'D': fraction_D, 'T': 1.0 - fraction_D},
          )
      )

    # For DT, d/df [f * (1 - f)] = 1 - 2 * f = +/- 4 * (0.25) at the endpoints.
    # For DD, d/df [0.5 * f^2] = f = 0 at f = 0.
    grad = jax.grad(rate_sum)(jnp.asarray(fraction_D_val, dtype=dtype))
    expected = expected_scale * rate_sum(jnp.asarray(0.5, dtype=dtype))
    rtol = 1e-5 if dtype == jnp.float32 else 1e-12
    np.testing.assert_allclose(grad, expected, rtol=rtol)


if __name__ == '__main__':
  absltest.main()
