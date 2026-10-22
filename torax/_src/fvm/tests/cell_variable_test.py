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
import chex
from jax import numpy as jnp
import numpy as np
from torax._src.fvm import cell_variable


def _make_face_centers(dr: float, num_cells: int) -> np.ndarray:
  """Creates uniform face centers from dr and number of cells."""
  return np.linspace(0.0, num_cells * dr, num=num_cells + 1)


class CellVariableTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name='face_sized_value',
          value_fn=lambda: jnp.ones(5),
          face_centers_fn=lambda: _make_face_centers(0.1, 4),
      ),
      dict(
          testcase_name='too_short_value',
          value_fn=lambda: jnp.ones(3),
          face_centers_fn=lambda: _make_face_centers(0.1, 4),
      ),
      dict(
          testcase_name='numpy_value_mismatch',
          value_fn=lambda: np.ones(5),
          face_centers_fn=lambda: _make_face_centers(0.1, 4),
      ),
      dict(
          testcase_name='scalar_value',
          value_fn=lambda: jnp.array(1.0),
          face_centers_fn=lambda: _make_face_centers(0.1, 4),
      ),
      dict(
          testcase_name='scalar_face_centers',
          value_fn=lambda: jnp.ones(4),
          face_centers_fn=lambda: np.array(1.0),
      ),
      dict(
          testcase_name='mismatched_batch_dims',
          value_fn=lambda: jnp.ones((2, 4)),
          face_centers_fn=lambda: np.ones((3, 5)),
      ),
  )
  def test_inconsistent_value_and_face_centers_shape_raises(
      self, value_fn, face_centers_fn
  ):
    with self.assertRaises(ValueError):
      cell_variable.CellVariable(
          value=value_fn(),
          face_centers=face_centers_fn(),
      )

  def test_unconstrained_left_raises_an_error(self):
    with self.assertRaisesRegex(ValueError, 'left_face_constraint'):
      cell_variable.CellVariable(
          value=jnp.array([1.0, 2.0, 5.0, 3.0]),
          face_centers=_make_face_centers(0.1, 4),
          left_face_constraint=None,
          left_face_grad_constraint=None,
      )

  def test_unconstrained_right_raises_an_error(self):
    with self.assertRaisesRegex(ValueError, 'right_face_constraint'):
      cell_variable.CellVariable(
          value=jnp.array([1.0, 2.0, 5.0, 3.0]),
          face_centers=_make_face_centers(0.1, 4),
          right_face_constraint=None,
          right_face_grad_constraint=None,
      )

  def test_overconstrained_left_raises_an_error(self):
    with self.assertRaisesRegex(ValueError, 'left_face_constraint'):
      cell_variable.CellVariable(
          value=jnp.array([1.0, 2.0, 5.0, 3.0]),
          face_centers=_make_face_centers(0.1, 4),
          left_face_constraint=jnp.array(1.0),
          left_face_grad_constraint=jnp.array(1.0),
      )

  def test_overconstrained_right_raises_an_error(self):
    with self.assertRaisesRegex(ValueError, 'right_face_constraint'):
      cell_variable.CellVariable(
          value=jnp.array([1.0, 2.0, 5.0, 3.0]),
          face_centers=_make_face_centers(0.1, 4),
          right_face_constraint=jnp.array(1.0),
          right_face_grad_constraint=jnp.array(1.0),
      )

  def test_get_right_bc_returns_value(self):
    var = cell_variable.CellVariable(
        value=jnp.array([1.0, 2.0, 5.0, 3.0]),
        face_centers=_make_face_centers(0.1, 4),
        right_face_constraint=jnp.array(4.0),
        right_face_grad_constraint=None,
    )
    np.testing.assert_allclose(var.get_right_bc(), 4.0)

  def test_get_right_bc_raises_when_none(self):
    var = cell_variable.CellVariable(
        value=jnp.array([1.0, 2.0, 5.0, 3.0]),
        face_centers=_make_face_centers(0.1, 4),
        right_face_grad_constraint=jnp.array(0.0),
    )
    with self.assertRaisesRegex(
        ValueError, 'right_face_constraint must be set'
    ):
      var.get_right_bc()

  def test_face_grad_unconstrained_no_input(self):
    var = cell_variable.CellVariable(
        value=jnp.array([1.0, 2.0, 5.0, 3.0]),
        face_centers=_make_face_centers(0.1, 4),
    )

    grad = var.face_grad()
    np.testing.assert_allclose(grad, jnp.array([0.0, 10.0, 30.0, -20.0, 0.0]))

  def test_face_grad_unconstrained_with_input(self):
    var = cell_variable.CellVariable(
        value=jnp.array([1.0, 2.0, 5.0, 3.0]),
        face_centers=_make_face_centers(0.1, 4),
    )

    grad = var.face_grad(
        x=jnp.array([4.0, 1.0, 5.0, 3.0]),
        x_left=jnp.array(5.5),
        x_right=jnp.array(1.0),
    )
    np.testing.assert_allclose(
        grad, jnp.array([0.0, 1.0 / -3.0, 3.0 / 4.0, -2.0 / -2.0, 0.0])
    )

  def test_face_grad_grad_constraint(self):
    var = cell_variable.CellVariable(
        value=jnp.array([1.0, 2.0, 5.0, 3.0]),
        face_centers=_make_face_centers(0.1, 4),
        left_face_grad_constraint=jnp.array(1.0),
        right_face_grad_constraint=jnp.array(2.0),
    )
    grad = var.face_grad()
    np.testing.assert_allclose(grad, jnp.array([1.0, 10.0, 30.0, -20.0, 2.0]))

  def test_face_grad_grad_constraint_with_input(self):
    # Gradient constraints are w.r.t. the face coordinate; with x = 2 * face
    # coordinate every entry, including the constrained ends, halves.
    var = cell_variable.CellVariable(
        value=jnp.array([1.0, 2.0, 5.0, 3.0]),
        face_centers=_make_face_centers(0.1, 4),
        left_face_grad_constraint=jnp.array(1.0),
        right_face_grad_constraint=jnp.array(2.0),
    )
    grad = var.face_grad(
        x=2.0 * var.cell_centers,
        x_left=2.0 * var.face_centers[0],
        x_right=2.0 * var.face_centers[-1],
    )
    np.testing.assert_allclose(
        grad, jnp.array([0.5, 5.0, 15.0, -10.0, 1.0]), rtol=1e-6
    )

  def test_face_grad_value_constraint(self):
    dr = 0.1
    var = cell_variable.CellVariable(
        value=jnp.array([1.0, 2.0, 5.0, 3.0]),
        face_centers=_make_face_centers(dr, 4),
        left_face_constraint=jnp.array(2.0),
        left_face_grad_constraint=None,
        right_face_constraint=jnp.array(5.0),
        right_face_grad_constraint=None,
    )
    grad = var.face_grad()
    left_grad = -1 / (0.5 * dr)
    right_grad = 2 / (0.5 * dr)
    np.testing.assert_allclose(
        grad, jnp.array([left_grad, 10.0, 30.0, -20.0, right_grad])
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='_uniform',
          face_centers=_make_face_centers(0.1, 4),
      ),
      dict(
          testcase_name='_non_uniform',
          face_centers=np.array([0.0, 0.1, 0.3, 0.6, 1.0]),
      ),
  )
  def test_constant_profile_gradient_is_exactly_zero(self, face_centers):
    value = jnp.full((len(face_centers) - 1,), 5.0)
    var = cell_variable.CellVariable(
        value=value,
        face_centers=face_centers,
    )
    grad = var.face_grad()
    np.testing.assert_array_equal(grad, jnp.zeros_like(grad))

  @parameterized.named_parameters(
      dict(
          testcase_name='_unconstrained',
          value=[1.0, 2.0, 5.0, 3.0],
          dr=0.1,
          left_face_grad_constraint=0.0,
          right_face_grad_constraint=0.0,
          expected_value=[1.0, 1.5, 3.5, 4.0, 3.0],
      ),
      dict(
          testcase_name='_constrained',
          value=[1.0, 2.0, 5.0, 3.0],
          dr=0.1,
          left_face_constraint=2.0,
          right_face_constraint=5.0,
          expected_value=[2.0, 1.5, 3.5, 4.0, 5.0],
      ),
      dict(
          testcase_name='_non_zero_grad_constraints',
          value=[1.0, 2.0, 5.0, 3.0],
          dr=0.1,
          left_face_grad_constraint=1.0,
          right_face_grad_constraint=2.0,
          expected_value=[0.95, 1.5, 3.5, 4.0, 3.1],
      ),
  )
  def test_face_value(
      self,
      value,
      dr,
      expected_value,
      left_face_constraint=None,
      right_face_constraint=None,
      left_face_grad_constraint=None,
      right_face_grad_constraint=None,
  ):
    """Tests face_value method for unbatched and batched cases."""
    var = cell_variable.CellVariable(
        value=jnp.array(value),
        face_centers=_make_face_centers(dr, len(value)),
        left_face_constraint=jnp.array(left_face_constraint)
        if left_face_constraint is not None
        else None,
        right_face_constraint=jnp.array(right_face_constraint)
        if right_face_constraint is not None
        else None,
        left_face_grad_constraint=jnp.array(left_face_grad_constraint)
        if left_face_grad_constraint is not None
        else None,
        right_face_grad_constraint=jnp.array(right_face_grad_constraint)
        if right_face_grad_constraint is not None
        else None,
    )
    face_val = var.face_value()
    np.testing.assert_allclose(face_val, jnp.array(expected_value))

  @parameterized.named_parameters(
      dict(
          testcase_name='_unconstrained',
          value=[1.0, 2.0, 5.0, 3.0],
          dr=0.1,
          left_face_constraint=None,
          right_face_constraint=None,
          left_face_grad_constraint=0.0,
          right_face_grad_constraint=0.0,
          expected_grad=[5.0, 20.0, 5.0, -10.0],
      ),
      dict(
          testcase_name='_constrained',
          value=[1.0, 2.0, 5.0, 3.0],
          dr=0.1,
          left_face_constraint=None,
          right_face_constraint=None,
          left_face_grad_constraint=1.0,
          right_face_grad_constraint=2.0,
          expected_grad=[5.5, 20.0, 5.0, -9.0],
      ),
  )
  def test_grad(
      self,
      value,
      dr,
      expected_grad,
      left_face_constraint=None,
      right_face_constraint=None,
      left_face_grad_constraint=None,
      right_face_grad_constraint=None,
  ):
    var = cell_variable.CellVariable(
        value=jnp.array(value),
        face_centers=_make_face_centers(dr, len(value)),
        left_face_constraint=jnp.array(left_face_constraint)
        if left_face_constraint is not None
        else None,
        left_face_grad_constraint=jnp.array(left_face_grad_constraint)
        if left_face_grad_constraint is not None
        else None,
        right_face_constraint=jnp.array(right_face_constraint)
        if right_face_constraint is not None
        else None,
        right_face_grad_constraint=jnp.array(right_face_grad_constraint)
        if right_face_grad_constraint is not None
        else None,
    )
    grad_val = var.grad()
    np.testing.assert_allclose(grad_val, jnp.array(expected_grad), rtol=1e-6)

  def test_cell_plus_boundaries(self):
    value = [1.0, 2.0, 5.0, 3.0]
    left_face_constraint = 2.0
    right_face_constraint = 5.0
    expected_output = [2.0, 1.0, 2.0, 5.0, 3.0, 5.0]
    dr = 0.1
    right_face_grad_constraint = None
    var = cell_variable.CellVariable(
        value=jnp.array((value)),
        left_face_constraint=jnp.array((left_face_constraint)),
        left_face_grad_constraint=None,
        right_face_constraint=jnp.array((right_face_constraint))
        if right_face_constraint is not None
        else None,
        right_face_grad_constraint=jnp.array(right_face_grad_constraint)
        if right_face_grad_constraint is not None
        else None,
        face_centers=_make_face_centers(dr, len(value)),
    )
    cell_plus_boundaries = var.cell_plus_boundaries()
    np.testing.assert_array_equal(
        cell_plus_boundaries, np.array(expected_output)
    )

  def test_cell_plus_boundaries_with_grad_constraints(self):
    value = [1.0, 2.0, 5.0, 3.0]
    dr = 0.1
    var = cell_variable.CellVariable(
        value=jnp.array(value),
        left_face_constraint=None,
        left_face_grad_constraint=jnp.array(1.0),
        right_face_constraint=None,
        right_face_grad_constraint=jnp.array(2.0),
        face_centers=_make_face_centers(dr, len(value)),
    )
    # left = 1.0 - 1.0 * 0.1 / 2 = 0.95
    # right = 3.0 + 2.0 * 0.1 / 2 = 3.1
    expected_output = [0.95, 1.0, 2.0, 5.0, 3.0, 3.1]
    np.testing.assert_allclose(
        var.cell_plus_boundaries(), np.array(expected_output)
    )

  def test_cell_plus_boundaries_batched(self):
    # Batched (time, cell) with shape (3, 4)
    value = jnp.array([
        [1.0, 2.0, 5.0, 3.0],
        [2.0, 3.0, 6.0, 4.0],
        [3.0, 4.0, 7.0, 5.0],
    ])
    left_face_constraint = jnp.array([2.0, 2.5, 3.0])
    right_face_constraint = jnp.array([5.0, 5.5, 6.0])
    face_centers = jnp.stack([_make_face_centers(0.1, 4) for _ in range(3)])

    # Dirichlet boundary test
    var_dirichlet = cell_variable.CellVariable(
        value=value,
        left_face_constraint=left_face_constraint,
        left_face_grad_constraint=None,
        right_face_constraint=right_face_constraint,
        right_face_grad_constraint=None,
        face_centers=face_centers,
    )
    expected_dirichlet = np.array([
        [2.0, 1.0, 2.0, 5.0, 3.0, 5.0],
        [2.5, 2.0, 3.0, 6.0, 4.0, 5.5],
        [3.0, 3.0, 4.0, 7.0, 5.0, 6.0],
    ])
    np.testing.assert_array_equal(
        var_dirichlet.cell_plus_boundaries(), expected_dirichlet
    )

    # Neumann boundary test (left_face_grad_constraint or
    # right_face_grad_constraint)
    var_neumann = cell_variable.CellVariable(
        value=value,
        left_face_constraint=None,
        left_face_grad_constraint=jnp.array([1.0, 2.0, 3.0]),
        right_face_constraint=None,
        right_face_grad_constraint=jnp.array([2.0, 4.0, 6.0]),
        face_centers=face_centers,
    )
    # left value = value[..., 0] - left_grad * dr / 2 =
    # [1.0 - 1.0*0.1/2, 2.0 - 2.0*0.1/2, 3.0 - 3.0*0.1/2] = [0.95, 1.9, 2.85]
    # right value = value[..., -1] + right_grad * dr / 2 =
    # [3.0 + 2*0.1/2, 4.0 + 4*0.1/2, 5.0 + 6*0.1/2] = [3.1, 4.2, 5.3]
    expected_neumann = np.array([
        [0.95, 1.0, 2.0, 5.0, 3.0, 3.1],
        [1.9, 2.0, 3.0, 6.0, 4.0, 4.2],
        [2.85, 3.0, 4.0, 7.0, 5.0, 5.3],
    ])
    np.testing.assert_allclose(
        var_neumann.cell_plus_boundaries(), expected_neumann
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='near_identical_values',
          var1_kwargs={
              'face_centers': _make_face_centers(0.4, 1),
              'value': np.array([1.0]),
              'right_face_constraint': np.array(1.0),
              'right_face_grad_constraint': None,
          },
          var2_kwargs={
              'face_centers': _make_face_centers(0.4, 1),
              'value': np.array([1.0 + 1e-7]),
              'right_face_constraint': np.array(1.0),
              'right_face_grad_constraint': None,
          },
          expected_almost_equal=True,
      ),
      dict(
          testcase_name='near_identical_right_face_constraint',
          var1_kwargs={
              'face_centers': _make_face_centers(0.4, 1),
              'value': np.array([1.0]),
              'right_face_constraint': np.array(1.0),
              'right_face_grad_constraint': None,
          },
          var2_kwargs={
              'face_centers': _make_face_centers(0.4, 1),
              'value': np.array([1.0]),
              'right_face_constraint': np.array(1.0 + 1e-7),
              'right_face_grad_constraint': None,
          },
          expected_almost_equal=True,
      ),
      dict(
          testcase_name='not_near_identical_values',
          var1_kwargs={
              'face_centers': _make_face_centers(0.4, 1),
              'value': np.array([1.0]),
              'right_face_constraint': np.array(1.0),
              'right_face_grad_constraint': None,
          },
          var2_kwargs={
              'face_centers': _make_face_centers(0.4, 1),
              'value': np.array([1.0 + 1e-5]),
              'right_face_constraint': np.array(1.0),
              'right_face_grad_constraint': None,
          },
          expected_almost_equal=False,
      ),
      dict(
          testcase_name='not_near_identical_right_face_constraint',
          var1_kwargs={
              'face_centers': _make_face_centers(0.4, 1),
              'value': np.array([1.0]),
              'right_face_constraint': np.array(1.0),
              'right_face_grad_constraint': None,
          },
          var2_kwargs={
              'face_centers': _make_face_centers(0.4, 1),
              'value': np.array([1.0]),
              'right_face_constraint': np.array(1.0 + 1e-5),
              'right_face_grad_constraint': None,
          },
          expected_almost_equal=False,
      ),
      dict(
          testcase_name='near_identical_right_face_constraint_low_precision',
          var1_kwargs={
              'face_centers': _make_face_centers(0.4, 1),
              'value': np.array([1.0]),
              'right_face_constraint': np.array(1.0),
              'right_face_grad_constraint': None,
          },
          var2_kwargs={
              'face_centers': _make_face_centers(0.4, 1),
              'value': np.array([1.0]),
              'right_face_constraint': np.array(1.0 + 1e-5),
              'right_face_grad_constraint': None,
          },
          expected_almost_equal=True,
          atol=1e-4,
      ),
  )
  def test_almost_equal(
      self, var1_kwargs, var2_kwargs, expected_almost_equal, atol=1e-6
  ):
    var1 = cell_variable.CellVariable(**var1_kwargs)
    var2 = cell_variable.CellVariable(**var2_kwargs)
    if expected_almost_equal:
      chex.assert_trees_all_close(var1, var2, atol=atol)
    else:
      with self.assertRaises(AssertionError):
        chex.assert_trees_all_close(var1, var2, atol=atol)

  @parameterized.named_parameters(
      dict(
          testcase_name='left_value_right_value_constrained',
          left_face_constraint=2.0,
          left_face_grad_constraint=None,
          right_face_constraint=5.0,
          right_face_grad_constraint=None,
      ),
      dict(
          testcase_name='left_grad_right_value_constrained',
          left_face_constraint=None,
          left_face_grad_constraint=2.0,
          right_face_constraint=5.0,
          right_face_grad_constraint=None,
      ),
      dict(
          testcase_name='left_value_right_grad_constrained',
          left_face_constraint=2.0,
          left_face_grad_constraint=None,
          right_face_constraint=None,
          right_face_grad_constraint=5.0,
      ),
      dict(
          testcase_name='left_grad_right_grad_constrained',
          left_face_constraint=None,
          left_face_grad_constraint=2.0,
          right_face_constraint=None,
          right_face_grad_constraint=5.0,
      ),
  )
  def test_shapes_consistent(
      self,
      left_face_constraint,
      left_face_grad_constraint,
      right_face_constraint,
      right_face_grad_constraint,
  ):
    cell_var = cell_variable.CellVariable(
        value=jnp.array([1.0, 2.0, 5.0, 3.0]),
        face_centers=_make_face_centers(0.1, 4),
        left_face_constraint=left_face_constraint,
        left_face_grad_constraint=left_face_grad_constraint,
        right_face_constraint=right_face_constraint,
        right_face_grad_constraint=right_face_grad_constraint,
    )
    face_value = cell_var.face_value()
    cell_value = cell_var.value
    self.assertEqual(face_value.ndim, cell_value.ndim)
    self.assertEqual(face_value.shape[0], cell_value.shape[0] + 1)

  @parameterized.named_parameters(
      dict(
          testcase_name='_non_uniform_cells1',
          face_centers=np.array([0.0, 0.1, 0.3, 0.6, 1.0]),
          c0=2,
          c1=5,
          c2=-3,
      ),
      dict(
          testcase_name='_non_uniform_cells2',
          face_centers=np.array([0.0, 0.5, 0.7, 0.9, 1.0]),
          c0=2,
          c1=5,
          c2=-3,
      ),
      dict(
          testcase_name='_uniform_cells',
          face_centers=_make_face_centers(0.1, 4),
          c0=2,
          c1=5,
          c2=-3,
      ),
  )
  def test_compute_grad_on_inner_faces(self, face_centers, c0, c1, c2):
    # cell points centered in faces
    x = (face_centers[:-1] + face_centers[1:]) / 2.0
    # We use a 2nd order polynomial so should get agreement with true gradient.
    cell_values = c2 * x**2 + c1 * x + c0
    face_right = c2 * face_centers[-1] ** 2 + c1 * face_centers[-1] + c0
    face_grad = 2 * c2 * face_centers[1:-1] + c1
    inner_grad = cell_variable._compute_inner_grad(
        cell_values,
        face_right,
        face_centers,
        x,
    )
    np.testing.assert_allclose(face_grad, inner_grad)

  def test_compute_face_grad_compared_to_forward_diff(self):
    f = lambda x: jnp.sin(jnp.exp(x))
    grad_f = lambda x: jnp.exp(x) * jnp.cos(jnp.exp(x))
    face_centers = np.array([0.0, 0.1, 0.3, 0.6, 1.0])
    cell_centers = (face_centers[:-1] + face_centers[1:]) / 2.0
    cell_values = f(cell_centers)
    face_right_value = f(face_centers[-1])
    true_face_grad = grad_f(face_centers[1:-1])

    # Compute the gradient using the accurate method and forward differences.
    inner_grad_accurate = cell_variable._compute_inner_grad(
        cell_values, face_right_value, face_centers, cell_centers
    )
    forward_difference = jnp.diff(cell_values) / jnp.diff(cell_centers)

    # The error should be smaller when working with the accurate method.
    accurate_method_error = jnp.abs(true_face_grad - inner_grad_accurate)
    forward_difference_error = jnp.abs(true_face_grad - forward_difference)
    np.testing.assert_array_less(
        accurate_method_error, forward_difference_error
    )

  def test_face_grad_two_point_mask_single_point(self):
    face_centers = np.array([0.0, 0.2, 0.45, 0.7, 1.0])
    cell_centers = (face_centers[:-1] + face_centers[1:]) / 2.0
    value = jnp.array([1.0, 3.0, 7.0, 15.0])
    var = cell_variable.CellVariable(value=value, face_centers=face_centers)

    grad_standard = np.asarray(var.face_grad())
    # Target face 2 (at r = 0.45)
    two_point_mask = jnp.array([False, False, True, False, False])
    grad_2pt_at_target = np.asarray(
        var.face_grad(two_point_mask=two_point_mask)
    )

    # Face 2 should be computed with 2-point difference:
    # (value[2] - value[1]) / (cell_centers[2] - cell_centers[1])
    expected_grad_face_2 = (value[2] - value[1]) / (
        cell_centers[2] - cell_centers[1]
    )
    np.testing.assert_allclose(grad_2pt_at_target[2], expected_grad_face_2)

    # Other inner faces (1 and 3) should match standard 3-point gradient
    np.testing.assert_allclose(grad_2pt_at_target[1], grad_standard[1])
    np.testing.assert_allclose(grad_2pt_at_target[3], grad_standard[3])

  def test_face_grad_two_point_mask_multi_point(self):
    face_centers = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    cell_centers = (face_centers[:-1] + face_centers[1:]) / 2.0
    value = jnp.array([1.0, 2.0, 5.0, 10.0, 17.0])
    var = cell_variable.CellVariable(value=value, face_centers=face_centers)

    grad_standard = np.asarray(var.face_grad())
    # Target face 1 (r = 0.2) and face 3 (r = 0.6)
    two_point_mask = jnp.array([False, True, False, True, False, False])
    grad_multi = np.asarray(var.face_grad(two_point_mask=two_point_mask))

    # Faces 1 and 3 should be 2-point differences
    expected_face_1 = (value[1] - value[0]) / (
        cell_centers[1] - cell_centers[0]
    )
    expected_face_3 = (value[3] - value[2]) / (
        cell_centers[3] - cell_centers[2]
    )
    np.testing.assert_allclose(grad_multi[1], expected_face_1)
    np.testing.assert_allclose(grad_multi[3], expected_face_3)

    # Face 2 and face 4 should match standard 3-point gradient
    np.testing.assert_allclose(grad_multi[2], grad_standard[2])
    np.testing.assert_allclose(grad_multi[4], grad_standard[4])

  @parameterized.named_parameters(
      dict(
          testcase_name='neumann_left_dirichlet_right',
          left_constraint_type='grad',
          left_a=0.0,
          left_b=1.5,
          right_constraint_type='val',
          right_a=2.0,
          right_b=3.0,
          expected_left_grad=1.5,
          expected_right=5.0,
      ),
      dict(
          testcase_name='dirichlet_left_neumann_right',
          left_constraint_type='val',
          left_a=1.0,
          left_b=4.0,
          right_constraint_type='grad',
          right_a=-0.5,
          right_b=2.5,
          expected_left=5.0,
          expected_right_grad=2.0,
      ),
  )
  def test_add_cell_variables_sums_values_and_matching_constraints(
      self,
      left_constraint_type,
      left_a,
      left_b,
      right_constraint_type,
      right_a,
      right_b,
      expected_left=None,
      expected_left_grad=None,
      expected_right=None,
      expected_right_grad=None,
  ):
    face_centers = _make_face_centers(0.1, 4)
    if left_constraint_type == 'grad':
      left_a_kwargs = {
          'left_face_grad_constraint': jnp.array(left_a),
          'left_face_constraint': None,
      }
      left_b_kwargs = {
          'left_face_grad_constraint': jnp.array(left_b),
          'left_face_constraint': None,
      }
    else:
      left_a_kwargs = {
          'left_face_constraint': jnp.array(left_a),
          'left_face_grad_constraint': None,
      }
      left_b_kwargs = {
          'left_face_constraint': jnp.array(left_b),
          'left_face_grad_constraint': None,
      }

    if right_constraint_type == 'grad':
      right_a_kwargs = {
          'right_face_grad_constraint': jnp.array(right_a),
          'right_face_constraint': None,
      }
      right_b_kwargs = {
          'right_face_grad_constraint': jnp.array(right_b),
          'right_face_constraint': None,
      }
    else:
      right_a_kwargs = {
          'right_face_constraint': jnp.array(right_a),
          'right_face_grad_constraint': None,
      }
      right_b_kwargs = {
          'right_face_constraint': jnp.array(right_b),
          'right_face_grad_constraint': None,
      }
    var_a = cell_variable.CellVariable(
        value=jnp.array([1.0, 2.0, 3.0, 4.0]),
        face_centers=face_centers,
        **left_a_kwargs,
        **right_a_kwargs,
    )
    var_b = cell_variable.CellVariable(
        value=jnp.array([10.0, 20.0, 30.0, 40.0]),
        face_centers=face_centers,
        **left_b_kwargs,
        **right_b_kwargs,
    )
    res = cell_variable.add_cell_variables(var_a, var_b)
    np.testing.assert_allclose(res.value, jnp.array([11.0, 22.0, 33.0, 44.0]))
    if expected_left is not None:
      self.assertIsNotNone(res.left_face_constraint)
      self.assertIsNone(res.left_face_grad_constraint)
      np.testing.assert_allclose(res.left_face_constraint, expected_left)
    if expected_left_grad is not None:
      self.assertIsNotNone(res.left_face_grad_constraint)
      self.assertIsNone(res.left_face_constraint)
      np.testing.assert_allclose(
          res.left_face_grad_constraint, expected_left_grad
      )
    if expected_right is not None:
      self.assertIsNotNone(res.right_face_constraint)
      self.assertIsNone(res.right_face_grad_constraint)
      np.testing.assert_allclose(res.right_face_constraint, expected_right)
    if expected_right_grad is not None:
      self.assertIsNotNone(res.right_face_grad_constraint)
      self.assertIsNone(res.right_face_constraint)
      np.testing.assert_allclose(
          res.right_face_grad_constraint, expected_right_grad
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='mismatched_left',
          left_a_type='val',
          left_b_type='grad',
          right_a_type='val',
          right_b_type='val',
          match_regex='left boundary constraint',
      ),
      dict(
          testcase_name='mismatched_right',
          left_a_type='grad',
          left_b_type='grad',
          right_a_type='val',
          right_b_type='grad',
          match_regex='right boundary constraint',
      ),
  )
  def test_add_cell_variables_mismatched_constraints_raises(
      self, left_a_type, left_b_type, right_a_type, right_b_type, match_regex
  ):
    face_centers = _make_face_centers(0.1, 4)
    var_a = cell_variable.CellVariable(
        value=jnp.array([1.0, 2.0, 3.0, 4.0]),
        face_centers=face_centers,
        left_face_constraint=jnp.array(1.0) if left_a_type == 'val' else None,
        left_face_grad_constraint=(
            jnp.array(0.0) if left_a_type == 'grad' else None
        ),
        right_face_constraint=jnp.array(1.0) if right_a_type == 'val' else None,
        right_face_grad_constraint=(
            jnp.array(0.0) if right_a_type == 'grad' else None
        ),
    )
    var_b = cell_variable.CellVariable(
        value=jnp.array([10.0, 20.0, 30.0, 40.0]),
        face_centers=face_centers,
        left_face_constraint=jnp.array(1.0) if left_b_type == 'val' else None,
        left_face_grad_constraint=(
            jnp.array(0.0) if left_b_type == 'grad' else None
        ),
        right_face_constraint=jnp.array(1.0) if right_b_type == 'val' else None,
        right_face_grad_constraint=(
            jnp.array(0.0) if right_b_type == 'grad' else None
        ),
    )
    with self.assertRaisesRegex(ValueError, match_regex):
      cell_variable.add_cell_variables(var_a, var_b)


if __name__ == '__main__':
  absltest.main()
