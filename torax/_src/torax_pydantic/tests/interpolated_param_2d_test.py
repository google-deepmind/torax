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

from typing import Annotated
from absl.testing import absltest
from absl.testing import parameterized
import chex
import jax
from jax import numpy as jnp
import numpy as np
import pydantic
from torax._src import jax_utils
from torax._src.torax_pydantic import config_base
from torax._src.torax_pydantic import interpolated_param_2d
import xarray as xr

RHO_NORM = 'rho_norm'
TIME_INTERPOLATION_MODE = 'time_interpolation_mode'
RHO_INTERPOLATION_MODE = 'rho_interpolation_mode'

_RHO_NORM_ARRAY = np.array([0.125, 0.375, 0.625, 0.875])
_VALUES_ARRAY = np.array([1.0, 2.0, 3.0, 4.0])


class InterpolatedParam2dTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name='2_tuple_input_t=0',
          time_rho_interpolated_input=(
              _RHO_NORM_ARRAY,
              _VALUES_ARRAY,
          ),
          nx=4,
          time=0.0,
          expected_output=np.array([1.0, 2.0, 3.0, 4.0]),
      ),
      dict(
          testcase_name='2_tuple_input_t=1',
          time_rho_interpolated_input=(
              _RHO_NORM_ARRAY,
              _VALUES_ARRAY,
          ),
          nx=4,
          time=1.0,
          expected_output=np.array([1.0, 2.0, 3.0, 4.0]),
      ),
      dict(
          testcase_name='2_tuple__list_input_t=1',
          time_rho_interpolated_input=(
              _RHO_NORM_ARRAY.tolist(),
              _VALUES_ARRAY.tolist(),
          ),
          nx=4,
          time=1.0,
          expected_output=np.array([1.0, 2.0, 3.0, 4.0]),
      ),
      dict(
          testcase_name='3_tuple_input_t=0',
          time_rho_interpolated_input=(
              np.array([0.0, 1.0]),
              np.array([0.125, 0.375, 0.625, 0.875]),
              np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]),
          ),
          nx=4,
          time=0.0,
          expected_output=np.array([1.0, 2.0, 3.0, 4.0]),
      ),
      dict(
          testcase_name='3_tuple_input_t=1',
          time_rho_interpolated_input=(
              np.array([0.0, 1.0]),
              _RHO_NORM_ARRAY,
              np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]),
          ),
          nx=4,
          time=1.0,
          expected_output=np.array([5.0, 6.0, 7.0, 8.0]),
      ),
      dict(
          testcase_name='3_tuple_list_input_t=1',
          time_rho_interpolated_input=(
              [0.0, 1.0],
              _RHO_NORM_ARRAY,
              [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]],
          ),
          nx=4,
          time=1.0,
          expected_output=np.array([5.0, 6.0, 7.0, 8.0]),
      ),
      dict(
          testcase_name='3_tuple_input_t=0.5',
          time_rho_interpolated_input=(
              np.array([0.0, 1.0]),
              _RHO_NORM_ARRAY,
              np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]),
          ),
          nx=4,
          time=0.5,
          expected_output=np.array([3.0, 4.0, 5.0, 6.0]),
      ),
      dict(
          testcase_name='3_tuple_rho_time_input_t=0.5',
          time_rho_interpolated_input=(
              np.array([0.0, 1.0]),
              [_RHO_NORM_ARRAY, _RHO_NORM_ARRAY],
              np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]),
          ),
          nx=4,
          time=0.5,
          expected_output=np.array([3.0, 4.0, 5.0, 6.0]),
      ),
      dict(
          testcase_name='3_tuple_input_t=0_time_step_interpolation',
          time_rho_interpolated_input=(
              (
                  np.array([0.0, 1.0]),
                  _RHO_NORM_ARRAY,
                  np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]),
              ),
              {
                  TIME_INTERPOLATION_MODE: 'step',
                  RHO_INTERPOLATION_MODE: 'piecewise_linear',
              },
          ),
          nx=4,
          time=0.0,
          expected_output=np.array([1.0, 2.0, 3.0, 4.0]),
      ),
      dict(
          testcase_name='3_tuple_input_t=1_time_step_interpolation',
          time_rho_interpolated_input=(
              (
                  np.array([0.0, 1.0]),
                  _RHO_NORM_ARRAY,
                  np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]),
              ),
              {
                  TIME_INTERPOLATION_MODE: 'step',
                  RHO_INTERPOLATION_MODE: 'piecewise_linear',
              },
          ),
          nx=4,
          time=1.01,
          expected_output=np.array([5.0, 6.0, 7.0, 8.0]),
      ),
      dict(
          testcase_name='3_tuple_input_t=0.5_time_step_interpolation',
          time_rho_interpolated_input=(
              (
                  np.array([0.0, 1.0]),
                  _RHO_NORM_ARRAY,
                  np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]),
              ),
              {
                  TIME_INTERPOLATION_MODE: 'step',
                  RHO_INTERPOLATION_MODE: 'piecewise_linear',
              },
          ),
          nx=4,
          time=0.5,
          expected_output=np.array([1.0, 2.0, 3.0, 4.0]),
      ),
      dict(
          testcase_name='xarray_input_t=0.0',
          time_rho_interpolated_input=xr.DataArray(
              data=np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]),
              coords={'time': [0.0, 1.0], 'rho_norm': _RHO_NORM_ARRAY},
          ),
          nx=4,
          time=0.0,
          expected_output=np.array([1.0, 2.0, 3.0, 4.0]),
      ),
      dict(
          testcase_name='xarray_input_t=1',
          time_rho_interpolated_input=xr.DataArray(
              data=np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]),
              coords={'time': [0.0, 1.0], 'rho_norm': _RHO_NORM_ARRAY},
          ),
          nx=4,
          time=1.0,
          expected_output=np.array([5.0, 6.0, 7.0, 8.0]),
      ),
      dict(
          testcase_name='xarray_input_t=0.5',
          time_rho_interpolated_input=xr.DataArray(
              data=np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]),
              coords={'time': [0.0, 1.0], 'rho_norm': _RHO_NORM_ARRAY},
          ),
          nx=4,
          time=0.5,
          expected_output=np.array([3.0, 4.0, 5.0, 6.0]),
      ),
      dict(
          testcase_name='xarray_input_full_t=0.5',
          time_rho_interpolated_input=xr.DataArray(
              data=np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]),
              coords={
                  'time': [0.0, 1.0],
                  'rho_norm': (
                      ('time', 'value'),
                      np.array([_RHO_NORM_ARRAY, _RHO_NORM_ARRAY]),
                  ),
              },
              dims=['time', 'value'],
          ),
          nx=4,
          time=0.5,
          expected_output=np.array([3.0, 4.0, 5.0, 6.0]),
      ),
      # Single dict represents a constant (in time) radial profile.
      dict(
          testcase_name='single_dict_t=0.5',
          time_rho_interpolated_input={
              0.1: 18.0,
              0.2: 5.0,
          },
          nx=4,
          time=0.5,
          expected_output=np.array([14.75, 5.0, 5.0, 5.0]),
      ),
      dict(
          testcase_name='single_dict_t=0.0',
          time_rho_interpolated_input={
              0.1: 18.0,
              0.2: 5.0,
          },
          nx=4,
          time=0.0,
          expected_output=np.array([14.75, 5.0, 5.0, 5.0]),
      ),
      dict(
          testcase_name='nested_dict_t=0.5',
          time_rho_interpolated_input={
              0.0: {0.125: 1.0, 0.375: 2.0, 0.625: 3.0, 0.875: 4.0},
              1.0: {0.125: 5.0, 0.375: 6.0, 0.625: 7.0, 0.875: 8.0},
          },
          nx=4,
          time=0.5,
          expected_output=np.array([3.0, 4.0, 5.0, 6.0]),
      ),
      # Single float represents a constant (in time and rho) profile.
      dict(
          testcase_name='float_t=0.0',
          time_rho_interpolated_input=1.0,
          nx=4,
          time=0.0,
          expected_output=np.array([1.0, 1.0, 1.0, 1.0]),
      ),
      dict(
          testcase_name='float_t=5.0',
          time_rho_interpolated_input=1.0,
          nx=4,
          time=5.0,
          expected_output=np.array([1.0, 1.0, 1.0, 1.0]),
      ),
  )
  def test_time_varying_array_parses_inputs_correctly(
      self, time_rho_interpolated_input, nx, time, expected_output
  ):
    interpolated = interpolated_param_2d.TimeVaryingArray.model_validate(
        time_rho_interpolated_input
    )
    face_centers = interpolated_param_2d.get_face_centers(nx)
    grid = interpolated_param_2d.Grid1D(face_centers=face_centers)
    interpolated_param_2d.set_grid(interpolated, grid=grid)

    np.testing.assert_allclose(
        interpolated.get_value(t=time),
        expected_output,
    )

    self.assertEqual(interpolated, interpolated)

  def test_right_boundary_conditions_defined(self):
    """Tests that right_boundary_conditions_defined works correctly."""

    with self.subTest('float_input'):
      # A single float is interpreted as defined at rho=0.
      self.assertFalse(
          interpolated_param_2d.TimeVaryingArray.model_validate(
              1.0
          ).right_boundary_conditions_defined
      )

    with self.subTest('xarray'):
      value = xr.DataArray(
          data=np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
          coords={'time': [0.0, 1.0], 'rho_norm': [0.25, 0.5, 1.0]},
      )
      self.assertTrue(
          interpolated_param_2d.TimeVaryingArray.model_validate(
              value
          ).right_boundary_conditions_defined
      )

  def test_raises_error_when_value_is_not_positive(self):
    class TestModel(config_base.ConfigBase):
      a: interpolated_param_2d.PositiveTimeVaryingArray

    with self.assertRaisesRegex(pydantic.ValidationError, 'greater than 0'):
      TestModel.model_validate({'a': {0.0: {0.0: 1.0, 1: -1.0}}})

  @parameterized.named_parameters(
      dict(
          testcase_name='gt_valid',
          field_type=Annotated[
              interpolated_param_2d.TimeVaryingArray,
              interpolated_param_2d.array_bounds_validator(gt=1.0),
          ],
          value={0.0: {0.0: 1.5, 1.0: 2.0}},
          should_fail=False,
      ),
      dict(
          testcase_name='gt_equal_invalid',
          field_type=Annotated[
              interpolated_param_2d.TimeVaryingArray,
              interpolated_param_2d.array_bounds_validator(gt=1.0),
          ],
          value={0.0: {0.0: 1.0, 1.0: 2.0}},
          should_fail=True,
          error_regex='greater than 1.0',
      ),
      dict(
          testcase_name='ge_equal_valid',
          field_type=Annotated[
              interpolated_param_2d.TimeVaryingArray,
              interpolated_param_2d.array_bounds_validator(ge=1.0),
          ],
          value={0.0: {0.0: 1.0, 1.0: 2.0}},
          should_fail=False,
      ),
      dict(
          testcase_name='interval_valid',
          field_type=Annotated[
              interpolated_param_2d.TimeVaryingArray,
              interpolated_param_2d.array_bounds_validator(
                  gt=0.0, lt=5.0
              ),
          ],
          value={0.0: {0.0: 0.5, 1.0: 4.5}},
          should_fail=False,
      ),
      dict(
          testcase_name='interval_above_invalid',
          field_type=Annotated[
              interpolated_param_2d.TimeVaryingArray,
              interpolated_param_2d.array_bounds_validator(
                  gt=0.0, lt=5.0
              ),
          ],
          value={0.0: {0.0: 0.5, 1.0: 5.5}},
          should_fail=True,
          error_regex='less than 5.0',
      ),
  )
  def test_bounded_time_varying_array(
      self, field_type, value, should_fail, error_regex=None
  ):
    test_model_cls = pydantic.create_model(
        'TestModel',
        a=(field_type, ...),
        __base__=config_base.ConfigBase,
    )

    if should_fail:
      assert error_regex is not None
      with self.assertRaisesRegex(pydantic.ValidationError, error_regex):
        test_model_cls.model_validate({'a': value})
    else:
      m = test_model_cls.model_validate({'a': value})
      self.assertIsNotNone(m)

  def test_array_bounds_validator_mutually_exclusive_bounds(self):
    with self.assertRaisesRegex(
        ValueError, 'At most one of `gt` and `ge` can be provided.'
    ):
      interpolated_param_2d.array_bounds_validator(gt=0.0, ge=1.0)

    with self.assertRaisesRegex(
        ValueError, 'At most one of `lt` and `le` can be provided.'
    ):
      interpolated_param_2d.array_bounds_validator(lt=0.0, le=1.0)

  def test_validate_array_bounds_mutually_exclusive_bounds(self):
    arr = interpolated_param_2d.TimeVaryingArray.model_validate(
        {0.0: (_RHO_NORM_ARRAY, _VALUES_ARRAY)}
    )
    with self.assertRaisesRegex(
        ValueError, 'At most one of `gt` and `ge` can be provided.'
    ):
      interpolated_param_2d._validate_array_bounds(
          arr, gt=0.0, ge=1.0
      )

    with self.assertRaisesRegex(
        ValueError, 'At most one of `lt` and `le` can be provided.'
    ):
      interpolated_param_2d._validate_array_bounds(
          arr, lt=0.0, le=1.0
      )

  def test_set_grid(self):

    class Test1(config_base.ConfigBase):
      x: float
      y: interpolated_param_2d.TimeVaryingArray

    class Test2(config_base.ConfigBase):
      x: Test1
      y: interpolated_param_2d.TimeVaryingArray
      z: int

    m1 = Test1(
        x=1.0, y=interpolated_param_2d.TimeVaryingArray.model_validate(1.0)
    )
    m2 = Test2(
        x=m1, y=interpolated_param_2d.TimeVaryingArray.model_validate(2.0), z=5
    )
    grid = interpolated_param_2d.Grid1D.uniform_from_n_rho(25)

    with self.subTest('set_grid_success'):
      interpolated_param_2d.set_grid(m2, grid)
      chex.assert_trees_all_equal(m2.x.y.grid.face_centers, grid.face_centers)  # pyrefly: ignore[missing-attribute]
      chex.assert_trees_all_equal(m2.x.y.grid.cell_centers, grid.cell_centers)  # pyrefly: ignore[missing-attribute]
      chex.assert_trees_all_equal(m2.y.grid.face_centers, grid.face_centers)  # pyrefly: ignore[missing-attribute]
      chex.assert_trees_all_equal(m2.y.grid.cell_centers, grid.cell_centers)  # pyrefly: ignore[missing-attribute]

    with self.subTest('set_grid_already_set'):
      with self.assertRaisesRegex(RuntimeError, '`grid` is already set'):
        interpolated_param_2d.set_grid(m2, grid)

    with self.subTest('set_grid_already_set_force'):
      face_centers = grid.face_centers**2
      grid._update_fields({'face_centers': face_centers})
      interpolated_param_2d.set_grid(m2, grid, mode='force')
      chex.assert_trees_all_equal(m2.y.grid.face_centers, grid.face_centers)  # pyrefly: ignore[missing-attribute]
      # Ensure that setting the grid does not re-use the grid object.
      self.assertTrue(m2._has_unique_submodels)

    with self.subTest('set_grid_already_set_relaxed'):
      interpolated_param_2d.set_grid(m2, grid, mode='relaxed')

  def test_test_equality_cached_property(self):
    array_1 = interpolated_param_2d.TimeVaryingArray.model_validate(1.0)
    array_2 = interpolated_param_2d.TimeVaryingArray.model_validate(1.0)

    grid = interpolated_param_2d.Grid1D.uniform_from_n_rho(25)
    interpolated_param_2d.set_grid(array_1, grid)
    interpolated_param_2d.set_grid(array_2, grid)

    # Check that the cached property does not break equality.
    self.assertEqual(array_1, array_2)
    array_1.get_value(t=0.0)
    self.assertEqual(array_1, array_2)

  def test_sorted_keys(self):

    value = xr.DataArray(
        data=np.array([[4.0, 5.0, 6.0], [1.0, 2.0, 3.0]]),
        coords={
            'time': [
                1.0,
                0.0,
            ],
            'rho_norm': [0.25, 0.5, 1.0],
        },
    )
    inter = interpolated_param_2d.TimeVaryingArray.model_validate(value)
    times = list(inter.value.keys())
    self.assertEqual(times, sorted(times))

  def test_time_varying_array_under_jit(self):
    time_rho_interpolated_input = (_RHO_NORM_ARRAY, _VALUES_ARRAY)
    interpolated = interpolated_param_2d.TimeVaryingArray.model_validate(
        time_rho_interpolated_input
    )
    grid = interpolated_param_2d.Grid1D.uniform_from_n_rho(4)
    interpolated_param_2d.set_grid(interpolated, grid=grid)

    @jax.jit
    def f(
        time_varying_array: interpolated_param_2d.TimeVaryingArray,
        t: chex.Numeric,
    ):
      return time_varying_array.get_value(t)

    with self.subTest('jit_result_matches_non_jit'):
      np.testing.assert_allclose(
          f(interpolated, 0.0), interpolated.get_value(t=0.0)
      )
      self.assertEqual(jax_utils.get_number_of_compiles(f), 1)

    with self.subTest('jit_cache_hit_only_once'):
      values_array_new = _VALUES_ARRAY + 1.0
      time_rho_interpolated_input = (_RHO_NORM_ARRAY, values_array_new)
      interpolated_new = interpolated_param_2d.TimeVaryingArray.model_validate(
          time_rho_interpolated_input
      )
      interpolated_param_2d.set_grid(interpolated_new, grid=grid)
      np.testing.assert_allclose(
          f(interpolated_new, 0.0), interpolated_new.get_value(t=0.0)
      )
      self.assertEqual(jax_utils.get_number_of_compiles(f), 1)

    with self.subTest('changing_shape_causes_new_compile'):
      values_array_new = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
      rho_norm_array_new = np.array([0.125, 0.375, 0.625, 0.875, 0.925])
      time_rho_interpolated_input = (rho_norm_array_new, values_array_new)
      interpolated_new_shape = (
          interpolated_param_2d.TimeVaryingArray.model_validate(
              time_rho_interpolated_input
          )
      )
      interpolated_param_2d.set_grid(interpolated_new_shape, grid=grid)
      np.testing.assert_allclose(
          f(interpolated_new_shape, 0.0),
          interpolated_new_shape.get_value(t=0.0),
      )
      self.assertEqual(jax_utils.get_number_of_compiles(f), 2)

  def test_time_varying_array_has_all_cached_interpolated_params(self):
    time_rho_interpolated_input = (_RHO_NORM_ARRAY, _VALUES_ARRAY)
    interpolated = interpolated_param_2d.TimeVaryingArray.model_validate(
        time_rho_interpolated_input
    )
    grid = interpolated_param_2d.Grid1D.uniform_from_n_rho(4)
    interpolated_param_2d.set_grid(interpolated, grid=grid)

    @jax.jit
    def f(
        time_varying_array: interpolated_param_2d.TimeVaryingArray,
        t: chex.Numeric,
    ):
      cell_values = time_varying_array.get_value(t, grid_type='cell')
      face_values = time_varying_array.get_value(t, grid_type='face')
      face_right_values = time_varying_array.get_value(
          t, grid_type='face_right'
      )
      return cell_values, face_values, face_right_values

    cell_values, face_values, face_right_values = f(interpolated, 0.0)
    np.testing.assert_allclose(
        cell_values, interpolated.get_value(t=0.0, grid_type='cell')
    )
    np.testing.assert_allclose(
        face_values, interpolated.get_value(t=0.0, grid_type='face')
    )
    np.testing.assert_allclose(
        face_right_values,
        interpolated.get_value(t=0.0, grid_type='face_right'),
    )

  def test_time_varying_array_update_validations_value_only(self):
    with self.assertRaisesRegex(
        ValueError,
        'Either both or neither of rho_norm and value must be provided.',
    ):
      interpolated_param_2d.TimeVaryingArrayUpdate(
          value=np.array([[1.0]]), rho_norm=None  # pyrefly: ignore[bad-argument-type]
      )

  def test_time_varying_array_update_validations_rhonorm_only(self):
    with self.assertRaisesRegex(
        ValueError,
        'Either both or neither of rho_norm and value must be provided.',
    ):
      interpolated_param_2d.TimeVaryingArrayUpdate(
          value=None, rho_norm=np.array([1.0])  # pyrefly: ignore[bad-argument-type]
      )

  def test_time_varying_array_update_validations_shape_mismatch(self):
    with self.assertRaisesRegex(
        ValueError,
        'rho_norm and value must have the same trailing dimension.',
    ):
      interpolated_param_2d.TimeVaryingArrayUpdate(
          value=np.array([[1.0, 2.0], [3.0, 4.0]]), rho_norm=np.array([1.0])  # pyrefly: ignore[bad-argument-type]
      )

  def test_time_varying_array_update_validations_time_dimension_mismatch(self):
    with self.assertRaisesRegex(
        ValueError,
        'value and time arrays must have same leading dimension.',
    ):
      interpolated_param_2d.TimeVaryingArrayUpdate(
          value=np.array([[1.0, 2.0], [3.0, 4.0]]),  # pyrefly: ignore[bad-argument-type]
          rho_norm=np.array([0.0, 1.0]),  # pyrefly: ignore[bad-argument-type]
          time=np.array([0.0]),  # pyrefly: ignore[bad-argument-type]
      )

  def test_allowed_mix_of_numpy_and_jax_arrays_for_update(self):
    interpolated_param_2d.TimeVaryingArrayUpdate(
        value=jnp.array([[1.0, 2.0], [3.0, 4.0]]),
        rho_norm=np.array([0.0, 1.0]),  # pyrefly: ignore[bad-argument-type]
        time=np.array([0.0, 1.0]),  # pyrefly: ignore[bad-argument-type]
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='update_values',
          new_values=interpolated_param_2d.TimeVaryingArrayUpdate(
              value=np.array([[0.0, 2.0, 4.0], [1.0, 3.0, 5.0]]),  # pyrefly: ignore[bad-argument-type]
              rho_norm=np.array([0.0, 0.5, 1.0]),  # pyrefly: ignore[bad-argument-type]
          ),
          expected_cell_values=np.array([0.5, 1.5, 2.5, 3.5]),
          expected_face_values=np.array([0.0, 1.0, 2.0, 3.0, 4.0]),
          expected_face_right_values=4.0,
      ),
      dict(
          testcase_name='update_time',
          new_values=interpolated_param_2d.TimeVaryingArrayUpdate(
              time=np.array([-1.0, 0.0]),  # pyrefly: ignore[bad-argument-type]
          ),
          # expect to receive the previous t=1 values.
          expected_cell_values=np.array([3.5, 4.5, 5.5, 6.5]),
          expected_face_values=np.array([3.0, 4.0, 5.0, 6.0, 7.0]),
          expected_face_right_values=7.0,
      ),
  )
  def test_update(
      self,
      new_values,
      expected_cell_values,
      expected_face_values,
      expected_face_right_values,
  ):
    time_rho_interpolated_input = (
        np.array([0.0, 1.0]),  # time
        np.array([0.0, 1.0]),  # rho_norm
        np.array([[1.0, 2.0], [3.0, 7.0]]),  # values
    )
    tva = interpolated_param_2d.TimeVaryingArray.model_validate(
        time_rho_interpolated_input
    )
    grid = interpolated_param_2d.Grid1D.uniform_from_n_rho(4)
    interpolated_param_2d.set_grid(tva, grid=grid)

    new_tva = tva.update(new_values)
    self.assertIsNot(tva, new_tva)
    np.testing.assert_allclose(
        new_tva.get_value(0.0, 'cell'), expected_cell_values
    )
    np.testing.assert_allclose(
        new_tva.get_value(0.0, 'face'), expected_face_values
    )
    np.testing.assert_allclose(
        new_tva.get_value(0.0, 'face_right'), expected_face_right_values
    )

  def test_update_under_jit(self):
    time_rho_interpolated_input = (
        np.array([0.0, 1.0]),  # time
        np.array([0.0, 1.0]),  # rho_norm
        np.array([[1.0, 2.0], [3.0, 7.0]]),  # values
    )
    tva = interpolated_param_2d.TimeVaryingArray.model_validate(
        time_rho_interpolated_input
    )
    grid = interpolated_param_2d.Grid1D.uniform_from_n_rho(4)
    interpolated_param_2d.set_grid(tva, grid=grid)

    @jax.jit
    def f(
        base_tva: interpolated_param_2d.TimeVaryingArray,
        replacements: interpolated_param_2d.TimeVaryingArrayUpdate,
        t: chex.Numeric,
    ):
      new_tva = base_tva.update(replacements)
      return (
          new_tva.get_value(t, 'cell'),
          new_tva.get_value(t, 'face'),
          new_tva.get_value(t, 'face_right'),
      )

    new_values = jnp.array(
        [[1.0, 2.0, 3.0, 4.0, 5.0], [6.0, 7.0, 8.0, 9.0, 10.0]]
    )
    new_grid = jnp.linspace(0.0, 1.0, 5)
    replacements = interpolated_param_2d.TimeVaryingArrayUpdate(
        value=new_values,
        rho_norm=new_grid,
    )
    cell, face, face_right = f(tva, replacements, 0.5)
    np.testing.assert_allclose(face, [3.5, 4.5, 5.5, 6.5, 7.5])
    np.testing.assert_allclose(face_right, 7.5)
    np.testing.assert_allclose(cell, [4.0, 5.0, 6.0, 7.0])
    self.assertEqual(jax_utils.get_number_of_compiles(f), 1)

    # second call with same shape
    new_values2 = new_values * 2
    replacements2 = interpolated_param_2d.TimeVaryingArrayUpdate(
        value=new_values2,
        rho_norm=new_grid,
    )
    cell, face, face_right = f(tva, replacements2, 0.5)
    np.testing.assert_allclose(face, [7.0, 9.0, 11.0, 13.0, 15.0])
    np.testing.assert_allclose(face_right, 15.0)
    np.testing.assert_allclose(cell, [8.0, 10.0, 12.0, 14.0])
    self.assertEqual(jax_utils.get_number_of_compiles(f), 1)


class SparseTimeVaryingArrayTest(parameterized.TestCase):

  def test_sparse_points_and_ranges(self):
    data = {0.0: {0.9: 1.5, (0.5, 0.7): 3.0}}
    stva = interpolated_param_2d.SparseTimeVaryingArray.model_validate(data)
    # Cell centers at 0.125, 0.375, 0.625, 0.875
    grid = interpolated_param_2d.Grid1D.uniform_from_n_rho(4)
    interpolated_param_2d.set_grid(stva, grid=grid)

    # 0.9 is closest to 0.875 (idx 3).
    # (0.5, 0.7) covers 0.625 (idx 2).
    expected = np.array([0.0, 0.0, 3.0, 1.5])
    np.testing.assert_allclose(stva.get_value(0.0), expected)

  def test_sparse_profile_in_range(self):
    data = {0.0: {(0.5, 0.7): {0.5: 1.0, 0.7: 2.0}}}
    stva = interpolated_param_2d.SparseTimeVaryingArray.model_validate(data)
    # Cell centers at 0.125, 0.375, 0.625, 0.875
    grid = interpolated_param_2d.Grid1D.uniform_from_n_rho(4)
    interpolated_param_2d.set_grid(stva, grid=grid)

    # (0.5, 0.7) covers 0.625 (idx 2).
    # Value at 0.625 is interpolated between (0.5, 1.0) and (0.7, 2.0).
    expected = np.array([0.0, 0.0, 1.625, 0.0])
    np.testing.assert_allclose(stva.get_value(0.0), expected)

  def test_sparse_profile_in_range_multi_time(self):
    data = {
        0.0: {(0.5, 0.7): {0.5: 1.0, 0.7: 2.0}},
        1.0: {(0.5, 0.7): {0.5: 2.0, 0.7: 4.0}},
    }
    stva = interpolated_param_2d.SparseTimeVaryingArray.model_validate(data)
    grid = interpolated_param_2d.Grid1D.uniform_from_n_rho(4)
    interpolated_param_2d.set_grid(stva, grid=grid)

    expected_t0 = np.array([0.0, 0.0, 1.625, 0.0])
    expected_t1 = np.array([0.0, 0.0, 3.25, 0.0])
    expected_t05 = np.array([0.0, 0.0, 2.4375, 0.0])

    np.testing.assert_allclose(stva.get_value(0.0), expected_t0)
    np.testing.assert_allclose(stva.get_value(1.0), expected_t1)
    np.testing.assert_allclose(stva.get_value(0.5), expected_t05)

  def test_sparse_time_varying_array_under_jit(self):
    data = {
        0.0: {
            0.9: 1.5,
            (0.5, 0.7): {0.5: 1.0, 0.7: 2.0},
        }
    }
    stva = interpolated_param_2d.SparseTimeVaryingArray.model_validate(data)
    grid = interpolated_param_2d.Grid1D.uniform_from_n_rho(4)
    interpolated_param_2d.set_grid(stva, grid=grid)

    @jax.jit
    def f(
        stva_model: interpolated_param_2d.SparseTimeVaryingArray,
        t: chex.Numeric,
    ):
      return stva_model.get_value(t)

    with self.subTest('jit_result_matches_non_jit'):
      np.testing.assert_allclose(f(stva, 0.0), stva.get_value(t=0.0))
      self.assertEqual(jax_utils.get_number_of_compiles(f), 1)

    with self.subTest('jit_cache_hit_only_once'):
      # Create a new instance with different values but same structure
      data_new = {
          0.0: {
              0.9: 2.5,
              (0.5, 0.7): {0.5: 2.0, 0.7: 4.0},
          }
      }
      stva_new = interpolated_param_2d.SparseTimeVaryingArray.model_validate(
          data_new
      )
      interpolated_param_2d.set_grid(stva_new, grid=grid)

      np.testing.assert_allclose(f(stva_new, 0.0), stva_new.get_value(t=0.0))
      self.assertEqual(jax_utils.get_number_of_compiles(f), 1)

  def test_sparse_overlapping_locations(self):
    with self.assertRaisesRegex(ValueError, 'Overlapping locations'):
      interpolated_param_2d.SparseTimeVaryingArray.model_validate(
          {
              0.0: {
                  (0.1, 0.5): 1.0,
                  (0.4, 0.6): 2.0,
              }
          }
      )

    with self.assertRaisesRegex(ValueError, 'Overlapping locations'):
      interpolated_param_2d.SparseTimeVaryingArray.model_validate(
          {
              0.0: {
                  (0.1, 0.5): 1.0,
                  0.3: 2.0,
              }
          }
      )

    with self.assertRaisesRegex(ValueError, 'Overlapping locations'):
      interpolated_param_2d.SparseTimeVaryingArray.model_validate(
          {
              0.0: {
                  0.3: 1.0,
                  (0.1, 0.5): 2.0,
              }
          }
      )

    with self.assertRaisesRegex(ValueError, 'Overlapping locations'):
      interpolated_param_2d.SparseTimeVaryingArray.model_validate({
          0.0: {
              (0.1, 0.3): 1.0,
          },
          1.0: {
              (0.1, 0.5): 1.0,
              (0.4, 0.6): 2.0,
          },
      })

  @parameterized.parameters(
      ('STEP', 'piecewise_linear'),
      ('PIECEWISE_LINEAR', 'piecewise_linear'),
      ('piecewise_linear', 'STEP'),
      ('piecewise_linear', 'PIECEWISE_LINEAR'),
  )
  def test_rejects_uppercase_interpolation_mode(
      self, time_mode: str, rho_mode: str
  ):
    with self.assertRaises(pydantic.ValidationError):
      interpolated_param_2d.TimeVaryingArray.model_validate((
          {0.0: {0.0: 1.0, 1.0: 2.0}},
          {
              TIME_INTERPOLATION_MODE: time_mode,
              RHO_INTERPOLATION_MODE: rho_mode,
          },
      ))


class Grid1DTest(parameterized.TestCase):

  @parameterized.parameters(4, 10)
  def test_uniform_from_n_rho_matches_get_face_centers(self, n_rho: int):
    grid = interpolated_param_2d.Grid1D.uniform_from_n_rho(n_rho)
    self.assertEqual(grid.nx, n_rho)
    np.testing.assert_allclose(
        grid.face_centers, interpolated_param_2d.get_face_centers(n_rho)
    )

  def test_uniform_from_n_rho_less_than_four_raises(self):
    with self.assertRaises(pydantic.ValidationError):
      interpolated_param_2d.Grid1D.uniform_from_n_rho(3)

  def test_from_dict_does_not_mutate_caller_dict(self):
    data = {'nx': 5}
    grid = interpolated_param_2d.Grid1D.from_dict(data)
    self.assertEqual(grid.nx, 5)
    self.assertEqual(data, {'nx': 5})

  def test_cell_widths_inside_jit_does_not_leak_tracers(self):
    face_centers = np.array([0.0, 0.1, 0.3, 0.6, 1.0])
    expected_widths = np.array([0.1, 0.2, 0.3, 0.4])

    with self.subTest('static_aux_data_in_time_varying_array'):
      tva = interpolated_param_2d.TimeVaryingArray.model_validate(
          (_RHO_NORM_ARRAY, _VALUES_ARRAY)
      )
      interpolated_param_2d.set_grid(
          tva, grid=interpolated_param_2d.Grid1D(face_centers=face_centers)
      )

      @jax.jit
      def get_widths(
          arr: interpolated_param_2d.TimeVaryingArray,
      ) -> jax.Array:
        assert arr.grid is not None
        return arr.grid.cell_widths

      np.testing.assert_allclose(get_widths(tva), expected_widths)
      assert tva.grid is not None
      self.assertNotIsInstance(tva.grid.cell_widths, jax.core.Tracer)
      np.testing.assert_allclose(tva.grid.cell_widths, expected_widths)
      np.testing.assert_allclose(
          jax.jit(lambda x: x + tva.grid.cell_widths)(jnp.ones(4)),
          1.0 + expected_widths,
      )

    with self.subTest('closed_over_grid_and_time_varying_array'):
      closed_grid = interpolated_param_2d.Grid1D(face_centers=face_centers)
      closed_tva = interpolated_param_2d.TimeVaryingArray.model_validate(
          (_RHO_NORM_ARRAY, _VALUES_ARRAY)
      )
      interpolated_param_2d.set_grid(closed_tva, grid=closed_grid)

      @jax.jit
      def eval_closed_over(t: jax.Array):
        return (
            closed_grid.cell_widths,
            closed_tva.get_value(t, grid_type='cell'),
            closed_tva.get_value(t, grid_type='face'),
            closed_tva.get_value(t, grid_type='face_right'),
        )

      widths, cell, face, face_right = eval_closed_over(jnp.asarray(0.0))
      self.assertNotIsInstance(closed_grid.cell_widths, jax.core.Tracer)
      np.testing.assert_allclose(widths, expected_widths)
      np.testing.assert_allclose(
          cell, closed_tva.get_value(0.0, grid_type='cell')
      )
      np.testing.assert_allclose(
          face, closed_tva.get_value(0.0, grid_type='face')
      )
      np.testing.assert_allclose(
          face_right, closed_tva.get_value(0.0, grid_type='face_right')
      )

    with self.subTest('sparse_time_varying_array_aux_data_and_closed_over'):
      sparse = interpolated_param_2d.SparseTimeVaryingArray.model_validate(
          {0.0: {(0.2, 0.8): 1.5}, 1.0: {(0.2, 0.8): 2.5}}
      )
      interpolated_param_2d.set_grid(
          sparse, grid=interpolated_param_2d.Grid1D(face_centers=face_centers)
      )

      @jax.jit
      def eval_sparse(
          arr: interpolated_param_2d.SparseTimeVaryingArray, t: jax.Array
      ):
        assert arr.grid is not None
        assert sparse.grid is not None
        return (
            arr.grid.cell_widths,
            sparse.grid.cell_widths,
            arr.get_value(t, grid_type='cell'),
            sparse.get_value(t, grid_type='face'),
        )

      traced_w, closed_w, sparse_cell, sparse_face = eval_sparse(
          sparse, jnp.asarray(0.5)
      )
      assert sparse.grid is not None
      self.assertNotIsInstance(sparse.grid.cell_widths, jax.core.Tracer)
      np.testing.assert_allclose(traced_w, expected_widths)
      np.testing.assert_allclose(closed_w, expected_widths)
      np.testing.assert_allclose(
          sparse_cell, sparse.get_value(0.5, grid_type='cell')
      )
      np.testing.assert_allclose(
          sparse_face, sparse.get_value(0.5, grid_type='face')
      )

    with self.subTest('traced_grid_argument'):
      traced_grid = interpolated_param_2d.Grid1D(face_centers=face_centers)
      np.testing.assert_allclose(
          jax.jit(lambda g: g.cell_widths)(traced_grid), expected_widths
      )


if __name__ == '__main__':
  absltest.main()
