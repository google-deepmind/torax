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

"""Unit tests for the `torax.torax_pydantic.config_base` module."""

import functools
from typing import Annotated, Any, Literal

from absl.testing import absltest
from absl.testing import parameterized
import jax
import pydantic
from torax._src.torax_pydantic import config_base
from torax._src.torax_pydantic import torax_pydantic


class PydanticBaseTest(parameterized.TestCase):

  def test_config_base_frozen(self):

    class TestModel(config_base.ConfigBase):
      x: float
      y: float

    m = TestModel(y=4.0, x=2.0)

    with self.subTest('frozen_model_cannot_be_updated'):
      with self.assertRaises(ValueError):
        m.x = 2.0  # pyrefly: ignore[read-only]

  def test_config_base_jax_pytree(self):

    class TestModel1(config_base.ConfigBase):
      name: Annotated[str, config_base.JAX_STATIC]
      y: float

    class TestModel2(config_base.ConfigBase):
      name: Annotated[
          str, 'distractor_1', config_base.JAX_STATIC, 'distractor_2'
      ]
      y: TestModel1
      z: float

    m = TestModel2(name='test2', y=TestModel1(name='test1', y=2.0), z=3.0)

    with self.subTest('flatten'):
      flat_dynamic, tree_struct = jax.tree.flatten(m)
      self.assertListEqual(flat_dynamic, [m.y.y, m.z])
      m_unflattened = jax.tree.unflatten(tree_struct, flat_dynamic)
      self.assertEqual(m_unflattened, m)

    with self.subTest('map_pytree'):
      m2 = jax.tree_util.tree_map(lambda x: x**2, m)

      self.assertEqual(m2.z, m.z**2)
      self.assertEqual(m2.y.y, m.y.y**2)

    # This would fail if data.name was not correctly marked as static, as it
    # is both an invalid JAX input type (string) and is used in control-flow.
    @jax.jit
    def f(data):
      if data.name == 'test2':
        return data.y.y * data.z
      else:
        return data.y.y + data.z

    with self.subTest('jit_works'):
      self.assertEqual(f(m), m.y.y * m.z)

  def test_model_field_metadata(self):

    class TestModel(config_base.ConfigBase):
      x: torax_pydantic.Second
      y: Annotated[
          torax_pydantic.Meter, 'other_metadata', config_base.TIME_INVARIANT
      ]
      z: Annotated[
          Annotated[
              torax_pydantic.OpenUnitInterval, config_base.TIME_INVARIANT
          ],
          'other_metadata',
      ]

    m = TestModel(x=2.0, y=4.0, z=0.1)

    with self.subTest('time_invariant_fields'):
      self.assertEqual(('y', 'z'), m.time_invariant_fields())

    with self.subTest('invalid_meter'):
      with self.assertRaises(ValueError):
        TestModel(x=2.0, y=-4.0, z=0.1)

    with self.subTest('invalid_open_unit_interval'):
      with self.assertRaises(ValueError):
        TestModel(x=2.0, y=4.0, z=1.0)

  def test_nested_model_graph(self):

    class Test1(config_base.ConfigBase):
      x: bool = False

    class Test2(config_base.ConfigBase):
      x: dict[str, Any]
      y: int
      z: list[tuple[Test1, Test1, int]]

    class Test3(config_base.ConfigBase):
      x: tuple[Test1, Test2, Test1]
      y: dict[str, int]

    t1 = Test1(x=True)
    t2 = Test2(x=dict(t1=Test1(), t2='dd'), y=2, z=[(Test1(), Test1(), 34)])
    t3 = Test3(x=(t1, t2, Test1()), y={'test': 2})

    model_tree_1 = t1.tree_build()
    model_tree_2 = t2.tree_build()
    model_tree_3 = t3.tree_build()

    with self.subTest('tree_size'):
      self.assertEqual(model_tree_1.size(), 1)
      self.assertEqual(model_tree_2.size(), 4)
      self.assertEqual(model_tree_3.size(), 7)

    with self.subTest('tree_consistency_get_submodels'):
      self.assertTrue(model_tree_3.size(), len(t3.submodels))

    with self.subTest('tree_depth'):
      self.assertEqual(model_tree_1.depth(), 0)
      self.assertEqual(model_tree_2.depth(), 1)
      self.assertEqual(model_tree_3.depth(), 2)

    with self.subTest('tree_depth'):
      self.assertEqual(model_tree_1.depth(), 0)
      self.assertEqual(model_tree_2.depth(), 1)
      self.assertEqual(model_tree_3.depth(), 2)

    # Test that data is correctly associated with nodes.
    with self.subTest('tree_3_leaves'):
      leaves = model_tree_3.leaves()
      self.assertLen(leaves, 5)
      leaf_ids = set(id(l.data) for l in leaves)
      leaf_ids_expected = {
          id(t1),
          id(t3.x[2]),
          id(t2.x['t1']),
          id(t2.z[0][0]),
          id(t2.z[0][1]),
      }
      self.assertEqual(leaf_ids, leaf_ids_expected)

    with self.subTest('tree_json'):
      json_1 = '"Test1"'
      json_2 = '{"Test2": {"children": ["Test1", "Test1", "Test1"]}}'
      json_3 = (
          '{"Test3": {"children": ["Test1", "Test1", {"Test2": {"children":'
          ' ["Test1", "Test1", "Test1"]}}]}}'
      )

      self.assertEqual(model_tree_1.to_json(), json_1)
      self.assertEqual(model_tree_2.to_json(), json_2)
      self.assertEqual(model_tree_3.to_json(), json_3)

  def test_nested_model_non_unique_submodels(self):

    class Test1(config_base.ConfigBase):
      x: bool = False

    class Test2(config_base.ConfigBase):
      x: Test1
      y: Test1

    t1 = Test1(x=True)
    t2 = Test2(x=t1, y=t1)

    with self.assertRaisesRegex(ValueError, 'model with non-unique submodels'):
      t2.tree_build()

  def test_update_fields(self):
    class Test1(config_base.ConfigBase):
      x: float

      @functools.cached_property
      def get_x(self):
        return self.x

    class Test2(config_base.ConfigBase):
      x: pydantic.PositiveFloat
      y: Test1
      z: Test1

      @functools.cached_property
      def get_yx(self):
        return self.y.x

    class Test3(config_base.ConfigBase):
      x: Test1
      y: Test2

      @functools.cached_property
      def get_square(self):
        return self.x.x**2

    class Test4(config_base.ConfigBase):
      x: Test1
      y: Test2
      z: Test3

      @functools.cached_property
      def get_yyx(self):
        return self.y.y.x

    x_ref = 4.0
    model_2 = Test2(x=0.1, y=Test1(x=x_ref), z=Test1(x=-1.0))
    model_3 = Test3(
        x=Test1(x=0.3),
        y=Test2(x=0.4, y=Test1(x=5.0), z=Test1(x=-4.0)),
    )
    model = Test4(x=Test1(x=1.0), y=model_2, z=model_3)

    with self.subTest('model_3_cache'):
      self.assertNotIn('get_square', model.z.__dict__)
      self.assertEqual(model.z.get_square, model.z.x.x**2)
      self.assertIn('get_square', model.z.__dict__)

    with self.subTest('check_getters_correct'):
      # This also sets the cache.
      self.assertEqual(model.y.y.get_x, x_ref)
      self.assertEqual(model.y.get_yx, x_ref)
      self.assertEqual(model.get_yyx, x_ref)

    new_x = 99.0
    model._update_fields({'y.y.x': new_x})

    with self.subTest('check_cache_invalidated'):
      self.assertEqual(model.y.y.x, new_x)
      self.assertEqual(model.y.y.get_x, new_x)
      self.assertEqual(model.y.get_yx, new_x)
      self.assertEqual(model.get_yyx, new_x)

    # The field update should not have invalidated the cache of Test3.
    with self.subTest('check_test_3_cache_not_invalidated'):
      self.assertIn('get_square', Test3.__dict__)

    with self.subTest('updates_trigger_validation'):
      with self.assertRaises(pydantic.ValidationError):
        model_2._update_fields({'x': -1.0})

    with self.subTest('invalid_path'):
      with self.assertRaisesRegex(
          ValueError,
          'The path x.zz does not refer to a field of a Pydantic'
          ' ConfigBase model',
      ):
        model._update_fields({'x.zz': -1.0})

  def test_update_fields_dict(self):
    class Test1(config_base.ConfigBase):
      x: float

    class Test2(config_base.ConfigBase):
      y: dict[str, dict[str, Test1]]

    model_1 = Test1(x=1.0)
    model = Test2(y={'test1': {'test2': model_1}})
    new_val = 9.0
    model._update_fields({'y.test1.test2.x': new_val})
    self.assertEqual(model.y['test1']['test2'].x, new_val)

  def test_unique_submodels(self):
    class Test1(config_base.ConfigBase):
      x: float

    class Test2(config_base.ConfigBase):
      x: list[Test1]
      y: float
      z: Test1

    t1_1 = Test1(x=1.0)
    t1_2 = Test1(x=2.0)
    t2 = Test2(x=[t1_1, t1_2], y=3.0, z=t1_2)

    with self.subTest('number_of_submodels'):
      self.assertLen(t2.submodels, 4)

    with self.subTest('unique_submodels'):
      submodels_set = set(id(m) for m in t2.submodels)
      self.assertSetEqual(submodels_set, {id(t2), id(t1_2), id(t1_1)})

  def test_update_fields_conform(self):
    class Test1(config_base.ConfigBase):
      x: float
      y: float

      @pydantic.model_validator(mode='before')
      @classmethod
      def conform_string(cls, data: Any) -> Any:
        if isinstance(data, dict):
          return data
        x, y = data.split(';')
        return dict(x=float(x), y=float(y))

    class Test2(config_base.ConfigBase):
      x: dict[int, Test1]
      y: Test1

    t = Test2(x={1: Test1(x=1.0, y=2.0)}, y=Test1(x=3.0, y=4.0))
    t._update_fields({'x': {1: '10.;11.0'}, 'y': Test1(x=12.0, y=13.0)})

    self.assertEqual(t.x[1].x, 10.0)
    self.assertEqual(t.x[1].y, 11.0)
    self.assertEqual(t.y.x, 12.0)
    self.assertEqual(t.y.y, 13.0)

  def test_cached_property_submodules(self):

    class TestModel1(config_base.ConfigBase):
      x: float
      y: float

    class TestModel2(config_base.ConfigBase):
      x: float
      y: float

      @functools.cached_property
      def get_model_1(self) -> TestModel1:
        return TestModel1(x=self.x, y=self.y)

    model = TestModel2(x=2.0, y=4.0)
    ids_before = tuple(id(m) for m in model.submodels)
    model.get_model_1  # pylint: disable=pointless-statement
    ids_after = tuple(id(m) for m in model.submodels)

    with self.subTest('submodels_unchanged_cached_property_called'):
      self.assertTupleEqual(ids_before, ids_after)

    with self.subTest('update_cached_property_raises_error'):
      with self.assertRaisesRegex(
          ValueError,
          'The path get_model_1 does not refer to a field of a Pydantic'
          ' ConfigBase model',
      ):
        model._update_fields({'get_model_1': TestModel1(x=1.0, y=2.0)})

      with self.assertRaisesRegex(
          ValueError,
          'The path get_model_1 does not refer to a field of a Pydantic'
          ' ConfigBase model',
      ):
        model._update_fields({'get_model_1.x': 2.3})

  def test_update_multiple_fields(self):

    class Test1(config_base.ConfigBase):
      a: float

    class Test2(config_base.ConfigBase):
      a: Test1
      b: float
      c: float

      @pydantic.model_validator(mode='after')
      def validator(self):
        if self.a.a > self.b:
          raise ValueError('a is greater than b')
        if self.b > self.c:
          raise ValueError('b is greater than c')
        return self

    a = 1.0
    b = 2.0
    c = 3.0
    m = Test2(a=Test1(a=a), b=b, c=c)

    with self.subTest('invalid_update_raises_error'):
      with self.assertRaises(pydantic.ValidationError):
        m._update_fields({'a.a': 10.0})

    # TODO(b/421888060): enable this test once the bug is fixed.
    # with self.subTest('invalid_update_leaves_model_unchanged'):
    #   self.assertEqual(m.a.a, a)

    with self.subTest('valid_update_updates_model'):
      a_new = 10.0
      b_new = 11.0
      c_new = 12.0
      m._update_fields({'a.a': a_new, 'b': b_new, 'c': c_new})
      self.assertEqual(m.a.a, a_new)
      self.assertEqual(m.b, b_new)
      self.assertEqual(m.c, c_new)

  @parameterized.named_parameters(
      dict(testcase_name='shallow', deep=False),
      dict(testcase_name='deep', deep=True),
  )
  def test_model_copy_clears_cached_properties(self, deep: bool):
    class TestModel(config_base.ConfigBase):
      x: float

      @functools.cached_property
      def doubled(self) -> float:
        return 2.0 * self.x

    original = TestModel(x=3.0)
    self.assertEqual(original.doubled, 6.0)
    self.assertIn('doubled', original.__dict__)

    copied = original.model_copy(update={'x': 5.0}, deep=deep)
    self.assertNotIn('doubled', copied.__dict__)
    self.assertEqual(copied.doubled, 10.0)
    self.assertEqual(original.doubled, 6.0)

  def test_model_copy_cached_property_supports_jax_ad(self):
    class TestModel(config_base.ConfigBase):
      x: float

      @functools.cached_property
      def squared(self):
        return self.x**2

    model = TestModel(x=3.0)
    # Warm cache before AD so a stale copied cache would give zero derivative.
    self.assertEqual(model.squared, 9.0)

    def eval_squared(x_val):
      return model.model_copy(update={'x': x_val}).squared

    _, tangent = jax.jvp(eval_squared, (3.0,), (1.0,))
    self.assertAlmostEqual(float(tangent), 6.0)
    self.assertAlmostEqual(float(jax.jit(jax.grad(eval_squared))(3.0)), 6.0)

  def test_update_fields_default_discriminator_value(self):
    class VariantA(config_base.ConfigBase):
      kind: Annotated[Literal['a'], config_base.JAX_STATIC] = 'a'
      x: float = 1.0

    class VariantB(config_base.ConfigBase):
      kind: Annotated[Literal['b'], config_base.JAX_STATIC] = 'b'
      y: float = 2.0

    class Container(config_base.ConfigBase):
      item: VariantA | VariantB | None = pydantic.Field(
          default=None,
          discriminator='kind',
          json_schema_extra={'default_discriminator_value': 'a'},
      )

    m = Container()
    m._update_fields({'item': {'x': 5.0}})
    assert isinstance(m.item, VariantA)
    self.assertEqual(m.item.x, 5.0)


if __name__ == '__main__':
  absltest.main()
