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

import dataclasses
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import numpy as jnp
import numpy as np
import pydantic
from torax._src import jax_utils
from torax._src.config import runtime_params as runtime_params_lib
from torax._src.core_profiles import core_profiles as core_profiles_lib
from torax._src.geometry import circular_geometry
from torax._src.mhd import runtime_params as mhd_runtime_params
from torax._src.mhd.sawtooth.discrete import prescribed_trigger
from torax._src.mhd.sawtooth.discrete import runtime_params as sawtooth_runtime_params
from torax._src.test_utils import core_profile_helpers

jax_utils.set_jax_precision()

_NRHO = 20
_Q_WITH_Q1 = 0.8 + np.linspace(0.0, 1.0, _NRHO + 1)


class PrescribedTriggerTest(parameterized.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.geo = (
        circular_geometry.CircularConfig(n_rho=_NRHO)
        .build_runtime_params(0.0)
        .geometry
    )
    cls.trigger = prescribed_trigger.PrescribedTrigger()

  def _get_core_profiles(
      self, q_face: np.ndarray
  ) -> core_profiles_lib.CoreProfiles:
    core_profiles = core_profile_helpers.make_zero_core_profiles(self.geo)
    return dataclasses.replace(
        core_profiles,
        poloidal_flux=dataclasses.replace(
            core_profiles.poloidal_flux,
            q_face=jnp.asarray(q_face, dtype=jax_utils.get_dtype()),
        ),
    )

  def _make_runtime_params(
      self,
      t: float,
      crash_times: tuple[float, ...] | list[float],
      minimum_radius: float = 0.05,
  ) -> runtime_params_lib.RuntimeParams:
    dtype = jax_utils.get_dtype()
    trigger_params = prescribed_trigger.RuntimeParams(
        minimum_radius=jnp.asarray(minimum_radius, dtype=dtype),
        crash_times=jnp.asarray(crash_times, dtype=dtype),
    )
    return mock.create_autospec(
        runtime_params_lib.RuntimeParams,
        instance=True,
        t=jnp.asarray(t, dtype=dtype),
        mhd=mhd_runtime_params.RuntimeParams(
            discrete_sawtooth=mock.create_autospec(
                sawtooth_runtime_params.RuntimeParams,
                instance=True,
                trigger_params=trigger_params,
            )
        ),
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='within_tolerance_with_q1',
          t=0.5 - 5e-8,
          crash_times=[0.5, 1.0],
          expected_trigger=True,
      ),
      dict(
          testcase_name='outside_tolerance',
          t=0.5 - 1e-5,
          crash_times=[0.5, 1.0],
          expected_trigger=False,
      ),
      dict(
          testcase_name='q1_below_minimum_radius_skips_crash',
          t=0.5,
          crash_times=[0.5, 1.0],
          q_profile=0.9 + np.linspace(0.0, 1.0, _NRHO + 1) ** 2,
          minimum_radius=0.4,
          expected_trigger=False,
      ),
  )
  def test_trigger_conditions(
      self,
      t: float,
      crash_times: list[float],
      expected_trigger: bool,
      q_profile: np.ndarray = _Q_WITH_Q1,
      minimum_radius: float = 0.05,
  ):
    core_profiles = self._get_core_profiles(q_profile)
    params = self._make_runtime_params(
        t=t, crash_times=crash_times, minimum_radius=minimum_radius
    )
    triggered, _ = self.trigger(params, self.geo, core_profiles)
    self.assertEqual(bool(triggered), expected_trigger)

  @parameterized.named_parameters(
      dict(
          testcase_name='before_first_crash',
          t=0.2,
          crash_times=[0.5, 1.0],
          expected_dt=0.3,
      ),
      dict(
          testcase_name='within_tolerance_advances_to_next',
          t=0.5 - 5e-8,
          crash_times=[0.5, 1.0],
          expected_dt=0.5 + 5e-8,
      ),
      dict(
          testcase_name='at_last_crash_returns_inf',
          t=1.0,
          crash_times=[0.5, 1.0],
          expected_dt=np.inf,
      ),
      dict(
          testcase_name='empty_crash_times_returns_inf',
          t=0.5,
          crash_times=[],
          expected_dt=np.inf,
      ),
  )
  def test_time_step_constraint(
      self,
      t: float,
      crash_times: list[float],
      expected_dt: float,
  ):
    params = self._make_runtime_params(t=t, crash_times=crash_times)
    core_profiles = self._get_core_profiles(_Q_WITH_Q1)
    constraint = self.trigger.time_step_constraint(
        params, self.geo, core_profiles
    )
    self.assertTrue(np.isinf(float(constraint.transient_dt_cap)))
    atol = 1e-6 if jax_utils.get_dtype() == jnp.float32 else 1e-12
    np.testing.assert_allclose(
        float(constraint.next_event_dt), expected_dt, rtol=0.0, atol=atol
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='list_sorted',
          crash_times=[0.9, 0.2, 0.5],
          expected=[0.2, 0.5, 0.9],
      ),
      dict(
          testcase_name='tuple_ints',
          crash_times=(3, 1, 2),
          expected=[1.0, 2.0, 3.0],
      ),
      dict(
          testcase_name='numpy_array',
          crash_times=np.array([0.8, 0.3]),
          expected=[0.3, 0.8],
      ),
      dict(
          testcase_name='empty_list',
          crash_times=[],
          expected=[],
      ),
  )
  def test_config_coerces_and_sorts_crash_times(
      self, crash_times, expected: list[float]
  ):
    cfg = prescribed_trigger.PrescribedTriggerConfig(crash_times=crash_times)
    self.assertIsInstance(cfg.crash_times, np.ndarray)
    np.testing.assert_array_equal(
        cfg.crash_times,
        np.array(expected, dtype=jax_utils.get_np_dtype()),
        strict=True,
    )

  def test_config_default_crash_times_is_empty_array(self):
    cfg = prescribed_trigger.PrescribedTriggerConfig()
    self.assertIsInstance(cfg.crash_times, np.ndarray)
    np.testing.assert_array_equal(
        cfg.crash_times,
        np.empty(0, dtype=jax_utils.get_np_dtype()),
        strict=True,
    )

  def test_config_accepts_jax_array_crash_times(self):
    cfg = prescribed_trigger.PrescribedTriggerConfig(
        crash_times=jnp.array([0.9, 0.2, 0.5])
    )
    self.assertIsInstance(cfg.crash_times, np.ndarray)
    np.testing.assert_array_equal(
        cfg.crash_times,
        np.array([0.2, 0.5, 0.9], dtype=jax_utils.get_np_dtype()),
        strict=True,
    )

  @parameterized.named_parameters(
      dict(testcase_name='nan', bad_value=[0.5, np.nan]),
      dict(testcase_name='inf', bad_value=[0.5, np.inf]),
      dict(testcase_name='scalar', bad_value=0.5),
      dict(testcase_name='2d_array', bad_value=[[0.1, 0.2]]),
      dict(testcase_name='string', bad_value='0.5'),
      dict(testcase_name='booleans', bad_value=[True, False]),
      dict(testcase_name='string_elements', bad_value=['0.5', '1.0']),
  )
  def test_config_rejects_invalid_crash_times(self, bad_value):
    with self.assertRaisesRegex(pydantic.ValidationError, 'crash_times'):
      prescribed_trigger.PrescribedTriggerConfig(crash_times=bad_value)

  def test_config_equality_and_serialization_round_trip(self):
    cfg = prescribed_trigger.PrescribedTriggerConfig(
        crash_times=[0.9, 0.2, 0.5]
    )
    same = prescribed_trigger.PrescribedTriggerConfig(
        crash_times=np.array([0.2, 0.5, 0.9])
    )
    different = prescribed_trigger.PrescribedTriggerConfig(
        crash_times=[0.2, 0.5]
    )
    self.assertEqual(cfg, same)
    self.assertNotEqual(cfg, different)
    self.assertEqual(
        prescribed_trigger.PrescribedTriggerConfig.from_dict(cfg.to_dict()),
        cfg,
    )
    self.assertEqual(
        prescribed_trigger.PrescribedTriggerConfig.model_validate_json(
            cfg.model_dump_json()
        ),
        cfg,
    )

  def test_config_pytree_single_array_leaf_and_jit_runtime_params(self):
    cfg_small = prescribed_trigger.PrescribedTriggerConfig(
        crash_times=[0.2, 0.5]
    )
    cfg_large = prescribed_trigger.PrescribedTriggerConfig(
        crash_times=[0.1, 0.2, 0.3, 0.4, 0.5]
    )
    self.assertLen(
        jax.tree_util.tree_leaves(cfg_large),
        len(jax.tree_util.tree_leaves(cfg_small)),
    )
    params = jax.jit(
        prescribed_trigger.PrescribedTriggerConfig.build_runtime_params
    )(cfg_small, jnp.asarray(0.0, dtype=jax_utils.get_dtype()))
    np.testing.assert_array_equal(
        np.asarray(params.crash_times),
        np.array([0.2, 0.5], dtype=jax_utils.get_np_dtype()),
        strict=True,
    )


if __name__ == '__main__':
  absltest.main()
