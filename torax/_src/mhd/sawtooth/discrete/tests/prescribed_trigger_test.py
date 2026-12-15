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

jax.config.update('jax_enable_x64', jax_utils.get_dtype() == jnp.float64)

_NRHO = 20
_Q_WITH_Q1 = 0.8 + np.linspace(0.0, 1.0, _NRHO + 1)
_Q_NO_Q1 = np.linspace(1.1, 3.0, _NRHO + 1)


class PrescribedTriggerTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.geo = (
        circular_geometry.CircularConfig(n_rho=_NRHO)
        .build_runtime_params(0.0)
        .geometry
    )
    self.trigger = prescribed_trigger.PrescribedTrigger()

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
      tolerance: float = 1e-7,
      t_dtype: jax.typing.DTypeLike | None = None,
  ) -> runtime_params_lib.RuntimeParams:
    dtype = jax_utils.get_dtype() if t_dtype is None else t_dtype
    trigger_params = prescribed_trigger.RuntimeParams(
        minimum_radius=jnp.asarray(minimum_radius, dtype=dtype),
        crash_times=jnp.asarray(crash_times, dtype=dtype),
        tolerance=jnp.asarray(tolerance, dtype=dtype),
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
          q_profile=_Q_WITH_Q1,
          expected_trigger=True,
      ),
      dict(
          testcase_name='outside_tolerance',
          t=0.5 - 1e-5,
          crash_times=[0.5, 1.0],
          q_profile=_Q_WITH_Q1,
          expected_trigger=False,
      ),
      dict(
          testcase_name='q_always_above_1_skips_crash',
          t=0.5,
          crash_times=[0.5, 1.0],
          q_profile=_Q_NO_Q1,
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
      dict(
          testcase_name='empty_crash_times',
          t=0.5,
          crash_times=[],
          q_profile=_Q_WITH_Q1,
          expected_trigger=False,
      ),
  )
  def test_trigger_conditions(
      self,
      t: float,
      crash_times: list[float],
      q_profile: np.ndarray,
      expected_trigger: bool,
      minimum_radius: float = 0.05,
  ):
    core_profiles = self._get_core_profiles(q_profile)
    params = self._make_runtime_params(
        t=t, crash_times=crash_times, minimum_radius=minimum_radius
    )
    triggered, rho_norm_q1 = self.trigger(params, self.geo, core_profiles)
    self.assertEqual(bool(triggered), expected_trigger)
    self.assertTrue(np.isfinite(float(rho_norm_q1)))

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
    dt_next = float(constraint.next_event_dt)
    if np.isinf(expected_dt):
      self.assertTrue(np.isinf(dt_next))
    else:
      atol = 1e-6 if jax_utils.get_dtype() == jnp.float32 else 1e-12
      np.testing.assert_allclose(dt_next, expected_dt, rtol=0.0, atol=atol)

  def test_config_roundtrip(self):
    cfg = prescribed_trigger.PrescribedTriggerConfig.from_dict(
        {'crash_times': np.array([0.2, 0.5, 0.9])}
    )
    self.assertEqual(
        cfg,
        prescribed_trigger.PrescribedTriggerConfig.from_dict(cfg.to_dict()),
    )
    self.assertEqual(
        cfg,
        prescribed_trigger.PrescribedTriggerConfig.model_validate_json(
            cfg.model_dump_json()
        ),
    )

  @parameterized.named_parameters(
      dict(testcase_name='unsorted', kwargs={'crash_times': [0.5, 0.2]}),
      dict(testcase_name='duplicate', kwargs={'crash_times': [0.5, 0.5]}),
      dict(
          testcase_name='non_finite_crash_time',
          kwargs={'crash_times': [0.2, float('nan')]},
      ),
      dict(
          testcase_name='2d_array',
          kwargs={'crash_times': np.array([[0.1, 0.2]])},
      ),
      dict(
          testcase_name='non_positive_tolerance',
          kwargs={'crash_times': [0.5], 'tolerance': 0.0},
      ),
      dict(
          testcase_name='non_finite_tolerance',
          kwargs={'crash_times': [0.5], 'tolerance': float('inf')},
      ),
  )
  def test_invalid_config_raises(self, kwargs):
    with self.assertRaises(pydantic.ValidationError):
      prescribed_trigger.PrescribedTriggerConfig(**kwargs)

  def test_crash_times_in_window(self):
    cfg = prescribed_trigger.PrescribedTriggerConfig(
        crash_times=[-0.1, 0.0 - 5e-8, 0.2, 0.5, 0.8],
        tolerance=1e-7,
    )
    self.assertEqual(cfg.crash_times_in_window(0.0, 0.5), (-5e-8, 0.2))
    self.assertEqual(cfg.crash_times_in_window(0.1, 0.5), (0.2,))

  @parameterized.parameters(1.0, 100.0)
  def test_float32_exact_and_near_landings_at_large_t(self, t_val: float):
    core_profiles = self._get_core_profiles(_Q_WITH_Q1)
    tc_f32 = np.float32(t_val)
    t_prev = np.float32(t_val - 0.1)
    t_land = np.float32(t_prev + np.float32(tc_f32 - t_prev))
    t_early = np.nextafter(tc_f32, np.float32(0.0))
    t_late = np.nextafter(tc_f32, np.float32(t_val + 1.0))
    for t_probe in (tc_f32, t_land, t_early, t_late):
      with self.subTest(t_probe=float(t_probe)):
        params = self._make_runtime_params(
            t=float(t_probe),
            crash_times=[float(tc_f32)],
            t_dtype=jnp.float32,
        )
        triggered, _ = self.trigger(params, self.geo, core_profiles)
        self.assertTrue(bool(triggered))
        dt_next = float(
            self.trigger.time_step_constraint(
                params, self.geo, core_profiles
            ).next_event_dt
        )
        self.assertTrue(np.isinf(dt_next))


if __name__ == '__main__':
  absltest.main()
