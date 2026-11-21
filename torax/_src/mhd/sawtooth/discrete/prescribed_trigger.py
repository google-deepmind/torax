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

"""Prescribed trigger model for sawteeth."""

import dataclasses
from typing import Annotated, Final, Literal

import chex
import jax
from jax import numpy as jnp
import pydantic
from torax._src import array_typing
from torax._src import jax_utils
from torax._src.config import runtime_params as runtime_params_lib
from torax._src.core_profiles import core_profiles as core_profiles_lib
from torax._src.geometry import geometry
from torax._src.mhd.sawtooth.discrete import runtime_params as sawtooth_runtime_params
from torax._src.mhd.sawtooth.discrete import trigger_base
from torax._src.time_step_calculator import time_step_constraint as time_step_constraint_lib
from torax._src.torax_pydantic import torax_pydantic


# Absolute time tolerance [s] for matching simulation time against prescribed
# `crash_times`.
CRASH_TIME_TOLERANCE: Final[float] = 1e-7


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class RuntimeParams(sawtooth_runtime_params.TriggerRuntimeParams):
  """Runtime params for prescribed trigger model.

  Attributes:
    crash_times: Sorted crash timestamps, shape `(N,)` [s].
  """

  crash_times: array_typing.FloatVector


def _get_trigger_params(
    runtime_params: runtime_params_lib.RuntimeParams,
) -> RuntimeParams:
  sawtooth_params = runtime_params.mhd.discrete_sawtooth
  assert isinstance(sawtooth_params, sawtooth_runtime_params.RuntimeParams)
  assert isinstance(sawtooth_params.trigger_params, RuntimeParams)
  return sawtooth_params.trigger_params


@dataclasses.dataclass(frozen=True, eq=False)
class PrescribedTrigger(trigger_base.TriggerModel):
  """Sawtooth trigger model firing at user-prescribed timestamps."""

  def __call__(
      self,
      runtime_params: runtime_params_lib.RuntimeParams,
      geo: geometry.Geometry,
      core_profiles: core_profiles_lib.CoreProfiles,
  ) -> tuple[array_typing.BoolScalar, array_typing.FloatScalar]:
    """Triggers when `runtime_params.t` matches a crash time and `q=1` exists."""
    trigger_params = _get_trigger_params(runtime_params)
    t = runtime_params.t
    at_crash_time = jnp.any(
        jnp.abs(trigger_params.crash_times - t) <= CRASH_TIME_TOLERANCE
    )
    rho_norm_q1 = trigger_base.find_rho_norm_q1(
        core_profiles.poloidal_flux.q_face, geo.rho_face_norm
    )
    return (
        jnp.logical_and(
            at_crash_time, rho_norm_q1 > trigger_params.minimum_radius
        ),
        rho_norm_q1,
    )

  def time_step_constraint(
      self,
      runtime_params: runtime_params_lib.RuntimeParams,
      geo: geometry.Geometry,
      core_profiles: core_profiles_lib.CoreProfiles,
  ) -> time_step_constraint_lib.TimeStepConstraint:
    """Returns `TimeStepConstraint` targeting the next crash past `t + tol`."""
    del geo, core_profiles
    trigger_params = _get_trigger_params(runtime_params)
    t = runtime_params.t
    crash_times = trigger_params.crash_times
    dt_candidates = jnp.where(
        crash_times > t + CRASH_TIME_TOLERANCE, crash_times - t, jnp.inf
    )
    return time_step_constraint_lib.TimeStepConstraint(
        next_event_dt=jnp.min(dt_candidates, initial=jnp.inf)
    )


class PrescribedTriggerConfig(trigger_base.TriggerConfig):
  """Pydantic model for prescribed sawtooth trigger configuration.

  Attributes:
    crash_times: 1D sequence of prescribed crash times [s] (sorted
      automatically). Entries outside the simulation window are ignored.
    model_name: Trigger model name, set to `'prescribed'`.
  """

  # TODO(b/414537757): Consider adding sawtooth period or frequency
  # specification in addition to explicit `crash_times`.
  crash_times: tuple[pydantic.FiniteFloat, ...] = ()
  model_name: Annotated[Literal['prescribed'], torax_pydantic.JAX_STATIC] = (
      'prescribed'
  )

  @pydantic.field_validator('crash_times', mode='after')
  @classmethod
  def _sort_crash_times(cls, value: tuple[float, ...]) -> tuple[float, ...]:
    return tuple(sorted(value))

  def build_runtime_params(
      self,
      t: chex.Numeric,
  ) -> RuntimeParams:
    base_params = super().build_runtime_params(t)
    dtype = jax_utils.get_dtype()
    return RuntimeParams(
        **vars(base_params),
        crash_times=jnp.asarray(self.crash_times, dtype=dtype),
    )

  def build_trigger_model(self) -> PrescribedTrigger:
    return PrescribedTrigger()
