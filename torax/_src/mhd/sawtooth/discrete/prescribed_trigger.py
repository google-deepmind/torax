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
from typing import Annotated, Any, Final, Literal

import chex
import jax
from jax import numpy as jnp
import numpy as np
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

# Multiplier on machine epsilon for the float32-safe effective matching
# tolerance.
ULP_TOLERANCE_MULTIPLIER: Final[float] = 4.0


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class RuntimeParams(sawtooth_runtime_params.TriggerRuntimeParams):
  """Runtime params for prescribed trigger model.

  Attributes:
    crash_times: Strictly increasing crash timestamps, shape `(N,)` [s].
    tolerance: Absolute time tolerance for matching simulation time against
      `crash_times` [s].
  """

  crash_times: array_typing.FloatVector
  tolerance: array_typing.FloatScalar


def _get_trigger_params(
    runtime_params: runtime_params_lib.RuntimeParams,
) -> RuntimeParams:
  sawtooth_params = runtime_params.mhd.discrete_sawtooth
  assert sawtooth_params is not None
  assert isinstance(sawtooth_params.trigger_params, RuntimeParams)
  return sawtooth_params.trigger_params


def _effective_tolerance(
    t: jax.Array, tolerance: array_typing.FloatScalar
) -> jax.Array:
  """Returns the float32-safe effective time-matching tolerance at `t`."""
  eps_ulp = jnp.finfo(t.dtype).eps * jnp.maximum(1.0, jnp.abs(t))
  return jnp.maximum(tolerance, ULP_TOLERANCE_MULTIPLIER * eps_ulp)


@dataclasses.dataclass(frozen=True, eq=False)
class PrescribedTrigger(trigger_base.TriggerModel):
  """Stateless sawtooth trigger model firing at user-prescribed timestamps.

  Overrides `TriggerModel.time_step_constraint` so `SimulationStepFn` passes the
  next crash timestamp into `TimeStepCalculator.next_dt` for landing and
  look-ahead splitting.
  """

  def __call__(
      self,
      runtime_params: runtime_params_lib.RuntimeParams,
      geo: geometry.Geometry,
      core_profiles: core_profiles_lib.CoreProfiles,
  ) -> tuple[array_typing.BoolScalar, array_typing.FloatScalar]:
    """Triggers when `runtime_params.t` matches a crash time and `q=1` exists."""
    trigger_params = _get_trigger_params(runtime_params)
    t = jnp.asarray(runtime_params.t)
    eff_tol = _effective_tolerance(t, trigger_params.tolerance)
    at_crash_time = jnp.any(jnp.abs(trigger_params.crash_times - t) <= eff_tol)
    rho_norm_q1 = trigger_base.find_rho_norm_q1(
        core_profiles.poloidal_flux.q_face, geo.rho_face_norm
    )
    # TODO(b/414537757): Report skipped prescribed crashes in sawtooth
    # diagnostics.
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
    t = jnp.asarray(runtime_params.t)
    eff_tol = _effective_tolerance(t, trigger_params.tolerance)
    crash_times = trigger_params.crash_times
    dt_candidates = jnp.where(
        crash_times > t + eff_tol, crash_times - t, jnp.inf
    )
    return time_step_constraint_lib.TimeStepConstraint(
        next_event_dt=jnp.min(dt_candidates, initial=jnp.inf)
    )


class PrescribedTriggerConfig(trigger_base.TriggerConfig):
  """Pydantic model for prescribed sawtooth trigger configuration.

  Attributes:
    crash_times: Strictly increasing 1D sequence of prescribed crash times [s].
      Entries outside the simulation window are ignored.
    tolerance: Positive finite absolute time tolerance for matching simulation
      time against `crash_times` [s]. Must be strictly less than half of
      `crash_step_duration`.
    model_name: Trigger model name, set to `'prescribed'`.
  """

  # TODO(b/414537757): Consider adding sawtooth period or frequency
  # specification in addition to explicit `crash_times`.
  crash_times: tuple[pydantic.FiniteFloat, ...] = ()
  tolerance: torax_pydantic.Second = pydantic.Field(
      default=1e-7, gt=0.0, allow_inf_nan=False
  )
  model_name: Annotated[Literal['prescribed'], torax_pydantic.JAX_STATIC] = (
      'prescribed'
  )

  @pydantic.field_validator('crash_times', mode='before')
  @classmethod
  def _coerce_array_crash_times(cls, value: Any) -> Any:
    if isinstance(value, (np.ndarray, jax.Array)):
      if value.ndim != 1:
        raise ValueError(f'crash_times must be 1D, got shape {value.shape}.')
      return value.tolist()
    return value

  @pydantic.field_validator('crash_times', mode='after')
  @classmethod
  def _validate_strictly_increasing(
      cls, value: tuple[float, ...]
  ) -> tuple[float, ...]:
    if any(b <= a for a, b in zip(value, value[1:])):
      raise ValueError(f'crash_times must be strictly increasing: {value}')
    return value

  def crash_times_in_window(
      self, t_start: float, t_final: float
  ) -> tuple[float, ...]:
    """Returns crash times falling within `[t_start - tolerance, t_final)`."""
    t_min = t_start - self.tolerance
    return tuple(t_c for t_c in self.crash_times if t_min <= t_c < t_final)

  def build_runtime_params(
      self,
      t: chex.Numeric,
  ) -> RuntimeParams:
    base_params = super().build_runtime_params(t)
    dtype = jax_utils.get_dtype()
    return RuntimeParams(
        **vars(base_params),
        crash_times=jnp.asarray(self.crash_times, dtype=dtype),
        tolerance=jnp.asarray(self.tolerance, dtype=dtype),
    )

  def build_trigger_model(self) -> PrescribedTrigger:
    return PrescribedTrigger()
