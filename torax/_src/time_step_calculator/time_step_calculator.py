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

"""Time step calculator base class."""

import abc
import dataclasses
from typing import Final

import jax
from jax import numpy as jnp
from torax._src import array_typing
from torax._src import static_dataclass
from torax._src.config import runtime_params as runtime_params_lib
from torax._src.orchestration import sim_state as sim_state_lib
from torax._src.time_step_calculator import runtime_params as time_step_calculator_params
from torax._src.time_step_calculator import time_step_calculator_state as time_step_calculator_state_lib
from torax._src.time_step_calculator import time_step_constraint

_EVENT_LOOKAHEAD_SPLIT_FACTOR: Final[float] = 1.5


def _apply_dt_constraint(
    dt: jax.Array,
    runtime_params: time_step_calculator_params.RuntimeParams,
    sim_state: sim_state_lib.SimState,
    dt_constraint: time_step_constraint.TimeStepConstraint,
) -> jax.Array:
  """Applies a transient timestep cap and lands cleanly on upcoming events.

  First caps `dt` by `transient_dt_cap`, then adjusts `dt` to land on
  `next_event_dt`. If the event lies between `dt` and `1.5 * dt` away, splits
  the interval into two equal half-steps rather than taking a full step
  followed by a tiny sliver; the 1.5x threshold ensures neither the split step
  nor the leftover step after an unsplit step is smaller than `0.5 * dt`.

  Args:
    dt: Base timestep [s] proposed by the calculator.
    runtime_params: Time step calculator runtime parameters.
    sim_state: Current simulation state.
    dt_constraint: Timestep constraint for the current step.

  Returns:
    Constrained timestep [s].
  """
  # Apply transient cap first so look-ahead splitting never exceeds it.
  dt = jnp.minimum(dt, dt_constraint.transient_dt_cap)

  # Ignore events at or after t_final (within tolerance) while the simulation
  # is still running, since `is_done` will end the run before they fire.
  t_cutoff = runtime_params.t_final - runtime_params.tolerance
  ignore_event = (sim_state.t < t_cutoff) & (
      sim_state.t + dt_constraint.next_event_dt >= t_cutoff
  )
  dt_event = jnp.where(ignore_event, jnp.inf, dt_constraint.next_event_dt)

  should_split = dt_event <= _EVENT_LOOKAHEAD_SPLIT_FACTOR * dt
  return jnp.where(
      dt_event <= dt,
      dt_event,
      jnp.where(should_split, 0.5 * dt_event, dt),
  )


def _clamp_to_t_final(
    dt: jax.Array,
    runtime_params: time_step_calculator_params.RuntimeParams,
    sim_state: sim_state_lib.SimState,
) -> jax.Array:
  """Clamps `dt` to land on `t_final` when `exact_t_final` is enabled."""
  crosses_t_final = (sim_state.t < runtime_params.t_final) * (
      sim_state.t + dt > runtime_params.t_final
  )
  return jnp.where(
      jnp.logical_and(runtime_params.exact_t_final, crosses_t_final),
      runtime_params.t_final - sim_state.t,
      dt,
  )


@dataclasses.dataclass(frozen=True, eq=False)
class TimeStepCalculator(static_dataclass.StaticDataclass, abc.ABC):
  """Iterates over time during simulation.

  Usage follows this pattern:

  ```
  ts = <TimeStepCalculator subclass constructor>
  ts_state = ts.initial_state(runtime_params)
  t = 0.
  while not ts.is_done(t, t_final, tolerance):
    dt, _ = ts.compute_dt(runtime_params, sim_state)
    t += dt
    sim_state = <update sim_state with step of size dt>
  ```
  """

  def initial_state(
      self, runtime_params: runtime_params_lib.RuntimeParams
  ) -> time_step_calculator_state_lib.TimeStepCalculatorState:
    """Returns the initial state for the time step calculator."""
    del runtime_params
    return time_step_calculator_state_lib.TimeStepCalculatorState()

  def get_updated_state(
      self,
      sim_state: sim_state_lib.SimState,
  ) -> time_step_calculator_state_lib.TimeStepCalculatorState:
    """Returns the updated time step calculator state.

    By default, the state is not updated.

    Args:
      sim_state: State of the simulation.

    Returns:
      Updated time step calculator state.
    """
    return sim_state.time_step_calculator_state

  def is_done(
      self, t: float | jax.Array, t_final: float, tolerance: float
  ) -> bool | jax.Array:
    if not isinstance(t, jax.core.Tracer):
      return float(t) >= (t_final - tolerance)
    return t >= (t_final - tolerance)

  @jax.jit(static_argnames=['self'])
  def compute_dt(
      self,
      runtime_params: time_step_calculator_params.RuntimeParams,
      sim_state: sim_state_lib.SimState,
      dt_constraint: time_step_constraint.TimeStepConstraint | None = None,
  ) -> tuple[jax.Array, jax.Array]:
    """Computes the next timestep and flags sub-`min_dt` calculator clipping.

    Adaptive stepping normally aborts with `REACHED_MIN_DT` when the proposed
    timestep falls below `min_dt`. However, either a physics
    `TimeStepConstraint` (such as landing on a prescribed crash time) or
    `exact_t_final` clamping can intentionally shorten a valid base timestep to
    `<= min_dt`. This helper returns both `dt` and `clipped_below_min_dt` to
    separate three cases for adaptive callers:

    - Neither `dt_constraint` nor `exact_t_final` shortens `base_dt` to
      `<= min_dt`: `clipped_below_min_dt` is False and normal adaptive rules
      apply.
    - Base timestep is valid (`>= min_dt`) and `dt_constraint` or
      `exact_t_final` shortens it to `<= min_dt`: `clipped_below_min_dt` is
      True, so the caller allows one step below `min_dt` without overwriting
      stateful calculator history.
    - Calculator-proposed base timestep is already `< min_dt`:
      `clipped_below_min_dt` is False even if `dt_constraint` or `exact_t_final`
      shortens it further, so adaptive stepping still aborts with
      `REACHED_MIN_DT`.

    Args:
      runtime_params: Time step calculator runtime parameters.
      sim_state: Current simulation state.
      dt_constraint: Optional timestep constraint from physics models.

    Returns:
      A tuple `(dt, clipped_below_min_dt)` where `dt` is the next timestep [s]
      and `clipped_below_min_dt` is True when `dt_constraint` or `exact_t_final`
      shortened a valid base timestep to `<= min_dt`.
    """
    # Unconstrained base timestep proposed by the calculator.
    base_dt = self._compute_base_dt(runtime_params, sim_state)
    # Apply any physics constraint, then clamp to t_final if enabled.
    dt = (
        _apply_dt_constraint(base_dt, runtime_params, sim_state, dt_constraint)
        if dt_constraint is not None
        else base_dt
    )
    dt = _clamp_to_t_final(dt, runtime_params, sim_state)

    # Flag only when the calculator proposed a valid base_dt >= min_dt and
    # dt_constraint or exact_t_final shortened it to <= min_dt.
    clipped_below_min_dt = (
        (base_dt >= runtime_params.min_dt)
        & (dt <= runtime_params.min_dt)
        & (dt < base_dt)
    )
    return dt, clipped_below_min_dt

  def backtrack_dt(
      self,
      initial_dt: array_typing.FloatScalar,
      attempt: array_typing.IntScalar,
      runtime_params: runtime_params_lib.RuntimeParams,
  ) -> jax.Array:
    """Returns the reduced trial timestep for backtracking attempt `attempt`."""
    return (
        jnp.asarray(initial_dt)
        / runtime_params.time_step_calculator.dt_backtracking_factor**attempt
    )

  @abc.abstractmethod
  def _compute_base_dt(
      self,
      runtime_params: time_step_calculator_params.RuntimeParams,
      sim_state: sim_state_lib.SimState,
  ) -> jax.Array:
    """Returns the unconstrained base timestep duration [s]."""
