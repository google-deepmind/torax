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

"""Timestep constraints from physics models."""

import dataclasses

import jax
from jax import numpy as jnp
from torax._src import array_typing


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class TimeStepConstraint:
  """Timestep constraints returned by physics models for the current step.

  Both fields are relative durations [s] (strictly positive or `+inf`) acting
  as upper bounds on the next timestep. When both are finite,
  `transient_dt_cap` is applied first and `next_event_dt` landing and
  look-ahead splitting operate on the capped step.

  Attributes:
    next_event_dt: Time [s] until the next discrete event to land on (`+inf`
      if none). Subject to look-ahead splitting in
      `TimeStepCalculator.compute_dt`.
    transient_dt_cap: Maximum timestep [s] during an active transient window
      (`+inf` if unconstrained). Applied before look-ahead splitting.
  """

  next_event_dt: array_typing.FloatScalar = jnp.inf
  transient_dt_cap: array_typing.FloatScalar = jnp.inf
