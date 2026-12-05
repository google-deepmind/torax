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

"""Runtime params for sawtooth model."""
# pylint: disable=invalid-name

import dataclasses

import jax
from torax._src import array_typing


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class TriggerRuntimeParams:
  """Runtime params for trigger models.

  Attributes:
    minimum_radius: Minimum radius of q=1 surface for triggering [rho_norm].
  """

  minimum_radius: array_typing.FloatScalar


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class RedistributionRuntimeParams:
  """Runtime params for redistribution models.

  Attributes:
    flattening_factor: Ratio of "flat" profile between magnetic axis and q=1
      surface.
  """

  flattening_factor: array_typing.FloatScalar


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class DiscreteSawtoothRuntimeParams:
  """Runtime params for discrete sawtooth model.

  Attributes:
    trigger_params: Runtime params for trigger models.
    redistribution_params: Runtime params for redistribution models.
    crash_step_duration: Sawtooth crash period for extra timestep generated.
  """

  trigger_params: TriggerRuntimeParams
  redistribution_params: RedistributionRuntimeParams
  crash_step_duration: array_typing.FloatScalar


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class ContinuousSawtoothRuntimeParams:
  """Runtime params for continuous (differentiable) sawtooth models.

  Attributes:
    q_target: Target safety factor threshold below which regulation activates
      [dimensionless].
    q_width: Smooth transition width in safety factor for the softplus
      activation [dimensionless].
    q_clamping_gain: Stiffness gain multiplying the normalized softplus
      activation in the poloidal-flux equation [dimensionless].
    chi_e_sawtooth: Additive core electron heat diffusivity inside the mixing
      zone [m^2/s].
    chi_i_sawtooth: Additive core ion heat diffusivity inside the mixing zone
      [m^2/s].
    D_e_sawtooth: Additive core electron particle diffusivity inside the mixing
      zone [m^2/s].
    mixing_radius_multiplier: Ratio of rho_norm_mix to rho_norm_q1 defining the
      smooth kinetic mixing zone [dimensionless].
    mixing_width: Radial transition width of the smooth kinetic mixing envelope
      [rho_norm].
  """

  q_target: array_typing.FloatScalar
  q_width: array_typing.FloatScalar
  q_clamping_gain: array_typing.FloatScalar
  chi_e_sawtooth: array_typing.FloatScalar
  chi_i_sawtooth: array_typing.FloatScalar
  D_e_sawtooth: array_typing.FloatScalar
  mixing_radius_multiplier: array_typing.FloatScalar
  mixing_width: array_typing.FloatScalar
