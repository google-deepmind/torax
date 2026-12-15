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

"""Pydantic config for sawtooth configuration."""

import itertools
from typing import Annotated, Literal, Self

import chex
import pydantic
from torax._src.mhd.sawtooth.discrete import models as discrete_models
from torax._src.mhd.sawtooth.discrete import prescribed_trigger
from torax._src.mhd.sawtooth.discrete import runtime_params as discrete_runtime_params
from torax._src.mhd.sawtooth.discrete import simple_redistribution
from torax._src.mhd.sawtooth.discrete import simple_trigger
from torax._src.torax_pydantic import torax_pydantic


class DiscreteSawtoothConfig(torax_pydantic.ConfigBase):
  """Pydantic config for discrete sawtooth configuration.

  Attributes:
    sawtooth_type: Sawtooth formulation type, set to `'discrete'`.
    trigger_model: Configuration for the sawtooth trigger model (`'simple'` or
      `'prescribed'`).
    redistribution_model: Configuration for the sawtooth profile redistribution
      model. Currently only the `'simple'` model is supported.
    crash_step_duration: Duration of a sawtooth crash step [s]. This is how much
      the solver time will be bumped forward during a crash. It is important
      that this is small enough to satisfy the assumption of timescale
      separation between the sawtooth crash and the transport timescale,
      otherwise issues may arise regarding conservation properties.
  """

  sawtooth_type: Annotated[Literal['discrete'], torax_pydantic.JAX_STATIC] = (
      'discrete'
  )

  trigger_model: (
      simple_trigger.SimpleTriggerConfig
      | prescribed_trigger.PrescribedTriggerConfig
  ) = pydantic.Field(discriminator='model_name')

  redistribution_model: simple_redistribution.SimpleRedistributionConfig = (
      pydantic.Field(discriminator='model_name')
  )

  crash_step_duration: torax_pydantic.Second = pydantic.Field(
      default=1e-5, gt=0.0, allow_inf_nan=False
  )

  @pydantic.model_validator(mode='after')
  def _validate_prescribed_trigger(self) -> Self:
    if isinstance(
        self.trigger_model, prescribed_trigger.PrescribedTriggerConfig
    ):
      tolerance = prescribed_trigger.CRASH_TIME_TOLERANCE
      if self.crash_step_duration <= 2.0 * tolerance:
        raise ValueError(
            'crash_step_duration must be strictly greater than '
            f'2 * CRASH_TIME_TOLERANCE ({2.0 * tolerance} s) to avoid '
            're-triggering on the post-crash step. '
            f'Got crash_step_duration={self.crash_step_duration}.'
        )
      crash_times = self.trigger_model.crash_times
      if len(crash_times) >= 2:
        min_spacing = self.crash_step_duration + 2.0 * tolerance
        actual_min_spacing = min(
            b - a for a, b in itertools.pairwise(crash_times)
        )
        if actual_min_spacing <= min_spacing:
          raise ValueError(
              'Consecutive prescribed crash_times must be separated by more '
              f'than crash_step_duration + 2 * tolerance ({min_spacing} s). '
              f'Minimum spacing found: {actual_min_spacing} s.'
          )
    return self

  def build_models(self) -> discrete_models.DiscreteSawtoothModels:
    return discrete_models.DiscreteSawtoothModels(
        trigger_model=self.trigger_model.build_trigger_model(),
        redistribution_model=(
            self.redistribution_model.build_redistribution_model()
        ),
    )

  def build_runtime_params(
      self, t: chex.Numeric
  ) -> discrete_runtime_params.RuntimeParams:
    return discrete_runtime_params.RuntimeParams(
        crash_step_duration=self.crash_step_duration,
        trigger_params=self.trigger_model.build_runtime_params(t),
        redistribution_params=self.redistribution_model.build_runtime_params(t),
    )
