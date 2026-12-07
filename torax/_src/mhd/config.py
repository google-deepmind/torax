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

"""Pydantic config for MHD models."""

from collections.abc import Mapping
from typing import Any

import chex
import pydantic
from torax._src.mhd import base
from torax._src.mhd import runtime_params as mhd_runtime_params
from torax._src.mhd.sawtooth.discrete import config as discrete_sawtooth_config
from torax._src.torax_pydantic import torax_pydantic


class MHDConfig(torax_pydantic.ConfigBase):
  """Config for MHD models.

  Attributes:
    sawtooth: Configuration for the sawtooth model. If `None` or omitted, the
      sawtooth model is disabled.
  """

  # TODO(b/590388748): In V3, remove the silent `'discrete'` default
  # (`_default_sawtooth_type` and `default_discriminator_value`) and require
  # callers to specify `sawtooth_type` explicitly.
  sawtooth: discrete_sawtooth_config.DiscreteSawtoothConfig | None = (
      pydantic.Field(
          default=None,
          discriminator='sawtooth_type',
          json_schema_extra={'default_discriminator_value': 'discrete'},
      )
  )

  @pydantic.model_validator(mode='before')
  @classmethod
  def _default_sawtooth_type(cls, data: Any) -> Any:
    """Defaults `sawtooth.sawtooth_type` to `'discrete'` for compatibility."""
    if isinstance(data, Mapping):
      sawtooth = data.get('sawtooth')
      if isinstance(sawtooth, Mapping) and 'sawtooth_type' not in sawtooth:
        return {
            **data,
            'sawtooth': {'sawtooth_type': 'discrete', **sawtooth},
        }
    return data

  def build_mhd_models(self) -> base.MHDModels:
    """Builds and returns a container with instantiated MHD model objects."""
    return base.MHDModels(
        discrete_sawtooth=(
            self.discrete_sawtooth.build_models()
            if self.discrete_sawtooth is not None
            else None
        ),
    )

  @property
  def discrete_sawtooth(
      self,
  ) -> discrete_sawtooth_config.DiscreteSawtoothConfig | None:
    """Returns the discrete sawtooth config if configured, else None."""
    if isinstance(
        self.sawtooth, discrete_sawtooth_config.DiscreteSawtoothConfig
    ):
      return self.sawtooth
    return None

  def build_runtime_params(
      self, t: chex.Numeric
  ) -> mhd_runtime_params.RuntimeParams:
    """Builds and returns a container with runtime params for MHD models."""
    return mhd_runtime_params.RuntimeParams(
        discrete_sawtooth=(
            self.discrete_sawtooth.build_runtime_params(t)
            if self.discrete_sawtooth is not None
            else None
        ),
    )
