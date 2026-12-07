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
from torax._src.mhd.sawtooth import config as sawtooth_config
from torax._src.mhd.sawtooth import (
    continuous_sawtooth as continuous_sawtooth_lib,
)
from torax._src.torax_pydantic import torax_pydantic


class MHDConfig(torax_pydantic.ConfigBase):
  """Config for MHD models.

  Attributes:
    sawtooth: Configuration for the sawtooth model (`'discrete'` or
      `'continuous'`). If `None` or omitted, the sawtooth model is disabled.
  """

  # TODO(b/590388748): In V3, remove the silent `'discrete'` default
  # (`_default_sawtooth_type` and `default_discriminator_value`) and require
  # callers to specify `sawtooth_type` explicitly.
  # `json_schema_extra` supplies the default discriminator for `update_fields`
  # (which validates via TypeAdapter), while `_default_sawtooth_type` covers
  # `from_dict` (mirroring `SourcesConfig._set_default_model_names`).
  sawtooth: (
      sawtooth_config.DiscreteSawtoothConfig
      | continuous_sawtooth_lib.ContinuousSawtoothConfig
      | None
  ) = pydantic.Field(
      discriminator='sawtooth_type',
      default=None,
      json_schema_extra={'default_discriminator_value': 'discrete'},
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
    discrete = self.discrete_sawtooth
    continuous = self.continuous_sawtooth
    return base.MHDModels(
        discrete_sawtooth_models=(
            discrete.build_models() if discrete is not None else None
        ),
        continuous_sawtooth_model=(
            continuous.build_models() if continuous is not None else None
        ),
    )

  @property
  def discrete_sawtooth(self) -> sawtooth_config.DiscreteSawtoothConfig | None:
    """Returns the discrete sawtooth config if configured, else None."""
    if isinstance(self.sawtooth, sawtooth_config.DiscreteSawtoothConfig):
      return self.sawtooth
    return None

  @property
  def continuous_sawtooth(
      self,
  ) -> continuous_sawtooth_lib.ContinuousSawtoothConfig | None:
    """Returns the continuous sawtooth config if configured, else None."""
    if isinstance(
        self.sawtooth, continuous_sawtooth_lib.ContinuousSawtoothConfig
    ):
      return self.sawtooth
    return None

  def build_runtime_params(
      self, t: chex.Numeric
  ) -> mhd_runtime_params.RuntimeParams:
    """Builds and returns a container with runtime params for MHD models."""
    discrete = self.discrete_sawtooth
    continuous = self.continuous_sawtooth
    return mhd_runtime_params.RuntimeParams(
        discrete_sawtooth=(
            discrete.build_runtime_params(t) if discrete is not None else None
        ),
        continuous_sawtooth=(
            continuous.build_runtime_params(t)
            if continuous is not None
            else None
        ),
    )
