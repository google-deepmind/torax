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
"""Register geometry models with TORAX."""

from typing import Annotated, get_args
from torax._src.geometry import base
from torax._src.geometry import config as geometry_config
from torax._src.torax_pydantic import config


def register_geometry_model(
    pydantic_model_class: type[base.GeometryConfigBase],
) -> None:
  """Registers a geometry model config with TORAX.

  This allows geometry models defined outside TORAX, e.g. an equilibrium solver
  that recomputes the geometry from the plasma state each step, to be selected
  by `model_name` in the `geometry` section of the config. Such a config
  overrides `build_geometry_model` to return its own `GeometryModel`.

  Args:
    pydantic_model_class: The Pydantic model configuration class to register.
      Must inherit from `base.GeometryConfigBase` and declare a unique
      `model_name` discriminator.
  """
  geometry_models, discriminator = get_args(geometry_config.GeometryConfig)
  new_geometry_config = Annotated[
      geometry_models | pydantic_model_class, discriminator
  ]
  setattr(geometry_config, 'GeometryConfig', new_geometry_config)
  setattr(
      config.ToraxConfig.model_fields['geometry'],
      'annotation',
      new_geometry_config,
  )
  config.ToraxConfig.model_rebuild(force=True)
