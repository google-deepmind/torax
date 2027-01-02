# Copyright 2027 DeepMind Technologies Limited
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

"""Pydantic config for periodic checkpointing."""

import pydantic
from torax._src.torax_pydantic import torax_pydantic


class CheckpointConfig(torax_pydantic.ConfigBase):
  """Periodically saves the latest state to a restartable NetCDF file.

  Attributes:
    path: NetCDF file, overwritten at each checkpoint. It holds a single time
      slice and can be passed to `restart.filename`.
    every_n_steps: Number of solver steps between checkpoints.
  """

  path: str
  every_n_steps: pydantic.PositiveInt
