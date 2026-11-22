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

"""Container for MHD model runtime params."""

import dataclasses

import jax
from torax._src.mhd.sawtooth import runtime_params as sawtooth_runtime_params


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class RuntimeParams:
  """Container for the parameters of all configured MHD models."""

  discrete_sawtooth: (
      sawtooth_runtime_params.DiscreteSawtoothRuntimeParams | None
  ) = None
  continuous_sawtooth: (
      sawtooth_runtime_params.ContinuousSawtoothRuntimeParams | None
  ) = None
