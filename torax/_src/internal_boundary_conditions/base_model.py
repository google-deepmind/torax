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

"""Abstract base class for internal boundary condition models."""

import abc

from torax._src import array_typing
from torax._src import static_dataclass
from torax._src.config import runtime_params as runtime_params_lib
from torax._src.core_profiles import core_profiles as core_profiles_lib
from torax._src.geometry import geometry
from torax._src.internal_boundary_conditions import internal_boundary_conditions
from torax._src.sources import core_sources as core_sources_lib


class InternalBoundaryConditionModel(static_dataclass.StaticDataclass, abc.ABC):
  """Abstract base class for internal boundary condition models."""

  @abc.abstractmethod
  def get_active_cell_mask(
      self,
      runtime_params: runtime_params_lib.RuntimeParams,
      geo: geometry.Geometry,
  ) -> array_typing.BoolVectorCell:
    """Returns True on cells where this model applies an IBC."""

  @abc.abstractmethod
  def __call__(
      self,
      runtime_params: runtime_params_lib.RuntimeParams,
      geo: geometry.Geometry,
      core_profiles: core_profiles_lib.CoreProfiles,
      source_profiles: core_sources_lib.CoreSources,
  ) -> internal_boundary_conditions.InternalBoundaryConditions:
    """Returns active InternalBoundaryConditions container."""
