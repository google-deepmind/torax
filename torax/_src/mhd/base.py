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

"""Base classes for MHD models."""

import dataclasses

from torax._src import static_dataclass
from torax._src.config import runtime_params as runtime_params_lib
from torax._src.core_profiles import core_profiles as core_profiles_lib
from torax._src.geometry import geometry
from torax._src.mhd.sawtooth.discrete import models as discrete_sawtooth_models
from torax._src.time_step_calculator import time_step_constraint as time_step_constraint_lib


@dataclasses.dataclass(frozen=True, eq=False)
class MHDModels(static_dataclass.StaticDataclass):
  """Container for instantiated MHD model objects.

  This class is designed to be used as a static argument to jitted Jax
  functions, so it is immutable and supports comparison and hashing by value.
  """

  discrete_sawtooth: (
      discrete_sawtooth_models.DiscreteSawtoothModels | None
  ) = None

  def time_step_constraint(
      self,
      runtime_params: runtime_params_lib.RuntimeParams,
      geo: geometry.Geometry,
      core_profiles: core_profiles_lib.CoreProfiles,
  ) -> time_step_constraint_lib.TimeStepConstraint | None:
    """Returns optional timestep constraints from active MHD models."""
    if self.discrete_sawtooth is None:
      return None
    return self.discrete_sawtooth.trigger_model.time_step_constraint(
        runtime_params, geo, core_profiles
    )
