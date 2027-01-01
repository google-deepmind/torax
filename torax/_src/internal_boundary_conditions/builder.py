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

"""Builder for active simulation internal boundary conditions."""

import jax
from torax._src import array_typing
from torax._src.config import runtime_params as runtime_params_lib
from torax._src.core_profiles import core_profiles as core_profiles_lib
from torax._src.geometry import geometry
from torax._src.internal_boundary_conditions import base_model
from torax._src.internal_boundary_conditions import (
    internal_boundary_conditions as internal_boundary_conditions_lib,
)
from torax._src.pedestal_model import (
    pedestal_model_output as pedestal_model_output_lib,
)
from torax._src.pedestal_model import pedestal_state as pedestal_state_lib
from torax._src.pedestal_model.structure import (
    pedestal_structure as pedestal_structure_lib,
)
from torax._src.sources import core_sources as core_sources_lib

# pylint: disable=invalid-name


def build_internal_boundary_conditions(
    runtime_params: runtime_params_lib.RuntimeParams,
    geo: geometry.Geometry,
    core_profiles: core_profiles_lib.CoreProfiles,
    pedestal_model_output: pedestal_model_output_lib.PedestalModelOutput,
    internal_boundary_condition_model: (
        base_model.InternalBoundaryConditionModel
    ),
    source_profiles: core_sources_lib.CoreSources,
) -> internal_boundary_conditions_lib.InternalBoundaryConditions:
  """Builds the active internal boundary conditions for this time step.

  When a pedestal model is actively controlling the edge (either in H-mode or
  during an L-H/H-L transition), user internal boundary conditions from
  profile_conditions are turned off to prevent conflicting boundary conditions
  or discontinuous cliffs at the edge.

  Args:
    runtime_params: Runtime parameters for the simulation.
    geo: Geometry of the torus.
    core_profiles: Core plasma profiles.
    pedestal_model_output: Output of the pedestal model for this step.
    internal_boundary_condition_model: Model used to evaluate profile-condition
      internal boundary conditions.
    source_profiles: Core source profiles.

  Returns:
    The active InternalBoundaryConditions object.
  """
  config_internal_boundary_conditions = internal_boundary_condition_model(
      runtime_params=runtime_params,
      geo=geo,
      core_profiles=core_profiles,
      source_profiles=source_profiles,
  )
  if isinstance(
      pedestal_model_output, pedestal_model_output_lib.IBCPedestalModelOutput
  ):
    pedestal_internal_boundary_conditions = (
        pedestal_model_output.to_internal_boundary_conditions(
            geo=geo,
            core_profiles=core_profiles,
            pedestal_profile_form=(
                runtime_params.pedestal.structure.pedestal_profile_form
            ),
        )
    )
    return jax.tree.map(
        lambda p, u: jax.lax.select(pedestal_model_output.is_active, p, u),
        pedestal_internal_boundary_conditions,
        config_internal_boundary_conditions,
    )
  return config_internal_boundary_conditions


def build_two_point_face_mask(
    runtime_params: runtime_params_lib.RuntimeParams,
    geo: geometry.Geometry,
    internal_boundary_condition_model: (
        base_model.InternalBoundaryConditionModel
    ),
    *,
    pedestal_state: pedestal_state_lib.PedestalState | None = None,
    explicit_pedestal_structure: (
        pedestal_structure_lib.PedestalStructure | None
    ) = None,
) -> array_typing.BoolVectorFace:
  """Builds the two-point gradient face mask for active IBCs.

  When an IBC pedestal is active, its mask overrides profile-condition IBCs,
  matching `build_internal_boundary_conditions`.

  Args:
    runtime_params: Runtime parameters for the simulation.
    geo: Geometry of the torus.
    internal_boundary_condition_model: Model used to evaluate profile-condition
      internal boundary conditions.
    pedestal_state: Current pedestal state, or None to use only the
      profile-condition IBC mask (for example before pedestal initialization).
    explicit_pedestal_structure: Pre-evaluated pedestal structure for this step,
      or None to read `rho_norm_top` from `pedestal_state`. For implicit
      pedestals whose location moves, that fallback lags by one step.

  Returns:
    Boolean face mask that is True on faces immediately left of active IBC
    cells.
  """
  profile_conditions_cell_mask = (
      internal_boundary_condition_model.get_active_cell_mask(
          runtime_params=runtime_params,
          geo=geo,
      )
  )
  if isinstance(pedestal_state, pedestal_state_lib.IBCPedestalState):
    rho_norm_top = (
        explicit_pedestal_structure.rho_norm_top
        if explicit_pedestal_structure is not None
        else pedestal_state.rho_norm_top
    )
    pedestal_cell_mask = pedestal_model_output_lib.pedestal_ibc_cell_mask(
        geo=geo,
        rho_norm_top=rho_norm_top,
        pedestal_profile_form=(
            runtime_params.pedestal.structure.pedestal_profile_form
        ),
    )
    active_cell_mask = jax.lax.select(
        pedestal_state.is_active,
        pedestal_cell_mask,
        profile_conditions_cell_mask,
    )
  else:
    active_cell_mask = profile_conditions_cell_mask
  return internal_boundary_conditions_lib.two_point_face_mask_from_cell_mask(
      active_cell_mask
  )
