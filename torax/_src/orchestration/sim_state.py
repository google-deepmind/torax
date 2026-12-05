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

"""Full simulator state to be used for orchestration."""

import dataclasses

from absl import logging
import jax
from jax import numpy as jnp
import numpy as np
from torax._src import array_typing
from torax._src import model_state as model_state_lib
from torax._src.core_profiles import core_profiles as core_profiles_lib
from torax._src.edge import base as edge_base
from torax._src.geometry import geometry
from torax._src.mhd import base as mhd_base
from torax._src.orchestration import sim_error
from torax._src.pedestal_model import (
    pedestal_model_output as pedestal_model_output_lib,
)
from torax._src.solver import (
    solver_numeric_outputs as solver_numeric_outputs_lib,
)
from torax._src.sources import core_sources as core_sources_lib
from torax._src.time_step_calculator import time_step_calculator_state
from torax._src.transport_model import transport_coeffs

_EXCLUDE_FROM_NAN_CHECK = ("edge_outputs",)
_GEOMETRY_EXCLUDE_FROM_NAN_CHECK = (
    "connection_length_target",
    "connection_length_divertor",
    "angle_of_incidence_target",
    "R_OMP",
    "R_target",
    "B_pol_OMP",
    "diverted",
    "_z_magnetic_axis",
)


def _should_exclude_path(path) -> bool:
  """Returns whether the path should be excluded from NaN checks."""
  if not path:
    return False
  first_step = path[0]
  if hasattr(first_step, "name"):
    # Exclude edge outputs and edge model state from NaN checks. This is
    # acceptable as the edge model can be run in a decoupled mode for
    # diagnostic purposes, in which case NaNs are not propagated to the
    # TORAX core profiles and can be ignored. If NaNs are produced in
    # coupled mode, these will be propagated to the TORAX core profiles
    # and thus will be caught by the NaN check there.
    if first_step.name in _EXCLUDE_FROM_NAN_CHECK:
      return True
    if first_step.name == "model_state" and len(path) > 1:
      second_step = path[1]
      if hasattr(second_step, "name") and second_step.name == "edge":
        return True
    if first_step.name == "geometry" and len(path) > 1:
      second_step = path[1]
      if (
          hasattr(second_step, "name")
          and second_step.name in _GEOMETRY_EXCLUDE_FROM_NAN_CHECK
      ):
        return True
  return False


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class SimState:
  """Full simulator state produced by an individual step of the simulation.

  Attributes:
    t: time coordinate.
    dt: timestep interval.
    core_profiles: Core plasma profiles at time t.
    core_transport: Core plasma transport coefficients computed at time t.
    core_sources: Profiles for all sources/sinks. These are the profiles that
      are used to calculate the coefficients for the t+dt time step. For the
      explicit sources, these are calculated at the start of the time step, so
      are the values at time t. For the implicit sources, these are the most
      recent guess for time t+dt. The profiles here are the merged version of
      the explicit and implicit profiles.
    edge_outputs: Outputs from the edge model, if one is active.
    geometry: Geometry at this time step used for the simulation.
    solver_numeric_outputs: Numerical quantities related to the solver.
    pedestal_output: Pedestal model output (structure, confinement mode, and
      optional transport multipliers).
    model_state: State of models across timesteps.
    time_step_calculator_state: State for the time step calculator.
    mhd_outputs: Optional outputs from active MHD models.
  """

  t: array_typing.FloatScalar
  dt: array_typing.FloatScalar
  core_profiles: core_profiles_lib.CoreProfiles
  core_transport: transport_coeffs.CoreTransport
  core_sources: core_sources_lib.CoreSources
  edge_outputs: edge_base.EdgeModelOutputs | None
  geometry: geometry.Geometry
  solver_numeric_outputs: solver_numeric_outputs_lib.SolverNumericOutputs
  time_step_calculator_state: time_step_calculator_state.TimeStepCalculatorState
  pedestal_output: pedestal_model_output_lib.PedestalModelOutput
  model_state: model_state_lib.ModelState
  mhd_outputs: mhd_base.MHDOutputs | None = None

  def check_for_errors(self) -> sim_error.SimError:
    """Checks for errors in the simulation state.

    Returns:
      A `SimError` enum value indicating any error detected in the state, or
      `SimError.NO_ERROR` if none.
    """
    if self.core_profiles.negative_temperature_or_density():
      logging.info("Unphysical negative values detected in core profiles:\n")
      _log_negative_profile_names(self.core_profiles)
      return sim_error.SimError.NEGATIVE_CORE_PROFILES
    if self.has_nan():
      logging.info("NaNs detected in ToraxSimState:\n")
      _log_nans(self)
      return sim_error.SimError.NAN_DETECTED
    elif not self.core_profiles.quasineutrality_satisfied():
      return sim_error.SimError.QUASINEUTRALITY_BROKEN
    else:
      return sim_error.SimError.NO_ERROR

  @jax.jit
  def has_nan(self) -> jax.Array:
    """Checks whether any checked leaf in SimState contains NaNs."""
    return jnp.any(
        jnp.stack([
            jnp.any(jnp.isnan(value))
            for path, value in jax.tree.leaves_with_path(self)
            if not _should_exclude_path(path)
        ])
    )


def _log_nans(
    inputs: SimState,
) -> None:
  path_vals, _ = jax.tree.flatten_with_path(inputs)
  nan_count = 0
  for path, value in path_vals:
    if np.any(np.isnan(value)) and not _should_exclude_path(path):
      logging.info("Found NaNs in sim_state%s", jax.tree_util.keystr(path))
      nan_count += 1

  if nan_count >= 10:
    logging.info("""\nA common cause of widespread NaNs is negative densities or
        temperatures evolving during the solver step. This often arises through
        physical reasons like radiation collapse, or unphysical configuration
        such as impurity densities incompatible with physical quasineutrality.
        Check the output file for near-zero temperatures or densities at the
        last valid step.""")


def _log_negative_profile_names(inputs: core_profiles_lib.CoreProfiles) -> None:
  path_vals, _ = jax.tree.flatten_with_path(inputs)
  for path, value in path_vals:
    if np.any(np.less(value, 0.0)):
      logging.info("Found negative value in %s", jax.tree_util.keystr(path))
