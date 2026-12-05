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

"""Evaluates derived plasma state variables from SolverState and runtime inputs.

Computes all derived profiles, sources, neoclassical quantities, pedestal and
internal boundary conditions, and transport coefficients that depend on the
primary SolverState and runtime configuration.
"""

from collections.abc import Mapping
import dataclasses

import jax
from jax import numpy as jnp
from torax._src import array_typing
from torax._src import jax_utils
from torax._src import model_state as model_state_lib
from torax._src import models as models_lib
from torax._src.config import runtime_params as runtime_params_lib
from torax._src.core_profiles import core_profiles as core_profiles_lib
from torax._src.core_profiles import profile_conditions
from torax._src.core_profiles import (
    runtime_params as core_profile_runtime_params,
)
from torax._src.core_profiles import (
    solver_profiles as solver_profiles_lib,
)
from torax._src.core_profiles import solver_state as solver_state_lib
from torax._src.geometry import geometry
from torax._src.internal_boundary_conditions import (
    builder as internal_boundary_conditions_builder,
)
from torax._src.internal_boundary_conditions import (
    internal_boundary_conditions as internal_boundary_conditions_lib,
)
from torax._src.mhd import base as mhd_base
from torax._src.mhd.sawtooth import continuous_sawtooth
from torax._src.neoclassical import (
    neoclassical_intermediates as neoclassical_intermediates_lib,
)
from torax._src.neoclassical import neoclassical_model as neoclassical_model_lib
from torax._src.neoclassical.bootstrap_current import (
    base as bootstrap_current_base,
)
from torax._src.orchestration import (
    explicit_model_outputs as explicit_model_outputs_lib,
)
from torax._src.pedestal_model import (
    pedestal_model_output as pedestal_model_output_lib,
)
from torax._src.physics import psi_calculations
from torax._src.sources import core_sources as core_sources_lib
from torax._src.sources import source_models as source_models_lib
from torax._src.sources import source_profile_builders
from torax._src.sources import source_state as source_state_lib
from torax._src.transport_model import transport_coefficients_builder
from torax._src.transport_model import transport_coeffs
from torax._src.transport_model import transport_state as transport_state_lib


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, eq=False)
class EvaluatedState:
  """Derived plasma state variables evaluated from SolverState and inputs.

  Attributes:
    core_profiles: Fully evaluated core plasma profiles.
    core_sources: Fully evaluated core source profiles.
    core_transport: Fully evaluated transport coefficients.
    pedestal_output: Pedestal model output.
    internal_boundary_conditions: Active internal boundary conditions.
    mhd_outputs: Optional outputs from active MHD models.
  """

  core_profiles: core_profiles_lib.CoreProfiles
  core_sources: core_sources_lib.CoreSources
  core_transport: transport_coeffs.CoreTransport
  pedestal_output: pedestal_model_output_lib.PedestalModelOutput
  internal_boundary_conditions: (
      internal_boundary_conditions_lib.InternalBoundaryConditions
  )
  mhd_outputs: mhd_base.MHDOutputs | None = None


def evaluate_state(
    runtime_params: runtime_params_lib.RuntimeParams,
    geo: geometry.Geometry,
    solver_state: solver_state_lib.SolverState,
    models: models_lib.Models,
    explicit_model_outputs: (
        explicit_model_outputs_lib.ExplicitModelOutputs | None
    ),
    model_state: model_state_lib.ModelState,
    *,
    use_pereverzev: bool = False,
) -> tuple[EvaluatedState, model_state_lib.ModelState]:
  """Evaluates derived state variables and updated model state from SolverState.

  Args:
    runtime_params: Runtime configuration parameters.
    geo: Geometry of the tokamak.
    solver_state: Primary solvable and prescribed profiles.
    models: Physical models configured for the simulation.
    explicit_model_outputs: Pre-evaluated explicit outputs from time t, or None.
    model_state: Model state carried across time steps.
    use_pereverzev: Whether to calculate Pereverzev-Corrigan stabilization
      transport terms.

  Returns:
    A tuple of (EvaluatedState, updated_model_state).
  """
  explicit = explicit_model_outputs is None
  explicit_source_outputs = (
      explicit_model_outputs.sources
      if explicit_model_outputs is not None
      else None
  )
  explicit_pedestal_structure = (
      explicit_model_outputs.pedestal
      if explicit_model_outputs is not None
      else None
  )
  # Base core profiles, fast ions and psi sources, neoclassical current and
  # psidot.
  (
      core_profiles,
      basic_source_outputs,
      basic_source_states,
      bootstrap_current,
      neoclassical_intermediates,
      continuous_sawtooth_outputs,
  ) = _build_core_profiles(
      runtime_params=runtime_params,
      geo=geo,
      solver_state=solver_state,
      source_models=models.source_models,
      neoclassical_model=models.neoclassical_model,
      mhd_models=models.mhd_models,
      source_states=model_state.sources,
      explicit=explicit,
      explicit_source_outputs=explicit_source_outputs,
      calculate_anyway=explicit,
      phi_b_dot=model_state.geometry.Phi_b_dot,
  )

  # Remaining implicit source profiles.
  total_source_profiles, updated_source_states = (
      source_profile_builders.evaluate_dependent_sources(
          runtime_params=runtime_params,
          geo=geo,
          core_profiles=core_profiles,
          source_models=models.source_models,
          source_states=basic_source_states,
          basic_source_outputs=basic_source_outputs,
          bootstrap_current=bootstrap_current,
          phi_b_dot=model_state.geometry.Phi_b_dot,
      )
  )

  # Pedestal model.
  pedestal_output, updated_pedestal_state = models.pedestal_model(
      runtime_params=runtime_params,
      geo=geo,
      core_profiles=core_profiles,
      source_profiles=total_source_profiles,
      pedestal_state=model_state.pedestal,
      explicit_pedestal_structure=explicit_pedestal_structure,
  )
  mhd_transport = (
      continuous_sawtooth_outputs.transport
      if continuous_sawtooth_outputs is not None
      else None
  )
  (
      internal_boundary_conditions,
      core_transport,
      updated_transport_state,
  ) = _evaluate_ibc_and_transport(
      runtime_params=runtime_params,
      geo=geo,
      core_profiles=core_profiles,
      pedestal_output=pedestal_output,
      models=models,
      source_profiles=total_source_profiles,
      neoclassical_intermediates=neoclassical_intermediates,
      transport_state=model_state.transport,
      use_pereverzev=use_pereverzev,
      mhd_transport=mhd_transport,
  )

  updated_model_state = model_state_lib.ModelState(
      geometry=model_state.geometry,
      pedestal=updated_pedestal_state,
      transport=updated_transport_state,
      sources=updated_source_states,
      edge=model_state.edge,
  )

  mhd_outputs = (
      mhd_base.MHDOutputs(sawtooth=continuous_sawtooth_outputs)
      if continuous_sawtooth_outputs is not None
      else None
  )
  evaluated_state = EvaluatedState(
      core_profiles=core_profiles,
      core_sources=total_source_profiles,
      core_transport=core_transport,
      pedestal_output=pedestal_output,
      internal_boundary_conditions=internal_boundary_conditions,
      mhd_outputs=mhd_outputs,
  )
  return evaluated_state, updated_model_state


def _build_core_profiles(
    runtime_params: runtime_params_lib.RuntimeParams,
    geo: geometry.Geometry,
    solver_state: solver_state_lib.SolverState,
    source_models: source_models_lib.SourceModels,
    neoclassical_model: neoclassical_model_lib.NeoclassicalModel,
    mhd_models: mhd_base.MHDModels,
    source_states: Mapping[str, source_state_lib.SourceState],
    *,
    explicit: bool,
    explicit_source_outputs: (
        Mapping[str, core_sources_lib.SourceOutput] | None
    ) = None,
    calculate_anyway: bool = False,
    phi_b_dot: array_typing.FloatScalar,
) -> tuple[
    core_profiles_lib.CoreProfiles,
    dict[str, core_sources_lib.SourceOutput],
    dict[str, source_state_lib.SourceState],
    bootstrap_current_base.BootstrapCurrent,
    neoclassical_intermediates_lib.NeoclassicalIntermediates,
    continuous_sawtooth.ContinuousSawtoothOutputs | None,
]:
  """Builds core profiles, basic source outputs, and neoclassical outputs.

  Args:
    runtime_params: Runtime configuration parameters.
    geo: Geometry of the tokamak.
    solver_state: The current set of primary profiles.
    source_models: Source models.
    neoclassical_model: Neoclassical model.
    mhd_models: MHD models container.
    source_states: Source states mapping.
    explicit: Whether to evaluate explicit sources.
    explicit_source_outputs: Pre-evaluated explicit source outputs, if any.
    calculate_anyway: Whether to calculate sources even if inactive.
    phi_b_dot: Time derivative of the toroidal magnetic flux at the plasma
      boundary (LCFS) [Wb/s].

  Returns:
    A tuple containing:
      - core_profiles: Fully constructed CoreProfiles.
      - basic_source_outputs: Fast-ion and psi source outputs.
      - updated_source_states: Source states updated by basic sources.
      - bootstrap_current: Bootstrap current output.
      - neoclassical_intermediates: Neoclassical intermediates for transport.
  """
  # Construct profiles that depend only on the solver variables.
  solver_profiles = solver_profiles_lib.SolverProfiles.from_solver_state(
      runtime_params=runtime_params,
      geo=geo,
      solver_state=solver_state,
  )

  # Evaluate sources that only depend on the solver profiles. These sources
  # may produce fast ions and current drive.
  basic_source_outputs, updated_source_states = (
      source_profile_builders.evaluate_basic_sources(
          runtime_params=runtime_params,
          geo=geo,
          solver_profiles=solver_profiles,
          source_models=source_models,
          source_states=source_states,
          explicit=explicit,
          calculate_anyway=calculate_anyway,
      )
  )
  if explicit_source_outputs is not None:
    basic_source_outputs = {
        **explicit_source_outputs,
        **basic_source_outputs,
    }
  if runtime_params.numerics.enable_fast_ions:
    fast_ions = profile_conditions.apply_prescribed_fast_ions(
        core_sources_lib.extract_fast_ions(basic_source_outputs),
        runtime_params.profile_conditions.prescribed_fast_ions,
        geo.rho_face_norm,
    )
  else:
    fast_ions = ()

  # Evaluate neoclassical conductivity, bootstrap current, and poloidal
  # velocity. These depend on fast ions.
  (
      conductivity,
      bootstrap_current,
      poloidal_velocity,
      neoclassical_intermediates,
  ) = neoclassical_model.calculate_conductivity_current_and_rotation(
      runtime_params, geo, solver_profiles, fast_ions=fast_ions
  )

  # Evaluate continuous sawtooth modifiers if configured.
  # Applying conductivity modifiers before `psidot` keeps `toc_psi`, `psidot`,
  # and `OhmicHeatSource` (`P_ohm = <E.B> * <j_tot.B> / <B^2>`) mutually
  # consistent when `evolve_current=True`; when `evolve_current=False`
  # (interpretive runs), current-diffusion modifiers are disabled while kinetic
  # transport remains active.
  continuous_sawtooth_model = mhd_models.continuous_sawtooth_model
  if continuous_sawtooth_model is not None:
    continuous_sawtooth_params = runtime_params.mhd.continuous_sawtooth
    if continuous_sawtooth_params is None:
      raise ValueError(
          'continuous_sawtooth runtime params must be present when'
          ' continuous_sawtooth_model is configured.'
      )
    continuous_sawtooth_outputs = continuous_sawtooth_model(
        continuous_sawtooth_params,
        geo,
        solver_profiles.poloidal_flux.q_face,
        evolve_current=runtime_params.numerics.evolve_current,
    )
    if runtime_params.numerics.evolve_current:
      conductivity = continuous_sawtooth_outputs.apply_to_conductivity(
          conductivity
      )
  else:
    continuous_sawtooth_outputs = None

  j_parallel_non_inductive = (
      core_sources_lib.sum_total_j_parallel_non_inductive(
          basic_source_outputs=basic_source_outputs,
          source_models=source_models,
          bootstrap_current=bootstrap_current,
          geo=geo,
      )
  )
  total_psi_sources = core_sources_lib.j_parallel_to_psi_source(
      j_parallel_non_inductive, geo
  )
  match runtime_params.profile_conditions.psi_bc_source:
    case core_profile_runtime_params.PsiBoundaryConditionSource.I_P:
      right_face_constraint = None
      right_face_grad_constraint = (
          solver_state.psidot_right_face_grad_constraint
      )
    case core_profile_runtime_params.PsiBoundaryConditionSource.V_LOOP:
      right_face_constraint = jnp.asarray(
          runtime_params.profile_conditions.v_loop_lcfs,
          dtype=jax_utils.get_dtype(),
      )
      right_face_grad_constraint = None
    case _:
      raise ValueError(
          'Unknown psi_bc_source:'
          f' {runtime_params.profile_conditions.psi_bc_source}'
      )

  psi_diffusivity_multiplier_face = None
  if (
      continuous_sawtooth_outputs is not None
      and runtime_params.numerics.evolve_current
  ):
    psi_diffusivity_multiplier_face = (
        continuous_sawtooth_outputs.psi_diffusivity_multiplier_face
    )

  # Combine psi sources with core profiles to compute psidot (PDE dpsi/dt).
  psidot = psi_calculations.calculate_psidot(
      psi=solver_profiles.poloidal_flux.psi,
      sigma=conductivity.sigma,
      psi_sources=total_psi_sources,
      geo=geo,
      evolve_current=runtime_params.numerics.evolve_current,
      prescribed_psidot=runtime_params.profile_conditions.psidot,
      right_face_constraint=right_face_constraint,
      right_face_grad_constraint=right_face_grad_constraint,
      phi_b_dot=phi_b_dot,
      psi_diffusivity_multiplier_face=psi_diffusivity_multiplier_face,
  )
  # Under `anomalous_psi_diffusion` continuous sawteeth, `psidot` includes the
  # extra poloidal-flux diffusion operator. Compute the M = 1 collisional loop
  # voltage `psidot_collisional` (`sigma_neo * E_coll = j_tot - j_ni`) so
  # `OhmicHeatSource` can reconstruct `<j_tot.B>` directly from the psi-equation
  # operator without circular-geometry metric mismatch or O(alpha) subtractive
  # cancellation against `j_parallel_anomalous_psi_diffusion`.
  if psi_diffusivity_multiplier_face is not None:
    psidot_collisional = psi_calculations.calculate_psidot(
        psi=solver_profiles.poloidal_flux.psi,
        sigma=conductivity.sigma,
        psi_sources=total_psi_sources,
        geo=geo,
        evolve_current=True,
        prescribed_psidot=None,
        right_face_constraint=right_face_constraint,
        right_face_grad_constraint=right_face_grad_constraint,
        phi_b_dot=phi_b_dot,
        psi_diffusivity_multiplier_face=None,
    )
  else:
    psidot_collisional = None
  core_profiles = core_profiles_lib.CoreProfiles(
      kinetic=solver_profiles.kinetic,
      ions=solver_profiles.ions,
      poloidal_flux=solver_profiles.poloidal_flux,
      fast_ions=fast_ions,
      conductivity=conductivity,
      poloidal_velocity=poloidal_velocity.poloidal_velocity,
      psidot=psidot,
      psidot_collisional=psidot_collisional,
      j_parallel_non_inductive=j_parallel_non_inductive,
      phi_b_dot=phi_b_dot,
  )

  return (
      core_profiles,
      basic_source_outputs,
      updated_source_states,
      bootstrap_current,
      neoclassical_intermediates,
      continuous_sawtooth_outputs,
  )


def _evaluate_ibc_and_transport(
    runtime_params: runtime_params_lib.RuntimeParams,
    geo: geometry.Geometry,
    core_profiles: core_profiles_lib.CoreProfiles,
    pedestal_output: pedestal_model_output_lib.PedestalModelOutput,
    models: models_lib.Models,
    source_profiles: core_sources_lib.CoreSources,
    neoclassical_intermediates: (
        neoclassical_intermediates_lib.NeoclassicalIntermediates
    ),
    transport_state: transport_state_lib.TransportState,
    *,
    use_pereverzev: bool,
    mhd_transport: transport_coeffs.TransportCoeffs | None = None,
) -> tuple[
    internal_boundary_conditions_lib.InternalBoundaryConditions,
    transport_coeffs.CoreTransport,
    transport_state_lib.TransportState,
]:
  """Evaluates internal boundary conditions and transport coefficients."""
  internal_boundary_conditions = (
      internal_boundary_conditions_builder.build_internal_boundary_conditions(
          runtime_params=runtime_params,
          geo=geo,
          core_profiles=core_profiles,
          pedestal_model_output=pedestal_output,
          internal_boundary_condition_model=(
              models.internal_boundary_condition_model
          ),
          source_profiles=source_profiles,
      )
  )

  # Neoclassical and turbulent transport coefficients.
  neoclassical_transport = models.neoclassical_model.calculate_transport(
      runtime_params,
      geo,
      core_profiles,
      neoclassical_intermediates,
  )
  core_transport, updated_transport_state = (
      transport_coefficients_builder.calculate_all_transport_coeffs(
          transport_model=models.transport_model,
          runtime_params=runtime_params,
          geo=geo,
          core_profiles=core_profiles,
          pedestal_model_output=pedestal_output,
          transport_state=transport_state,
          neoclassical_transport=neoclassical_transport,
          internal_boundary_conditions=internal_boundary_conditions,
          use_pereverzev=use_pereverzev,
          mhd_transport=mhd_transport,
      )
  )
  return internal_boundary_conditions, core_transport, updated_transport_state


def evaluate_initial_state(
    runtime_params: runtime_params_lib.RuntimeParams,
    geo: geometry.Geometry,
    solver_state: solver_state_lib.SolverState,
    models: models_lib.Models,
) -> tuple[EvaluatedState, model_state_lib.ModelState]:
  """Evaluates derived state variables and initial model state at t = 0.

  Args:
    runtime_params: Runtime configuration parameters at t = 0.
    geo: Magnetic geometry at t = 0.
    solver_state: Initial primary profiles.
    models: Physical models configured for the simulation.

  Returns:
    A tuple of (EvaluatedState, initial_model_state).
  """
  _, initial_geometry_state = models.geometry_model.initialize(runtime_params)
  initial_source_states = models.source_models.initial_state(runtime_params)
  (
      core_profiles,
      basic_source_outputs,
      basic_source_states,
      bootstrap_current,
      neoclassical_intermediates,
      continuous_sawtooth_outputs,
  ) = _build_core_profiles(
      runtime_params=runtime_params,
      geo=geo,
      solver_state=solver_state,
      source_models=models.source_models,
      neoclassical_model=models.neoclassical_model,
      mhd_models=models.mhd_models,
      source_states=initial_source_states,
      explicit=True,
      calculate_anyway=True,
      phi_b_dot=initial_geometry_state.Phi_b_dot,
  )
  total_source_profiles, initial_source_states = (
      source_profile_builders.evaluate_dependent_sources(
          runtime_params=runtime_params,
          geo=geo,
          core_profiles=core_profiles,
          source_models=models.source_models,
          source_states=basic_source_states,
          basic_source_outputs=basic_source_outputs,
          bootstrap_current=bootstrap_current,
          phi_b_dot=initial_geometry_state.Phi_b_dot,
      )
  )
  initial_pedestal_output, initial_pedestal_state = (
      models.pedestal_model.initialize(
          runtime_params=runtime_params,
          geo=geo,
          core_profiles=core_profiles,
          source_profiles=total_source_profiles,
      )
  )
  mhd_transport = (
      continuous_sawtooth_outputs.transport
      if continuous_sawtooth_outputs is not None
      else None
  )
  (
      internal_boundary_conditions,
      core_transport,
      initial_transport_state,
  ) = _evaluate_ibc_and_transport(
      runtime_params=runtime_params,
      geo=geo,
      core_profiles=core_profiles,
      pedestal_output=initial_pedestal_output,
      models=models,
      source_profiles=total_source_profiles,
      neoclassical_intermediates=neoclassical_intermediates,
      transport_state=models.transport_model.initial_state(runtime_params),
      use_pereverzev=False,
      mhd_transport=mhd_transport,
  )
  mhd_outputs = (
      mhd_base.MHDOutputs(sawtooth=continuous_sawtooth_outputs)
      if continuous_sawtooth_outputs is not None
      else None
  )
  evaluated_state = EvaluatedState(
      core_profiles=core_profiles,
      core_sources=total_source_profiles,
      core_transport=core_transport,
      pedestal_output=initial_pedestal_output,
      internal_boundary_conditions=internal_boundary_conditions,
      mhd_outputs=mhd_outputs,
  )
  initial_model_state = model_state_lib.ModelState(
      geometry=initial_geometry_state,
      pedestal=initial_pedestal_state,
      transport=initial_transport_state,
      sources=initial_source_states,
  )
  return evaluated_state, initial_model_state
