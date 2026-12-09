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

"""Logic which controls the stepping over time of the simulation."""

import dataclasses
import functools

import chex
import jax
from jax import numpy as jnp
from torax._src import array_typing
from torax._src import constants
from torax._src import jax_utils
from torax._src import model_state as model_state_lib
from torax._src.config import build_runtime_params
from torax._src.config import runtime_params as runtime_params_lib
from torax._src.core_profiles import updaters
from torax._src.edge import base as edge_base
from torax._src.geometry import geometry

from torax._src.mhd.sawtooth import sawtooth_solver as sawtooth_solver_lib
from torax._src.orchestration import adaptive_step
from torax._src.orchestration import explicit_model_outputs as explicit_model_outputs_lib
from torax._src.orchestration import sawtooth_step
from torax._src.orchestration import sim_error
from torax._src.orchestration import sim_state
from torax._src.orchestration import step_function_processing
from torax._src.orchestration import whilei_loop
from torax._src.output_tools import post_processing
from torax._src.solver import solver as solver_lib
from torax._src.solver import (
    solver_numeric_outputs as solver_numeric_outputs_lib,
)
from torax._src.time_step_calculator import time_step_calculator as ts


# pylint: disable=invalid-name


@jax.jit(static_argnames=['allow_backtracking'])
def _check_for_errors(
    output_state: sim_state.SimState,
    post_processed_outputs: post_processing.PostProcessedOutputs,
    T_min_eV: array_typing.FloatScalar,
    allow_backtracking: bool,
) -> array_typing.IntScalar:
  """Single fused XLA check returning the integer value of the `SimError`."""
  core_profiles = output_state.core_profiles
  # In decreasing order of priority. Reaching the minimum time step (which is
  # the case if the solver did not converge with adaptive stepping) is often
  # caused by other errors, so those are checked first to be more informative.
  reached_min_dt = (
      output_state.solver_numeric_outputs.solver_error_state == 1
      if allow_backtracking
      else False
  )
  errors = (
      (
          sim_error.SimError.LOW_TEMPERATURE_COLLAPSE,
          core_profiles.below_minimum_temperature(T_min_eV),
      ),
      (
          sim_error.SimError.NEGATIVE_CORE_PROFILES,
          core_profiles.negative_temperature_or_density(),
      ),
      (sim_error.SimError.NAN_DETECTED, output_state.has_nan()),
      (
          sim_error.SimError.QUASINEUTRALITY_BROKEN,
          ~core_profiles.quasineutrality_satisfied(),
      ),
      (sim_error.SimError.NAN_DETECTED, post_processed_outputs.has_nan()),
      (sim_error.SimError.REACHED_MIN_DT, reached_min_dt),
  )
  return jnp.select(
      [has_error for _, has_error in errors],
      [error.value for error, _ in errors],
      default=sim_error.SimError.NO_ERROR.value,
  )


@jax.tree_util.register_pytree_node_class
class SimulationStepFn:
  """Advances the TORAX simulation one time step.

  Unlike the Solver class, which updates certain parts of the state, a
  SimulationStepFn takes in the ToraxSimState and outputs the updated
  ToraxSimState, which contains not only the CoreProfiles but also extra
  simulation state useful for stepping as well as extra outputs useful for
  inspection inside the main run loop in `run_simulation()`. It wraps calls to
  Solver with useful features to increase robustness for convergence, like
  dt-backtracking.
  """

  def __init__(
      self,
      solver: solver_lib.Solver,
      time_step_calculator: ts.TimeStepCalculator,
      runtime_params_provider: build_runtime_params.RuntimeParamsProvider,
  ):
    """Initializes the SimulationStepFn.

    Args:
      solver: Evolves the core profiles.
      time_step_calculator: Calculates the dt for each time step.
      runtime_params_provider: Object that returns a set of runtime parameters
        which may change from time step to time step or simulation run to run.
    """
    self._solver = solver
    if self._solver.models.mhd_models.sawtooth_models is not None:
      self._sawtooth_solver = sawtooth_solver_lib.SawtoothSolver(
          models=self._solver.models,
      )
    else:
      self._sawtooth_solver = None
    self._time_step_calculator = time_step_calculator
    self._runtime_params_provider = runtime_params_provider

  @property
  def runtime_params_provider(
      self,
  ) -> build_runtime_params.RuntimeParamsProvider:
    """Returns the `RuntimeParamsProvider` used by the step function."""
    return self._runtime_params_provider

  def tree_flatten(self):
    """Flattens the SimulationStepFn for JAX PyTree registration."""
    children = (self._runtime_params_provider,)
    aux_data = (
        self._solver,
        self._time_step_calculator,
    )
    return children, aux_data

  @classmethod
  def tree_unflatten(cls, aux_data, children):
    """Unflattens a SimulationStepFn from JAX auxiliary data and children."""
    return cls(
        solver=aux_data[0],
        time_step_calculator=aux_data[1],
        runtime_params_provider=children[0],
    )

  @property
  def solver(self) -> solver_lib.Solver:
    """Returns the `Solver` used by the step function."""
    return self._solver

  @property
  def time_step_calculator(self) -> ts.TimeStepCalculator:
    """Returns the `TimeStepCalculator` used by the step function."""
    return self._time_step_calculator

  def is_done(
      self,
      t: jax.Array,
      runtime_params_overrides: (
          build_runtime_params.RuntimeParamsProvider | None
      ) = None,
  ) -> bool | jax.Array:
    """Returns whether the simulation has reached `t_final`."""
    runtime_params_provider = (
        runtime_params_overrides or self._runtime_params_provider
    )
    return self._time_step_calculator.is_done(
        t=t,
        t_final=runtime_params_provider.time_step_calculator.t_final,
        tolerance=runtime_params_provider.time_step_calculator.tolerance,
    )

  def check_for_errors(
      self,
      output_state: sim_state.SimState,
      post_processed_outputs: post_processing.PostProcessedOutputs,
      runtime_params_overrides: (
          build_runtime_params.RuntimeParamsProvider | None
      ) = None,
  ) -> sim_error.SimError:
    """Checks for errors in the simulation state and post-processed outputs.

    Args:
      output_state: Simulation state to check.
      post_processed_outputs: Post-processed outputs to check.
      runtime_params_overrides: Optional runtime parameters provider override.

    Returns:
      A `SimError` enum value indicating any detected error, or
      `SimError.NO_ERROR` if none.
    """
    error = sim_error.SimError(
        int(
            self.check_for_errors_jax(
                output_state,
                post_processed_outputs,
                runtime_params_overrides=runtime_params_overrides,
            )
        )
    )
    # Log details only for the component responsible for the error.
    if error == sim_error.SimError.NEGATIVE_CORE_PROFILES:
      output_state.check_for_errors()
    elif error == sim_error.SimError.NAN_DETECTED:
      if output_state.check_for_errors() == sim_error.SimError.NO_ERROR:
        post_processed_outputs.check_for_errors()
    return error

  def check_for_errors_jax(
      self,
      output_state: sim_state.SimState,
      post_processed_outputs: post_processing.PostProcessedOutputs,
      runtime_params_overrides: (
          build_runtime_params.RuntimeParamsProvider | None
      ) = None,
  ) -> array_typing.IntScalar:
    """JAX-traceable `check_for_errors`, returning the value of the `SimError`."""
    runtime_params_provider = (
        runtime_params_overrides or self._runtime_params_provider
    )
    return _check_for_errors(
        output_state,
        post_processed_outputs,
        runtime_params_provider.numerics.T_min_eV,
        bool(runtime_params_provider.time_step_calculator.allow_backtracking),
    )

  @jax.jit
  def __call__(
      self,
      input_state: sim_state.SimState,
      previous_post_processed_outputs: post_processing.PostProcessedOutputs,
      max_dt: chex.Numeric = jnp.inf,
      runtime_params_overrides: (
          build_runtime_params.RuntimeParamsProvider | None
      ) = None,
  ) -> tuple[
      sim_state.SimState,
      post_processing.PostProcessedOutputs,
  ]:
    """Advances the simulation state one time step.

      If a sawtooth model is provided, it will be checked to see if a sawtooth
    should trigger. If it does, the sawtooth model will be applied and instead
    of a full PDE solve, the step_fn will return early with a state following
    sawtooth redistribution, at a t+dt set by the sawtooth model.

    Args:
      input_state: State at the start of the time step, including the core
        profiles which are being evolved.
      previous_post_processed_outputs: Post-processed outputs from the previous
        time step.
      max_dt: The maximum time step duration to allow the simulation to take. If
        set this will override the properties set in the time_step_calculator
        config. If this is infinite, the time step duration will be chosen based
        on the values set in the time_step_calculator config.
      runtime_params_overrides: Runtime parameters to override the ones set in
        the runtime params provider.

    Returns:
      ToraxSimState containing:
        - the core profiles at the end of the time step.
        - time and time step calculator state info.
        - core_sources and core_transport at the end of the time step.
        - solver_numeric_outputs. This contains the number of iterations
          performed in the solver and the error state. The error states are:
            0 if solver converged with fine tolerance for this step
            1 if solver did not converge for this step (was above coarse tol)
            2 if solver converged within coarse tolerance. Allowed to pass with
              a warning. Occasional error=2 has low impact on final sim state.
      PostProcessedOutputs containing:
        - post-processed outputs at the end of the time step.
        - cumulative quantities.
      SimError indicating if an error has occurred during simulation.
    """
    runtime_params_provider = (
        runtime_params_overrides or self.runtime_params_provider
    )
    (
        runtime_params_t,
        geo_t,
        explicit_model_outputs,
        edge_outputs,
        model_state_t,
    ) = step_function_processing.pre_step(
        input_state=input_state,
        runtime_params_provider=runtime_params_provider,
        models=self._solver.models,
    )

    def _step():
      """Take either the adaptive or fixed step, depending on the config."""
      step_args = (
          max_dt,
          runtime_params_t,
          geo_t,
          explicit_model_outputs,
          edge_outputs,
          input_state,
          previous_post_processed_outputs,
          runtime_params_provider,
          model_state_t,
      )
      # If dt backtracking is enabled, take the adaptive step if the max_dt is
      # greater than the min_dt, otherwise take the fixed step.
      if runtime_params_provider.time_step_calculator.allow_backtracking:
        return jax.lax.cond(
            max_dt > runtime_params_t.time_step_calculator.min_dt,
            self._adaptive_step,
            self._fixed_step,
            *step_args,
        )
      else:
        return self._fixed_step(*step_args)

    if self._sawtooth_solver is not None:
      output_state, post_processed_outputs = self._sawtooth_step(
          max_dt,
          runtime_params_t,
          geo_t,
          explicit_model_outputs,
          edge_outputs,
          input_state,
          previous_post_processed_outputs,
          runtime_params_provider,
          model_state_t,
      )

      output_state, post_processed_outputs = jax.lax.cond(
          # If the current state is a sawtooth and the previous state was not,
          # then we triggered a sawtooth crash and exit early.
          output_state.solver_numeric_outputs.sawtooth_crash
          & ~input_state.solver_numeric_outputs.sawtooth_crash,
          lambda: (output_state, post_processed_outputs),
          _step,
      )
    else:
      # If no sawtooth model is provided, take a normal step.
      output_state, post_processed_outputs = _step()

    return output_state, post_processed_outputs

  def fixed_time_step(
      self,
      dt: array_typing.Array,
      input_state: sim_state.SimState,
      previous_post_processed_outputs: post_processing.PostProcessedOutputs,
      runtime_params_overrides: (
          build_runtime_params.RuntimeParamsProvider | None
      ) = None,
  ) -> tuple[
      sim_state.SimState,
      post_processing.PostProcessedOutputs,
  ]:
    """Runs the simulation until it has advanced by dt.

    Args:
      dt: Total time duration to advance the simulation by.
      input_state: State at the start of the time step.
      previous_post_processed_outputs: Post-processed outputs from the previous
        time step.
      runtime_params_overrides: Optional runtime parameters provider override.

    Returns:
      Tuple of (`SimState`, `PostProcessedOutputs`) after advancing by `dt`
      (or less if the simulation exits early due to an error).
    """
    remaining_dt = dt

    def cond(args):
      remaining_dt, prev_state, _ = args
      # If adaptive dt is enabled and the solver errors then we must have
      # reached the minimum time step, so we should exit the simulation
      # and an error will be raised when the state is checked. Here we set a
      # the bool min_dt_reached to True to indicate that we should exit the
      # simulation.
      runtime_params_provider = (
          runtime_params_overrides or self.runtime_params_provider
      )
      if runtime_params_provider.time_step_calculator.allow_backtracking:
        exit_min_dt = prev_state.solver_numeric_outputs.solver_error_state == 1
      else:
        exit_min_dt = False
      return jnp.logical_and(
          remaining_dt > constants.CONSTANTS.eps, ~exit_min_dt
      )

    def body(args):
      remaining_dt, prev_state, prev_post_processed = args
      output_state, post_processed_outputs = self(
          prev_state,
          prev_post_processed,
          max_dt=remaining_dt,
          runtime_params_overrides=runtime_params_overrides,
      )
      remaining_dt -= output_state.dt
      return remaining_dt, output_state, post_processed_outputs

    remaining_dt, output_state, post_processed_outputs = jax.lax.while_loop(
        cond,
        body,
        (remaining_dt, input_state, previous_post_processed_outputs),
    )
    # TODO(b/456188184): Add a return value for the number of steps, sawtooth
    # crashes, and solver error states etc.
    # Set the dt to the original dt passed to the function, and the t to the
    # final time.
    # In case we exited early return the actual elapsed dt.
    elapsed_dt = dt - remaining_dt
    output_state = dataclasses.replace(
        output_state,
        t=input_state.t + elapsed_dt,
        dt=elapsed_dt,
    )
    return output_state, post_processed_outputs

  @jax.jit
  def jitted_fixed_time_step(
      self,
      dt: array_typing.Array,
      input_state: sim_state.SimState,
      previous_post_processed_outputs: post_processing.PostProcessedOutputs,
      runtime_params_overrides: (
          build_runtime_params.RuntimeParamsProvider | None
      ) = None,
  ) -> tuple[
      sim_state.SimState,
      post_processing.PostProcessedOutputs,
  ]:
    """Runs the simulation until it has advanced by dt (JIT-compiled).

    Args:
      dt: Total time duration to advance the simulation by.
      input_state: State at the start of the time step.
      previous_post_processed_outputs: Post-processed outputs from the previous
        time step.
      runtime_params_overrides: Optional runtime parameters provider override.

    Returns:
      Tuple of (`SimState`, `PostProcessedOutputs`) after advancing by `dt`
      (or less if the simulation exits early due to an error).
    """
    return self.fixed_time_step(
        dt,
        input_state,
        previous_post_processed_outputs,
        runtime_params_overrides,
    )

  def _sawtooth_step(
      self,
      max_dt: chex.Numeric,
      runtime_params_t: runtime_params_lib.RuntimeParams,
      geo_t: geometry.Geometry,
      explicit_model_outputs: explicit_model_outputs_lib.ExplicitModelOutputs,
      edge_outputs: edge_base.EdgeModelOutputs | None,
      input_state: sim_state.SimState,
      previous_post_processed_outputs: post_processing.PostProcessedOutputs,
      runtime_params_provider: build_runtime_params.RuntimeParamsProvider,
      model_state_t: model_state_lib.ModelState,
  ) -> tuple[
      sim_state.SimState,
      post_processing.PostProcessedOutputs,
  ]:
    """Performs a simulation step if a sawtooth crash is triggered."""
    sawtooth_params = runtime_params_t.mhd.sawtooth
    # Sawtooth params should always be provided if a sawtooth model is
    # provided.
    assert sawtooth_params is not None, 'Sawtooth params are None'

    def _sawtooth_step_fn():
      assert self._sawtooth_solver is not None
      return sawtooth_step.sawtooth_step(
          sawtooth_solver=self._sawtooth_solver,
          runtime_params_t=runtime_params_t,
          runtime_params_provider=runtime_params_provider,
          geo_t=geo_t,
          explicit_model_outputs=explicit_model_outputs,
          edge_outputs=edge_outputs,
          input_state=input_state,
          input_post_processed_outputs=previous_post_processed_outputs,
          time_step_calculator_state_t=input_state.time_step_calculator_state,
          model_state_t=model_state_t,
      )

    # Skip the sawtooth check and return the input state unchanged if the
    # previous step was a sawtooth crash or if max_dt < crash_step_duration.
    # Otherwise check whether a sawtooth triggers; if it does, apply
    # redistribution over crash_step_duration instead of a full PDE solve.
    return jax.lax.cond(
        jnp.logical_or(
            input_state.solver_numeric_outputs.sawtooth_crash,
            max_dt < sawtooth_params.crash_step_duration,
        ),
        lambda *args: (input_state, previous_post_processed_outputs),
        _sawtooth_step_fn,
    )

  def _adaptive_step(
      self,
      max_dt: chex.Numeric,
      runtime_params_t: runtime_params_lib.RuntimeParams,
      geo_t: geometry.Geometry,
      explicit_model_outputs: explicit_model_outputs_lib.ExplicitModelOutputs,
      edge_outputs: edge_base.EdgeModelOutputs | None,
      input_state: sim_state.SimState,
      previous_post_processed_outputs: post_processing.PostProcessedOutputs,
      runtime_params_provider: build_runtime_params.RuntimeParamsProvider,
      model_state_t: model_state_lib.ModelState,
  ) -> tuple[
      sim_state.SimState,
      post_processing.PostProcessedOutputs,
  ]:
    """Performs a (possibly) adaptive simulation step."""
    evolving_names = runtime_params_t.numerics.evolving_names
    initial_dt = self.time_step_calculator.next_dt(
        runtime_params_t.time_step_calculator,
        input_state,
    )
    initial_dt = jnp.minimum(initial_dt, max_dt)
    initial_loop_stats = {
        'inner_solver_iterations': jnp.array(0, jax_utils.get_int_dtype()),
    }
    initial_state = adaptive_step.create_initial_state(
        input_state,
        evolving_names,
        initial_dt,
        runtime_params_t,
        geo_t,
    )

    result = whilei_loop.whilei_loop(
        adaptive_step.cond_fun,
        functools.partial(
            adaptive_step.compute_state,
            solver=self.solver,
            time_step_calculator=self.time_step_calculator,
        ),
        (
            initial_state,
            initial_loop_stats,
        ),
        initial_dt,
        runtime_params_t,
        geo_t,
        input_state,
        explicit_model_outputs,
        edge_outputs,
        runtime_params_provider,
        model_state_t,
    )
    assert isinstance(
        result.state, adaptive_step.AdaptiveStepState
    ), 'adaptive step state is not the expected type.'

    final_solver_numeric_outputs = (
        solver_numeric_outputs_lib.SolverNumericOutputs(
            solver_error_state=jnp.array(
                result.state.solver_numeric_outputs.solver_error_state,
                jax_utils.get_int_dtype(),
            ),
            outer_solver_iterations=jnp.array(
                result.counter, jax_utils.get_int_dtype()
            ),
            inner_solver_iterations=jnp.array(
                result.loop_statistics['inner_solver_iterations'],
                jax_utils.get_int_dtype(),
            ),
            sawtooth_crash=False,
        )
    )
    output_state, post_processed_outputs = (
        step_function_processing.finalize_outputs(
            t=input_state.t,
            dt=result.state.dt,
            x_new=result.state.x_new,
            solver_numeric_outputs=final_solver_numeric_outputs,
            runtime_params_t_plus_dt=result.state.runtime_params,
            geometry_t_plus_dt=result.state.geo,
            solver_state_t_plus_dt=result.state.solver_state,
            explicit_model_outputs=explicit_model_outputs,
            edge_outputs=edge_outputs,
            models=self._solver.models,
            evolving_names=evolving_names,
            input_post_processed_outputs=previous_post_processed_outputs,
            time_step_calculator_state_t=input_state.time_step_calculator_state,
            model_state_t=result.state.model_state,
        )
    )
    return output_state, post_processed_outputs

  def _fixed_step(
      self,
      max_dt: chex.Numeric,
      runtime_params_t: runtime_params_lib.RuntimeParams,
      geo_t: geometry.Geometry,
      explicit_model_outputs: explicit_model_outputs_lib.ExplicitModelOutputs,
      edge_outputs: edge_base.EdgeModelOutputs | None,
      input_state: sim_state.SimState,
      previous_post_processed_outputs: post_processing.PostProcessedOutputs,
      runtime_params_provider: build_runtime_params.RuntimeParamsProvider,
      model_state_t: model_state_lib.ModelState,
  ) -> tuple[
      sim_state.SimState,
      post_processing.PostProcessedOutputs,
  ]:
    """Performs a single simulation step."""
    dt = self.time_step_calculator.next_dt(
        runtime_params_t.time_step_calculator,
        input_state,
    )
    dt = jnp.minimum(dt, max_dt)

    runtime_params_t_plus_dt, geo_t_plus_dt, updated_geometry_state = (
        build_runtime_params.step_consistent_runtime_params_and_geometry(
            t=input_state.t + dt,
            dt=dt,
            geometry_state=model_state_t.geometry,
            runtime_params_provider=runtime_params_provider,
            geometry_model=self._solver.models.geometry_model,
            edge_outputs=edge_outputs,
            core_profiles=input_state.core_profiles,
        )
    )
    solver_state_t, solver_state_t_plus_dt = (
        updaters.provide_solver_states(
            dt=dt,
            runtime_params_t=runtime_params_t,
            runtime_params_t_plus_dt=runtime_params_t_plus_dt,
            geo_t_plus_dt=geo_t_plus_dt,
            core_profiles_t=input_state.core_profiles,
        )
    )
    model_state = dataclasses.replace(
        model_state_t,
        geometry=updated_geometry_state,
    )
    x_new, solver_numeric_outputs = self._solver(
        t=input_state.t,
        dt=dt,
        runtime_params_t=runtime_params_t,
        runtime_params_t_plus_dt=runtime_params_t_plus_dt,
        geo_t=geo_t,
        geo_t_plus_dt=geo_t_plus_dt,
        solver_state_t=solver_state_t,
        solver_state_t_plus_dt=solver_state_t_plus_dt,
        explicit_model_outputs=explicit_model_outputs,
        model_state=model_state,
    )
    output_state, post_processed_outputs = (
        step_function_processing.finalize_outputs(
            t=input_state.t,
            dt=dt,
            x_new=x_new,
            solver_numeric_outputs=solver_numeric_outputs,
            runtime_params_t_plus_dt=runtime_params_t_plus_dt,
            geometry_t_plus_dt=geo_t_plus_dt,
            solver_state_t_plus_dt=solver_state_t_plus_dt,
            explicit_model_outputs=explicit_model_outputs,
            edge_outputs=edge_outputs,
            models=self._solver.models,
            evolving_names=runtime_params_t.numerics.evolving_names,
            input_post_processed_outputs=previous_post_processed_outputs,
            time_step_calculator_state_t=input_state.time_step_calculator_state,
            model_state_t=model_state,
        )
    )
    return output_state, post_processed_outputs
