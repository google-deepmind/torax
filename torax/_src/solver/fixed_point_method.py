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

"""Carries out the fixed point method for the PDE solution.

Picard iterations to approximate the nonlinear solution. If
runtime_params_slice.solver.use_fixed_point is False, reverts to
a standard linear solution.
"""


import jax
from jax import numpy as jnp
from torax._src import jax_utils
from torax._src import model_state as model_state_lib
from torax._src.config import runtime_params as runtime_params_lib
from torax._src.core_profiles import solver_state
from torax._src.fvm import block_1d_coeffs
from torax._src.fvm import calc_coeffs
from torax._src.fvm import cell_variable
from torax._src.fvm import implicit_solve_block
from torax._src.geometry import geometry
from torax._src.orchestration import explicit_model_outputs as explicit_model_outputs_lib
from torax._src.solver import jax_fixed_point


@jax.jit(
    static_argnames=[
        'coeffs_callback',
    ],
)
def fixed_point_method(
    dt: jax.Array,
    runtime_params_t_plus_dt: runtime_params_lib.RuntimeParams,
    geo_t_plus_dt: geometry.Geometry,
    x_old: tuple[cell_variable.CellVariable, ...],
    x_new_guess: tuple[cell_variable.CellVariable, ...],
    solver_state_t_plus_dt: solver_state.SolverState,
    coeffs_exp: block_1d_coeffs.Block1DCoeffs,
    coeffs_callback: calc_coeffs.CoeffsCallback,
    explicit_model_outputs: explicit_model_outputs_lib.ExplicitModelOutputs,
    model_state: model_state_lib.ModelState,
) -> tuple[tuple[cell_variable.CellVariable, ...], jax.Array]:
  """Fixed-point method.

  Args:
    dt: current timestep
    runtime_params_t_plus_dt: Runtime parameters corresponding to the next time
      step, needed for the implicit PDE coefficients.
    geo_t_plus_dt: Geometry at the next time step.
    x_old: Tuple of CellVariables correspond to the evolving core profiles at
      time t.
    x_new_guess: Tuple of CellVariables corresponding to the initial guess for
      the next time step.
    solver_state_t_plus_dt: Primary profiles at the next time step.
    coeffs_exp: Block1DCoeffs PDE coefficients at beginning of timestep.
    coeffs_callback: coefficient callback function.
    explicit_model_outputs: Explicit model outputs evaluated at time t.
    model_state: State of models across timesteps.

  Returns:
    A tuple `(x_new, iterations)` containing the solution of evolving core
    profile state variables and the number of iterations performed.
  """
  solver_params = runtime_params_t_plus_dt.solver

  # fixed-point loop. Will only be traversed once if not in
  # fixed-point mode
  def loop_body(x_new_guess):
    coeffs_new = coeffs_callback(
        runtime_params_t_plus_dt,
        geo_t_plus_dt,
        solver_state_t_plus_dt,
        x=x_new_guess,
        explicit_model_outputs=explicit_model_outputs,
        model_state=model_state,
        allow_pereverzev=True,
    )

    return implicit_solve_block.implicit_solve_block(
        dt=dt,
        x_old=x_old,
        x_new_guess=x_new_guess,
        coeffs_old=coeffs_exp,
        coeffs_new=coeffs_new,
        theta_implicit=solver_params.theta_implicit,
        implicit_solver_type=solver_params.implicit_solver_type,
    )

  if solver_params.use_fixed_point:
    x_new, iterations = jax_fixed_point.fixed_point(
        loop_body,
        x_new_guess,
        maxiter=solver_params.n_fixed_point_iterations + 1,
        atol=solver_params.fixed_point_atol,
        rtol=solver_params.fixed_point_rtol,
        termination_criterion=solver_params.fixed_point_termination_criterion,
        use_backtracking=solver_params.fixed_point_use_backtracking,
        sufficient_decrease=solver_params.fixed_point_sufficient_decrease,
        step_size_reduction_factor=solver_params.delta_reduction_factor,
    )
  else:
    x_new = loop_body(x_new_guess)
    iterations = jnp.array(1, dtype=jax_utils.get_int_dtype())
  return x_new, iterations
