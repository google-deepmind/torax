# Copyright 2025 DeepMind Technologies Limited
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
"""Solver methods for the extended Lengyel model."""

import copy
import dataclasses
import enum
import functools
import jax
from jax import numpy as jnp
from torax._src import constants
from torax._src import math_utils
from torax._src.edge.extended_lengyel import collisional_radiative_models
from torax._src.edge.extended_lengyel import divertor_sol_1d as divertor_sol_1d_lib
from torax._src.edge.extended_lengyel import extended_lengyel_defaults
from torax._src.solver import jax_root_finding
# pylint: disable=invalid-name

# Scale factors for physics calculations to avoid numerical issues in fp32.
# Defined via integer base-10 exponents so that derived scale factors are
# computed from exact integer arithmetic rather than products of extreme floats.
_LINT_SCALE_EXPONENT = 30
_DENSITY_SCALE_EXPONENT = -20
_HEAT_FLUX_SCALE_EXPONENT = -5
_LINT_SCALE_FACTOR = 10.0**_LINT_SCALE_EXPONENT
_DENSITY_SCALE_FACTOR = 10.0**_DENSITY_SCALE_EXPONENT
_HEAT_FLUX_SCALE_FACTOR = 10.0**_HEAT_FLUX_SCALE_EXPONENT
# Converts k * L_INT (with scaled density and L_INT) into the units of the
# scaled squared heat flux. Equal to 1.0 for the current choice of exponents.
_LINT_K_INVERSE_SCALE_FACTOR = 10.0 ** (
    _LINT_SCALE_EXPONENT
    + 2 * _DENSITY_SCALE_EXPONENT
    - 2 * _HEAT_FLUX_SCALE_EXPONENT
)

# scale factors for residuals
_KAPPA_SCALE_FACTOR = 1e-3
_C_Z_SCALE_FACTOR = 1e2

# Safety catch for hybrid solver
_T_E_LOWER_BOUND = 1.0e-2  # in eV


class PhysicsOutcome(enum.IntEnum):
  """Status of the _solve_for_qcc or _solve_for_c_z_prefactor calculations.

  Attributes:
    SUCCESS: The calculation was successful.
    C_Z_PREFACTOR_NEGATIVE: c_z_prefactor was negative. This is unphysical and
      indicates that even with no seeded impurities, a value lower than the
      target temperature is reached. To reach the target temperature, we thus
      need added heating with "negative impurities" which is not physically
      possible.
    QCC_SQUARED_NEGATIVE: qcc_squared was negative. This is unphysical and
      indicates that so much power has been lost such that the target
      temperature would be negative according to the formulations used in the
      model. This indicates full detachment.
  """

  SUCCESS = 0
  C_Z_PREFACTOR_NEGATIVE = 1
  Q_CC_SQUARED_NEGATIVE = 2


class FixedPointOutcome(enum.IntEnum):
  """Status of the fixed-point iterative solver.

  Attributes:
    SUCCESS: The solver ran successfully. Currently this is the only possible
      outcome since no convergence criteria (e.g. tolerance) are used.
  """

  SUCCESS = 0


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class ExtendedLengyelSolverStatus:
  """Container for solver status outputs.

  Attributes:
    physics_outcome: Outcome of the physics helper functions. See
      `extended_lengyel_solvers.PhysicsOutcome` for details.
    numerics_outcome: Outcome of the numerical solver. This will be a
      `jax_root_finding.RootMetadata` for the Newton-Raphson solver, or a
      `extended_lengyel_solvers.FixedPointOutcome` for the fixed-point solver.
  """

  physics_outcome: jax.Array | PhysicsOutcome
  numerics_outcome: jax_root_finding.RootMetadata | FixedPointOutcome


def inverse_mode_fixed_point_solver(
    initial_sol_model: divertor_sol_1d_lib.DivertorSOL1D,
    iterations: int = extended_lengyel_defaults.FIXED_POINT_ITERATIONS,
) -> tuple[divertor_sol_1d_lib.DivertorSOL1D, ExtendedLengyelSolverStatus]:
  """Runs the fixed-point iterative solver for the inverse mode."""

  def body_fun(_, carry):

    current_sol_model, _ = carry

    current_sol_model.state.q_parallel = divertor_sol_1d_lib.calc_q_parallel(
        params=current_sol_model.params,
        T_e_separatrix=current_sol_model.T_e_separatrix,
        alpha_t=current_sol_model.state.alpha_t,
    )

    # Solve for the impurity concentration required to achieve the target
    # temperature for a given q_parallel. This also updates the divertor and
    # separatrix Z_eff values in sol_model, used downstream.
    c_z_prefactor, physics_outcome = _solve_for_c_z_prefactor(
        sol_model=current_sol_model
    )
    # Clip to physical values (non-negative impurity concentration).
    current_sol_model.state.c_z_prefactor = jnp.maximum(c_z_prefactor, 0.0)

    # Update alpha_t for the next loop iteration.
    current_sol_model.state.alpha_t = divertor_sol_1d_lib.calc_alpha_t(
        params=current_sol_model.params,
        T_e_separatrix=current_sol_model.T_e_separatrix,
        Z_eff_separatrix=current_sol_model.Z_eff_separatrix,
    )

    # Update kappa_e for the next loop iteration.
    current_sol_model.state.kappa_e = divertor_sol_1d_lib.calc_kappa_e(
        current_sol_model.divertor_Z_eff
    )

    # Returning the updated-in-place current_sol_model.
    return current_sol_model, physics_outcome

  final_sol_model, physics_outcome = jax.lax.fori_loop(
      lower=0,
      upper=iterations,
      body_fun=body_fun,
      init_val=(initial_sol_model, PhysicsOutcome.SUCCESS),
  )

  solver_status = ExtendedLengyelSolverStatus(
      physics_outcome=physics_outcome,
      numerics_outcome=FixedPointOutcome.SUCCESS,
  )

  return final_sol_model, solver_status


def forward_mode_fixed_point_solver(
    initial_sol_model: divertor_sol_1d_lib.DivertorSOL1D,
    iterations: int = extended_lengyel_defaults.FIXED_POINT_ITERATIONS,
    relaxation_factor: float = (
        extended_lengyel_defaults.FIXED_POINT_RELAXATION_FACTOR
    ),
) -> tuple[divertor_sol_1d_lib.DivertorSOL1D, ExtendedLengyelSolverStatus]:
  """Runs the fixed-point iterative solver for the forward mode."""

  def body_fun(i, carry):

    current_sol_model, _ = carry

    # Store previous state values for under-relaxation after the first step.
    prev_state = copy.copy(current_sol_model.state)

    # Relaxation function needed for fixed point iteration in forward mode for
    # stability. Applied only after the first iteration (i > 0).
    def _relax(new_value, prev_value):
      return jnp.where(
          i > 0,
          relaxation_factor * new_value
          + (1.0 - relaxation_factor) * prev_value,
          new_value,
      )

    # Update state variables in-place (with relaxation) in causal Gauss-Seidel /
    # SOR order: q_parallel -> (q_cc) -> T_e_target -> kappa_e -> alpha_t.
    #
    # Each step updates current_sol_model.state immediately so downstream
    # properties (T_e_separatrix, divertor_entrance_electron_temp,
    # divertor_Z_eff, Z_eff_separatrix) use the latest relaxed values:
    #
    # 1. q_parallel is updated first from upstream power and alpha_t so that
    #    _solve_for_qcc and calc_T_e_target have a consistent heat flux.
    # 2. T_e_target is updated from q_cc and sets the downstream temperature
    #    profile used by divertor_Z_eff (which does not depend on alpha_t).
    # 3. kappa_e is updated from divertor_Z_eff before alpha_t because
    #    T_e_separatrix and Z_eff_separatrix depend on kappa_e.
    # 4. alpha_t is updated last and feeds directly into calc_q_parallel on the
    #    next iteration.
    new_q_parallel = divertor_sol_1d_lib.calc_q_parallel(
        params=current_sol_model.params,
        T_e_separatrix=current_sol_model.T_e_separatrix,
        alpha_t=current_sol_model.state.alpha_t,
    )
    current_sol_model.state.q_parallel = _relax(
        new_q_parallel, prev_state.q_parallel
    )

    # Calculate heat flux at the cc-interface for fixed impurity concentrations.
    new_q_cc, physics_outcome = _solve_for_qcc(sol_model=current_sol_model)

    # Calculate new target electron temperature with forward two-point model.
    # Clip to small positive value to avoid NaNs.
    new_T_e_target = jnp.maximum(
        divertor_sol_1d_lib.calc_T_e_target(
            sol_model=current_sol_model,
            parallel_heat_flux_at_cc_interface=new_q_cc,
        ),
        constants.CONSTANTS.eps,
    )
    current_sol_model.state.T_e_target = _relax(
        new_T_e_target, prev_state.T_e_target
    )

    # Update kappa_e and alpha_t for the next iteration.
    current_sol_model.state.kappa_e = divertor_sol_1d_lib.calc_kappa_e(
        current_sol_model.divertor_Z_eff
    )

    new_alpha_t = divertor_sol_1d_lib.calc_alpha_t(
        params=current_sol_model.params,
        T_e_separatrix=current_sol_model.T_e_separatrix,
        Z_eff_separatrix=current_sol_model.Z_eff_separatrix,
    )
    current_sol_model.state.alpha_t = _relax(new_alpha_t, prev_state.alpha_t)

    return current_sol_model, physics_outcome

  final_sol_model, physics_outcome = jax.lax.fori_loop(
      lower=0,
      upper=iterations,
      body_fun=body_fun,
      init_val=(initial_sol_model, PhysicsOutcome.SUCCESS),
  )

  solver_status = ExtendedLengyelSolverStatus(
      physics_outcome=physics_outcome,
      numerics_outcome=FixedPointOutcome.SUCCESS,
  )

  return final_sol_model, solver_status


def forward_mode_newton_solver(
    initial_sol_model: divertor_sol_1d_lib.DivertorSOL1D,
    maxiter: int = extended_lengyel_defaults.NEWTON_RAPHSON_ITERATIONS,
    tol: float = extended_lengyel_defaults.NEWTON_RAPHSON_TOL,
    tau_min: float = extended_lengyel_defaults.NEWTON_RAPHSON_TAU_MIN,
) -> tuple[divertor_sol_1d_lib.DivertorSOL1D, ExtendedLengyelSolverStatus]:
  """Runs the Newton-Raphson solver for the forward mode.

  Solves for {q_parallel, alpha_t, kappa_e, T_e_target} given fixed
  impurities.

  Args:
    initial_sol_model: A DivertorSOL1D object containing the initial plasma
      parameters and fixed impurity concentrations.
    maxiter: Maximum number of iterations for the Newton-Raphson solver.
    tol: Tolerance for convergence of the Newton-Raphson solver.
    tau_min: Minimum step size (tau) allowed before checking termination.
      Smaller values allow the solver to take smaller steps through difficult
      regions.

  Returns:
    final_sol_model: The updated DivertorSOL1D object with the solved state
      variables.
    metadata: Metadata from the root-finding process, including convergence
      status and number of iterations.
  """

  # 1. Create initial guess state vector.
  # Uses log space and softplus for strictly positive variables and to improve
  # conditioning. alpha_t, kappa_e, and T_e_target are strictly positive, but is
  # enforced via softplus in the residual. Therefore we must inverse softplus
  # the initial guess to maintain consistency.

  x0 = jnp.stack([
      jnp.log(initial_sol_model.state.q_parallel),
      math_utils.inverse_softplus(initial_sol_model.state.alpha_t),
      math_utils.inverse_softplus(initial_sol_model.state.kappa_e),
      math_utils.inverse_softplus(initial_sol_model.state.T_e_target),
  ])

  # 2. Define residual function, closing over params and fixed c_z.
  fixed_cz = initial_sol_model.state.c_z_prefactor
  params = initial_sol_model.params

  residual_fun = functools.partial(
      _forward_residual, params=params, fixed_cz=fixed_cz
  )

  # 3. Run Newton-Raphson.
  x_root, metadata = jax_root_finding.root_newton_raphson(
      residual_fun,
      x0,
      maxiter=maxiter,
      atol=tol,
      use_jax_custom_root=True,
      tau_min=tau_min,
  )

  # 4. Construct final model.
  final_state = divertor_sol_1d_lib.ExtendedLengyelState(
      q_parallel=jnp.exp(x_root[0]),
      alpha_t=jax.nn.softplus(x_root[1]),
      kappa_e=jax.nn.softplus(x_root[2]),
      T_e_target=jax.nn.softplus(x_root[3]),
      c_z_prefactor=fixed_cz,
  )
  final_sol_model = divertor_sol_1d_lib.DivertorSOL1D(
      params=params, state=final_state
  )

  # 5. Re-calculate physics outcome at final state to return the physics_outcome
  _, physics_outcome = _solve_for_qcc(sol_model=final_sol_model)

  solver_status = ExtendedLengyelSolverStatus(
      physics_outcome=physics_outcome,
      numerics_outcome=metadata,
  )

  return final_sol_model, solver_status


def inverse_mode_newton_solver(
    initial_sol_model: divertor_sol_1d_lib.DivertorSOL1D,
    maxiter: int = extended_lengyel_defaults.NEWTON_RAPHSON_ITERATIONS,
    tol: float = extended_lengyel_defaults.NEWTON_RAPHSON_TOL,
    tau_min: float = extended_lengyel_defaults.NEWTON_RAPHSON_TAU_MIN,
) -> tuple[divertor_sol_1d_lib.DivertorSOL1D, ExtendedLengyelSolverStatus]:
  """Runs the Newton-Raphson solver for the inverse mode.

  Solves for {q_parallel, alpha_t, kappa_e, c_z_prefactor} given a fixed
  target electron temperature.

  Args:
    initial_sol_model: A DivertorSOL1D object containing the initial plasma
      parameters and a fixed target electron temperature.
    maxiter: Maximum number of iterations for the Newton-Raphson solver.
    tol: Tolerance for convergence of the Newton-Raphson solver.
    tau_min: Minimum step size (tau) allowed before checking termination.
      Smaller values allow the solver to take smaller steps through difficult
      regions.

  Returns:
    final_sol_model: The updated DivertorSOL1D object with the solved state
      variables.
    metadata: Metadata from the root-finding process, including convergence
      status and number of iterations.
  """
  # 1. Create initial guess state vector.

  # Uses log space and softplus for strictly positive variables and to improve
  # conditioning. alpha_t and kappa_e are strictly positive, but is enforced via
  # softplus in the residual. Therefore we must inverse softplus the initial
  # guess to maintain consistency.

  x0 = jnp.stack([
      jnp.log(initial_sol_model.state.q_parallel),
      math_utils.inverse_softplus(initial_sol_model.state.alpha_t),
      math_utils.inverse_softplus(initial_sol_model.state.kappa_e),
      initial_sol_model.state.c_z_prefactor,
  ])

  # 2. Define residual function, closing over params and fixed T_t.
  fixed_Tt = initial_sol_model.state.T_e_target
  params = initial_sol_model.params

  residual_fun = functools.partial(
      _inverse_residual, params=params, fixed_Tt=fixed_Tt
  )

  # 3. Run Newton-Raphson.
  x_root, metadata = jax_root_finding.root_newton_raphson(
      residual_fun,
      x0,
      maxiter=maxiter,
      atol=tol,
      use_jax_custom_root=True,
      tau_min=tau_min,
  )

  # 4. Construct final model.
  # Clip c_z_prefactor to 0.0 if it is negative (unphysical solution).
  # Negative values are allowed during the solve process (to ensure smooth
  # gradients for the solver), but the final physical state must have
  # non-negative concentrations.
  final_state = divertor_sol_1d_lib.ExtendedLengyelState(
      q_parallel=jnp.exp(x_root[0]),
      alpha_t=jax.nn.softplus(x_root[1]),
      kappa_e=jax.nn.softplus(x_root[2]),
      c_z_prefactor=jnp.maximum(x_root[3], 0.0),
      T_e_target=fixed_Tt,
  )

  final_sol_model = divertor_sol_1d_lib.DivertorSOL1D(
      params=params, state=final_state
  )

  # 5. Re-calculate physics outcome at final state to return the physics_outcome
  # This uses the clipped (physical) c_z_prefactor.
  _, physics_outcome = _solve_for_c_z_prefactor(sol_model=final_sol_model)

  solver_status = ExtendedLengyelSolverStatus(
      physics_outcome=physics_outcome,
      numerics_outcome=metadata,
  )
  return final_sol_model, solver_status


def forward_mode_hybrid_solver(
    initial_sol_model: divertor_sol_1d_lib.DivertorSOL1D,
    fixed_point_iterations: int = extended_lengyel_defaults.HYBRID_FIXED_POINT_ITERATIONS,
    newton_raphson_iterations: int = extended_lengyel_defaults.NEWTON_RAPHSON_ITERATIONS,
    newton_raphson_tol: float = extended_lengyel_defaults.NEWTON_RAPHSON_TOL,
    newton_raphson_tau_min: float = extended_lengyel_defaults.NEWTON_RAPHSON_TAU_MIN,
    fixed_point_relaxation_factor: float = (
        extended_lengyel_defaults.FIXED_POINT_RELAXATION_FACTOR
    ),
) -> tuple[divertor_sol_1d_lib.DivertorSOL1D, ExtendedLengyelSolverStatus]:
  """Runs the hybrid solver for the forward mode."""

  intermediate_sol_model, _ = forward_mode_fixed_point_solver(
      initial_sol_model=initial_sol_model,
      iterations=fixed_point_iterations,
      relaxation_factor=fixed_point_relaxation_factor,
  )

  # Safety Catch: Detect if fixed-point "sabotaged" the initial guess.
  # If fixed-point collapsed T_e_target below threshold but initial was above,
  # revert.
  fp_collapsed = intermediate_sol_model.state.T_e_target < _T_E_LOWER_BOUND
  initial_was_hot = initial_sol_model.state.T_e_target > _T_E_LOWER_BOUND
  start_sol_model = jax.lax.cond(
      fp_collapsed & initial_was_hot,
      lambda: initial_sol_model,  # Revert to safe hot start
      lambda: intermediate_sol_model,  # Continue with warm start
  )

  final_sol_model, solver_status = forward_mode_newton_solver(
      initial_sol_model=start_sol_model,
      maxiter=newton_raphson_iterations,
      tol=newton_raphson_tol,
      tau_min=newton_raphson_tau_min,
  )
  return final_sol_model, solver_status


def inverse_mode_hybrid_solver(
    initial_sol_model: divertor_sol_1d_lib.DivertorSOL1D,
    fixed_point_iterations: int = extended_lengyel_defaults.HYBRID_FIXED_POINT_ITERATIONS,
    newton_raphson_iterations: int = extended_lengyel_defaults.NEWTON_RAPHSON_ITERATIONS,
    newton_raphson_tol: float = extended_lengyel_defaults.NEWTON_RAPHSON_TOL,
    newton_raphson_tau_min: float = extended_lengyel_defaults.NEWTON_RAPHSON_TAU_MIN,
) -> tuple[divertor_sol_1d_lib.DivertorSOL1D, ExtendedLengyelSolverStatus]:
  """Runs the hybrid solver for the inverse mode."""
  intermediate_sol_model, _ = inverse_mode_fixed_point_solver(
      initial_sol_model=initial_sol_model,
      iterations=fixed_point_iterations,
  )
  final_sol_model, solver_status = inverse_mode_newton_solver(
      initial_sol_model=intermediate_sol_model,
      maxiter=newton_raphson_iterations,
      tol=newton_raphson_tol,
      tau_min=newton_raphson_tau_min,
  )
  return final_sol_model, solver_status


def _forward_residual(
    x_vec: jax.Array,
    params: divertor_sol_1d_lib.ExtendedLengyelParameters,
    fixed_cz: jax.Array,
) -> jax.Array:
  """Calculates the residual vector for Forward Mode F(x) = 0."""
  # 1. Construct physical state from vector guess (uses exp/softplus).
  current_state = divertor_sol_1d_lib.ExtendedLengyelState(
      q_parallel=jnp.exp(x_vec[0]),
      alpha_t=jax.nn.softplus(x_vec[1]),
      kappa_e=jax.nn.softplus(x_vec[2]),
      T_e_target=jax.nn.softplus(x_vec[3]),
      c_z_prefactor=fixed_cz,
  )
  temp_model = divertor_sol_1d_lib.DivertorSOL1D(
      params=params, state=current_state
  )

  # 2. Calculate next guess of state variables.

  # a) q_parallel
  qp_calc = divertor_sol_1d_lib.calc_q_parallel(
      params=params,
      T_e_separatrix=temp_model.T_e_separatrix,
      alpha_t=current_state.alpha_t,
  )

  # b) alpha_t
  at_calc = divertor_sol_1d_lib.calc_alpha_t(
      params=temp_model.params,
      T_e_separatrix=temp_model.T_e_separatrix,
      Z_eff_separatrix=temp_model.Z_eff_separatrix,
  )

  # c) kappa_e
  ke_calc = divertor_sol_1d_lib.calc_kappa_e(temp_model.divertor_Z_eff)

  # d) T_t
  q_cc_calc, _ = _solve_for_qcc(sol_model=temp_model)
  Tt_calc = divertor_sol_1d_lib.calc_T_e_target(
      sol_model=temp_model,
      parallel_heat_flux_at_cc_interface=q_cc_calc,
  )

  # 3. Compute conditioned residuals.
  # q_parallel has a log mapping since it is on order 1e8.
  # kappa is scaled by 1e-3 to be on order O(1).
  # alpha_t is already on order O(1).
  # T_e_target uses unconstrained-space residual: we compare
  # inverse_softplus(calculated) - x_vec[3]. This ensures ∂r/∂x always has
  # a -1 term, preventing vanishing gradients when T_e ~ 0 (the "cold root
  # trap").
  qp_calc_safe = jnp.maximum(qp_calc, constants.CONSTANTS.eps)
  # Use a larger floor for T_e to avoid extreme values in inverse_softplus.
  Tt_calc_safe = jnp.maximum(Tt_calc, 1e-3)

  r_qp = jnp.log(qp_calc_safe) - x_vec[0]
  r_at = at_calc - current_state.alpha_t
  r_ke = (ke_calc - current_state.kappa_e) * _KAPPA_SCALE_FACTOR
  # Unconstrained-space residual for T_e: ensures Jacobian diagonal ≠ 0.
  x_Tt_physics = math_utils.inverse_softplus(Tt_calc_safe)
  r_Tt = x_Tt_physics - x_vec[3]

  return jnp.stack([r_qp, r_at, r_ke, r_Tt])


def _inverse_residual(
    x_vec: jax.Array,
    params: divertor_sol_1d_lib.ExtendedLengyelParameters,
    fixed_Tt: jax.Array,
) -> jax.Array:
  """Calculates the residual vector for Inverse Mode F(x) = 0."""
  # 1. Construct physical state from vector guess.
  # Note: c_z_prefactor is clipped to be non-negative for physics calculations
  # to avoid NaNs (e.g. in Z_eff -> alpha_t). The solver is allowed to explore
  # negative values in x_vec[3] to properly find the root (even if unphysical),
  # but the state used for consistent physics checks must be valid.
  current_state = divertor_sol_1d_lib.ExtendedLengyelState(
      q_parallel=jnp.exp(x_vec[0]),
      alpha_t=jax.nn.softplus(x_vec[1]),
      kappa_e=jax.nn.softplus(x_vec[2]),
      c_z_prefactor=jnp.maximum(x_vec[3], 0.0),
      T_e_target=fixed_Tt,
  )

  temp_model = divertor_sol_1d_lib.DivertorSOL1D(
      params=params, state=current_state
  )

  # 2. Calculate next guess of state variables.

  # a) q_parallel
  qp_calc = divertor_sol_1d_lib.calc_q_parallel(
      params=params,
      T_e_separatrix=temp_model.T_e_separatrix,
      alpha_t=current_state.alpha_t,
  )

  # b) alpha_t
  at_calc = divertor_sol_1d_lib.calc_alpha_t(
      params=temp_model.params,
      T_e_separatrix=temp_model.T_e_separatrix,
      Z_eff_separatrix=temp_model.Z_eff_separatrix,
  )

  # c) kappa_e
  ke_calc = divertor_sol_1d_lib.calc_kappa_e(temp_model.divertor_Z_eff)

  # d) c_z_prefactor
  cz_calc, _ = _solve_for_c_z_prefactor(sol_model=temp_model)

  # 3. Compute residuals in solver space for conditioning.
  # q_parallel has a log mapping since it is on order 1e8.
  # kappa is scaled by 1e-3 to be on order O(1).
  # alpha_t is already on order O(1).
  # c_z_prefactor is on order O(1e-2). We scale it to order O(1), but do
  # *not* take log since we allow it to be negative.
  qp_calc_safe = jnp.maximum(qp_calc, constants.CONSTANTS.eps)

  r_qp = jnp.log(qp_calc_safe) - x_vec[0]
  r_at = at_calc - current_state.alpha_t
  r_ke = (ke_calc - current_state.kappa_e) * _KAPPA_SCALE_FACTOR
  # Residual for c_z compares the calculated required c_z against the
  # *raw* solver guess x_vec[3], not the clipped state value.
  # This provides a gradient signal even when x_vec[3] is negative.
  r_cz = (cz_calc - x_vec[3]) * _C_Z_SCALE_FACTOR

  return jnp.stack([r_qp, r_at, r_ke, r_cz])


def _solve_for_c_z_prefactor(
    sol_model: divertor_sol_1d_lib.DivertorSOL1D,
) -> tuple[jax.Array, jax.Array]:
  """Solves the extended Lengyel model for the required impurity concentration.

  This function implements the extended Lengyel model in inverse mode,
  calculating the seeded impurity concentration (`c_z`) needed to achieve the
  an input target temperature consistent with a given set of plasma parameters.

  See Section 5 of T. Body et al 2025 Nucl. Fusion 65 086002 for the derivation.
  https://doi.org/10.1088/1741-4326/ade4d9

  Args:
    sol_model: A DivertorSOL1D object containing the plasma parameters.

  Returns:
      c_z_prefactor: The scaling factor for the seeded impurity concentrations.
        To be multiplied by seed_impurity_weights to get each seeded impurity
        concentration. Clipped to zero if the solution required it
        to be negative, which is unphysical.
      status: A PhysicsOutcome enum indicating the outcome of the calculation.
  """
  # Temperatures must be in keV for the L_INT calculation.
  cc_temp_keV = sol_model.electron_temp_at_cc_interface / 1000.0
  div_temp_keV = sol_model.divertor_entrance_electron_temp / 1000.0
  sep_temp_keV = sol_model.T_e_separatrix / 1000.0

  # Calculate integrated radiation terms (L_INT) for seeded impurities.
  # See Eq. 34 in Body et al. 2025.
  Ls_cc_div = (
      collisional_radiative_models.calculate_weighted_L_INT(
          sol_model.params.seed_impurity_weights,
          start_temp=cc_temp_keV,
          stop_temp=div_temp_keV,
          n_e_tau=sol_model.params.n_e_tau,
      )
      * _LINT_SCALE_FACTOR
  )
  Ls_cc_u = (
      collisional_radiative_models.calculate_weighted_L_INT(
          sol_model.params.seed_impurity_weights,
          start_temp=cc_temp_keV,
          stop_temp=sep_temp_keV,
          n_e_tau=sol_model.params.n_e_tau,
      )
      * _LINT_SCALE_FACTOR
  )
  Ls_div_u = Ls_cc_u - Ls_cc_div

  # Calculate integrated radiation terms for fixed background impurities.
  Lf_cc_div = (
      collisional_radiative_models.calculate_weighted_L_INT(
          sol_model.params.fixed_impurity_concentrations,
          start_temp=cc_temp_keV,
          stop_temp=div_temp_keV,
          n_e_tau=sol_model.params.n_e_tau,
      )
      * _LINT_SCALE_FACTOR
  )
  Lf_cc_u = (
      collisional_radiative_models.calculate_weighted_L_INT(
          sol_model.params.fixed_impurity_concentrations,
          start_temp=cc_temp_keV,
          stop_temp=sep_temp_keV,
          n_e_tau=sol_model.params.n_e_tau,
      )
      * _LINT_SCALE_FACTOR
  )
  Lf_div_u = Lf_cc_u - Lf_cc_div

  # Define shorthand variables for clarity, matching the paper's notation.
  # Heat fluxes are scaled so that squared heat fluxes and k * L_INT share
  # units (see _LINT_K_INVERSE_SCALE_FACTOR) and stay well within fp32 range.
  qu = sol_model.state.q_parallel * _HEAT_FLUX_SCALE_FACTOR
  qcc = sol_model.parallel_heat_flux_at_cc_interface * _HEAT_FLUX_SCALE_FACTOR
  b = sol_model.params.divertor_broadening_factor
  # `k` is a lumped parameter from the Lengyel model derivation.
  # See Eq. 33 in Body et al. 2025.
  # Need log to avoid overflow in fp32 when jitted.
  log_k = (
      jnp.log(2.0)
      + jnp.log(sol_model.state.kappa_e)
      + 2.0
      * jnp.log(
          sol_model.params.separatrix_electron_density * _DENSITY_SCALE_FACTOR
      )
      + 2.0 * jnp.log(sol_model.T_e_separatrix)
  )

  k = jnp.exp(log_k)

  # Calculate the squared parallel heat flux at the divertor entrance.
  # This formula is derived by combining the Lengyel equations for the region
  # above and below the divertor entrance. See Eq. 40 in Body et al. 2025.
  # The scaled seeded L_INT terms (Ls_*) are O(1-10) for typical SOL conditions
  # and strictly positive since inverse mode requires a positive total seeded
  # impurity weight and only seeded species with a non-coronal cooling rate
  # fit (validated in the config), so the divisions are safe.
  q_div_squared = (
      Ls_div_u * (qcc**2 + k * Lf_cc_div / _LINT_K_INVERSE_SCALE_FACTOR)
      + Ls_cc_div * (qu**2 - k * Lf_div_u / _LINT_K_INVERSE_SCALE_FACTOR)
  ) / (Ls_div_u / b**2 + Ls_cc_div)

  # Calculate the required seeded impurity concentration `c_z`.
  # See Eq. 42 in Body et al. 2025.
  c_z_prefactor = (
      (qu**2 + (1.0 / b**2 - 1.0) * q_div_squared - qcc**2)
      / (k * Ls_cc_u / _LINT_K_INVERSE_SCALE_FACTOR)
  ) - (Lf_cc_u / Ls_cc_u)

  # Check for unphysical result.
  status = jnp.where(
      c_z_prefactor < 0.0,
      PhysicsOutcome.C_Z_PREFACTOR_NEGATIVE,
      PhysicsOutcome.SUCCESS,
  )

  return jnp.asarray(c_z_prefactor), status


def _solve_for_qcc(
    sol_model: divertor_sol_1d_lib.DivertorSOL1D,
) -> tuple[jax.Array, jax.Array]:
  """Calculates the parallel heat flux at the cc-interface for fixed impurities.

  This function is part of the extended Lengyel model in forward mode,
  calculating the parallel heat flux at the convective-conductive interface
  (`q_cc`) which is needed to calculate the target temperature consistent with
  a given set of plasma parameters.

  See Section 5 of T. Body et al 2025 Nucl. Fusion 65 086002 for the derivation.
  This is equation 38 rearranged for q_cc, and using equation 39 to calculate
  q_div.
  https://doi.org/10.1088/1741-4326/ade4d9

  Args:
    sol_model: A DivertorSOL1D object containing the plasma parameters.

  Returns:
      q_cc: The parallel heat flux at the cc-interface
      status: A PhysicsOutcome enum indicating the outcome of the calculation.
  """
  # Temperatures must be in keV for the L_INT calculation.
  cc_temp_keV = sol_model.electron_temp_at_cc_interface / 1000.0
  div_temp_keV = sol_model.divertor_entrance_electron_temp / 1000.0
  sep_temp_keV = sol_model.T_e_separatrix / 1000.0

  # Calculate integrated radiation terms for fixed impurities.
  # See Eq. 34 in Body et al. 2025.
  Lint_cc_div = (
      collisional_radiative_models.calculate_weighted_L_INT(
          sol_model.params.fixed_impurity_concentrations,
          start_temp=cc_temp_keV,
          stop_temp=div_temp_keV,
          n_e_tau=sol_model.params.n_e_tau,
      )
      * _LINT_SCALE_FACTOR
  )
  Lint_cc_u = (
      collisional_radiative_models.calculate_weighted_L_INT(
          sol_model.params.fixed_impurity_concentrations,
          start_temp=cc_temp_keV,
          stop_temp=sep_temp_keV,
          n_e_tau=sol_model.params.n_e_tau,
      )
      * _LINT_SCALE_FACTOR
  )
  Lint_div_u = Lint_cc_u - Lint_cc_div

  # Define shorthand variables for clarity, matching the paper's notation.
  # The heat flux is scaled so that squared heat fluxes and k * L_INT share
  # units (see _LINT_K_INVERSE_SCALE_FACTOR) and stay well within fp32 range.
  qu = sol_model.state.q_parallel * _HEAT_FLUX_SCALE_FACTOR
  b = sol_model.params.divertor_broadening_factor
  # `k` is a lumped parameter from the Lengyel model derivation.
  # See Eq. 33 in Body et al. 2025.
  # Need log to avoid overflow in fp32 when jitted.
  log_k = (
      jnp.log(2.0)
      + jnp.log(sol_model.state.kappa_e)
      + 2.0
      * jnp.log(
          sol_model.params.separatrix_electron_density * _DENSITY_SCALE_FACTOR
      )
      + 2.0 * jnp.log(sol_model.T_e_separatrix)
  )

  k = jnp.exp(log_k)

  qcc_squared = (
      qu**2 / b**2
      - k * (Lint_div_u / b**2 + Lint_cc_div) / _LINT_K_INVERSE_SCALE_FACTOR
  )

  # Check for unphysical result.
  status = jnp.where(
      qcc_squared <= 0.0,
      PhysicsOutcome.Q_CC_SQUARED_NEGATIVE,
      PhysicsOutcome.SUCCESS,
  )

  # Use smooth_sqrt to avoid vanishing gradients when qcc_squared is negative.
  # We scale inputs to smooth_sqrt by qu^2 + epsilon so that the dimensionless
  # argument is order 1 (or 0), allowing a fixed dimensionless epsilon to be
  # effective. This prevents vanishing gradients for deep negative excursions.
  qcc_norm = math_utils.smooth_sqrt(
      math_utils.safe_divide(  # pyrefly: ignore[bad-argument-type]
          num=qcc_squared,
          denom=qu**2,
          eps=constants.CONSTANTS.eps,  # pyrefly: ignore[bad-argument-type]
      ),
      epsilon=1e-3,
  )

  qcc = qcc_norm * jnp.abs(sol_model.state.q_parallel)

  return qcc, status
