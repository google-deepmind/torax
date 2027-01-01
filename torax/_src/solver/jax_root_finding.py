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

"""JAX root finding functions."""

import dataclasses
import functools
from typing import Callable, Final

import jax
import jax.numpy as jnp
from torax._src import array_typing
from torax._src import jax_utils
from torax._src.solver import linesearch

# Minimum damped Newton step (`tau * max(|delta_x|)`) tried during backtracking.
# Further line-search trials stop once the damped step falls to or below this
# floor, without accepting an unverified iterate.
MIN_DELTA: Final[float] = 1e-7


def rms_norm(
    x: array_typing.Array, scale: jax.Array | None = None
) -> jax.Array:
  """Root-mean-square (RMS) norm."""
  if scale is not None:
    x = x / scale
  return jnp.linalg.norm(x) / jnp.sqrt(x.size)


def max_abs_norm(
    x: array_typing.Array, scale: jax.Array | None = None
) -> jax.Array:
  """Maximum absolute value norm (aka L-infinity norm)."""
  if scale is not None:
    x = x / scale
  return jnp.linalg.norm(x, ord=jnp.inf)


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class RootMetadata:
  iterations: jax.Array
  residual: jax.Array
  last_tau: jax.Array
  error: jax.Array


def root_newton_raphson(
    fun: Callable[[jax.Array], jax.Array],
    x0: array_typing.Array,
    *,
    maxiter: int = 30,
    atol: float = 1e-5,
    coarse_atol: float = 1e-3,
    rtol: float = 1.0,
    step_tol: float = 0.0,
    delta_reduction_factor: float = 0.5,
    tau_min: float = 0.01,
    sufficient_decrease: float = 1e-4,
    log_iterations: bool = False,
    use_jax_custom_root: bool = True,
    custom_jac: Callable[[jax.Array], jax.Array] | None = None,
    linesearch_norm: Callable[[jax.Array], jax.Array] = rms_norm,
    convergence_norm: Callable[[jax.Array], jax.Array] = max_abs_norm,
    vmap_linesearch: bool = False,
    max_linesearch_steps: int = 100,
) -> tuple[jax.Array, RootMetadata]:
  """A differentiable Newton-Raphson root finder.

  A similar API to scipy.optimize.root.

  Args:
    fun: The function to find the root of.
    x0: The initial guess of the location of the root.
    maxiter: Quit iterating after this many iterations reached.
    atol: Quit iterating after convergence_norm(residual) <= atol and the
      relative reduction criterion is met.
    coarse_atol: Coarser allowed absolute tolerance for cases when solver
      develops small steps in the vicinity of the solution.
    rtol: Relative residual tolerance in `(0, 1]`, requiring
      `norm <= rtol * init_norm` in addition to `atol` (AND logic, above the
      dtype-aware steady-state floor) and `norm < rtol * init_norm` in addition
      to `coarse_atol` (`error = 2`). Defaults to `1.0`, which disables extra
      fine-tolerance tightening and requires strict residual decrease for coarse
      acceptance.
    step_tol: Tolerance on `max(|delta_x|)` of the full Newton step before
      line-search scaling, in the same units and scaling as `x0`, for step-size
      convergence (`error = 0`). Requires at least one iteration and either
      `norm <= atol` or coarse residual convergence. Set to `0.0` to disable.
    delta_reduction_factor: Multiply by delta_reduction_factor after each failed
      line search step.
    tau_min: Minimum delta/delta_original allowed before the newton raphson
      routine resets at a lower timestep.
    sufficient_decrease: Acceptance threshold for sufficient decrease in the
      line search.
    log_iterations: If true, output diagnostic information from within iteration
      loop.
    use_jax_custom_root: If true, use jax.lax.custom_root to allow for
      differentiable solving. This can increase compile times even when no
      derivatives are requested.
    custom_jac: If provided, use this function to compute the Jacobian of `fun`
      instead of jax.jacfwd.
    linesearch_norm: Scalar norm function applied to residual vectors for line
      search acceptance. Defaults to RMS norm.
    convergence_norm: Scalar norm function applied to residual vectors for outer
      loop convergence checks and error classification. Defaults to L-infinity
      norm (maximum absolute deviation).
    vmap_linesearch: If True, use parallel vmapped linesearch instead of
      sequential backtracking.
    max_linesearch_steps: Maximum number of linesearch steps to try.

  Returns:
    A tuple `(x_root, RootMetadata(...))`.
  """

  def _newton_raphson(
      f: Callable[[jax.Array], jax.Array],
      x: array_typing.Array,
      jacobian_fun: Callable[[jax.Array], jax.Array] | None = None,
  ) -> tuple[jax.Array, dict[str, jax.Array]]:
    init_x_new_vec = jnp.asarray(x)
    residual_fun = f

    if jacobian_fun is None:
      jacobian_fun = jax.jit(jax.jacfwd(f), inline=jax.Inline.XLA_LATE)

    # initialize state dict being passed around Newton-Raphson iterations
    residual_vec_init_x_new = residual_fun(init_x_new_vec)
    init_residual_norm = convergence_norm(residual_vec_init_x_new)
    # Match linesearch step_size dtype so the while_loop carry stays consistent
    # when x0 differs from JAX_PRECISION.
    tau_dtype = jnp.result_type(init_x_new_vec, 0.0)
    initial_state = {
        'x': init_x_new_vec,
        # jax.lax.custom_root is broken with aux outputs of integer type. Use
        # float for the iterations https://github.com/jax-ml/jax/issues/24295.
        # TODO(b/558163533): Fixed in JAX > 0.11.1.
        'iterations': jnp.array(0, dtype=jax_utils.get_dtype()),
        'residual': residual_vec_init_x_new,
        'last_tau': jnp.array(1.0, dtype=tau_dtype),
        # inf ensures step_tol cannot trigger before iteration 1.
        'last_step_norm': jnp.array(jnp.inf, dtype=tau_dtype),
        'residual_norm': init_residual_norm,
    }

    # carry out iterations.
    cond_fun = functools.partial(
        _cond,
        init_norm=init_residual_norm,
        atol=atol,
        coarse_atol=coarse_atol,
        rtol=rtol,
        step_tol=step_tol,
        tau_min=tau_min,
        maxiter=maxiter,
    )
    body_fun = functools.partial(
        _body,
        jacobian_fun=jacobian_fun,
        residual_fun=residual_fun,
        log_iterations=log_iterations,
        delta_reduction_factor=delta_reduction_factor,
        sufficient_decrease=sufficient_decrease,
        linesearch_norm=linesearch_norm,
        convergence_norm=convergence_norm,
        vmap_linesearch=vmap_linesearch,
        max_linesearch_steps=max_linesearch_steps,
    )
    output_state = jax.lax.while_loop(cond_fun, body_fun, initial_state)
    x_out = output_state.pop('x')
    output_state['init_residual_norm'] = init_residual_norm
    return x_out, output_state

  # jax.lax.custom_root allows for differentiating through the solver,
  # efficiently. As the solver has a jax.lax.while_loop, it cannot be
  # reverse-mode differentiated. But even if we could, this would be highly
  # inefficient. This uses the implicit function theorem to differentiate
  # through the solver with only needing the result of the solver,
  # rather than the entire solver computational graph.
  # See also this discussion:
  # https://docs.jax.dev/en/latest/advanced-autodiff.html#example-implicit-function-differentiation-of-iterative-implementations

  def back(
      g: Callable[[jax.Array], jax.Array],
      y: jax.Array,
  ) -> jax.Array:
    return jnp.linalg.solve(jax.jacfwd(g)(y), y)

  if use_jax_custom_root:
    if custom_jac is not None:
      raise ValueError('custom_jac is not compatible with use_jax_custom_root.')
    x_out, metadata = jax.lax.custom_root(
        f=fun,
        initial_guess=x0,
        solve=_newton_raphson,
        tangent_solve=back,
        has_aux=True,
    )
  else:
    x_out, metadata = _newton_raphson(fun, x0, jacobian_fun=custom_jac)

  # Error flag tells the caller whether x_new successfully reduces the residual
  # below the tolerance.
  error = _get_error_flag(
      norm=metadata.pop('residual_norm'),
      init_norm=metadata.pop('init_residual_norm'),
      last_step_norm=metadata.pop('last_step_norm'),
      coarse_atol=coarse_atol,
      atol=atol,
      rtol=rtol,
      step_tol=step_tol,
  )
  # Workaround for https://github.com/google/jax/issues/24295: cast iterations
  # to the correct int dtype.
  # TODO(b/558163533): Fixed in JAX > 0.11.1.
  metadata['iterations'] = metadata['iterations'].astype(
      jax_utils.get_int_dtype()
  )
  return x_out, RootMetadata(**metadata, error=error)


def _check_convergence(
    norm: jax.Array,
    init_norm: jax.Array,
    last_step_norm: jax.Array,
    *,
    atol: float,
    coarse_atol: float,
    rtol: float,
    step_tol: float,
) -> tuple[jax.Array, jax.Array]:
  """Returns `(fine_converged, coarse_converged)` boolean flags."""
  # Steady-state floor scaled to machine epsilon. Float64 uses 1e3 * eps
  # (~2.2e-13) to absorb residual cancellation noise, whereas float32 uses
  # 10 * eps (~1.2e-6) so the floor stays well below typical atol (1e-5).
  eps_factor = 1e3 if norm.dtype == jnp.float64 else 10.0
  min_fine_atol = eps_factor * float(jnp.finfo(norm.dtype).eps)
  rel_atol = rtol * init_norm
  fine_residual_converged = (norm <= atol) & (
      (norm <= rel_atol) | (norm <= min_fine_atol)
  )
  coarse_converged = (norm < coarse_atol) & (norm < rel_atol)
  step_converged = (last_step_norm < step_tol) & (
      (norm <= atol) | coarse_converged
  )
  return fine_residual_converged | step_converged, coarse_converged


def _get_error_flag(
    norm: jax.Array,
    init_norm: jax.Array,
    last_step_norm: jax.Array,
    coarse_atol: float,
    atol: float,
    rtol: float,
    step_tol: float,
) -> jax.Array:
  """Computes the flag indicating whether a solve step converged.

  Args:
    norm: Scalar norm of the final residual vector.
    init_norm: Scalar norm of the initial residual vector at `x0`.
    last_step_norm: L-infinity norm of the latest undamped Newton step.
    coarse_atol: Coarser allowed absolute tolerance for early exits near a root.
    atol: Fine absolute convergence tolerance.
    rtol: Relative residual tolerance requiring `norm <= rtol * init_norm`
      in addition to `atol` and `coarse_atol` (AND logic).
    step_tol: Maximum Newton step norm for step-size convergence.

  Returns:
    An integer scalar flag indicating the convergence status:
      - 0: Converged within fine residual tolerance or step-size tolerance.
      - 1: Not converged (`norm >= coarse_atol` or insufficient reduction).
      - 2: Residual within coarse tolerance with sufficient relative reduction.
  """
  fine_converged, coarse_converged = _check_convergence(
      norm=norm,
      init_norm=init_norm,
      last_step_norm=last_step_norm,
      atol=atol,
      coarse_atol=coarse_atol,
      rtol=rtol,
      step_tol=step_tol,
  )
  return jnp.where(
      fine_converged,
      0,
      jnp.where(coarse_converged, 2, 1),
  )


def _cond(
    state: dict[str, jax.Array],
    init_norm: jax.Array,
    tau_min: float,
    maxiter: int,
    atol: float,
    coarse_atol: float,
    rtol: float,
    step_tol: float,
) -> jax.Array:
  """Check if exit condition reached for Newton-Raphson iterations."""
  iteration = state['iterations'][...]
  fine_converged, _ = _check_convergence(
      norm=state['residual_norm'],
      init_norm=init_norm,
      last_step_norm=state['last_step_norm'],
      atol=atol,
      coarse_atol=coarse_atol,
      rtol=rtol,
      step_tol=step_tol,
  )
  # Stop on NaN because ~(NaN <= atol) is True.
  return (
      ~fine_converged
      & ~jnp.isnan(state['residual_norm'])
      & (iteration < maxiter)
      & (state['last_tau'] > tau_min)
  )


def _body(
    input_state: dict[str, jax.Array],
    jacobian_fun: Callable[[jax.Array], jax.Array],
    residual_fun: Callable[[jax.Array], jax.Array],
    log_iterations: bool,
    delta_reduction_factor: float,
    sufficient_decrease: float,
    linesearch_norm: Callable[[jax.Array], jax.Array],
    convergence_norm: Callable[[jax.Array], jax.Array],
    max_linesearch_steps: int,
    vmap_linesearch: bool = False,
) -> dict[str, jax.Array]:
  """Calculates next guess in Newton-Raphson iteration."""
  rhs = -input_state['residual']
  init_ls_norm = linesearch_norm(input_state['residual'])

  a_mat = jacobian_fun(input_state['x'])

  direction = jnp.linalg.solve(a_mat, rhs)
  max_abs_dir = jnp.max(jnp.abs(direction))

  def accept_fn(step_size, trial_norm):
    sufficient_decrease_met = (
        trial_norm <= (1.0 - sufficient_decrease * step_size) * init_ls_norm
    )
    return sufficient_decrease_met & ~jnp.isnan(trial_norm)

  # Convert the damped step floor MIN_DELTA (`tau * max(|delta_x|)`) into a
  # floor on the dimensionless multiplier tau (`step_size`).
  min_tau = MIN_DELTA / jnp.maximum(max_abs_dir, MIN_DELTA)
  ls_state = linesearch.backtracking_linesearch(
      residual_fn=residual_fun,
      x_init=input_state['x'],
      direction=direction,
      accept_fn=accept_fn,
      norm_fn=linesearch_norm,
      initial_residual=input_state['residual'],
      initial_residual_norm=init_ls_norm,
      delta_reduction_factor=delta_reduction_factor,
      max_steps=max_linesearch_steps,
      vmap=vmap_linesearch,
      min_step_size=min_tau,
  )

  # Keep the previous iterate and exit the outer loop if backtracking could not
  # find an acceptable step (e.g., hit MIN_DELTA or max_linesearch_steps).
  x_next = jnp.where(ls_state.accepted, ls_state.x, input_state['x'])
  residual_next = jnp.where(
      ls_state.accepted, ls_state.residual, input_state['residual']
  )
  last_tau = jnp.where(
      ls_state.accepted,
      ls_state.step_size,
      jnp.zeros_like(ls_state.step_size),
  )
  residual_norm_next = jnp.where(
      ls_state.accepted,
      convergence_norm(ls_state.residual),
      input_state['residual_norm'],
  )

  output_state = {
      'x': x_next,
      'residual': residual_next,
      'iterations': input_state['iterations'] + 1,
      'last_tau': last_tau,
      'last_step_norm': max_abs_dir.astype(input_state['last_step_norm'].dtype),
      'residual_norm': residual_norm_next,
  }

  if log_iterations:
    jax.debug.print(
        'Iteration: {iteration:d}. Residual: {residual:.16f}. tau = {tau:.6f}.'
        ' step = {step_norm:.3e}',
        iteration=output_state['iterations'].astype(jax_utils.get_int_dtype()),
        residual=output_state['residual_norm'],
        tau=last_tau,
        step_norm=max_abs_dir,
    )

  return output_state
