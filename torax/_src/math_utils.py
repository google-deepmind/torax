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

"""Math operations.

Math operations that are needed for Torax, but are not specific to plasma
physics or differential equation solvers.
"""

from collections.abc import Sequence
import enum
import functools
import math

import jax
from jax import numpy as jnp
from torax._src import array_typing
from torax._src import constants
from torax._src import jax_utils
from torax._src.geometry import geometry


@enum.unique
class IntegralPreservationQuantity(enum.Enum):
  """The quantity to preserve the integral of when converting to face values."""

  # Indicate that the volume integral should be preserved.
  VOLUME = 'volume'
  # Indicate that the surface integral should be preserved.
  SURFACE = 'surface'
  # Indicate that the value integral should be preserved.
  VALUE = 'value'


@jax.jit
def inner_face_values_from_cell_values(
    *,
    cell_values: array_typing.Array,
    face_centers: array_typing.Array,
    cell_centers: array_typing.Array,
) -> array_typing.Array:
  """Interpolate inner face values from cell values."""
  face_pts = face_centers[1:-1]
  left_cells = cell_centers[:-1]
  right_cells = cell_centers[1:]

  # Linearly interpolate within cell centers as faces aren't uniformly spaced.
  weights = (face_pts - left_cells) / (right_cells - left_cells)
  inner = (1.0 - weights) * cell_values[:-1] + weights * cell_values[1:]
  return inner


@array_typing.jaxtyped
def cell_to_face(
    cell_values: array_typing.FloatVectorCell,
    geo: geometry.Geometry,
    preserved_quantity: IntegralPreservationQuantity = IntegralPreservationQuantity.VALUE,
) -> array_typing.FloatVectorFace:
  """Convert cell values to face values.

  We make three assumptions:
  1) Inner face values are the interpolation of neighboring cell values.
  2) The left most face value is linearly extrapolated from the left most cell
    values.
  3) The transformation from cell to face is integration preserving and the
    quantity to preserve the integral of is specified by `preserved_quantity`.

  Args:
    cell_values: Values defined on the TORAX cell grid.
    geo: A geometry object.
    preserved_quantity: The quantity to preserve the integral of when converting
      to face values.

  Returns:
    Values defined on the TORAX face grid.
  """

  if len(cell_values) < 2:
    raise ValueError(
        'Cell values must have at least two values to convert to face values.'
    )
  inner_face_values = inner_face_values_from_cell_values(
      cell_values=cell_values,
      face_centers=geo.rho_face_norm,
      cell_centers=geo.rho_norm,
  )
  # Linearly extrapolate to get left value.
  left = cell_values[0] - (inner_face_values[0] - cell_values[0])
  face_values_without_right = jnp.concatenate([left[None], inner_face_values])
  # Use the last cell width for the rightmost face calculation
  last_drho = geo.drho_norm[-1]
  # Preserve integral.
  match preserved_quantity:
    case IntegralPreservationQuantity.VOLUME:
      diff = jnp.sum(
          cell_values * geo.vpr * geo.drho_norm
      ) - jax.scipy.integrate.trapezoid(
          face_values_without_right * geo.vpr_face[:-1], geo.rho_face_norm[:-1]
      )
      right = (
          2 * diff / last_drho
          - face_values_without_right[-1] * geo.vpr_face[-2]
      ) / geo.vpr_face[-1]
    case IntegralPreservationQuantity.SURFACE:
      diff = jnp.sum(
          cell_values * geo.spr * geo.drho_norm
      ) - jax.scipy.integrate.trapezoid(
          face_values_without_right * geo.spr_face[:-1], geo.rho_face_norm[:-1]
      )
      right = (
          2 * diff / last_drho
          - face_values_without_right[-1] * geo.spr_face[-2]
      ) / geo.spr_face[-1]
    case IntegralPreservationQuantity.VALUE:
      diff = jnp.sum(
          cell_values * geo.drho_norm
      ) - jax.scipy.integrate.trapezoid(
          face_values_without_right, geo.rho_face_norm[:-1]
      )
      right = 2 * diff / last_drho - face_values_without_right[-1]

  face_values = jnp.concatenate([face_values_without_right, right[None]])
  return face_values


@jax.jit
def face_grid_gradient(
    value_face: array_typing.FloatVectorFace,
    x_face: array_typing.FloatVectorFace,
    *,
    two_point_mask: array_typing.BoolVectorFace | None = None,
) -> array_typing.FloatVectorFace:
  """Differentiates a face-grid profile with respect to a face coordinate.

  Uses second-order centered differences on the possibly non-uniform grid at
  interior faces, one-sided backward differences where `two_point_mask` is True
  and at the outer boundary, and zero on axis. The backward differences keep
  steep gradients in IBC-constrained cells from leaking into the core side.

  Args:
    value_face: Face-grid profile to differentiate.
    x_face: Monotonic face-grid coordinate, e.g. midplane minor radius [m].
    two_point_mask: Optional boolean face mask (True on faces immediately left
      of IBC-constrained cells).

  Returns:
    Derivative `d(value_face) / d(x_face)` on the face grid.
  """
  d_interior = jnp.asarray(jnp.gradient(value_face, x_face))[1:-1]
  d_back = jnp.diff(value_face) / jnp.diff(x_face)
  if two_point_mask is not None:
    d_interior = jnp.where(two_point_mask[1:-1], d_back[:-1], d_interior)
  return jnp.concatenate([
      jnp.zeros(1, dtype=value_face.dtype),
      d_interior,
      d_back[-1:],
  ])


@jax.jit(static_argnames=['axis', 'initial'])
def cumulative_trapezoid(
    y: jax.Array,
    x: jax.Array | None = None,
    dx: float = 1.0,
    axis: int = -1,
    initial: float | None = None,
) -> jax.Array:
  """Cumulatively integrate y = f(x) using the trapezoid rule.

  JAX equivalent of scipy.integrate.cumulative_trapezoid.

  Args:
    y: array of data to integrate.
    x: optional array of sample points corresponding to the `y` values. If not
      provided, `x` defaults to equally spaced with spacing given by `dx`.
    dx: the spacing between sample points when `x` is None (default: 1.0).
    axis: the axis along which to integrate (default: -1)
    initial: a scalar value to prepend to the result. Either None (default) or
      0.0. If `initial=0`, the result is an array with the same shape as `y`. If
      ``initial=None``, the resulting array has one fewer elements than `y`
      along the `axis` dimension.

  Returns:
    The cumulative definite integral approximated by the trapezoidal rule.
  """

  if x is None:
    dx = jnp.asarray(dx, dtype=y.dtype)  # pyrefly: ignore[bad-assignment]
  else:
    if x.ndim == 1:
      if y.shape[axis] != len(x):
        raise ValueError(
            f'The length of x is {len(x)}, but expected {y.shape[axis]}.'
        )
    else:
      if x.shape != y.shape:
        raise ValueError(
            'If x is not 1 dimensional, it must have the same shape as y.'
        )

    if x.ndim == 1:
      dx = jnp.diff(x)  # pyrefly: ignore[bad-assignment]
      new_shape = [1] * y.ndim
      new_shape[axis] = len(dx)  # pyrefly: ignore[bad-argument-type]
      dx = jnp.reshape(dx, new_shape)  # pyrefly: ignore[bad-assignment]
    else:
      dx = jnp.diff(x, axis=axis)  # pyrefly: ignore[bad-assignment]

  y_sliced = functools.partial(jax.lax.slice_in_dim, y, axis=axis)

  out = jnp.cumsum(dx * (y_sliced(1, None) + y_sliced(0, -1)), axis=axis) / 2.0

  if initial is not None:
    if initial != 0.0:
      raise ValueError(
          '`initial` must be 0 or None. Non-zero values have been deprecated'
          ' since SciPy version 1.12.0.'
      )
    initial_array = jnp.asarray(initial, dtype=out.dtype)
    initial_shape = list(out.shape)
    initial_shape[axis] = 1
    initial_array = jnp.broadcast_to(initial_array, initial_shape)
    out = jnp.concatenate((initial_array, out), axis=axis)
  return out


@array_typing.jaxtyped
def cell_integration(
    x: array_typing.FloatVectorCell, geo: geometry.Geometry
) -> array_typing.FloatScalar:
  r"""Integrate a value `x` over the rhon grid.

  Cell variables in TORAX are defined as the average of the face values. This
  method integrates that face value over the rhon grid implicitly using the
  trapezium rule to sum the averaged face values by the face grid spacing.

  Args:
    x: The cell averaged value to integrate.
    geo: The geometry instance.

  Returns:
    Integration over the rhon grid: :math:`\int_0^1 x_{face} d\hat{rho}`
  """
  if x.shape != geo.rho_norm.shape:
    raise ValueError(
        'For cell_integration, input "x" must have same shape as the cell grid'
        f'Got x.shape={x.shape}, expected {geo.rho_norm.shape}.'
    )
  return jnp.sum(x * geo.drho_norm)


@array_typing.jaxtyped
def area_integration(
    value: array_typing.FloatVector,
    geo: geometry.Geometry,
) -> array_typing.FloatScalar:
  """Calculates integral of value using an area metric."""
  return cell_integration(value * geo.spr, geo)


@array_typing.jaxtyped
def volume_integration(
    value: array_typing.FloatVector,
    geo: geometry.Geometry,
) -> array_typing.FloatScalar:
  """Calculates integral of value using a volume metric."""
  return cell_integration(value * geo.vpr, geo)


@array_typing.jaxtyped
def line_average(
    value: array_typing.FloatVector,
    geo: geometry.Geometry,
) -> array_typing.FloatScalar:
  """Calculates line-averaged value from input profile."""
  return cell_integration(value, geo)


@array_typing.jaxtyped
def volume_average(
    value: array_typing.FloatVector,
    geo: geometry.Geometry,
) -> array_typing.FloatScalar:
  """Calculates volume-averaged value from input profile."""
  return cell_integration(value * geo.vpr, geo) / geo.volume_face[-1]


@array_typing.jaxtyped
def cumulative_cell_integration(
    x: array_typing.FloatVectorCell, geo: geometry.Geometry
) -> array_typing.FloatVectorCell:
  r"""Cumulative integration of a value `x` over the rhon grid.

  Args:
    x: The cell averaged value to integrate.
    geo: The geometry instance.

  Returns:
    Cumulative integration array same size as x.
  """
  if x.shape != geo.rho_norm.shape:
    raise ValueError(
        'For cumulative_cell_integration, input "x" must have same shape as '
        f'the cell grid. Got x.shape={x.shape}, '
        f'expected {geo.rho_norm.shape}.'
    )
  # Uses cumsum to accumulate x * drho_norm.
  # The first element will be x[0] * drho_norm[0].
  return jnp.cumsum(x * geo.drho_norm)


@array_typing.jaxtyped
def cumulative_area_integration(
    value: array_typing.FloatVectorCell,
    geo: geometry.Geometry,
) -> array_typing.FloatVectorCell:
  """Calculates cumulative integral of value using an area metric."""
  return cumulative_cell_integration(value * geo.spr, geo)


@array_typing.jaxtyped
def cumulative_volume_integration(
    value: array_typing.FloatVectorCell,
    geo: geometry.Geometry,
) -> array_typing.FloatVectorCell:
  """Calculates cumulative integral of value using a volume metric."""
  return cumulative_cell_integration(value * geo.vpr, geo)


@jax.jit
def safe_divide(
    *, num: array_typing.Array, denom: array_typing.Array, eps: float
) -> array_typing.Array:
  """Divides num by denom with a sign-preserving epsilon offset.

  Args:
    num: Numerator.
    denom: Denominator.
    eps: Small positive value added to the denominator magnitude to prevent
      division by zero. Choose a value small relative to denom.

  Returns:
    num / (denom + sign(denom) * eps).
  """
  safe_denom = denom + jnp.where(denom >= 0, eps, -eps)
  return num / safe_denom


@jax.jit
def inverse_softplus(x: jax.Array) -> jax.Array:
  """Inverse of softplus function."""
  # Enforce minimum value to avoid log(0) or log(negative).
  # We want a function that maps x back to y such that softplus(y) = x.
  # y = log(exp(x) - 1).
  # If x -> 0, y -> -inf.
  # For avoiding overflow/underflow issues with float32:
  # exp(x) overflows if x > 88.
  # But for x > 30, softplus(x) ~ x.
  # For x < 1e-32, exp(x) = 1 and we get log(0). Avoid by clipping.
  return jnp.where(x > 30.0, x, jnp.log(jnp.expm1(jnp.maximum(x, 1e-20))))


@jax.jit
def sqrt_with_zero_gradient_at_zero(x: jax.Array) -> jax.Array:
  """Computes sqrt(x) with safe 1st, 2nd, and N-th order gradients at x=0."""
  # Swap zeros for ones BEFORE the sqrt.
  # If x=0, safe_x becomes 1.0.
  safe_x = jnp.where(x == 0.0, jnp.ones_like(x), x)

  # JAX's autodiff only ever sees positive numbers here.
  # No division by zero in any derivative.
  safe_sqrt_out = jnp.sqrt(safe_x)

  # Mask the dummy 1.0s back to 0.0 for the final output.
  return jnp.where(x == 0.0, jnp.zeros_like(x), safe_sqrt_out)


@jax.jit
def smooth_sqrt(
    x: jax.Array, epsilon: float = constants.CONSTANTS.eps  # pyrefly: ignore[bad-function-definition]
) -> jax.Array:
  """Smoothed sqrt that linearly extrapolates for x < epsilon.

  This function avoids vanishing gradients for x <= 0, which can happen with
  simple clipping. This function returns a linear extrapolation for x < epsilon,
  connecting smoothly (C1 continuity) to sqrt(x) at x = epsilon.

  For x >= epsilon: sqrt(x)
  For x < epsilon: 2 * eps^1.5 / (3 * eps - x)
  This matches value and derivative at x = epsilon.

  Decays as 1/|x| for x -> -infinity, avoiding vanishing gradients.
  Derivative always positive, avoiding zero-slope trap.

  Args:
    x: Input array.
    epsilon: Threshold below which linear extrapolation is used.

  Returns:
    Approximation of sqrt(x) that is linear for x < epsilon.
  """

  sqrt_eps = jnp.sqrt(epsilon)
  # Guard against negative x in sqrt, even when not selected, to avoid NaN
  # gradients. We clamp to epsilon/2 to ensuring the argument is strictly
  # positive (avoiding sqrt(0) singularity) and that at x=epsilon, the
  # derivative is continuous.
  safe_sqrt_x = jnp.sqrt(jnp.maximum(x, epsilon / 2.0))

  # Rational tail for x < epsilon.
  # Note: 3*eps - x is always positive for x < epsilon (since eps > 0).
  rational_approx = 2 * epsilon * sqrt_eps / (3 * epsilon - x)

  return jnp.where(x >= epsilon, safe_sqrt_x, rational_approx)


@enum.unique
class SmoothClipMethod(enum.Enum):
  """Transition polynomial family for smooth clipping functions."""

  # Symmetric C1 quadratic on [bound - margin, bound + margin]: 0 <= dy/dx <= 1,
  # peak curvature 0.5 / margin, y(bound) = bound +/- 0.25 * margin.
  SYMMETRIC_QUADRATIC = 'symmetric_quadratic'
  # One-sided C2 quintic on [bound, bound +/- margin]: exact bound at x = bound,
  # 0 <= dy/dx <= 1.512. Use for strict domain walls (e.g. Mavrin fits).
  INNER_C2 = 'inner_c2'


@jax.jit(static_argnames=['method'])
def smooth_lower_clip(
    x: jax.Array,
    min_val: array_typing.FloatScalar,
    *,
    margin: array_typing.FloatScalar,
    method: SmoothClipMethod = SmoothClipMethod.SYMMETRIC_QUADRATIC,
) -> jax.Array:
  """Lower-clips `x` at `min_val` with a smooth polynomial transition.

  Supports `SmoothClipMethod.SYMMETRIC_QUADRATIC` (default, symmetric C1
  quadratic on `[min_val - margin, min_val + margin]`, `0 <= dy/dx <= 1`) and
  `SmoothClipMethod.INNER_C2` (one-sided C2 quintic on
  `[min_val, min_val + margin]`, `0 <= dy/dx <= 1.512`). `margin == 0` reduces
  to hard `jnp.maximum(x, min_val)`, and NaN `min_val` or `margin` propagates
  as NaN.

  Requires `margin >= 0` (checked via `jax_utils.error_if` when
  `TORAX_ERRORS_ENABLED=1`; if disabled, negative margins degrade to hard
  clipping).

  Args:
    x: Floating-point input array. Output preserves `x`'s dtype.
    min_val: Lower clip bound.
    margin: Non-negative finite transition width in the units of `x`. `0` (or
      negative values when `TORAX_ERRORS_ENABLED=0`) reduces to hard clipping.
    method: Smoothing transition family.

  Returns:
    Smoothly lower-clipped array matching the shape and dtype of `x`.
  """
  bound = jnp.asarray(min_val, dtype=x.dtype)
  margin_arr = jnp.asarray(margin, dtype=x.dtype)
  margin_arr = jax_utils.error_if(
      margin_arr,
      margin_arr < 0.0,
      'margin must be non-negative.',
  )
  eff_margin = jnp.maximum(margin_arr, 0.0)
  safe_margin = jnp.where(eff_margin > 0.0, eff_margin, 1.0)
  dx = x - bound
  match method:
    case SmoothClipMethod.SYMMETRIC_QUADRATIC:
      # Clip numerator before dividing so x = +/-inf yields finite AD gradients
      # w.r.t. `margin` (avoids 0 * inf = NaN in reverse mode).
      u = jnp.clip(dx + safe_margin, 0.0, 2.0 * safe_margin) / (
          2.0 * safe_margin
      )
      smooth = bound + eff_margin * u**2
      clipped = jnp.where(
          dx <= -eff_margin, bound, jnp.where(dx >= eff_margin, x, smooth)
      )
    case SmoothClipMethod.INNER_C2:
      # Quintic `t^3 * (6 - 8t + 3t^2)` on `t = (x - bound) / margin in [0, 1]`
      # matches y=bound, y'=0, y''=0 at t=0 and y=x, y'=1, y''=0 at t=1.
      t = jnp.clip(dx, 0.0, safe_margin) / safe_margin
      smooth = bound + eff_margin * t**3 * (6.0 - 8.0 * t + 3.0 * t**2)
      clipped = jnp.where(
          dx <= 0.0, bound, jnp.where(dx >= eff_margin, x, smooth)
      )
    case _:
      raise ValueError(f'Unsupported SmoothClipMethod: {method!r}.')
  # Check `isnan(margin_arr)` explicitly so a NaN margin propagates even when
  # `x <= bound`.
  return jnp.where(jnp.isnan(margin_arr), margin_arr, clipped)


@jax.jit(static_argnames=['method'])
def smooth_upper_clip(
    x: jax.Array,
    max_val: array_typing.FloatScalar,
    *,
    margin: array_typing.FloatScalar,
    method: SmoothClipMethod = SmoothClipMethod.SYMMETRIC_QUADRATIC,
) -> jax.Array:
  """Upper-clips `x` at `max_val` with a smooth polynomial transition.

  Reflection of `smooth_lower_clip`; see `SmoothClipMethod` for transition
  families.

  Args:
    x: Floating-point input array. Output preserves `x`'s dtype.
    max_val: Upper clip bound.
    margin: Non-negative finite transition width in the units of `x`. `0` (or
      negative values when `TORAX_ERRORS_ENABLED=0`) reduces to hard clipping.
    method: Smoothing transition family.

  Returns:
    Smoothly upper-clipped array matching the shape and dtype of `x`.
  """
  return -smooth_lower_clip(-x, -max_val, margin=margin, method=method)


@jax.jit(static_argnames=['method'])
def smooth_clip(
    x: jax.Array,
    min_val: array_typing.FloatScalar,
    max_val: array_typing.FloatScalar,
    *,
    lower_margin: array_typing.FloatScalar,
    upper_margin: array_typing.FloatScalar,
    method: SmoothClipMethod = SmoothClipMethod.SYMMETRIC_QUADRATIC,
) -> jax.Array:
  """Clips `x` to `[min_val, max_val]` with smooth polynomial transitions.

  Composes `smooth_lower_clip` and `smooth_upper_clip` using `method`.

  Requires `min_val <= max_val`, `lower_margin >= 0`, `upper_margin >= 0`, and
  non-overlapping transition bands (`lower_margin + upper_margin <= max_val -
  min_val`). These invariants are checked via `jax_utils.error_if` when
  `TORAX_ERRORS_ENABLED=1` (enabled in tests; callers with static bounds should
  also validate them at setup time).

  Args:
    x: Floating-point input array. Output preserves `x`'s dtype.
    min_val: Lower clip bound.
    max_val: Upper clip bound.
    lower_margin: Non-negative finite transition width for `min_val`, in the
      units of `x`. `0` (or negative values when `TORAX_ERRORS_ENABLED=0`)
      reduces the lower side to hard clipping.
    upper_margin: Non-negative finite transition width for `max_val`, in the
      units of `x`. `0` (or negative values when `TORAX_ERRORS_ENABLED=0`)
      reduces the upper side to hard clipping.
    method: Smoothing transition family.

  Returns:
    Smoothly clipped array matching the shape and dtype of `x`.
  """
  min_arr = jnp.asarray(min_val, dtype=x.dtype)
  max_arr = jnp.asarray(max_val, dtype=x.dtype)
  lower_arr = jnp.asarray(lower_margin, dtype=x.dtype)
  upper_arr = jnp.asarray(upper_margin, dtype=x.dtype)
  x = jax_utils.error_if(
      x,
      min_arr > max_arr,
      'min_val must be <= max_val.',
  )
  x = jax_utils.error_if(
      x,
      lower_arr + upper_arr > max_arr - min_arr,
      'Transition bands must not overlap: lower_margin + upper_margin must be'
      ' <= max_val - min_val.',
  )
  x = smooth_lower_clip(x, min_arr, margin=lower_arr, method=method)
  return smooth_upper_clip(x, max_arr, margin=upper_arr, method=method)


@jax.jit(static_argnames=['log_scale'])
def smoothstep_transition(
    x: jax.Array,
    smoothing_start: float,
    smoothing_end: float,
    y_left: jax.Array,
    y_right: jax.Array,
    log_scale: bool = True,
) -> jax.Array:
  """Sigmoid-like transition between two models using smoothstep.

  For x < smoothing_start, returns y_left.
  For x > smoothing_end, returns y_right.
  For smoothing_start < x < smoothing_end, returns a sigmoid transition between
  y_left and y_right.

  The smoothstep function is a sigmoid-like function that exactly satisfies f(0)
  = 0, f(1) = 1, and has zero gradient at the endpoints. The standard logistic
  sigmoid has non-zero gradients at the endpoints, and only approaches 0 and 1
  asymptotically.

  Args:
    x: The independent variable.
    smoothing_start: The start of the sigmoid transition.
    smoothing_end: The end of the sigmoid transition.
    y_left: The value of the left model.
    y_right: The value of the right model.
    log_scale: Whether to use a logarithmic scale for the sigmoid transition. If
      True, the sigmoid transition is applied in log(x) space.

  Returns:
    A weighted average of the left and right models, with the weight given by a
    sigmoid (smoothstep) function.
  """
  if log_scale:
    x, smoothing_start, smoothing_end = jax.tree.map(
        jnp.log, (x, smoothing_start, smoothing_end)
    )
  t = (x - smoothing_start) / (smoothing_end - smoothing_start)
  # Clip t to [0, 1] to avoid extrapolation
  t = jnp.clip(t, 0.0, 1.0)
  # Smoothstep function (https://en.wikipedia.org/wiki/Smoothstep)
  w = 3.0 * t**2 - 2.0 * t**3
  return w * y_right + (1 - w) * y_left


def smooth_piecewise_lookup(
    x: jax.Array,
    knots: Sequence[float] | array_typing.Array,
    values: array_typing.Array,
    *,
    smoothing_frac: float,
    log_scale: bool = True,
) -> jax.Array:
  """Smoothly blends interval-indexed values across sorted knots.

  Selects values from `M + 1` intervals delimited by `knots`, transitioning
  C1-continuously between `values[..., k]` and `values[..., k + 1]` around each
  boundary `b_k` via `smoothstep_transition` so outputs and derivatives stay
  smooth across interval boundaries. Each transition spans `[b_k / (1 +
  smoothing_frac), b_k * (1 + smoothing_frac)]` when `log_scale=True`, or
  `[b_k * (1 - smoothing_frac), b_k * (1 + smoothing_frac)]` when
  `log_scale=False`. Assumes adjacent transition bands do not overlap.

  Args:
    x: Query points of arbitrary shape (including scalar).
    knots: Sorted 1D sequence/array of `M` finite positive interval boundaries
      (may be empty).
    values: Array of shape `(*leading_shape, M + 1)` whose last axis indexes the
      `M + 1` intervals.
    smoothing_frac: Positive relative half-width of each knot transition band.
    log_scale: Whether to center and evaluate each smoothstep in `log(x)` space.

  Returns:
    Array of shape `(*leading_shape, *x.shape)` with `x`'s floating dtype
    (promoting non-floating `x` to the default float dtype).
  """
  x_arr = jnp.asarray(x)
  if not jnp.issubdtype(x_arr.dtype, jnp.floating):
    x_arr = x_arr.astype(jnp.result_type(float))
  values_arr = jnp.asarray(values, dtype=x_arr.dtype)
  knot_vals = tuple(float(k) for k in knots)
  if values_arr.shape[-1] != len(knot_vals) + 1:
    raise ValueError(
        f'Expected values.shape[-1] == len(knots) + 1 ({len(knot_vals) + 1}),'
        f' got {values_arr.shape[-1]}.'
    )
  if (
      not math.isfinite(smoothing_frac)
      or smoothing_frac <= 0.0
      or (not log_scale and smoothing_frac >= 1.0)
  ):
    raise ValueError(
        'smoothing_frac must be finite and positive (and < 1 for linear'
        f' scale), got {smoothing_frac}.'
    )
  prev_end: float | None = None
  for knot_val in knot_vals:
    if not math.isfinite(knot_val) or knot_val <= 0.0:
      raise ValueError(f'knots must be finite and positive, got {knot_val}.')
    band_start = (
        knot_val / (1.0 + smoothing_frac)
        if log_scale
        else knot_val * (1.0 - smoothing_frac)
    )
    if prev_end is not None and band_start < prev_end:
      raise ValueError(
          'Knots must be strictly increasing with non-overlapping transition'
          f' bands (got overlap before knot {knot_val}).'
      )
    prev_end = knot_val * (1.0 + smoothing_frac)
  # Append trailing singleton axes for `x_arr`'s dims so each interval slice
  # `values_arr[..., k]` (shape `(*leading, 1, ..., 1)`) broadcasts against
  # `x_arr` whether `x` is scalar or N-D (e.g. `radiation.py` passes both 1D
  # `T_e` profiles and scalar `T_e_min`) and `values` is 1D or N-D.
  slice_shape = values_arr.shape[:-1] + (1,) * x_arr.ndim
  result = jnp.broadcast_to(
      values_arr[..., 0].reshape(slice_shape),
      values_arr.shape[:-1] + x_arr.shape,
  )
  for k, knot_val in enumerate(knot_vals):
    # Center the transition band at `knot_val` (weight 0.5 at the knot):
    # symmetric in log(x) via `[knot / (1 + f), knot * (1 + f)]`, or
    # symmetric in x via `[knot * (1 - f), knot * (1 + f)]`.
    if log_scale:
      smoothing_start = knot_val / (1.0 + smoothing_frac)
    else:
      smoothing_start = knot_val * (1.0 - smoothing_frac)
    result = smoothstep_transition(
        x_arr,
        smoothing_start=smoothing_start,
        smoothing_end=knot_val * (1.0 + smoothing_frac),
        y_left=result,
        y_right=values_arr[..., k + 1].reshape(slice_shape),
        log_scale=log_scale,
    )
  return result


def gaussian_smoothing_matrix(
    rho_face_norm: array_typing.FloatVectorFace,
    smoothing_width: array_typing.FloatVectorFace | array_typing.FloatScalar,
    active: array_typing.BoolVectorFace,
    lower_cutoff: float = 0.0,
) -> jax.Array:
  """Returns a row-normalized Gaussian smoothing matrix on the face grid.

  Row i averages face values j with weights
  exp(-ln(2) (rho_i - rho_j)^2 / w_i^2) * face_width_j, where w_i is the
  kernel half width at half maximum for row i. Only active faces are smoothed
  and used as sources. Inactive rows and rows with vanishing width (<= eps) are
  left unchanged.

  Args:
    rho_face_norm: Face grid.
    smoothing_width: Kernel half width at half maximum. Can be a profile.
    active: Boolean mask of the faces taking part in the smoothing.
    lower_cutoff: Kernel values below this are set to zero before normalization,
      which limits the range of the convolution independently of grid
      resolution.

  Returns:
    The smoothing matrix, with rows summing to 1.
  """
  # Kernel matrix with variable width (width_i for each destination row i).
  # Rows with width <= eps are left unchanged (identity, see below); a
  # placeholder width there keeps the kernel and its gradient finite.
  width = jnp.broadcast_to(smoothing_width, rho_face_norm.shape)[:, jnp.newaxis]
  has_width = width > constants.CONSTANTS.eps
  safe_width = jnp.where(has_width, width, 1.0)
  r_diff = rho_face_norm[:, jnp.newaxis] - rho_face_norm
  kernel = jnp.exp(-jnp.log(2) * (r_diff / safe_width) ** 2)

  # Clip Gaussian weights below lower_cutoff before normalization so that the
  # convolution is independent of grid resolution.
  kernel = jnp.where(kernel < lower_cutoff, 0.0, kernel)

  # Weight columns by face widths so each source face contributes in
  # proportion to the interval it represents on non-uniform grids. Full widths
  # at the endpoints keep uniform grids identical to an unweighted average.
  dr = jnp.diff(rho_face_norm)
  face_widths = jnp.concatenate([dr[:1], 0.5 * (dr[1:] + dr[:-1]), dr[-1:]])
  kernel = kernel * face_widths[jnp.newaxis, :]

  # Zero out inactive columns (sources) and replace inactive or vanishing-width
  # rows (destinations) with the identity so smoothing is a no-op there.
  kernel = jnp.where(active[jnp.newaxis, :], kernel, 0.0)
  kernel = jnp.where(
      active[:, jnp.newaxis] & has_width,
      kernel,
      jnp.eye(rho_face_norm.shape[0]),
  )

  # Row-normalize so active rows sum to 1.
  return kernel / jnp.sum(kernel, axis=1, keepdims=True)
