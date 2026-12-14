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

"""Unified evaluation helpers for piecewise Mavrin atomic-physics fits."""

from collections.abc import Mapping
from typing import Final

import jax
import jax.numpy as jnp
from torax._src import array_typing
from torax._src import math_utils

# pylint: disable=invalid-name

# Coronal equilibrium is reached when n_e * tau_p ~ 10^19 m^-3 s.
# A. Mavrin. "Radiative Cooling Rates for Low-Z Impurities in Non-coronal
# Equilibrium State", J Fusion Energ (2017) 36:161-172,
# DOI 10.1007/s10894-017-0136-z.
N_E_TAU_CORONAL_LIMIT: Final[float] = 1e19
# Relative C2 smooth-clip margin applied at Mavrin temperature validity bounds.
BOUND_SMOOTH_FRAC: Final[float] = 0.025
# Relative log-symmetric C1 smoothstep half-width around Mavrin interval knots.
INTERVAL_SMOOTH_FRAC: Final[float] = 0.025


def _resolve_bound(
    bound: float | Mapping[str, float], ion_symbol: str
) -> float:
  if isinstance(bound, Mapping):
    return bound[ion_symbol]
  return bound


def _clip_and_lookup_coeffs(
    T_e: array_typing.Array,
    ion_symbol: str,
    *,
    coeffs: Mapping[str, array_typing.Array],
    min_temperatures: float | Mapping[str, float],
    max_temperatures: float | Mapping[str, float],
    temperature_intervals: Mapping[str, array_typing.Array],
) -> tuple[jax.Array, jax.Array]:
  """Smoothly clips `T_e` to validity bounds and blends interval coeffs."""
  T_e_arr = jnp.asarray(T_e)
  if not jnp.issubdtype(T_e_arr.dtype, jnp.floating):
    T_e_arr = T_e_arr.astype(jnp.result_type(float))
  T_e_min = _resolve_bound(min_temperatures, ion_symbol)
  T_e_max = _resolve_bound(max_temperatures, ion_symbol)
  T_e_clipped = math_utils.smooth_clip(
      T_e_arr,
      T_e_min,
      T_e_max,
      lower_margin=BOUND_SMOOTH_FRAC * T_e_min,
      upper_margin=BOUND_SMOOTH_FRAC * T_e_max,
      method=math_utils.SmoothClipMethod.INNER_C2,
  )
  coeffs_in_range = math_utils.smooth_piecewise_lookup(
      T_e_clipped,
      knots=temperature_intervals.get(ion_symbol, ()),
      values=coeffs[ion_symbol],
      smoothing_frac=INTERVAL_SMOOTH_FRAC,
  )
  return T_e_clipped, coeffs_in_range


def evaluate_mavrin_2018_fit(
    T_e: array_typing.Array,
    ion_symbol: str,
    *,
    coeffs: Mapping[str, array_typing.Array],
    min_temperatures: float | Mapping[str, float],
    max_temperatures: float | Mapping[str, float],
    temperature_intervals: Mapping[str, array_typing.Array],
    log10_output: bool,
) -> jax.Array:
  """Evaluates a 1D piecewise polynomial fit in log10(T_e [keV]) (Mavrin 2018).

  Args:
    T_e: Electron temperature [keV].
    ion_symbol: Impurity ion symbol present in `coeffs`.
    coeffs: Per-ion coefficient arrays of shape `(5, num_intervals)`.
    min_temperatures: Lower validity bound(s) [keV].
    max_temperatures: Upper validity bound(s) [keV].
    temperature_intervals: Per-ion sorted 1D knot arrays [keV].
    log10_output: If True, returns `10 ** P(log10(T_e))` (cooling rate); if
      False, returns `P(log10(T_e))` directly (average charge state).

  Returns:
    Evaluated fit values with the shape of `T_e`.
  """
  T_e_clipped, coeffs_in_range = _clip_and_lookup_coeffs(
      T_e,
      ion_symbol,
      coeffs=coeffs,
      min_temperatures=min_temperatures,
      max_temperatures=max_temperatures,
      temperature_intervals=temperature_intervals,
  )
  poly_value = jnp.polyval(coeffs_in_range, jnp.log10(T_e_clipped))
  if log10_output:
    return 10**poly_value
  return poly_value


def evaluate_mavrin_2017_fit(
    T_e: array_typing.Array,
    ion_symbol: str,
    n_e_tau: array_typing.FloatScalar = N_E_TAU_CORONAL_LIMIT,
    *,
    coeffs: Mapping[str, array_typing.Array],
    min_temperatures: float | Mapping[str, float],
    max_temperatures: float | Mapping[str, float],
    temperature_intervals: Mapping[str, array_typing.Array],
    table_in_ev: bool = False,
) -> jax.Array:
  """Evaluates a 2D piecewise polynomial fit from Mavrin (2017), Eq. 8.

  Evaluates `10 ** P(log10(T_e [eV]), log10(n_e_tau / 1e19))` with `n_e_tau`
  capped at `N_E_TAU_CORONAL_LIMIT`.

  Args:
    T_e: Electron temperature [keV].
    ion_symbol: Impurity ion symbol present in `coeffs`.
    n_e_tau: Non-coronal residence parameter [m^-3 s].
    coeffs: Per-ion coefficient arrays of shape `(10, num_intervals)`.
    min_temperatures: Lower validity bound(s) in the table's temperature units.
    max_temperatures: Upper validity bound(s) in the table's temperature units.
    temperature_intervals: Per-ion sorted 1D knot arrays in the table's units.
    table_in_ev: If True, `min_temperatures`, `max_temperatures`, and
      `temperature_intervals` are in [eV]; otherwise they are in [keV].

  Returns:
    Evaluated fit values with the shape of `T_e`.
  """
  T_e_table = jnp.asarray(T_e) * 1e3 if table_in_ev else T_e
  T_e_clipped, coeffs_in_range = _clip_and_lookup_coeffs(
      T_e_table,
      ion_symbol,
      coeffs=coeffs,
      min_temperatures=min_temperatures,
      max_temperatures=max_temperatures,
      temperature_intervals=temperature_intervals,
  )
  T_e_ev = T_e_clipped if table_in_ev else T_e_clipped * 1e3
  n_e_tau_clipped = jnp.clip(n_e_tau, max=N_E_TAU_CORONAL_LIMIT)
  X = jnp.log10(T_e_ev)
  Y = jnp.log10(n_e_tau_clipped) - jnp.log10(N_E_TAU_CORONAL_LIMIT)
  log10_value = (
      coeffs_in_range[0]
      + coeffs_in_range[1] * X
      + coeffs_in_range[2] * Y
      + coeffs_in_range[3] * X**2
      + coeffs_in_range[4] * X * Y
      + coeffs_in_range[5] * Y**2
      + coeffs_in_range[6] * X**3
      + coeffs_in_range[7] * X**2 * Y
      + coeffs_in_range[8] * X * Y**2
      + coeffs_in_range[9] * Y**3
  )
  return 10**log10_value
