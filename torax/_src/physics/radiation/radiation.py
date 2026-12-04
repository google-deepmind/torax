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
"""Combined model for atomic cooling rates."""

import enum
from typing import Final

import jax
import jax.numpy as jnp
from torax._src import array_typing
from torax._src import constants
from torax._src import math_utils
from torax._src.physics.radiation import mavrin_coronal_cooling_rate
from torax._src.physics.radiation import mavrin_noncoronal_cooling_rate

# Coronal equilibrium is reached when n_e * tau_p ~ 10^19 m^-3 s.
# Above this limit, we are in the coronal regime, below, we are in the
# non-coronal regime.
# A. Mavrin. "Radiative Cooling Rates for Low-Z Impurities in Non-coronal
# Equilibrium State", J Fusion Energ (2017) 36:161–172
# DOI 10.1007/s10894-017-0136-z

_N_E_TAU_CORONAL_LIMIT: Final[float] = 1e19
_BOUND_SMOOTH_FRAC: Final[float] = 1e-4
_INTERVAL_SMOOTH_FRAC: Final[float] = 0.025
_LOWER_SEAM_SMOOTH_FRAC: Final[float] = 0.003

# pylint: disable=invalid-name


class MavrinModelType(enum.StrEnum):
  CORONAL = 'coronal'
  NONCORONAL = 'noncoronal'


def _resolve_mavrin_symbol(ion_symbol: str) -> str:
  """Returns the symbol used to look up Mavrin fit data for a species."""
  # Alias He3 and He4 to He as they are chemically identical
  if ion_symbol in ('He3', 'He4'):
    return 'He'
  return ion_symbol


def has_mavrin_cooling_rate(
    ion_symbol: str, model_type: MavrinModelType
) -> bool:
  """Returns whether a Mavrin cooling rate fit exists for a species.

  For species without a noncoronal fit, `calculate_mavrin_cooling_rate` returns
  zero cooling in the noncoronal model.

  Args:
    ion_symbol: Ion symbol of the impurity species.
    model_type: The Mavrin model type.
  """
  match model_type:
    case MavrinModelType.CORONAL:
      coeffs = mavrin_coronal_cooling_rate.COEFFS
    case MavrinModelType.NONCORONAL:
      coeffs = mavrin_noncoronal_cooling_rate.COEFFS
    case _:
      allowed_models = ', '.join([v.name for v in MavrinModelType])
      raise ValueError(
          f'Invalid model type: {model_type}. Allowed models are:'
          f' {allowed_models}'
      )
  return _resolve_mavrin_symbol(ion_symbol) in coeffs


@jax.jit(
    static_argnames=[
        'ion_symbol',
    ],
)
def calculate_cooling_rate(
    T_e: array_typing.FloatVector,
    ion_symbol: str,
    n_e_tau: array_typing.FloatScalar = _N_E_TAU_CORONAL_LIMIT,
) -> array_typing.FloatVector:
  """Compute the cooling rate for a single impurity species.

  Different models are used in different temperature regimes:
  - For T_e > T_min_coronal we use the coronal Mavrin model
  - For T_min_noncoronal < T_e < T_min_coronal, we use the noncoronal Mavrin
    model
  - For T_e < T_min_noncoronal, we use 0

  The coronal Mavrin model fit is valid for temperatures between 100eV - 100keV,
  and the noncoronal Mavrin model fit is valid for temperatures between
  ~1eV-~10keV (with some variation between different elements). To maximise the
  predictive range, we combine the two models by using a smooth transition to
  blend their predictions.

  Args:
    T_e: Electron temperature [keV]. Can be any sized array, e.g. on cell grid,
      face grid, or a single scalar.
    ion_symbol: Ion symbol of the impurity species.
    n_e_tau: Effective residence parameter [m^-3 s]. Only used for the
      noncoronal model.

  Returns:
    Cooling rate on the same grid as T_e [W m^-3].
  """

  if ion_symbol not in constants.ION_SYMBOLS:
    raise ValueError(
        f'Invalid ion symbol: {ion_symbol}. Allowed symbols are :'
        f' {constants.ION_SYMBOLS}'
    )

  ion_symbol_lookup = _resolve_mavrin_symbol(ion_symbol)

  # H, D, T are fully ionized and have negligible cooling rates.
  if ion_symbol in constants.HYDROGENIC_IONS:
    return jnp.zeros_like(T_e)

  # Cooling rate in the coronal regime
  T_e_min_coronal = mavrin_coronal_cooling_rate.MIN_TEMPERATURES[
      ion_symbol_lookup
  ]
  coronal_cooling_rate = calculate_mavrin_cooling_rate(
      T_e, ion_symbol_lookup, MavrinModelType.CORONAL
  )

  # Cooling rate in the noncoronal regime
  if not has_mavrin_cooling_rate(
      ion_symbol_lookup, MavrinModelType.NONCORONAL
  ):
    # For ions that do not have a noncoronal model, we linearly extrapolate
    # from (T_e_min_coronal, LZ_min_coronal) to (0, 0).
    noncoronal_cooling_rate = (
        T_e
        / T_e_min_coronal
        * calculate_mavrin_cooling_rate(
            T_e_min_coronal, ion_symbol_lookup, MavrinModelType.CORONAL  # pyrefly: ignore[bad-argument-type]
        )
    )
  else:
    noncoronal_cooling_rate_from_mavrin_fit = calculate_mavrin_cooling_rate(
        T_e, ion_symbol_lookup, MavrinModelType.NONCORONAL, n_e_tau
    )

    # For temperatures below the Mavrin noncoronal fit range, we extrapolate the
    # cooling rate linearly from the minimum.
    T_e_min_noncoronal = mavrin_noncoronal_cooling_rate.MIN_TEMPERATURES[
        ion_symbol_lookup
    ]
    min_noncoronal_cooling_rate = calculate_mavrin_cooling_rate(
        T_e_min_noncoronal,  # pyrefly: ignore[bad-argument-type]
        ion_symbol_lookup,
        MavrinModelType.NONCORONAL,
        n_e_tau,
    )
    extrapolated_noncoronal_cooling_rate = min_noncoronal_cooling_rate * (
        T_e / T_e_min_noncoronal
    )
    # Start the transition above `smooth_clip`'s lower margin
    # (`_BOUND_SMOOTH_FRAC * T_e_min`) so the Mavrin fit is in its interior.
    noncoronal_cooling_rate = math_utils.smoothstep_transition(
        T_e,
        smoothing_start=T_e_min_noncoronal * (1.0 + _BOUND_SMOOTH_FRAC),
        smoothing_end=T_e_min_noncoronal * (1.0 + _LOWER_SEAM_SMOOTH_FRAC),
        y_left=extrapolated_noncoronal_cooling_rate,
        y_right=noncoronal_cooling_rate_from_mavrin_fit,
        log_scale=False,
    )

  # Smoothly transition between the noncoronal and coronal models based on the
  # minimum temperature of the coronal model.
  return math_utils.smoothstep_transition(
      T_e,
      smoothing_start=T_e_min_coronal / 1.5,
      smoothing_end=T_e_min_coronal * 1.5,
      y_left=noncoronal_cooling_rate,
      y_right=coronal_cooling_rate,
      log_scale=True,
  )


def calculate_mavrin_cooling_rate(
    T_e: array_typing.FloatVector,
    ion_symbol: str,
    model_type: MavrinModelType,
    n_e_tau: array_typing.FloatScalar = _N_E_TAU_CORONAL_LIMIT,
) -> array_typing.FloatVector:
  """Compute the cooling rate for a single impurity species using Mavrin fits."""
  ion_symbol = _resolve_mavrin_symbol(ion_symbol)

  match model_type:
    case MavrinModelType.CORONAL:
      cooling_rate_module = mavrin_coronal_cooling_rate
    case MavrinModelType.NONCORONAL:
      cooling_rate_module = mavrin_noncoronal_cooling_rate
    case _:
      allowed_models = ', '.join([v.name for v in MavrinModelType])
      raise ValueError(
          f'Invalid model type: {model_type}. Allowed models are:'
          f' {allowed_models}'
      )

  if model_type is MavrinModelType.NONCORONAL and not has_mavrin_cooling_rate(
      ion_symbol, model_type
  ):
    # If the ion is not supported by the edge radiation model, we assume it
    # negligibly contributes to the edge physics (radiation or Z_eff/dilution in
    # the divertor). This is a good assumption for heavy impurities like W,
    # which this case covers. This behaviour is silent to avoid log spam.
    return jnp.zeros_like(T_e)

  # Restrict temperature to region of validity for Mavrin fits
  T_e = jnp.asarray(T_e)
  T_e_min = cooling_rate_module.MIN_TEMPERATURES[ion_symbol]
  T_e_max = cooling_rate_module.MAX_TEMPERATURES[ion_symbol]
  T_e = math_utils.smooth_clip(
      T_e,
      T_e_min,
      T_e_max,
      margin=(_BOUND_SMOOTH_FRAC * T_e_min, _BOUND_SMOOTH_FRAC * T_e_max),
  )

  # Restrict residence parameter to below the coronal limit
  n_e_tau = jnp.clip(n_e_tau, max=_N_E_TAU_CORONAL_LIMIT)

  # Smoothly interpolate Mavrin polynomial coefficients across interval knots.
  coeffs_in_range = math_utils.smooth_piecewise_lookup(
      T_e,
      knots=cooling_rate_module.TEMPERATURE_INTERVALS.get(ion_symbol, ()),
      values=cooling_rate_module.COEFFS[ion_symbol],
      smoothing_frac=_INTERVAL_SMOOTH_FRAC,
  )

  return cooling_rate_module.evaluate_polynomial_fit(
      T_e, n_e_tau / _N_E_TAU_CORONAL_LIMIT, coeffs_in_range
  )
