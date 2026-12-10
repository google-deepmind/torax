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

"""Routines for calculating coronal and non-coronal impurity charge states."""

from collections.abc import Mapping
from typing import Final

import jax
from jax import numpy as jnp
from torax._src import array_typing
from torax._src import constants
from torax._src.physics.atomic.mavrin import coronal_charge_states as mavrin_coronal_charge_states
from torax._src.physics.atomic.mavrin import noncoronal_charge_states as mavrin_noncoronal_charge_states

# pylint: disable=invalid-name

_N_E_TAU_CORONAL_LIMIT: Final[float] = 1e19


def calculate_average_charge_state_single_species(
    T_e: array_typing.FloatVector,
    ion_symbol: str,
) -> array_typing.FloatVector:
  """Calculates average charge state of an impurity via the Mavrin 2018 fit.

  The polynomial fit range is 0.1-100 keV, which is well within the typical
  bounds of core tokamak modelling. For safety, inputs are clipped to avoid
  extrapolation outside this range.

  Args:
    T_e: Electron temperature [keV].
    ion_symbol: Species to calculate average charge state for.

  Returns:
    Average charge state [dimensionless].
  """

  # Assert array input. Runtime typechecking not always on, add explicit check.
  if T_e.ndim == 0:
    raise ValueError(
        'T_e must be a 1D array, but is a scalar. Please provide a 1D array.'
    )

  if ion_symbol not in constants.ION_SYMBOLS:
    raise ValueError(
        f'Invalid ion symbol: {ion_symbol}. Allowed symbols are :'
        f' {constants.ION_SYMBOLS}'
    )
  # Return the Z value for light ions that are fully ionized for T > 0.1 keV.
  if ion_symbol not in mavrin_coronal_charge_states.COEFFS:
    return jnp.ones_like(T_e) * constants.ION_PROPERTIES_DICT[ion_symbol].Z

  # Avoid extrapolating fitted polynomial out of bounds.
  T_e = jnp.clip(
      T_e,
      mavrin_coronal_charge_states.MIN_TEMPERATURE,
      mavrin_coronal_charge_states.MAX_TEMPERATURE,
  )

  # Gather coefficients for each temperature.
  interval_indices = jnp.searchsorted(
      mavrin_coronal_charge_states.TEMPERATURE_INTERVALS[ion_symbol], T_e
  )
  Zavg_coeffs_in_range = jnp.take(
      mavrin_coronal_charge_states.COEFFS[ion_symbol], interval_indices, axis=1
  )

  # Calculate Zavg from the polynomial fit.
  X = jnp.log10(T_e)
  return jnp.polyval(Zavg_coeffs_in_range, X)


@jax.jit(static_argnames=['ion_symbol'])
def calculate_mavrin_noncoronal_charge_state(
    T_e: array_typing.FloatVector,
    n_e_tau: array_typing.FloatScalar,
    ion_symbol: str,
) -> jax.Array:
  """Calculates the average charge state of an impurity via the Mavrin 2017 fit.

  Polynomial fit range is ~1 eV-15 keV, which is within the typical
  bounds of tokamak edge plasmas. For safety, inputs are clipped to avoid
  polynomial extrapolation outside the precise per-species ranges.

  Args:
    T_e: Electron temperature [keV].
    n_e_tau: The non-coronal parameter, being the product of electron density
      and impurity residence time [m^-3 s]. High values of n_e_tau correspond to
      the coronal limit.
    ion_symbol: Species to calculate average charge state for.

  Returns:
    Average charge state of the impurity.
  """
  # Alias He3 and He4 to He as they are chemically identical.
  if ion_symbol in ('He3', 'He4'):
    ion_symbol_lookup = 'He'
  else:
    ion_symbol_lookup = ion_symbol

  if ion_symbol_lookup not in mavrin_noncoronal_charge_states.COEFFS:
    # If the ion is not supported by the edge radiation model, we assume it
    # negligibly contributes to the edge physics (radiation or Z_eff/dilution in
    # the divertor). This is a good assumption for heavy impurities like W,
    # which this case covers. This behaviour is silent to avoid log spam.
    return jnp.zeros_like(T_e)

  # Mavrin 2017 formulas are constructed for [eV] temperature input.
  T_e_ev = T_e * 1e3

  # Avoid extrapolating fitted polynomial out of bounds.
  min_temp = mavrin_noncoronal_charge_states.MIN_TEMPERATURES[ion_symbol_lookup]
  max_temp = mavrin_noncoronal_charge_states.MAX_TEMPERATURES[ion_symbol_lookup]
  T_e_ev = jnp.clip(T_e_ev, min_temp, max_temp)
  # Residence parameter capped at 10^19, which is the coronal limit.
  n_e_tau = jnp.clip(n_e_tau, max=_N_E_TAU_CORONAL_LIMIT)

  # Gather coefficients for each temperature.
  interval_indices = jnp.searchsorted(
      mavrin_noncoronal_charge_states.TEMPERATURE_INTERVALS[ion_symbol_lookup],
      T_e_ev,
  )
  coeffs_in_range = jnp.take(
      mavrin_noncoronal_charge_states.COEFFS[ion_symbol_lookup],
      interval_indices,
      axis=1,
  )

  X = jnp.log10(T_e_ev)
  Y = jnp.log10(n_e_tau / _N_E_TAU_CORONAL_LIMIT)

  # 2D polynomial from Mavrin 2017, Eq. 8.
  log10_variable = (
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

  return 10**log10_variable


def get_average_charge_state_per_species(
    T_e: array_typing.FloatVector,
    ion_symbols: tuple[str, ...],
    Z_override: array_typing.FloatScalar | None = None,
) -> dict[str, array_typing.FloatVector]:
  """Calculates or prescribes per-species average charge state profiles.

  Args:
    T_e: 1D electron temperature profile [keV].
    ion_symbols: Ion symbols to evaluate.
    Z_override: Optional scalar charge state applied uniformly to all species.

  Returns:
    Mapping from each symbol in `ion_symbols` to its 1D charge state profile.

  Raises:
    ValueError: If `T_e` is a 0D scalar.
  """
  if T_e.ndim == 0:
    raise ValueError(
        'T_e must be a 1D array, but is a scalar. Please provide a 1D array.'
    )
  if Z_override is not None:
    override_val = jnp.ones_like(T_e) * Z_override
    return {ion_symbol: override_val for ion_symbol in ion_symbols}
  return {
      ion_symbol: calculate_average_charge_state_single_species(T_e, ion_symbol)
      for ion_symbol in ion_symbols
  }


def get_average_charge_state(
    Z_per_species: Mapping[str, array_typing.FloatVector],
    fractions: Mapping[
        str, array_typing.FloatVector | array_typing.FloatScalar
    ],
) -> array_typing.FloatVector:
  """Calculates the weighted charge state sum(w_k * Z_k).

  Args:
    Z_per_species: Mapping of ion symbols to 1D per-species charge states.
    fractions: Mapping of ion symbols to scalar or 1D weights (e.g. species
      fractions summing to 1, or n_k / n_e ratios).

  Returns:
    Weighted sum of per-species charge states across `fractions`.
  """
  return jnp.sum(
      jnp.asarray([
          Z_per_species[ion_symbol] * fraction
          for ion_symbol, fraction in fractions.items()
      ]),
      axis=0,
  )


def get_bundled_charge_state(
    Z_per_species: Mapping[str, array_typing.FloatVector],
    fractions: Mapping[
        str, array_typing.FloatVector | array_typing.FloatScalar
    ],
    Z_avg: array_typing.FloatVector | None = None,
) -> array_typing.FloatVector:
  """Calculates the bundled mixture charge state <Z^2> / <Z>.

  When bundling an ion mixture with per-species densities n_k = f_k * n_tot and
  charge states Z_k into a single bundled species (n_bundled, Z_bundled) that
  simultaneously preserves total charge density and Z_eff contribution:

    sum_k n_k * Z_k = n_bundled * Z_bundled
    sum_k n_k * Z_k**2 = n_bundled * Z_bundled**2

  Taking the ratio gives
  Z_bundled = sum_k(f_k * Z_k**2) / sum_k(f_k * Z_k) = <Z^2> / <Z>.

  Args:
    Z_per_species: Mapping of ion symbols to per-species charge states.
    fractions: Mapping of ion symbols to species fractions.
    Z_avg: Optional pre-computed mean charge state <Z> = sum(f_k * Z_k). If
      None, it is computed via `get_average_charge_state`.

  Returns:
    Bundled charge state <Z^2> / <Z> of the mixture.
  """
  if Z_avg is None:
    Z_avg = get_average_charge_state(Z_per_species, fractions)
  Z2_avg = jnp.sum(
      jnp.asarray([
          Z_per_species[ion_symbol] ** 2 * fraction
          for ion_symbol, fraction in fractions.items()
      ]),
      axis=0,
  )
  # Guard jnp.where dead branch against zero division when Z_avg == 0.
  safe_Z_avg = jnp.where(Z_avg == 0.0, 1.0, Z_avg)
  return jnp.where(Z_avg == 0.0, 0.0, Z2_avg / safe_Z_avg)
