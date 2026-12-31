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

"""Thermal fusion reactivity and reaction rate density calculations."""

from collections.abc import Mapping
import dataclasses
from typing import Final

import jax
from jax import numpy as jnp
from torax._src import array_typing
from torax._src.fvm import cell_variable

# pylint: disable=invalid-name

# Relativistic two-body DT kinematics at zero center-of-mass kinetic energy,
# rounded to 0.1 keV (Ballabio, Källne & Gorini, Nucl. Fusion 38 (1998) 1723,
# https://doi.org/10.1088/0029-5515/38/11/310, and AME2020, Wang et al.,
# Chin. Phys. C 45 (2021) 030003, https://doi.org/10.1088/1674-1137/abddaf).
# Bare-nuclear masses give Q = 17589.25 keV, E_alpha = 3560.85 keV, and
# E_n = 14028.39 keV. Q_DT_KEV matches the atomic-mass Q (17589.30 keV, omitting
# the 51.8 eV electron-binding correction) and equals 3560.9 + 14028.4 keV.
Q_DT_KEV: Final[float] = 17589.3
E_ALPHA_DT_KEV: Final[float] = 3560.9

_M3_TO_CM3: Final[float] = 1e6


@dataclasses.dataclass(frozen=True, kw_only=True)
class BoschHaleParams:
  """Bosch-Hale (NF 1992) Table VII reactivity fit parameters.

  Reference: H.-S. Bosch and G. M. Hale, "Improved formulas for fusion
  cross-sections and thermal reactivities", Nuclear Fusion 32 (1992) 611,
  https://doi.org/10.1088/0029-5515/32/4/I07.

  Attributes:
    B_G: Gamow constant [keV^(1/2)].
    mrc2: Reduced mass energy [keV].
    C1: Fit coefficient C1 [cm^3 keV / s].
    C2: Fit coefficient C2 [keV^-1].
    C3: Fit coefficient C3 [keV^-1].
    C4: Fit coefficient C4 [keV^-2].
    C5: Fit coefficient C5 [keV^-2].
    C6: Fit coefficient C6 [keV^-3].
    C7: Fit coefficient C7 [keV^-3].
  """

  B_G: float
  mrc2: float
  C1: float
  C2: float
  C3: float
  C4: float
  C5: float
  C6: float
  C7: float


# Bosch & Hale (1992), Table VII: T(d,n)4He, valid for 0.2 <= T_i <= 100 keV.
BOSCH_HALE_DT: Final[BoschHaleParams] = BoschHaleParams(
    B_G=34.3827,
    mrc2=1124656.0,
    C1=1.17302e-9,
    C2=1.51361e-2,
    C3=7.51886e-2,
    C4=4.60643e-3,
    C5=1.35000e-2,
    C6=-1.06750e-4,
    C7=1.36600e-5,
)

# Bosch & Hale (1992), Table VII: D(d,n)3He, valid for 0.2 <= T_i <= 100 keV.
# Because C5 < 0, theta has a pole at T_i ~= 965.1 keV and is negative for
# 965.1 < T_i < 2716.1 keV, where the reactivity fit returns NaN.
BOSCH_HALE_DD_N: Final[BoschHaleParams] = BoschHaleParams(
    B_G=31.3970,
    mrc2=937814.0,
    C1=5.43360e-12,
    C2=5.85778e-3,
    C3=7.68222e-3,
    C4=0.0,
    C5=-2.96400e-6,
    C6=0.0,
    C7=0.0,
)


def _bosch_hale_log_reactivity(
    T_i: array_typing.Array,
    params: BoschHaleParams,
) -> jax.Array:
  """Computes the natural log of thermal fusion reactivity <sigma*v>.

  Implements Eqs. (12)-(14) of Bosch & Hale, Nuclear Fusion 32 (1992) 611,
  https://doi.org/10.1088/0029-5515/32/4/I07.

  Args:
    T_i: Thermal ion temperature [keV]. Must be strictly positive.
    params: Bosch-Hale Table VII fit parameters for the target reaction.

  Returns:
    Dimensionless ln(<sigma*v>), with <sigma*v> expressed in [m^3/s].
  """
  # Eq. (13): scaled temperature theta [keV].
  theta = T_i / (
      1.0
      - (T_i * (params.C2 + T_i * (params.C4 + T_i * params.C6)))
      / (1.0 + T_i * (params.C3 + T_i * (params.C5 + T_i * params.C7)))
  )
  # Eq. (14): dimensionless Gamow factor xi.
  xi = (params.B_G**2 / (4.0 * theta)) ** (1.0 / 3.0)
  # Eq. (12) in log space, converting reactivity from [cm^3/s] to [m^3/s].
  return (
      jnp.log(params.C1 * theta)
      + 0.5 * jnp.log(xi / (params.mrc2 * T_i**3))
      - 3.0 * xi
      - jnp.log(_M3_TO_CM3)
  )


def calculate_DT_fusion_rate_density(
    *,
    T_i: cell_variable.CellVariable,
    n_i: cell_variable.CellVariable,
    main_ion_fractions: Mapping[str, array_typing.FloatScalar],
) -> array_typing.FloatVectorCell:
  """Computes the thermal DT fusion reaction rate density on the cell grid.

  Evaluates f_D * f_T * n_i^2 * <sigma*v>_DT for T(d,n)4He on cell centers
  using the Bosch-Hale (1992) parameterization. Computes in log space to avoid
  float32 overflow of n_i^2 and underflow of <sigma*v> at low ion
  temperatures. Each reaction yields one neutron and one alpha particle.

  Args:
    T_i: Thermal ion temperature profile [keV].
    n_i: Main-ion density profile [m^-3].
    main_ion_fractions: Mapping from main-ion species symbol to number fraction
      of n_i.

  Returns:
    Thermal DT reaction rate density on the cell grid [m^-3 s^-1].
  """
  if 'D' not in main_ion_fractions or 'T' not in main_ion_fractions:
    return jnp.zeros_like(T_i.value)
  species_factor = main_ion_fractions['D'] * main_ion_fractions['T']
  # Keep species_factor outside log so zero fractions retain finite gradients.
  log_rate_unit_fraction = 2.0 * jnp.log(
      n_i.value
  ) + _bosch_hale_log_reactivity(T_i.value, BOSCH_HALE_DT)
  return species_factor * jnp.exp(log_rate_unit_fraction)


def calculate_DD_neutron_rate_density(
    *,
    T_i: cell_variable.CellVariable,
    n_i: cell_variable.CellVariable,
    main_ion_fractions: Mapping[str, array_typing.FloatScalar],
) -> array_typing.FloatVectorCell:
  """Computes the thermal DD(n) neutron rate density on the cell grid.

  Evaluates 0.5 * f_D^2 * n_i^2 * <sigma*v>_DD,n for the D(d,n)3He branch on
  cell centers using the Bosch-Hale (1992) parameterization, including the 1/2
  symmetry factor for identical deuterons. Computes in log space to avoid
  float32 overflow of n_i^2 and underflow of <sigma*v> at low ion
  temperatures. The fit is valid for 0.2 to 100 keV and is not clamped. Above
  the ~965.1 keV pole (up to ~2716.1 keV), it returns NaN.

  Args:
    T_i: Thermal ion temperature profile [keV].
    n_i: Main-ion density profile [m^-3].
    main_ion_fractions: Mapping from main-ion species symbol to number fraction
      of n_i.

  Returns:
    Thermal DD(n) neutron rate density on the cell grid [m^-3 s^-1].
  """
  if 'D' not in main_ion_fractions:
    return jnp.zeros_like(T_i.value)
  fraction_D = main_ion_fractions['D']
  # Keep fraction_D outside log so zero fractions retain finite gradients.
  log_rate_unit_fraction = 2.0 * jnp.log(
      n_i.value
  ) + _bosch_hale_log_reactivity(T_i.value, BOSCH_HALE_DD_N)
  return 0.5 * fraction_D * fraction_D * jnp.exp(log_rate_unit_fraction)
