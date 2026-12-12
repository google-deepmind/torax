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

"""Profile condition pydantic models and helper functions."""

import dataclasses
import logging
from typing import Annotated, Callable, Final, Self, Sequence

import chex
import numpy as np
import pydantic
from torax._src import array_typing
from torax._src.core_profiles import runtime_params as runtime_params_lib
from torax._src.fvm import cell_variable
from torax._src.internal_boundary_conditions import config as ibc_config
from torax._src.physics import fast_ion as fast_ion_lib
from torax._src.torax_pydantic import torax_pydantic

# pylint: disable=invalid-name

# Order of magnitude validations to catch common config errors.
_MIN_I_P_AMPS: Final[float] = 1e3
_MIN_DENSITY_M3: Final[float] = 1e10
_MAX_DENSITY_GW: Final[float] = 1e2
_MAX_TEMPERATURE_KEV: Final[float] = 1e3
_MAX_TEMPERATURE_BC_KEV: Final[float] = 5e1


class PrescribedFastIon(torax_pydantic.ConfigBase):
  """User-facing config for prescribed fast ion density and temperature.

  This is the Pydantic configuration class that users interact with. Fields
  support time-varying interpolation (e.g. `{0.0: 1e19, 1.0: 2e19}`).
  At simulation time, these are evaluated into concrete arrays via
  `PrescribedFastIonData` for use in JAX-compiled functions.

  Attributes:
    source: Source name (e.g., `'icrh'`).
    species: Fast ion species name (must be one of `'H'`, `'D'`, `'T'`, `'He3'`,
      or `'He4'`).
    n: Prescribed density profile [m^-3].
    n_right_bc: Right boundary condition for density [m^-3].
    T: Prescribed temperature profile [keV].
    T_right_bc: Right boundary condition for temperature [keV].
  """

  source: Annotated[str, torax_pydantic.JAX_STATIC]
  species: Annotated[str, torax_pydantic.JAX_STATIC]
  n: torax_pydantic.TimeVaryingArray
  n_right_bc: torax_pydantic.TimeVaryingScalar
  T: torax_pydantic.TimeVaryingArray
  T_right_bc: torax_pydantic.TimeVaryingScalar

  @pydantic.model_validator(mode='after')
  def _validate_species(self) -> Self:
    fast_ion_lib.validate_fast_ion_species(self.species, self.source)
    return self


class ProfileConditions(torax_pydantic.ConfigBase):
  """Generic numeric parameters for the simulation.

  The `from_dict(...)` method can accept a dictionary defined by
  https://torax.readthedocs.io/en/latest/configuration/profile_conditions.html.

  Attributes:
    I_p: Total plasma current [A]. Required when `I_p_source =
      'profile_conditions'`; ignored otherwise. When `I_p_source` is
      `'profile_conditions'`, sets the initial `psi` boundary condition, and
      also sets the time-dependent `psi` LCFS boundary condition if
      `psi_bc_source` is `'I_p'`.
    I_p_source: Source for the total plasma current $I_p$. Options are
      `'profile_conditions'` (uses the `I_p` scalar attribute, which must be
      provided) or `'geometry'` (reads $I_p$ from numerical geometry; not
      supported for `'circular'` geometry).
    psi_bc_source: Source for the `psi` boundary condition at the LCFS (`'I_p'`
      or `'v_loop'`). When `'I_p'`, `dpsi/drho_norm` at the LCFS is constrained
      by `I_p`. When `'v_loop'`, `psi` at the LCFS is evolved from
      `v_loop_lcfs`. Can only be `'v_loop'` when `numerics.evolve_current` is
      `True`.
    v_loop_lcfs: Boundary condition at LCFS for $V_loop = dpsi_lcfs / dt$ [V].
      Required when `psi_bc_source` is `'v_loop'`; ignored otherwise.
    T_i_right_bc: Ion temperature boundary condition at $r = a_min$ [keV]. If
      `None`, the boundary condition is taken from `T_i` at $rho_norm = 1$.
    T_e_right_bc: Electron temperature boundary condition at $r = a_min$ [keV].
      If `None`, the boundary condition is taken from `T_e` at $rho_norm = 1$.
    T_i: Ion temperature profile [keV]. Used as the initial condition if
      `numerics.evolve_ion_heat` is `True`, or as the prescribed temperature for
      all times if `False`.
    T_e: Electron temperature profile [keV]. Used as the initial condition if
      `numerics.evolve_electron_heat` is `True`, or as the prescribed
      temperature for all times if `False`.
    psi: Poloidal flux profile $psi$ [Wb]. Used as the initial $psi$ when
      `psi_source = 'profile_conditions'` (required in that mode unless
      restarting from a file), and prescribes $psi$ for $t > t_initial$ when
      `numerics.evolve_current` is `False`. Must not be provided when
      `psi_source` is not `'profile_conditions'`.
    psidot: Prescribed time derivative of poloidal flux (loop voltage) [V]. If
      provided and `numerics.evolve_current` is `False`, this prescribed
      `psidot` is used instead of the internally calculated one, which is useful
      for overriding unphysical transient `psidot` values from an initial `psi`
      condition. Must not be provided when `numerics.evolve_current` is `True`.
    toroidal_angular_velocity: Toroidal angular velocity profile [rad/s]. If
      `None`, the velocity is initialized to zero.
    toroidal_angular_velocity_right_bc: Toroidal angular velocity boundary
      condition at $r = a_min$ [rad/s]. If `None`, taken from
      `toroidal_angular_velocity` at $rho_norm = 1$ (or zero if
      `toroidal_angular_velocity` is also `None`).
    n_e: Electron density profile [m^-3 if `n_e_bar_is_f_GW = False`, or
      Greenwald fraction if `True`]. Used as the initial condition if
      `numerics.evolve_density` is `True`, or as the prescribed density for all
      times if `False`.
    normalize_n_e: Whether to renormalize the density profile to have the
      desired line-averaged density `n_e_bar`.
    n_e_bar: Line-averaged electron density [m^-3 if `n_e_bar_is_f_GW = False`,
      or Greenwald fraction if `True`], where $n_GW = I_p / (pi * a^2)$ with $a$
      [m], $n_GW$ [10^20 m^-3], and $I_p$ [MA].
    n_e_bar_is_f_GW: Toggle units of `n_e_bar` and `n_e` (`True` for Greenwald
      fraction, `False` for [m^-3]).
    n_e_right_bc: Electron density boundary condition at $r = a_min$ [m^-3 if
      `n_e_right_bc_is_f_GW = False`, or Greenwald fraction if `True`]. If
      `None`, taken from `n_e` at $rho_norm = 1$.
    n_e_right_bc_is_f_GW: Toggle units of `n_e_right_bc` (`True` for Greenwald
      fraction, `False` for [m^-3]).
    n_e_right_bc_mode: Mode for setting the electron density boundary condition
      at $r = a_min$:

      - `'prescribed'`: Use `n_e_right_bc` directly
        (or `n_e` at $rho_norm = 1$ if `n_e_right_bc` is `None`).
      - `'density_fraction'`: Compute `n_e_right_bc` from the evolved electron
        density profile as $n_e(rho_norm_ref, t) times multiplier$, where
        $rho_norm_ref$ is set by `n_e_right_bc_reference_rho` and the multiplier
        by `n_e_right_bc_multiplier`. At initialization, the prescribed `n_e`
        profile is used as fallback. `n_e_right_bc` and `n_e_right_bc_is_f_GW`
        are ignored in this mode.
    n_e_right_bc_reference_rho: Reference normalized toroidal flux coordinate
      $rho_norm_ref$ at which to evaluate electron density in
      `'density_fraction'` mode. Required when `n_e_right_bc_mode =
      'density_fraction'`.
    n_e_right_bc_multiplier: Multiplicative factor applied to electron density
      at $rho_norm_ref$ in `'density_fraction'` mode. Required when
      `n_e_right_bc_mode = 'density_fraction'`.
    internal_boundary_conditions: Configuration dictionary for internal boundary
      conditions (`'no_ibc'`, `'prescribed'`, or `'beta_poloidal_prime'`).
      Defaults to `{'model_name': 'no_ibc'}`.
    current_profile_nu: Peaking factor $nu$ of initial toroidal current
      $j_toroidal = j_0 * (1 - r^2 / a^2)^nu$. Used when
      `psi_source = 'j'`.
    initial_j_is_total_current: Toggle whether the initial current formula set
      by `current_profile_nu` represents total toroidal current
      (`j_toroidal_total`, `True`) or Ohmic toroidal current
      (`j_toroidal_ohmic`, `False`, where Ohmic current is scaled so total
      non-inductive + Ohmic current equals `I_p`).
    psi_source: Source of poloidal flux $psi$ at initialization, and for
      $t > t_initial$ when `numerics.evolve_current` is `False`:

      - `'profile_conditions'`: Uses the `psi` array attribute (required unless
        restarting from a file).
      - `'geometry'`: Uses $psi$ from numerical geometry (not supported for
        `'circular'` geometry).
      - `'j'`: Computes $psi$ from the `current_profile_nu` current formula at
        initialization only ($psi$ remains fixed for $t > t_initial$ if
        `numerics.evolve_current` is `False`).
    fast_ions: Optional list of prescribed fast ion density and temperature
      configurations (`PrescribedFastIon`), overriding model-computed fast ion
      values for each `(source, species)` pair. Requires
      `numerics.enable_fast_ions` to be `True`.
  """  # fmt: skip

  I_p: torax_pydantic.TimeVaryingScalar | None = None
  I_p_source: Annotated[
      runtime_params_lib.IpSource, torax_pydantic.JAX_STATIC
  ] = runtime_params_lib.IpSource.PROFILE_CONDITIONS
  psi_bc_source: Annotated[
      runtime_params_lib.PsiBoundaryConditionSource, torax_pydantic.JAX_STATIC
  ] = runtime_params_lib.PsiBoundaryConditionSource.I_P
  v_loop_lcfs: torax_pydantic.TimeVaryingScalar | None = None
  T_i_right_bc: torax_pydantic.PositiveTimeVaryingScalar | None = None
  T_e_right_bc: torax_pydantic.PositiveTimeVaryingScalar | None = None
  T_i: torax_pydantic.PositiveTimeVaryingArray = (
      torax_pydantic.ValidatedDefault({0: {0: 15.0, 1: 1.0}})
  )
  T_e: torax_pydantic.PositiveTimeVaryingArray = (
      torax_pydantic.ValidatedDefault({0: {0: 15.0, 1: 1.0}})
  )
  psi: torax_pydantic.TimeVaryingArray | None = None
  psidot: torax_pydantic.TimeVaryingArray | None = None
  toroidal_angular_velocity: torax_pydantic.TimeVaryingArray | None = None
  toroidal_angular_velocity_right_bc: (
      torax_pydantic.TimeVaryingScalar | None
  ) = None
  n_e: torax_pydantic.PositiveTimeVaryingArray = (
      torax_pydantic.ValidatedDefault({0: {0: 1.2e20, 1: 0.8e20}})
  )
  normalize_n_e: Annotated[bool, torax_pydantic.JAX_STATIC] = False
  n_e_bar: torax_pydantic.TimeVaryingScalar = torax_pydantic.ValidatedDefault(
      0.85e20
  )
  n_e_bar_is_f_GW: bool = False
  n_e_right_bc: torax_pydantic.TimeVaryingScalar | None = None
  n_e_right_bc_is_f_GW: bool = False
  # TODO(b/495851657): V2 API: move boundary condition attributes to a
  # dedicated nested object, and merge with attributes currently in edge model,
  # e.g. update_temperatures.
  n_e_right_bc_mode: Annotated[
      runtime_params_lib.NeBoundaryConditionMode, torax_pydantic.JAX_STATIC
  ] = runtime_params_lib.NeBoundaryConditionMode.PRESCRIBED
  n_e_right_bc_reference_rho: torax_pydantic.TimeVaryingScalar | None = None
  n_e_right_bc_multiplier: torax_pydantic.TimeVaryingScalar | None = None
  internal_boundary_conditions: ibc_config.InternalBoundaryConditionsConfig = (
      torax_pydantic.ValidatedDefault(ibc_config.NoIBCConfig())
  )
  # TODO(b/379839070): V3 API: change current_profile_nu formula to
  # j_0 * (1 - (r/a)^nu) to match RAPTOR.
  current_profile_nu: float = 1.0
  initial_j_is_total_current: Annotated[bool, torax_pydantic.JAX_STATIC] = False
  # TODO(b/581363815): Support updating psi from j for t > t_initial when
  # numerics.evolve_current is False (or disallow this combination).
  psi_source: Annotated[
      runtime_params_lib.PsiSource, torax_pydantic.JAX_STATIC
  ]
  fast_ions: list[PrescribedFastIon] | None = None

  @pydantic.model_validator(mode='after')
  def after_validator(self) -> Self:
    error_messages = []

    def _sanity_check_profile_boundary_conditions(
        values,
        value_name,
        errors_list,
    ):
      """Check that the profile is defined at rho=1.0 for various cases."""
      if not values.right_boundary_conditions_defined:
        error_message = (
            f'As no right boundary condition was set for {value_name}, the'
            f' profile for {value_name} must include a rho=1.0 boundary'
            ' condition.'
        )
        errors_list.append(error_message)

    if self.T_i_right_bc is None:
      _sanity_check_profile_boundary_conditions(self.T_i, 'T_i', error_messages)
    if self.T_e_right_bc is None:
      _sanity_check_profile_boundary_conditions(self.T_e, 'T_e', error_messages)
    if (
        self.n_e_right_bc is None
        and self.n_e_right_bc_mode
        == runtime_params_lib.NeBoundaryConditionMode.PRESCRIBED
    ):
      _sanity_check_profile_boundary_conditions(self.n_e, 'n_e', error_messages)

    # Validate density_fraction mode attributes.
    if (
        self.n_e_right_bc_mode
        == runtime_params_lib.NeBoundaryConditionMode.DENSITY_FRACTION
    ):
      if self.n_e_right_bc_reference_rho is None:
        error_messages.append(
            'n_e_right_bc_reference_rho must be set when'
            ' n_e_right_bc_mode is "density_fraction".'
        )
      if self.n_e_right_bc_multiplier is None:
        error_messages.append(
            'n_e_right_bc_multiplier must be set when'
            ' n_e_right_bc_mode is "density_fraction".'
        )
      if self.n_e_right_bc_is_f_GW:
        error_messages.append(
            'n_e_right_bc_is_f_GW must be False when n_e_right_bc_mode is'
            ' "density_fraction". The density_fraction mode computes an'
            ' absolute boundary condition in SI units (m^-3).'
        )
      if self.n_e_right_bc is not None:
        logging.warning(
            'n_e_right_bc is set but will be ignored because'
            ' n_e_right_bc_mode is "density_fraction".'
        )
    elif (
        self.n_e_right_bc_mode
        == runtime_params_lib.NeBoundaryConditionMode.PRESCRIBED
    ):
      if self.n_e_right_bc_reference_rho is not None:
        logging.warning(
            'n_e_right_bc_reference_rho is set but will be ignored because'
            ' n_e_right_bc_mode is "prescribed".'
        )
      if self.n_e_right_bc_multiplier is not None:
        logging.warning(
            'n_e_right_bc_multiplier is set but will be ignored because'
            ' n_e_right_bc_mode is "prescribed".'
        )

    if (
        self.I_p_source == runtime_params_lib.IpSource.PROFILE_CONDITIONS
        and self.I_p is None
    ):
      error_messages.append(
          "I_p must be provided when I_p_source is 'profile_conditions'."
      )

    # Validate psi_bc_source attributes.
    if (
        self.psi_bc_source
        == runtime_params_lib.PsiBoundaryConditionSource.V_LOOP
    ):
      if self.v_loop_lcfs is None:
        error_messages.append(
            'v_loop_lcfs must be set when psi_bc_source is "v_loop".'
        )
    elif (
        self.psi_bc_source == runtime_params_lib.PsiBoundaryConditionSource.I_P
    ):
      if self.v_loop_lcfs is not None:
        logging.warning(
            'v_loop_lcfs is set but will be ignored because psi_bc_source is'
            ' "I_p".'
        )

    # Validate plasma current input order of magnitude.
    if self.I_p is not None and np.any(self.I_p.value < _MIN_I_P_AMPS):
      failed_val, time_at_fail = _get_first_failing_value_and_time_or_rho(
          self.I_p.value, self.I_p.time, lambda x: x < _MIN_I_P_AMPS
      )
      error_messages.append(
          f'Plasma current I_p at time {time_at_fail}s is {failed_val:.2e} A,'
          f' which is below the minimum threshold of {_MIN_I_P_AMPS:.0e} A.'
          ' Possible cause: erroneous input I_p in MA instead of A.'
      )

    # Validate plasma density inputs order of magnitude.
    if not self.n_e_bar_is_f_GW and self.normalize_n_e:
      if np.any(self.n_e_bar.value < _MIN_DENSITY_M3):
        failed_val, time_at_fail = _get_first_failing_value_and_time_or_rho(
            self.n_e_bar.value,
            self.n_e_bar.time,
            lambda x: x < _MIN_DENSITY_M3,
        )
        error_messages.append(
            'Density inputs set in m^-3 units. Line-averaged density n_e_bar'
            f' at time {time_at_fail}s is {failed_val:.2e} m^-3  which is below'
            f' the minimum threshold of {_MIN_DENSITY_M3:.0e} m^-3. Possible'
            ' cause: erroneous input n_e_bar in normalized units instead of'
            ' m^-3.'
        )

    if self.n_e_bar_is_f_GW and self.normalize_n_e:
      if np.any(self.n_e_bar.value > _MAX_DENSITY_GW):
        failed_val, time_at_fail = _get_first_failing_value_and_time_or_rho(
            self.n_e_bar.value,
            self.n_e_bar.time,
            lambda x: x > _MAX_DENSITY_GW,
        )
        error_messages.append(
            'Density inputs set in Greenwald fraction. Line-averaged density'
            f' n_e_bar time {time_at_fail}s is {failed_val:.2e} f_GW which is'
            f' above the maximum threshold of {_MAX_DENSITY_GW:.0e} f_GW.'
            ' Possible cause: erroneous input n_e_bar in m^-3 instead of f_GW.'
        )

    if not self.n_e_bar_is_f_GW and not self.normalize_n_e:
      for n_e_time, n_e_value in self.n_e.value.items():
        if np.any(n_e_value[1] < _MIN_DENSITY_M3):
          failed_val, rho_norm_at_fail = (
              _get_first_failing_value_and_time_or_rho(
                  n_e_value[1], n_e_value[0], lambda x: x < _MIN_DENSITY_M3
              )
          )
          error_messages.append(
              f'Density inputs set in m^-3 units. n_e at time {n_e_time}s and'
              f' rho_norm {rho_norm_at_fail} is {failed_val:.2e} m^-3  which is'
              f' below the minimum threshold of {_MIN_DENSITY_M3:.0e} m^-3.'
              ' Possible cause: erroneous input n_e in normalized units instead'
              ' of m^-3.'
          )
        break

    if self.n_e_bar_is_f_GW and not self.normalize_n_e:
      for n_e_time, n_e_value in self.n_e.value.items():
        if np.any(n_e_value[1] > _MAX_DENSITY_GW):
          (
              failed_val,
              rho_norm_at_fail,
          ) = _get_first_failing_value_and_time_or_rho(
              n_e_value[1], n_e_value[0], lambda x: x > _MAX_DENSITY_GW
          )
          error_messages.append(
              'Density inputs set in Greenwald fraction. n_e at time'
              f' {n_e_time}s and rho_norm {rho_norm_at_fail} is'
              f' {failed_val:.2e} m^-3  which is above the maximum threshold of'
              f' {_MAX_DENSITY_GW:.0e} f_GW. Possible cause: erroneous input'
              ' n_e in m^-3 instead of f_GW.'
          )
          break

    if self.n_e_right_bc is not None:
      if not self.n_e_right_bc_is_f_GW:
        if np.any(self.n_e_right_bc.value < _MIN_DENSITY_M3):
          failed_val, time_at_fail = _get_first_failing_value_and_time_or_rho(
              self.n_e_right_bc.value,
              self.n_e_right_bc.time,
              lambda x: x < _MIN_DENSITY_M3,
          )
          error_messages.append(
              'Density boundary condition inputs set in m^-3 units,'
              f' n_e_right_bc at time {time_at_fail}s is {failed_val:.2e} m^-3'
              f' which is below the minimum threshold of {_MIN_DENSITY_M3:.0e}'
              ' m^-3. Possible cause: erroneous input n_e_right_bc in'
              ' normalized units instead of m^-3.'
          )
      else:
        if np.any(self.n_e_right_bc.value > _MAX_DENSITY_GW):
          failed_val, time_at_fail = _get_first_failing_value_and_time_or_rho(
              self.n_e_right_bc.value,
              self.n_e_right_bc.time,
              lambda x: x > _MAX_DENSITY_GW,
          )
          error_messages.append(
              'Density boundary condition inputs set in Greenwald fraction,'
              f' n_e_right_bc at time {time_at_fail}s is {failed_val:.2e} f_GW'
              f' which is above the maximum threshold of {_MAX_DENSITY_GW:.0e}'
              ' f_GW. Possible cause: erroneous input n_e_right_bc in m^-3'
              ' instead of f_GW.'
          )

    # Validate temperature inputs order of magnitude.
    for T_e_time, T_e_value in self.T_e.value.items():
      if np.any(T_e_value[1] > _MAX_TEMPERATURE_KEV):
        (
            failed_val,
            rho_norm_at_fail,
        ) = _get_first_failing_value_and_time_or_rho(
            T_e_value[1], T_e_value[0], lambda x: x > _MAX_TEMPERATURE_KEV
        )
        error_messages.append(
            f'T_e at time {T_e_time}s and rho_norm {rho_norm_at_fail} is'
            f' {failed_val:.2e} which is above the maximum threshold of'
            f' {_MAX_TEMPERATURE_KEV:.0e} keV. Possible cause: erroneous'
            ' input T_e in eV instead of keV.'
        )
        break

    for T_i_time, T_i_value in self.T_i.value.items():
      if np.any(T_i_value[1] > _MAX_TEMPERATURE_KEV):
        (
            failed_val,
            rho_norm_at_fail,
        ) = _get_first_failing_value_and_time_or_rho(
            T_i_value[1], T_i_value[0], lambda x: x > _MAX_TEMPERATURE_KEV
        )
        error_messages.append(
            f'T_i at time {T_i_time}s and rho_norm {rho_norm_at_fail} is'
            f' {failed_val:.2e} which is above the maximum threshold of'
            f' {_MAX_TEMPERATURE_KEV:.0e} keV. Possible cause: erroneous'
            ' input T_i in eV instead of keV.'
        )
        break

    if self.T_e_right_bc is not None:
      if np.any(self.T_e_right_bc.value > _MAX_TEMPERATURE_BC_KEV):
        failed_val, time_at_fail = _get_first_failing_value_and_time_or_rho(
            self.T_e_right_bc.value,
            self.T_e_right_bc.time,
            lambda x: x > _MAX_TEMPERATURE_BC_KEV,
        )
        error_messages.append(
            f'T_e_right_bc at time {time_at_fail}s is {failed_val:.2e} keV'
            ' which is above the maximum threshold of'
            f' {_MAX_TEMPERATURE_BC_KEV:.0e} keV. Possible cause: erroneous'
            ' input T_e_right_bc in eV instead of keV.'
        )

    if self.T_i_right_bc is not None:
      if np.any(self.T_i_right_bc.value > _MAX_TEMPERATURE_BC_KEV):
        failed_val, time_at_fail = _get_first_failing_value_and_time_or_rho(
            self.T_i_right_bc.value,
            self.T_i_right_bc.time,
            lambda x: x > _MAX_TEMPERATURE_BC_KEV,
        )
        error_messages.append(
            f'T_i_right_bc at time {time_at_fail}s is {failed_val:.2e} keV'
            ' which is above the maximum threshold of'
            f' {_MAX_TEMPERATURE_BC_KEV:.0e} keV. Possible cause: erroneous'
            ' input T_i_right_bc in eV instead of keV.'
        )

    if error_messages:
      error_message_preamble = (
          f'{len(error_messages)} errors were found in profile conditions'
          ' config:\n\n'
      )
      final_error_message = '\n\n'.join(error_messages)
      raise ValueError(error_message_preamble + final_error_message)

    return self

  def build_runtime_params(
      self, t: chex.Numeric
  ) -> runtime_params_lib.RuntimeParams:
    """Builds a RuntimeParams object for time t."""

    runtime_params = {
        x.name: getattr(self, x.name)
        for x in dataclasses.fields(runtime_params_lib.RuntimeParams)
        if x.name not in (
            'n_e_right_bc_is_absolute',
            'prescribed_fast_ions',
            'internal_boundary_conditions',
        )
    }

    if self.I_p is None:
      # When I_p is None (only valid when I_p_source is GEOMETRY), the actual
      # I_p value is populated from geometry later in make_I_p_consistent.
      # Set a placeholder here so RuntimeParams.I_p is always a FloatScalar.
      runtime_params['I_p'] = 0.0

    if self.v_loop_lcfs is None:
      runtime_params['v_loop_lcfs'] = 0.0

    if self.T_e_right_bc is None:
      runtime_params['T_e_right_bc'] = self.T_e.get_value(
          t, grid_type='face_right'
      )

    if self.T_i_right_bc is None:
      runtime_params['T_i_right_bc'] = self.T_i.get_value(
          t, grid_type='face_right'
      )

    if self.toroidal_angular_velocity_right_bc is None:
      if self.toroidal_angular_velocity is None:
        runtime_params['toroidal_angular_velocity_right_bc'] = 0.0
      else:
        runtime_params['toroidal_angular_velocity_right_bc'] = (
            self.toroidal_angular_velocity.get_value(t, grid_type='face_right')
        )

    if (
        self.n_e_right_bc_mode
        == runtime_params_lib.NeBoundaryConditionMode.DENSITY_FRACTION
    ):
      # In density_fraction mode, the actual n_e_right_bc value is computed
      # later in build_runtime_params.py. Set a placeholder here and mark
      # it as absolute (SI units, not Greenwald fraction).
      runtime_params['n_e_right_bc'] = 1e19
      runtime_params['n_e_right_bc_is_absolute'] = True
    elif self.n_e_right_bc is None:
      runtime_params['n_e_right_bc'] = self.n_e.get_value(
          t, grid_type='face_right'
      )
      runtime_params['n_e_right_bc_is_f_GW'] = self.n_e_bar_is_f_GW
      runtime_params['n_e_right_bc_is_absolute'] = False
    else:
      runtime_params['n_e_right_bc_is_absolute'] = True

    # Evaluate prescribed fast ions at time t.
    prescribed_fast_ions = _build_prescribed_fast_ions(self.fast_ions, t)
    runtime_params['prescribed_fast_ions'] = prescribed_fast_ions

    # Evaluate internal boundary conditions at time t. Required as IBCs are a
    # nested class within the config.
    runtime_params['internal_boundary_conditions'] = (
        self.internal_boundary_conditions.build_runtime_params(t)
    )

    def _get_value(x):
      if isinstance(
          x,
          (
              torax_pydantic.TimeVaryingScalar,
              torax_pydantic.TimeVaryingArray,
          ),
      ):
        return x.get_value(t)
      else:
        return x

    runtime_params = {k: _get_value(v) for k, v in runtime_params.items()}
    return runtime_params_lib.RuntimeParams(**runtime_params)


def _build_prescribed_fast_ions(
    fast_ions: list[PrescribedFastIon] | None,
    t: chex.Numeric,
) -> tuple[runtime_params_lib.PrescribedFastIonData, ...]:
  """Evaluates prescribed fast ion configs at time t.

  Args:
    fast_ions: List of prescribed fast ion configs.
    t: Time at which to evaluate the time-varying fields.

  Returns:
    Tuple of PrescribedFastIonData evaluated at time t.
  """
  if fast_ions is None:
    return ()
  return tuple(
      runtime_params_lib.PrescribedFastIonData(
          source=pfi.source,
          species=pfi.species,
          n=pfi.n.get_value(t),
          n_right_bc=pfi.n_right_bc.get_value(t),
          T=pfi.T.get_value(t),
          T_right_bc=pfi.T_right_bc.get_value(t),
      )
      for pfi in fast_ions
  )


def _prescribed_to_fast_ion(
    p: runtime_params_lib.PrescribedFastIonData,
    face_centers: array_typing.FloatVectorFace,
) -> fast_ion_lib.FastIon:
  """Constructs a FastIon from PrescribedFastIonData and face_centers."""
  return fast_ion_lib.FastIon(
      species=p.species,
      source=p.source,
      n=cell_variable.CellVariable(
          value=p.n,
          face_centers=face_centers,
          right_face_grad_constraint=None,
          right_face_constraint=p.n_right_bc,
      ),
      T=cell_variable.CellVariable(
          value=p.T,
          face_centers=face_centers,
          right_face_grad_constraint=None,
          right_face_constraint=p.T_right_bc,
      ),
  )


def apply_prescribed_fast_ions(
    fast_ions: Sequence[fast_ion_lib.FastIon],
    prescribed: tuple[runtime_params_lib.PrescribedFastIonData, ...],
    face_centers: array_typing.FloatVectorFace,
    enable_fast_ions: bool,
) -> tuple[fast_ion_lib.FastIon, ...]:
  """Overrides matching fast ions with prescribed data and appends unmatched.

  If `enable_fast_ions` is False, returns `()` immediately.

  For each prescribed fast ion, if a matching (source, species) pair exists in
  `fast_ions`, it is replaced in-place with the prescribed values; otherwise
  it is appended.

  Args:
    fast_ions: Existing fast ion objects (e.g. from sources).
    prescribed: Prescribed fast ion data from profile_conditions.
    face_centers: Face-grid coordinates for building CellVariables.
    enable_fast_ions: Whether fast ions are enabled.

  Returns:
    Updated tuple of FastIon objects with prescribed fast ions applied.
  """
  if not enable_fast_ions:
    return ()
  if not prescribed:
    return tuple(fast_ions)
  by_key = {(fi.source, fi.species): fi for fi in fast_ions}
  for p in prescribed:
    by_key[(p.source, p.species)] = _prescribed_to_fast_ion(p, face_centers)
  return tuple(by_key.values())


def _get_first_failing_value_and_time_or_rho(
    values: np.ndarray,
    time_or_rho: np.ndarray,
    comparator: Callable[[np.ndarray], np.ndarray],
) -> tuple[float, float]:
  """Returns the first failing value and time or rho for a given comparator.

  If values came from a TimeVaryingScalar, then time_or_rho will be the time.
  If values came from a TimeVaryingArray, then time_or_rho will be the rho.

  Args:
    values: The values to check.
    time_or_rho: The time or rho associated with the values.
    comparator: A function that takes an array of values and returns an array of
      bools indicating whether each value passes the check.

  Returns:
    A tuple of (first_failing_value, time_or_rho)
  """
  fail_indices = np.where(comparator(values))[0]
  if fail_indices.size == 0:
    raise ValueError(
        '_get_first_failing_time was called with no failing values.'
    )
  return values[fail_indices[0]], time_or_rho[fail_indices[0]]
