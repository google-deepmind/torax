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
import dataclasses

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from torax._src import constants
from torax._src import jax_utils
from torax._src import math_utils
from torax._src.fvm import cell_variable
from torax._src.geometry import circular_geometry
from torax._src.geometry import geometry
from torax._src.physics import formulas
from torax._src.physics import psi_calculations
from torax._src.test_utils import core_profile_helpers


# pylint: disable=invalid-name
class FormulasTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    jax_utils.enable_errors(True)
    self.geo = (
        circular_geometry.CircularConfig(n_rho=10, a_minor=1.0)
        .build_runtime_params(0.0)
        .geometry
    )
    self.core_profiles = core_profile_helpers.make_zero_core_profiles(self.geo)
    self.core_profiles = dataclasses.replace(
        self.core_profiles,
        kinetic=dataclasses.replace(
            self.core_profiles.kinetic,
            T_i=core_profile_helpers.make_constant_core_profile(self.geo, 1.0),
            T_e=core_profile_helpers.make_constant_core_profile(self.geo, 2.0),
            n_e=core_profile_helpers.make_constant_core_profile(
                self.geo, 3.0e20
            ),
            n_i=core_profile_helpers.make_constant_core_profile(
                self.geo, 2.5e20
            ),
            n_impurity_total=core_profile_helpers.make_constant_core_profile(
                self.geo, 0.25e20
            ),
        ),
        poloidal_flux=dataclasses.replace(
            self.core_profiles.poloidal_flux,
            I_p_profile_face=np.array([np.pi * 1e6]),
        ),
    )

  # TODO(b/377225415): generalize to arbitrary number of ions.
  @parameterized.parameters([
      dict(Z_i=1.0, Z_impurity_bundled=10.0, Z_eff=1.0, expected=1.0),
      dict(Z_i=1.0, Z_impurity_bundled=5.0, Z_eff=1.0, expected=1.0),
      dict(Z_i=2.0, Z_impurity_bundled=10.0, Z_eff=2.0, expected=0.5),
      dict(Z_i=2.0, Z_impurity_bundled=5.0, Z_eff=2.0, expected=0.5),
      dict(Z_i=1.0, Z_impurity_bundled=10.0, Z_eff=1.9, expected=0.9),
      dict(Z_i=2.0, Z_impurity_bundled=10.0, Z_eff=3.6, expected=0.4),
  ])
  def test_calculate_main_ion_dilution_factor(
      self, Z_i, Z_impurity_bundled, Z_eff, expected
  ):
    np.testing.assert_allclose(
        formulas.calculate_main_ion_dilution_factor(
            Z_i, Z_impurity_bundled, Z_eff
        ),
        expected,
    )

  def test_calculate_stored_thermal_energy(self):
    """Test that stored thermal energy is computed correctly."""
    p_el = core_profile_helpers.make_constant_core_profile(self.geo, 1.0)
    p_ion = core_profile_helpers.make_constant_core_profile(self.geo, 2.0)
    p_tot = core_profile_helpers.make_constant_core_profile(self.geo, 3.0)
    wth_el, wth_ion, wth_tot = formulas.calculate_stored_thermal_energy(
        p_el, p_ion, p_tot, self.geo
    )

    volume = math_utils.volume_integration(np.array([1.0]), self.geo)

    np.testing.assert_allclose(wth_el, 1.5 * p_el.value[0] * volume)
    np.testing.assert_allclose(wth_ion, 1.5 * p_ion.value[0] * volume)
    np.testing.assert_allclose(wth_tot, 1.5 * p_tot.value[0] * volume)

  def test_calculate_greenwald_density(self):
    n_GW = formulas.calculate_greenwald_density(self.core_profiles, self.geo)
    np.testing.assert_allclose(n_GW, 1.0e20)

  def test_calculate_greenwald_fraction(self):
    """Test that Greenwald fraction is calculated correctly."""
    n_e_avg = 1.0e20

    f_GW_n_e_volume_avg_calculated = formulas.calculate_greenwald_fraction(
        n_e_avg, self.core_profiles, self.geo
    )

    f_GW_n_e_volume_avg_expected = 1.0

    np.testing.assert_allclose(
        f_GW_n_e_volume_avg_calculated, f_GW_n_e_volume_avg_expected
    )

  def test_calculate_betas(self):
    """Test that betas are calculated correctly."""

    beta_tor, beta_pol, beta_N = formulas.calculate_betas(  # pyrefly: ignore[not-iterable]
        self.core_profiles, self.geo
    )
    beta_tor_expected = 0.012530022
    beta_pol_expected = 1.5334594
    beta_N_expected = 2.113868
    np.testing.assert_allclose(beta_tor, beta_tor_expected)
    np.testing.assert_allclose(beta_pol, beta_pol_expected)
    np.testing.assert_allclose(beta_N, beta_N_expected)

  def test_calc_dvar_dpsi_against_analytical_solution(self):
    geo = (
        circular_geometry.CircularConfig(
            n_rho=50, a_minor=1.0, R_major=10.0, B_0=2.0
        )
        .build_runtime_params(0.0)
        .geometry
    )
    psi_0 = 1.0
    Delta_psi = 2.5
    rho_norm_face = geo.rho_face / geo.rho_face[-1]
    rho_norm_cell = geo.rho / geo.rho_face[-1]

    psi_face = psi_0 + Delta_psi * (rho_norm_face**2)
    psi_cell = psi_0 + Delta_psi * (rho_norm_cell**2)
    psi_var = cell_variable.CellVariable(
        value=psi_cell,
        face_centers=geo.rho_face,
        left_face_constraint=psi_face[0],
        right_face_constraint=psi_face[-1],
        left_face_grad_constraint=None,
        right_face_grad_constraint=None,
    )

    c0, c1 = 3.0, -1.5
    psi_N_face = rho_norm_face**2
    psi_N_cell = rho_norm_cell**2
    var_face = c0 + c1 * psi_N_face
    var_cell = c0 + c1 * psi_N_cell

    var = cell_variable.CellVariable(
        value=var_cell,
        face_centers=geo.rho_face,
        left_face_constraint=var_face[0],
        right_face_constraint=var_face[-1],
        left_face_grad_constraint=None,
        right_face_grad_constraint=None,
    )

    expected_dvar_dpsi_norm = c1 * np.ones_like(rho_norm_face)
    expected_dvar_dpsi = expected_dvar_dpsi_norm / Delta_psi

    with self.subTest('unnormalized'):
      dvar_dpsi = formulas.calc_dvar_dpsi(var, psi_var, normalized=False)
      np.testing.assert_allclose(dvar_dpsi, expected_dvar_dpsi, rtol=1e-6)

    with self.subTest('normalized'):
      dvar_dpsi_norm = formulas.calc_dvar_dpsi(var, psi_var, normalized=True)
      np.testing.assert_allclose(
          dvar_dpsi_norm, expected_dvar_dpsi_norm, rtol=1e-6
      )

  @parameterized.named_parameters(
      ('uniform', np.linspace(0.0, 1.0, 17)),
      ('nonuniform_sign_reversal', np.array([
          0.0, 0.04, 0.07, 0.1061, 0.1861, 0.3061, 0.55, 0.8, 1.0
      ])),
      ('stretched', np.array([
          0.0, 0.02, 0.05, 0.09, 0.15, 0.25, 0.4, 0.65, 1.0
      ])),
  )
  def test_calc_dvar_dpsi_axis_nonuniform_grids(self, face_centers):
    """Axis derivative respects physical coordinates, including under JIT/AD."""
    faces = jnp.asarray(face_centers)
    centers = (faces[:-1] + faces[1:]) / 2.0

    def cell_var(profile):
      return cell_variable.CellVariable(
          value=profile(centers),
          face_centers=faces,
          left_face_constraint=None,
          left_face_grad_constraint=jnp.array(0.0),
          right_face_constraint=profile(faces[-1]),
          right_face_grad_constraint=None,
      )

    psi = cell_var(lambda rho: rho**2)

    def axis(slope):
      pressure = cell_var(
          lambda rho: 3.0 + slope * rho**2 - 0.5 * rho**4
      )
      return formulas.calc_dvar_dpsi(pressure, psi)[0]

    # dP/dpsi at rho=0 is exactly -2 for the chosen analytic profiles.
    actual = axis(-2.0)
    np.testing.assert_allclose(actual, -2.0, rtol=0, atol=0.05)
    np.testing.assert_allclose(jax.jit(axis)(-2.0), actual, rtol=1e-6)
    np.testing.assert_allclose(jax.grad(axis)(-2.0), 1.0, rtol=0, atol=0.03)

  def test_calculate_beta_pol_profile_and_derivative_analytical_circular(self):
    geo = (
        circular_geometry.CircularConfig(
            n_rho=50, a_minor=1.0, R_major=10.0, B_0=2.0
        )
        .build_runtime_params(0.0)
        .geometry
    )
    I_p = 1e6
    mu0 = constants.CONSTANTS.mu_0
    R0 = geo.R_major

    psi_face = 0.5 * mu0 * I_p * R0 * (geo.rho_face / geo.rho_face[-1]) ** 2
    psi_cell = 0.5 * mu0 * I_p * R0 * (geo.rho / geo.rho_face[-1]) ** 2
    psi_var = cell_variable.CellVariable(
        value=psi_cell,
        face_centers=geo.rho_face,
        left_face_constraint=psi_face[0],
        right_face_constraint=psi_face[-1],
        left_face_grad_constraint=None,
        right_face_grad_constraint=None,
    )

    # Compute magnetic pressure denominator: <Bp^2> / (2 * mu0)
    bpol2_face = psi_calculations.calc_bpol_squared(geo, psi_var)
    bpol2_cell = geometry.face_to_cell(bpol2_face)
    denom_cell = bpol2_cell / (2.0 * mu0)
    denom_right = bpol2_face[-1] / (2.0 * mu0)

    # Define a linear profile in normalized psi space:
    # beta_pol_target = beta_0 + beta_prime * (1 - psi_N)
    # Then d(beta_pol) / d(psi_N) = -beta_prime everywhere.
    psi_range = psi_var.right_face_value - psi_var.left_face_value
    psi_N_cell = (psi_var.value - psi_var.left_face_value) / psi_range
    beta_0 = 0.5
    beta_prime = 1.2
    target_beta_pol_cell = beta_0 + beta_prime * (1.0 - psi_N_cell)

    P_tot_cell = target_beta_pol_cell * denom_cell
    P_tot_right = beta_0 * denom_right

    # Construct T_e and n_e so that pressure_total equals P_tot:
    # With n_i = 0, n_impurity = 0, fast_ions = ():
    # P_tot = P_el = n_e * T_e * keV_to_J.
    # Set n_e = 1.0 / keV_to_J, and T_e = P_tot.
    n_e_val = cell_variable.CellVariable(
        value=np.ones_like(geo.rho) / constants.CONSTANTS.keV_to_J,
        face_centers=geo.rho_face,
        right_face_constraint=1.0 / constants.CONSTANTS.keV_to_J,
        right_face_grad_constraint=None,
    )
    T_e_val = cell_variable.CellVariable(
        value=P_tot_cell,
        face_centers=geo.rho_face,
        left_face_constraint=None,
        left_face_grad_constraint=0.0,
        right_face_constraint=P_tot_right,
        right_face_grad_constraint=None,
    )

    core_profiles = core_profile_helpers.make_zero_core_profiles(geo)
    core_profiles = dataclasses.replace(
        core_profiles,
        poloidal_flux=dataclasses.replace(
            core_profiles.poloidal_flux, psi=psi_var
        ),
        kinetic=dataclasses.replace(
            core_profiles.kinetic, n_e=n_e_val, T_e=T_e_val
        ),
    )

    with self.subTest('beta_pol_profile'):
      beta_pol_prof = formulas.calculate_beta_pol_profile(core_profiles, geo)
      np.testing.assert_allclose(
          beta_pol_prof.value, target_beta_pol_cell, rtol=1e-6
      )
      self.assertIsNotNone(beta_pol_prof.right_face_constraint)
      np.testing.assert_allclose(
          beta_pol_prof.right_face_constraint, beta_0, rtol=1e-6
      )

    with self.subTest('beta_pol_prime'):
      beta_pol_prime = formulas.calculate_beta_pol_prime(core_profiles, geo)
      # Check inner faces (faces 1 through N-1) and right face
      np.testing.assert_allclose(beta_pol_prime[1:], beta_prime, rtol=1e-4)

  def test_calculate_alpha_mhd_analytical_circular(self):
    geo = (
        circular_geometry.CircularConfig(
            n_rho=50, a_minor=1.0, R_major=10.0, B_0=2.0
        )
        .build_runtime_params(0.0)
        .geometry
    )
    mu0 = constants.CONSTANTS.mu_0
    p_0 = 1.0e5
    # Quadratic pressure profile p(r_mid) = p_0 * (1 - (r_mid / a_minor)^2),
    # which has zero gradient on axis and dp/dr_mid = -2 * p_0 * r_mid / a^2.
    p_tot_cell = p_0 * (1.0 - (geo.r_mid / geo.a_minor) ** 2)
    p_tot_right = 0.0

    n_e_val = cell_variable.CellVariable(
        value=np.ones_like(geo.rho) / constants.CONSTANTS.keV_to_J,
        face_centers=geo.rho_face,
        right_face_constraint=1.0 / constants.CONSTANTS.keV_to_J,
        right_face_grad_constraint=None,
    )
    T_e_val = cell_variable.CellVariable(
        value=p_tot_cell,
        face_centers=geo.rho_face,
        left_face_constraint=None,
        left_face_grad_constraint=0.0,
        right_face_constraint=p_tot_right,
        right_face_grad_constraint=None,
    )
    q_face = 1.0 + 2.0 * (geo.r_mid_face / geo.a_minor) ** 2

    core_profiles = core_profile_helpers.make_zero_core_profiles(geo)
    core_profiles = dataclasses.replace(
        core_profiles,
        kinetic=dataclasses.replace(
            core_profiles.kinetic, n_e=n_e_val, T_e=T_e_val
        ),
        poloidal_flux=dataclasses.replace(
            core_profiles.poloidal_flux, q_face=q_face
        ),
    )

    alpha_mhd = formulas.calculate_alpha_mhd(core_profiles, geo)
    expected_dp_dr = -2.0 * p_0 * geo.r_mid_face / geo.a_minor**2
    expected_alpha_mhd = (
        -2.0 * mu0 * geo.R_major * q_face**2 / geo.B_0**2 * expected_dp_dr
    )
    # 3-point stencil is exact for quadratic profiles on axis and inner faces.
    np.testing.assert_allclose(
        alpha_mhd[:-1], expected_alpha_mhd[:-1], rtol=1e-6, atol=1e-12
    )

  def test_calculate_alpha_mhd_miller(self):
    # In unelongated circular geometry (elongation_LCFS=1.0), Miller alpha_mhd
    # reduces identically to the circular s-alpha definition when q = dPhi/dpsi.
    geo = (
        circular_geometry.CircularConfig(
            n_rho=50,
            a_minor=1.0,
            R_major=10.0,
            B_0=2.0,
            elongation_LCFS=1.0,
        )
        .build_runtime_params(0.0)
        .geometry
    )
    p_0 = 1.0e5
    # Quadratic pressure profile p(rho_norm) = p_0 * (1 - rho_norm^2).
    p_tot_cell = p_0 * (1.0 - geo.rho_norm**2)
    p_tot_right = 0.0

    # Quadratic poloidal flux psi(rho_norm) = psi_edge * rho_norm^2, which gives
    # constant safety factor q_true = Phi_b / psi_edge.
    q_true = 2.0
    psi_edge = float(geo.Phi_b / q_true)
    psi_var = cell_variable.CellVariable(
        value=psi_edge * geo.rho_norm**2,
        face_centers=geo.rho_face_norm,
        left_face_constraint=None,
        left_face_grad_constraint=0.0,
        right_face_constraint=psi_edge,
        right_face_grad_constraint=None,
    )

    n_e_val = cell_variable.CellVariable(
        value=np.ones_like(geo.rho) / constants.CONSTANTS.keV_to_J,
        face_centers=geo.rho_face_norm,
        right_face_constraint=1.0 / constants.CONSTANTS.keV_to_J,
        right_face_grad_constraint=None,
    )
    T_e_val = cell_variable.CellVariable(
        value=p_tot_cell,
        face_centers=geo.rho_face_norm,
        left_face_constraint=None,
        left_face_grad_constraint=0.0,
        right_face_constraint=p_tot_right,
        right_face_grad_constraint=None,
    )
    q_face = np.full_like(geo.rho_face_norm, q_true)

    core_profiles = core_profile_helpers.make_zero_core_profiles(geo)
    core_profiles = dataclasses.replace(
        core_profiles,
        poloidal_flux=dataclasses.replace(
            core_profiles.poloidal_flux, psi=psi_var, q_face=q_face
        ),
        kinetic=dataclasses.replace(
            core_profiles.kinetic, n_e=n_e_val, T_e=T_e_val
        ),
    )

    alpha_mhd_miller = formulas.calculate_alpha_mhd_miller(core_profiles, geo)
    alpha_mhd = formulas.calculate_alpha_mhd(core_profiles, geo)
    np.testing.assert_allclose(alpha_mhd_miller[0], 0.0, atol=1e-12)
    np.testing.assert_allclose(
        alpha_mhd_miller[:-1], alpha_mhd[:-1], rtol=1e-6, atol=1e-12
    )

  def test_calculate_time_derivative_with_exponential_smoothing_positive_dt(
      self,
  ):
    current_value = 12.0
    previous_value = 10.0
    previous_smoothed = 2.0
    dt = 0.5
    tau = 1.0
    raw, smoothed = (
        formulas.calculate_time_derivative_with_exponential_smoothing(
            current_value=current_value,
            previous_value=previous_value,
            previous_smoothed_derivative=previous_smoothed,
            dt=dt,
            smoothing_time_scale=tau,
        )
    )
    expected_raw = (current_value - previous_value) / dt
    alpha = 1.0 - np.exp(-dt / tau)
    expected_smoothed = (1.0 - alpha) * previous_smoothed + alpha * expected_raw
    np.testing.assert_allclose(raw, expected_raw)
    np.testing.assert_allclose(smoothed, expected_smoothed)

  def test_calculate_time_derivative_with_exponential_smoothing_zero_time_scale(
      self,
  ):
    raw, smoothed = (
        formulas.calculate_time_derivative_with_exponential_smoothing(
            current_value=15.0,
            previous_value=5.0,
            previous_smoothed_derivative=1.0,
            dt=2.0,
            smoothing_time_scale=0.0,
        )
    )
    expected_raw = (15.0 - 5.0) / 2.0
    np.testing.assert_allclose(raw, expected_raw)
    np.testing.assert_allclose(smoothed, expected_raw)


if __name__ == '__main__':
  absltest.main()
