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
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax.numpy as jnp
import numpy as np
from torax._src import jax_utils
from torax._src.core_profiles import initialization
from torax._src.geometry import circular_geometry
from torax._src.physics import psi_calculations
from torax._src.sources import ohmic_heat_source
from torax._src.sources import source_state as source_state_lib
from torax._src.sources.tests import test_lib


class OhmicHeatSourceTest(test_lib.SingleProfileSourceTestCase):
  """Tests for OhmicHeatSource."""

  source_config_class = ohmic_heat_source.OhmicHeatSourceConfig
  source_name = ohmic_heat_source.OhmicHeatSource.SOURCE_ID
  needs_source_models = True
  can_be_explicit = False

  @parameterized.parameters(-2.0, 2.0)
  def test_ohmic_power_with_psidot(self, psidot_val):
    n_rho = 10
    psidot = jnp.full((n_rho,), psidot_val)

    geo = mock.Mock()
    geo.rho_norm = jnp.linspace(0.05, 0.95, n_rho)
    geo.Phi_b = jnp.asarray(4.0)
    geo.F = jnp.full((n_rho,), 15.0)
    geo.g3 = jnp.full((n_rho,), 0.04)
    geo.gm5 = jnp.full((n_rho,), 9.0)

    core_profiles = mock.Mock()
    core_profiles.poloidal_flux.psi.grad.return_value = jnp.ones(n_rho)
    core_profiles.psidot = mock.Mock(value=psidot)
    core_profiles.psidot_collisional = None
    core_profiles.j_parallel_non_inductive = None
    conductivity = mock.Mock()
    conductivity.sigma = jnp.full((n_rho,), 1e6)
    core_profiles.conductivity = conductivity

    output, _ = ohmic_heat_source.OhmicHeatSource()._get_model_value(
        runtime_params=mock.ANY,
        geo=geo,
        core_profiles=core_profiles,
        source_state=source_state_lib.SourceState(),
        phi_b_dot=jnp.asarray(0.0),
    )
    assert output.power_density_e is not None

    expected_e_dot_b = geo.F * geo.g3 / (2.0 * jnp.pi) * psidot
    expected_pohm = conductivity.sigma * expected_e_dot_b**2 / geo.gm5
    np.testing.assert_allclose(
        np.asarray(output.power_density_e), expected_pohm
    )

  def test_ohmic_power_subtracts_phi_b_dot_grid_motion(self):
    n_rho = 4
    rho_norm = jnp.linspace(0.1, 0.9, n_rho)
    phi_b = jnp.asarray(5.0)
    phi_b_dot = jnp.asarray(2.0)
    psi_grad = jnp.full((n_rho,), 3.0)
    # Set psidot equal to the pure grid-motion term so (dpsi/dt)|_Phi == 0.
    psidot = rho_norm * phi_b_dot / (2.0 * phi_b) * psi_grad

    geo = mock.Mock()
    geo.rho_norm = rho_norm
    geo.Phi_b = phi_b
    geo.F = jnp.full((n_rho,), 10.0)
    geo.g3 = jnp.full((n_rho,), 0.05)
    geo.gm5 = jnp.full((n_rho,), 4.0)

    core_profiles = mock.Mock()
    core_profiles.poloidal_flux.psi.grad.return_value = psi_grad
    core_profiles.psidot = mock.Mock(value=psidot)
    core_profiles.psidot_collisional = None
    core_profiles.j_parallel_non_inductive = None
    conductivity = mock.Mock()
    conductivity.sigma = jnp.full((n_rho,), 1e6)
    core_profiles.conductivity = conductivity

    output, _ = ohmic_heat_source.OhmicHeatSource()._get_model_value(
        runtime_params=mock.ANY,
        geo=geo,
        core_profiles=core_profiles,
        source_state=source_state_lib.SourceState(),
        phi_b_dot=phi_b_dot,
    )
    assert output.power_density_e is not None

    np.testing.assert_allclose(
        np.asarray(output.power_density_e), 0.0, atol=1e-12
    )

  def test_ohmic_power_agrees_with_large_aspect_ratio_formula_for_pure_ohmic_current(
      self,
  ):
    geo = (
        circular_geometry.CircularConfig(
            n_rho=25,
            elongation_LCFS=1.0,
            R_major=100.0,
            a_minor=1.0,
            B_0=5.0,
        )
        .build_runtime_params(0.0)
        .geometry
    )
    ip_tot = 1e6
    j_toroidal_total_hires_shape = (1.0 - geo.rho_hires_norm**2) ** 2
    j_toroidal_total_hires = jnp.asarray(
        j_toroidal_total_hires_shape
        * (
            ip_tot
            / jnp.trapezoid(
                j_toroidal_total_hires_shape * geo.spr_hires, geo.rho_hires_norm
            )
        )
    )
    psi = initialization.update_psi_from_j(ip_tot, geo, j_toroidal_total_hires)
    j_toroidal_total, _, _ = psi_calculations.calc_j_toroidal_total(
        geo, psi, min_rho_norm=0.01
    )

    sigma = jnp.full_like(geo.rho_norm, 1e6)
    zero_psi_sources = jnp.zeros_like(geo.rho_norm)
    psidot = psi_calculations.calculate_psidot(
        psi=psi,
        sigma=sigma,
        psi_sources=zero_psi_sources,
        geo=geo,
        evolve_current=True,
        right_face_grad_constraint=jnp.zeros((), dtype=jax_utils.get_dtype()),
        phi_b_dot=jnp.zeros((), dtype=jax_utils.get_dtype()),
    )

    core_profiles = mock.Mock()
    core_profiles.poloidal_flux.psi = psi
    core_profiles.psidot = psidot
    core_profiles.psidot_collisional = None
    core_profiles.j_parallel_non_inductive = None
    conductivity = mock.Mock()
    conductivity.sigma = sigma
    core_profiles.conductivity = conductivity

    output, _ = ohmic_heat_source.OhmicHeatSource()._get_model_value(
        runtime_params=mock.ANY,
        geo=geo,
        core_profiles=core_profiles,
        source_state=source_state_lib.SourceState(),
        phi_b_dot=jnp.zeros((), dtype=jax_utils.get_dtype()),
    )
    assert output.power_density_e is not None
    large_aspect_ratio_pohm = (
        j_toroidal_total * psidot.value / (2.0 * jnp.pi * geo.R_major_profile)
    )
    np.testing.assert_allclose(
        np.asarray(output.power_density_e), large_aspect_ratio_pohm, rtol=3e-4
    )

  def _make_mock_geo_and_cp(
      self,
      *,
      psidot_val: float,
      j_ni_val: float,
      psidot_coll_val: float | None = None,
      ip_sign: float = 1.0,
      b0_sign: float = 1.0,
      n_rho: int = 6,
  ):
    rho_norm = jnp.linspace(0.1, 0.9, n_rho)
    geo = mock.Mock(
        rho_norm=rho_norm,
        Phi_b=jnp.asarray(4.0 * b0_sign),
        F=jnp.full((n_rho,), 15.0 * b0_sign),
        g3=jnp.full((n_rho,), 0.04),
        gm5=jnp.full((n_rho,), 9.0),
        vpr=jnp.full((n_rho,), 12.0),
        B_0=jnp.asarray(3.0 * b0_sign),
    )
    core_profiles = mock.Mock()
    core_profiles.poloidal_flux.psi.grad.return_value = jnp.full(
        (n_rho,), 2.0 * ip_sign
    )
    core_profiles.psidot = mock.Mock(
        value=jnp.full((n_rho,), psidot_val * ip_sign)
    )
    core_profiles.psidot_collisional = (
        None
        if psidot_coll_val is None
        else mock.Mock(value=jnp.full((n_rho,), psidot_coll_val * ip_sign))
    )
    core_profiles.j_parallel_non_inductive = jnp.full(
        (n_rho,), j_ni_val * ip_sign
    )
    core_profiles.conductivity = mock.Mock(sigma=jnp.full((n_rho,), 1e6))
    return geo, core_profiles

  @parameterized.named_parameters(
      dict(testcase_name='co_assisted', psidot_val=1.0, j_ni_val=2e5),
      dict(testcase_name='overdrive_negative', psidot_val=-0.2, j_ni_val=2e6),
      dict(testcase_name='zero_loop_voltage', psidot_val=0.0, j_ni_val=2e6),
  )
  def test_ohmic_power_includes_non_inductive_cross_term(
      self, psidot_val: float, j_ni_val: float
  ):
    geo, core_profiles = self._make_mock_geo_and_cp(
        psidot_val=psidot_val, j_ni_val=j_ni_val
    )
    output, _ = ohmic_heat_source.OhmicHeatSource()._get_model_value(
        runtime_params=mock.ANY,
        geo=geo,
        core_profiles=core_profiles,
        source_state=source_state_lib.SourceState(),
        phi_b_dot=jnp.asarray(0.0),
    )
    assert output.power_density_e is not None

    e_dot_b = geo.F * geo.g3 / (2.0 * jnp.pi) * core_profiles.psidot.value
    expected_pohm = (
        e_dot_b
        * (
            core_profiles.conductivity.sigma * e_dot_b
            + core_profiles.j_parallel_non_inductive * geo.B_0
        )
        / geo.gm5
    )
    np.testing.assert_allclose(
        np.asarray(output.power_density_e), expected_pohm, rtol=1e-6, atol=1e-12
    )
    if psidot_val < 0.0:
      self.assertTrue(bool(jnp.all(output.power_density_e < 0.0)))

  @parameterized.product(
      ip_sign=[-1.0, 1.0],
      b0_sign=[-1.0, 1.0],
      psidot_coll_val=[None, 1.5],
  )
  def test_ohmic_power_invariant_under_ip_and_b0_sign_flips(
      self, ip_sign: float, b0_sign: float, psidot_coll_val: float | None
  ):
    src = ohmic_heat_source.OhmicHeatSource()
    ref_geo, ref_cp = self._make_mock_geo_and_cp(
        psidot_val=0.8, j_ni_val=5e5, psidot_coll_val=psidot_coll_val
    )
    geo, cp = self._make_mock_geo_and_cp(
        psidot_val=0.8,
        j_ni_val=5e5,
        psidot_coll_val=psidot_coll_val,
        ip_sign=ip_sign,
        b0_sign=b0_sign,
    )
    ref_out, _ = src._get_model_value(
        runtime_params=mock.ANY,
        geo=ref_geo,
        core_profiles=ref_cp,
        source_state=source_state_lib.SourceState(),
        phi_b_dot=jnp.asarray(0.5),
    )
    got_out, _ = src._get_model_value(
        runtime_params=mock.ANY,
        geo=geo,
        core_profiles=cp,
        source_state=source_state_lib.SourceState(),
        phi_b_dot=jnp.asarray(0.5 * b0_sign),
    )
    assert ref_out.power_density_e is not None
    assert got_out.power_density_e is not None
    np.testing.assert_allclose(
        np.asarray(got_out.power_density_e),
        np.asarray(ref_out.power_density_e),
        rtol=1e-6,
        atol=1e-12,
    )

  @parameterized.named_parameters(
      dict(testcase_name='zero_inductive', psidot_val=0.0, expect_floor=False),
      dict(
          testcase_name='positive_inductive',
          psidot_val=0.5,
          expect_floor=False,
      ),
      dict(
          testcase_name='negative_clamped_to_m1_floor',
          psidot_val=-5.0,
          expect_floor=True,
      ),
  )
  def test_ohmic_power_anomalous_psi_diffusion_branch_and_lower_bound(
      self, psidot_val: float, expect_floor: bool
  ):
    geo, cp = self._make_mock_geo_and_cp(
        psidot_val=psidot_val, j_ni_val=4e5, psidot_coll_val=2.0
    )
    output, _ = ohmic_heat_source.OhmicHeatSource()._get_model_value(
        runtime_params=mock.ANY,
        geo=geo,
        core_profiles=cp,
        source_state=source_state_lib.SourceState(),
        phi_b_dot=jnp.asarray(0.0),
    )
    assert output.power_density_e is not None
    sigma = cp.conductivity.sigma
    j_ni = cp.j_parallel_non_inductive
    if expect_floor:
      expected = -((j_ni * geo.B_0) ** 2) / (4.0 * sigma * geo.gm5)
    else:
      e_dot_b = geo.F * geo.g3 / (2.0 * jnp.pi) * psidot_val
      e_coll_dot_b = geo.F * geo.g3 / (2.0 * jnp.pi) * 2.0
      expected = e_dot_b * (sigma * e_coll_dot_b + j_ni * geo.B_0) / geo.gm5
    np.testing.assert_allclose(
        np.asarray(output.power_density_e), expected, rtol=1e-6, atol=1e-12
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='standard_overdrive',
          psidot_val=-0.2,
          psidot_coll_val=None,
      ),
      dict(
          testcase_name='anomalous_psi_diffusion_positive',
          psidot_val=0.5,
          psidot_coll_val=2.0,
      ),
      dict(
          testcase_name='anomalous_psi_diffusion_floored',
          psidot_val=-5.0,
          psidot_coll_val=2.0,
      ),
  )
  def test_calculate_ohmic_power_components_sum_to_total(
      self, psidot_val: float, psidot_coll_val: float | None
  ):
    geo, cp = self._make_mock_geo_and_cp(
        psidot_val=psidot_val,
        j_ni_val=5e5,
        psidot_coll_val=psidot_coll_val,
    )
    p_ohm, outputs = ohmic_heat_source.calculate_ohmic_power_components(
        geo=geo, core_profiles=cp, phi_b_dot=jnp.asarray(0.0)
    )
    np.testing.assert_allclose(
        np.asarray(
            outputs.p_ohmic_dissipative_e
            + outputs.p_ohmic_non_inductive_e
            + outputs.p_ohmic_anomalous_psi_diffusion_e
        ),
        np.asarray(p_ohm),
        rtol=1e-6,
        atol=1e-10,
    )
    self.assertTrue(bool(jnp.all(outputs.p_ohmic_dissipative_e >= 0.0)))
    if psidot_coll_val is None:
      np.testing.assert_allclose(
          np.asarray(outputs.p_ohmic_anomalous_psi_diffusion_e),
          0.0,
          atol=1e-12,
      )
    else:
      self.assertTrue(
          bool(
              jnp.any(jnp.abs(outputs.p_ohmic_anomalous_psi_diffusion_e) > 0.0)
          )
      )


if __name__ == '__main__':
  absltest.main()
