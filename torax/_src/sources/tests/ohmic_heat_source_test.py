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
from torax._src.sources import core_sources
from torax._src.sources import ohmic_heat_source
from torax._src.sources import source_state as source_state_lib
from torax._src.sources.tests import test_lib


def _build_circular_state(
    *,
    noninductive_fraction: float,
    b0: float = 5.0,
    ip_tot: float = 1e6,
):
  """Builds a large-aspect-ratio circular geometry state for Ohmic tests."""
  geo = (
      circular_geometry.CircularConfig(
          n_rho=25,
          elongation_LCFS=1.0,
          R_major=100.0,
          a_minor=1.0,
          B_0=b0,
      )
      .build_runtime_params(0.0)
      .geometry
  )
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
  min_rho_norm = 0.01
  j_toroidal_total, _, _ = psi_calculations.calc_j_toroidal_total(
      geo, psi, min_rho_norm=min_rho_norm
  )
  j_parallel_total = psi_calculations.j_toroidal_to_j_parallel(
      j_toroidal_total, geo, min_rho_norm=min_rho_norm
  )
  j_parallel_noninductive = noninductive_fraction * j_parallel_total
  psi_sources = core_sources.j_parallel_to_psi_source(
      j_parallel_noninductive, geo
  )
  sigma = jnp.full_like(geo.rho_norm, 1e6)
  psidot = psi_calculations.calculate_psidot(
      psi=psi,
      sigma=sigma,
      psi_sources=psi_sources,
      geo=geo,
      evolve_current=True,
      right_face_grad_constraint=jnp.zeros((), dtype=jax_utils.get_dtype()),
      phi_b_dot=jnp.zeros((), dtype=jax_utils.get_dtype()),
  )
  runtime_params = mock.Mock()
  runtime_params.numerics.min_rho_norm = min_rho_norm
  core_profiles = mock.Mock()
  core_profiles.poloidal_flux.psi = psi
  core_profiles.poloidal_flux.j_toroidal_total = j_toroidal_total
  core_profiles.psidot = psidot
  core_profiles.conductivity = mock.Mock(sigma=sigma)
  return (
      geo,
      runtime_params,
      core_profiles,
      j_toroidal_total,
      j_parallel_noninductive,
      sigma,
      psidot,
  )


class OhmicHeatSourceTest(test_lib.SingleProfileSourceTestCase):
  """Tests for OhmicHeatSource."""

  source_config_class = ohmic_heat_source.OhmicHeatSourceConfig
  source_name = ohmic_heat_source.OhmicHeatSource.SOURCE_ID
  needs_source_models = True
  can_be_explicit = False

  @parameterized.parameters(-2.0, 2.0)
  @mock.patch.object(
      ohmic_heat_source.psi_calculations, 'j_toroidal_to_j_parallel'
  )
  def test_ohmic_power_with_psidot(self, psidot_val, mock_j_to_par):
    n_rho = 10
    psidot = jnp.full((n_rho,), psidot_val)
    j_parallel_total = jnp.full((n_rho,), 2e5)
    mock_j_to_par.return_value = j_parallel_total

    geo = mock.Mock()
    geo.rho_norm = jnp.linspace(0.05, 0.95, n_rho)
    geo.Phi_b = jnp.asarray(4.0)
    geo.B_0 = jnp.asarray(3.0)
    geo.F = jnp.full((n_rho,), 15.0)
    geo.g3 = jnp.full((n_rho,), 0.04)
    geo.gm5 = jnp.full((n_rho,), 9.0)

    runtime_params = mock.Mock()
    runtime_params.numerics.min_rho_norm = 0.01

    core_profiles = mock.Mock()
    core_profiles.poloidal_flux.psi.grad.return_value = jnp.ones(n_rho)
    core_profiles.poloidal_flux.j_toroidal_total = jnp.full((n_rho,), 2e5)
    core_profiles.psidot = mock.Mock(value=psidot)

    output, _ = ohmic_heat_source.OhmicHeatSource()._get_model_value(
        runtime_params=runtime_params,
        geo=geo,
        core_profiles=core_profiles,
        source_state=source_state_lib.SourceState(),
        phi_b_dot=jnp.asarray(0.0),
    )
    assert output.power_density_e is not None

    expected_e_dot_b = geo.F * geo.g3 / (2.0 * jnp.pi) * psidot
    expected_pohm = expected_e_dot_b * (j_parallel_total * geo.B_0) / geo.gm5
    np.testing.assert_allclose(
        np.asarray(output.power_density_e), expected_pohm
    )

  @mock.patch.object(
      ohmic_heat_source.psi_calculations, 'j_toroidal_to_j_parallel'
  )
  def test_ohmic_power_subtracts_phi_b_dot_grid_motion(self, mock_j_to_par):
    n_rho = 4
    rho_norm = jnp.linspace(0.1, 0.9, n_rho)
    phi_b = jnp.asarray(5.0)
    phi_b_dot = jnp.asarray(2.0)
    psi_grad = jnp.full((n_rho,), 3.0)
    # Set psidot equal to the pure grid-motion term so (dpsi/dt)|_Phi == 0.
    psidot = rho_norm * phi_b_dot / (2.0 * phi_b) * psi_grad
    mock_j_to_par.return_value = jnp.full((n_rho,), 1e6)

    geo = mock.Mock()
    geo.rho_norm = rho_norm
    geo.Phi_b = phi_b
    geo.B_0 = jnp.asarray(2.0)
    geo.F = jnp.full((n_rho,), 10.0)
    geo.g3 = jnp.full((n_rho,), 0.05)
    geo.gm5 = jnp.full((n_rho,), 4.0)

    runtime_params = mock.Mock()
    runtime_params.numerics.min_rho_norm = 0.01

    core_profiles = mock.Mock()
    core_profiles.poloidal_flux.psi.grad.return_value = psi_grad
    core_profiles.poloidal_flux.j_toroidal_total = jnp.full((n_rho,), 1e6)
    core_profiles.psidot = mock.Mock(value=psidot)

    output, _ = ohmic_heat_source.OhmicHeatSource()._get_model_value(
        runtime_params=runtime_params,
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
    geo, runtime_params, core_profiles, j_toroidal_total, _, sigma, psidot = (
        _build_circular_state(noninductive_fraction=0.0)
    )

    output, _ = ohmic_heat_source.OhmicHeatSource()._get_model_value(
        runtime_params=runtime_params,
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
    e_dot_b = geo.F * geo.g3 / (2.0 * jnp.pi) * psidot.value
    pure_ohmic_pohm = sigma * e_dot_b**2 / geo.gm5
    np.testing.assert_allclose(
        np.asarray(output.power_density_e), pure_ohmic_pohm, rtol=1e-10
    )

  @parameterized.named_parameters(
      ('pure_ohmic', 0.0),
      ('partial_co_noninductive', 0.5),
      ('overdriven_co_noninductive', 1.2),
      ('counter_noninductive', -0.3),
  )
  def test_ohmic_power_includes_noninductive_cross_term(
      self, noninductive_fraction
  ):
    (
        geo,
        runtime_params,
        core_profiles,
        j_toroidal_total,
        j_parallel_noninductive,
        sigma,
        psidot,
    ) = _build_circular_state(noninductive_fraction=noninductive_fraction)

    output, _ = ohmic_heat_source.OhmicHeatSource()._get_model_value(
        runtime_params=runtime_params,
        geo=geo,
        core_profiles=core_profiles,
        source_state=source_state_lib.SourceState(),
        phi_b_dot=jnp.zeros((), dtype=jax_utils.get_dtype()),
    )
    assert output.power_density_e is not None

    e_dot_b = geo.F * geo.g3 / (2.0 * jnp.pi) * psidot.value
    expected_from_ohms_law = (
        e_dot_b
        * (sigma * e_dot_b + j_parallel_noninductive * geo.B_0)
        / geo.gm5
    )
    np.testing.assert_allclose(
        np.asarray(output.power_density_e), expected_from_ohms_law, rtol=3e-4
    )
    large_aspect_ratio_pohm = (
        j_toroidal_total * psidot.value / (2.0 * jnp.pi * geo.R_major_profile)
    )
    np.testing.assert_allclose(
        np.asarray(output.power_density_e), large_aspect_ratio_pohm, rtol=3e-4
    )

  def test_ohmic_power_is_negative_when_noninductive_current_overdrives_total(
      self,
  ):
    geo, runtime_params, core_profiles, _, _, sigma, psidot = (
        _build_circular_state(noninductive_fraction=1.2)
    )

    output, _ = ohmic_heat_source.OhmicHeatSource()._get_model_value(
        runtime_params=runtime_params,
        geo=geo,
        core_profiles=core_profiles,
        source_state=source_state_lib.SourceState(),
        phi_b_dot=jnp.zeros((), dtype=jax_utils.get_dtype()),
    )
    assert output.power_density_e is not None

    e_dot_b = geo.F * geo.g3 / (2.0 * jnp.pi) * psidot.value
    dissipative_only = sigma * e_dot_b**2 / geo.gm5
    self.assertTrue(bool(jnp.all(dissipative_only > 0.0)))
    self.assertTrue(bool(jnp.all(output.power_density_e < 0.0)))

  @parameterized.parameters(
      (-5.0, 1e6),
      (5.0, -1e6),
      (-5.0, -1e6),
  )
  def test_ohmic_power_invariant_under_field_and_current_reversal(
      self, b0, ip_tot
  ):
    geo_ref, rp_ref, cp_ref, _, _, _, _ = _build_circular_state(
        noninductive_fraction=0.4, b0=5.0, ip_tot=1e6
    )
    ref_output, _ = ohmic_heat_source.OhmicHeatSource()._get_model_value(
        runtime_params=rp_ref,
        geo=geo_ref,
        core_profiles=cp_ref,
        source_state=source_state_lib.SourceState(),
        phi_b_dot=jnp.zeros((), dtype=jax_utils.get_dtype()),
    )

    geo, runtime_params, core_profiles, _, _, _, _ = _build_circular_state(
        noninductive_fraction=0.4, b0=b0, ip_tot=ip_tot
    )
    output, _ = ohmic_heat_source.OhmicHeatSource()._get_model_value(
        runtime_params=runtime_params,
        geo=geo,
        core_profiles=core_profiles,
        source_state=source_state_lib.SourceState(),
        phi_b_dot=jnp.zeros((), dtype=jax_utils.get_dtype()),
    )
    assert ref_output.power_density_e is not None
    assert output.power_density_e is not None
    np.testing.assert_allclose(
        np.asarray(output.power_density_e),
        np.asarray(ref_output.power_density_e),
        rtol=1e-10,
    )


if __name__ == '__main__':
  absltest.main()
