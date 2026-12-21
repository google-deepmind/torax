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

from typing import Callable
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from torax._src import constants
from torax._src import jax_utils
from torax._src.core_profiles import initialization
from torax._src.core_profiles import runtime_params as runtime_params_lib
from torax._src.geometry import circular_geometry
from torax._src.geometry import geometry
from torax._src.geometry import imas as imas_geometry
from torax._src.geometry import standard_geometry
from torax._src.imas_tools.input import loader as imas_loader
from torax._src.physics import psi_calculations
from torax._src.sources import source_profile_builders
from torax._src.test_utils import core_profile_helpers
from torax._src.test_utils import torax_refs
from torax._src.torax_pydantic import torax_pydantic

# pylint: disable=invalid-name

_trapz = jax.scipy.integrate.trapezoid


class PsiCalculationsTest(parameterized.TestCase):

  def _get_geo_and_j_profiles_from_IMAS(self, imas_filename: str) -> tuple[
      standard_geometry.StandardGeometry,
      jax.Array,
      jax.Array,
  ]:
    # Load geo from IMAS
    config = imas_geometry.IMASConfig.from_dict({
        'imas_filepath': imas_filename,
        'n_rho': 200,
    })
    geo = config.build_runtime_params(0.0).geometry
    assert isinstance(geo, standard_geometry.StandardGeometry)

    # Load profiles from IMAS
    core_profiles_ids = imas_loader.load_imas_data(
        imas_filename, 'core_profiles'
    )
    rho_norm_imas = core_profiles_ids.profiles_1d[0].grid.rho_tor_norm[:]
    j_parallel_truth = jnp.interp(
        geo.rho_norm, rho_norm_imas, core_profiles_ids.profiles_1d[0].j_total[:]
    )
    j_tor_truth = jnp.interp(
        geo.rho_norm, rho_norm_imas, core_profiles_ids.profiles_1d[0].j_phi[:]
    )

    return geo, j_parallel_truth, j_tor_truth

  def test_extrapolation_to_axis(self):
    grid = torax_pydantic.Grid1D.uniform_from_n_rho(5)
    rho_norm = grid.cell_centers
    rho_face_norm = grid.face_centers
    cell_profile = rho_norm
    face_profile = rho_face_norm

    geo = mock.Mock(
        spec=geometry.Geometry,
        rho_norm=rho_norm,
        rho_face_norm=rho_face_norm,
    )

    # Check that the cell profile is extrapolated correctly
    extrapolated_cell_profile = (
        psi_calculations._extrapolate_cell_profile_to_axis(
            cell_profile,
            geo,
            min_rho_norm=(rho_norm[0] + rho_face_norm[1]) / 2,
        )
    )
    np.testing.assert_equal(
        extrapolated_cell_profile,
        np.hstack([cell_profile[1], cell_profile[1:]]),
    )

    # Check that the face profile is extrapolated correctly in multiple cases
    # 1. min_rho_norm has a cell point to the left and a face point to the right
    # In this case, the face point to the right is also clamped
    extrapolated_face_profile = (
        psi_calculations._extrapolate_face_profile_to_axis(
            face_profile,
            cell_profile,
            geo,
            min_rho_norm=(rho_norm[0] + rho_face_norm[1]) / 2,
        )
    )
    np.testing.assert_equal(
        extrapolated_face_profile,
        np.hstack([cell_profile[1], cell_profile[1], face_profile[2:]]),
    )

    # 2. min_rho_norm has a face point to the left and a cell point to the right
    # In this case, only the face points to the left are clamped
    extrapolated_face_profile = (
        psi_calculations._extrapolate_face_profile_to_axis(
            face_profile,
            cell_profile,
            geo,
            min_rho_norm=(rho_face_norm[1] + rho_norm[1]) / 2,
        )
    )
    np.testing.assert_equal(
        extrapolated_face_profile,
        np.hstack([cell_profile[1], cell_profile[1], face_profile[2:]]),
    )

    # 3. min_rho_norm has the axis to the left and a cell point to the right
    # In this case, only the axis value is changed
    extrapolated_face_profile = (
        psi_calculations._extrapolate_face_profile_to_axis(
            face_profile,
            cell_profile,
            geo,
            min_rho_norm=(rho_face_norm[0] + rho_norm[0]) / 2,
        )
    )
    np.testing.assert_equal(
        extrapolated_face_profile,
        np.hstack([cell_profile[0], face_profile[1:]]),
    )

  @parameterized.parameters([
      dict(references_getter=torax_refs.circular_references),
      dict(references_getter=torax_refs.chease_references_I_p_from_chease),
      dict(
          references_getter=torax_refs.chease_references_I_p_from_runtime_params
      ),
  ])
  def test_calc_q(self, references_getter: Callable[[], torax_refs.References]):
    references = references_getter()

    _, geo = references.get_runtime_params_and_geo()

    q_face_calculated = psi_calculations.calc_q_face(geo, references.psi)
    np.testing.assert_allclose(q_face_calculated, references.q, rtol=1e-5)

  @parameterized.parameters([
      dict(references_getter=torax_refs.circular_references),
      dict(references_getter=torax_refs.chease_references_I_p_from_chease),
      dict(
          references_getter=torax_refs.chease_references_I_p_from_runtime_params
      ),
  ])
  def test_calc_j_toroidal_total(
      self, references_getter: Callable[[], torax_refs.References]
  ):
    references = references_getter()
    _, geo = references.get_runtime_params_and_geo()
    # pylint: disable=invalid-name
    j, _, I_p_profile_face = psi_calculations.calc_j_toroidal_total(
        geo,
        references.psi,
        min_rho_norm=references.torax_config.numerics.min_rho_norm,
    )
    # pylint: enable=invalid-name
    np.testing.assert_allclose(j, references.j_toroidal_total, rtol=1e-5)

    if isinstance(geo, standard_geometry.StandardGeometry):
      if (
          references.torax_config.profile_conditions.I_p_source
          == runtime_params_lib.IpSource.GEOMETRY
      ):
        np.testing.assert_allclose(
            I_p_profile_face[-1],
            geo.I_p_profile_face[-1],
            rtol=1e-6,
        )

  @parameterized.parameters([
      dict(references_getter=torax_refs.circular_references),
      dict(references_getter=torax_refs.chease_references_I_p_from_chease),
      dict(
          references_getter=torax_refs.chease_references_I_p_from_runtime_params
      ),
  ])
  def test_calc_s(self, references_getter: Callable[[], torax_refs.References]):
    references = references_getter()
    _, geo = references.get_runtime_params_and_geo()

    s = psi_calculations.calc_s_face(geo, references.psi)
    np.testing.assert_allclose(s, references.s, rtol=1e-5)

  @parameterized.parameters([
      dict(references_getter=torax_refs.circular_references),
      dict(references_getter=torax_refs.chease_references_I_p_from_chease),
      dict(
          references_getter=torax_refs.chease_references_I_p_from_runtime_params
      ),
  ])
  def test_calc_psidot(
      self, references_getter: Callable[[], torax_refs.References]
  ):
    references = references_getter()
    references.torax_config.update_fields(
        {'sources.generic_current.mode': 'model_based'}
    )
    initial_core_profiles, _, _ = core_profile_helpers.make_initial_inputs(
        references.torax_config
    )
    source_models = references.torax_config.sources.build_models()
    neoclassical_model = references.torax_config.neoclassical.build_model()
    runtime_params, geo = references.get_runtime_params_and_geo()
    source_states = source_models.initial_state(runtime_params)
    psi_sources, _ = source_profile_builders.evaluate_psi_sources(
        runtime_params=runtime_params,
        geo=geo,
        solver_profiles=initial_core_profiles,
        source_models=source_models,
        source_states=source_states,
        calculate_anyway=True,
    )
    conductivity, _, _, _ = (
        neoclassical_model.calculate_conductivity_current_and_rotation(
            runtime_params,
            geo,
            initial_core_profiles,
            fast_ions=initial_core_profiles.fast_ions,
        )
    )

    psidot_calculated = psi_calculations.calculate_psidot_from_psi_sources(
        psi_sources=sum(psi_sources.values(), start=jnp.zeros_like(geo.rho)),
        sigma=conductivity.sigma,
        psi=references.psi,
        geo=geo,
        phi_b_dot=jnp.zeros((), dtype=jax_utils.get_dtype()),
    )

    psidot_expected = references.psidot

    np.testing.assert_allclose(psidot_calculated, psidot_expected, atol=1e-6)

  # pylint: disable=invalid-name
  def test_calc_Wpol(self):
    # Small inverse aspect ratio limit of circular geometry, such that we
    # approximate the simplest form of circular geometry where the analytical
    # Bpol formula is applicable.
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
    I_p = 15e6
    # calculate high resolution j_toroidal_total consistent with total current
    # profile
    j_toroidal_total_profile = (1 - geo.rho_hires_norm**2) ** 2
    denom = _trapz(j_toroidal_total_profile * geo.spr_hires, geo.rho_hires_norm)
    Ctot = I_p / denom
    j_toroidal_total = j_toroidal_total_profile * Ctot
    psi_cell_variable = initialization.update_psi_from_j(
        I_p,
        geo,
        j_toroidal_total,  # pyrefly: ignore[bad-argument-type]
    )
    _, _, I_p_profile_face = psi_calculations.calc_j_toroidal_total(
        geo,
        psi_cell_variable,
        min_rho_norm=0.01,
    )

    # Analytical formula for Bpol in circular geometry (Ampere's law)
    Bpol_bulk = (
        constants.CONSTANTS.mu_0
        * I_p_profile_face[1:]
        / (2 * np.pi * geo.rho_face[1:])
    )
    Bpol = np.concatenate([np.array([0.0]), Bpol_bulk])

    expected_Wpol = _trapz(Bpol**2 * geo.vpr_face, geo.rho_face_norm) / (
        2 * constants.CONSTANTS.mu_0
    )

    calculated_Wpol = psi_calculations.calc_Wpol(geo, psi_cell_variable)

    # Relatively low tolerance because the analytical formula is not exact for
    # our circular geometry, but approximates it at low inverse aspect ratio.
    np.testing.assert_allclose(calculated_Wpol, expected_Wpol, rtol=1e-3)

  def test_calc_bpol_squared(self):
    # Small inverse aspect ratio limit of circular geometry, such that we
    # approximate the simplest form of circular geometry where the analytical
    # Bpol formula is applicable.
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
    I_p = 15e6
    # calculate high resolution j_toroidal_total consistent with total current
    # profile
    j_toroidal_total_profile = (1 - geo.rho_hires_norm**2) ** 2
    denom = _trapz(j_toroidal_total_profile * geo.spr_hires, geo.rho_hires_norm)
    Ctot = I_p / denom
    j_toroidal_total = j_toroidal_total_profile * Ctot
    psi_cell_variable = initialization.update_psi_from_j(
        I_p,
        geo,
        j_toroidal_total,  # pyrefly: ignore[bad-argument-type]
    )
    _, _, I_p_profile_face = psi_calculations.calc_j_toroidal_total(
        geo,
        psi_cell_variable,
        min_rho_norm=0.01,
    )

    # Analytical formula for Bpol^2 in circular geometry (Ampere's law)
    bpol_squared_bulk = (
        constants.CONSTANTS.mu_0
        * I_p_profile_face[1:]
        / (2 * np.pi * geo.rho_face[1:])
    ) ** 2
    expected_bpol_squared = np.concatenate([np.array([0.0]), bpol_squared_bulk])

    calculated_bpol_squared = psi_calculations.calc_bpol_squared(
        geo, psi_cell_variable
    )

    # Relatively low tolerance because the analytical formula is not exact for
    # our circular geometry, but approximates it at low inverse aspect ratio.
    np.testing.assert_allclose(
        calculated_bpol_squared, expected_bpol_squared, rtol=1e-3
    )

  # pylint: enable=invalid-name

  def test_calc_j_tor_from_j_parallel(self):
    # Use a STEP case for the j profiles as the differences between j_tor and
    # j_parallel are larger in a spherical tokamak
    geo, j_parallel_truth, j_tor_truth = self._get_geo_and_j_profiles_from_IMAS(
        'STEP_SPP_001_ECHD_ftop.nc'
    )

    # Default value in TORAX config
    min_rho_norm = 0.015
    j_tor_from_j_parallel = psi_calculations.j_parallel_to_j_toroidal(
        j_parallel_truth, geo, min_rho_norm
    )
    np.testing.assert_allclose(j_tor_from_j_parallel, j_tor_truth, rtol=0.05)
    np.testing.assert_allclose(
        psi_calculations.j_toroidal_to_j_parallel(
            j_tor_from_j_parallel, geo, min_rho_norm
        ),
        j_parallel_truth,
        rtol=0.05,
    )

  def test_calc_j_parallel_from_j_tor(self):
    # Use a STEP case for the j profiles as the differences between j_tor and
    # j_parallel are larger in a spherical tokamak
    geo, j_parallel_truth, j_tor_truth = self._get_geo_and_j_profiles_from_IMAS(
        'STEP_SPP_001_ECHD_ftop.nc'
    )

    # Default value in TORAX config
    min_rho_norm = 0.015
    j_parallel_from_j_tor = psi_calculations.j_toroidal_to_j_parallel(
        j_tor_truth, geo, min_rho_norm
    )
    np.testing.assert_allclose(
        j_parallel_from_j_tor, j_parallel_truth, rtol=0.05
    )
    np.testing.assert_allclose(
        psi_calculations.j_parallel_to_j_toroidal(
            j_parallel_from_j_tor, geo, min_rho_norm
        ),
        j_tor_truth,
        rtol=0.05,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='evolved_current_with_zero_right_face_grad_constraint',
          evolve_current=True,
          use_prescribed_psidot=False,
          right_face_constraint=None,
          right_face_grad_constraint=0.0,
      ),
      dict(
          testcase_name='evolved_current_with_right_face_grad_constraint',
          evolve_current=True,
          use_prescribed_psidot=False,
          right_face_constraint=None,
          right_face_grad_constraint=3.5,
      ),
      dict(
          testcase_name='evolved_current_ignores_prescribed_psidot',
          evolve_current=True,
          use_prescribed_psidot=True,
          right_face_constraint=0.75,
      ),
      dict(
          testcase_name='prescribed_psidot_with_right_face_grad_constraint',
          evolve_current=False,
          use_prescribed_psidot=True,
          right_face_constraint=None,
          right_face_grad_constraint=0.0,
      ),
      dict(
          testcase_name='prescribed_psidot_with_right_face_constraint',
          evolve_current=False,
          use_prescribed_psidot=True,
          right_face_constraint=-1.25,
      ),
      dict(
          testcase_name='non_evolved_current_falls_back_when_no_prescribed',
          evolve_current=False,
          use_prescribed_psidot=False,
          right_face_constraint=0.5,
      ),
  )
  def test_calculate_psidot(
      self,
      evolve_current: bool,
      use_prescribed_psidot: bool,
      right_face_constraint: float | None,
      right_face_grad_constraint: float | None = None,
  ):
    geo = (
        circular_geometry.CircularConfig(n_rho=8)
        .build_runtime_params(0.0)
        .geometry
    )
    psi = initialization.update_psi_from_j(
        1e6, geo, jnp.ones_like(geo.rho_hires_norm) * 1e5
    )
    sigma = jnp.full_like(geo.rho_norm, 1e6)
    psi_sources = jnp.zeros_like(geo.rho_norm)
    prescribed_psidot = (
        jnp.linspace(-2.0, -0.5, geo.rho_norm.shape[0])
        if use_prescribed_psidot
        else None
    )
    right_face_arg = (
        jnp.asarray(right_face_constraint, dtype=jax_utils.get_dtype())
        if right_face_constraint is not None
        else None
    )
    grad_arg = (
        jnp.asarray(right_face_grad_constraint, dtype=jax_utils.get_dtype())
        if right_face_grad_constraint is not None
        else None
    )

    psidot = psi_calculations.calculate_psidot(
        psi=psi,
        sigma=sigma,
        psi_sources=psi_sources,
        geo=geo,
        evolve_current=evolve_current,
        phi_b_dot=jnp.zeros((), dtype=jax_utils.get_dtype()),
        prescribed_psidot=prescribed_psidot,
        right_face_constraint=right_face_arg,
        right_face_grad_constraint=grad_arg,
    )

    if not evolve_current and prescribed_psidot is not None:
      expected_value = prescribed_psidot
    else:
      expected_value = psi_calculations.calculate_psidot_from_psi_sources(
          psi_sources=psi_sources,
          sigma=sigma,
          psi=psi,
          geo=geo,
          phi_b_dot=jnp.zeros((), dtype=jax_utils.get_dtype()),
      )
    expected_grad = (
        0.0 if right_face_grad_constraint is None
        else right_face_grad_constraint
    )
    if right_face_constraint is not None:
      self.assertIsNone(psidot.right_face_grad_constraint)
      assert psidot.right_face_constraint is not None
      np.testing.assert_allclose(
          psidot.right_face_constraint, right_face_constraint
      )
      expected_right_bc = right_face_constraint
    else:
      self.assertIsNone(psidot.right_face_constraint)
      assert psidot.right_face_grad_constraint is not None
      np.testing.assert_allclose(
          psidot.right_face_grad_constraint, expected_grad
      )
      expected_right_bc = (
          expected_value[-1] + expected_grad * geo.drho_norm[-1] / 2.0
      )

    np.testing.assert_allclose(psidot.value, expected_value)
    np.testing.assert_allclose(psidot.face_value()[-1], expected_right_bc)

  def test_calculate_psidot_raises_when_both_constraints_none(self):
    geo = (
        circular_geometry.CircularConfig(n_rho=8)
        .build_runtime_params(0.0)
        .geometry
    )
    psi = initialization.update_psi_from_j(
        1e6, geo, jnp.ones_like(geo.rho_hires_norm) * 1e5
    )
    sigma = jnp.full_like(geo.rho_norm, 1e6)
    psi_sources = jnp.zeros_like(geo.rho_norm)
    with self.assertRaises(ValueError):
      psi_calculations.calculate_psidot(
          psi=psi,
          sigma=sigma,
          psi_sources=psi_sources,
          geo=geo,
          evolve_current=True,
          right_face_constraint=None,
          right_face_grad_constraint=None,
          phi_b_dot=jnp.zeros((), dtype=jax_utils.get_dtype()),
      )

  def test_calculate_psidot_raises_when_both_constraints_set(self):
    geo = (
        circular_geometry.CircularConfig(n_rho=8)
        .build_runtime_params(0.0)
        .geometry
    )
    psi = initialization.update_psi_from_j(
        1e6, geo, jnp.ones_like(geo.rho_hires_norm) * 1e5
    )
    sigma = jnp.full_like(geo.rho_norm, 1e6)
    psi_sources = jnp.zeros_like(geo.rho_norm)
    with self.assertRaises(ValueError):
      psi_calculations.calculate_psidot(
          psi=psi,
          sigma=sigma,
          psi_sources=psi_sources,
          geo=geo,
          evolve_current=True,
          right_face_constraint=jnp.zeros((), dtype=jax_utils.get_dtype()),
          right_face_grad_constraint=jnp.zeros((), dtype=jax_utils.get_dtype()),
          phi_b_dot=jnp.zeros((), dtype=jax_utils.get_dtype()),
      )

  def test_calculate_psidot_with_phi_b_dot(self):
    geo = (
        circular_geometry.CircularConfig(n_rho=8)
        .build_runtime_params(0.0)
        .geometry
    )
    psi = initialization.update_psi_from_j(
        1e6, geo, jnp.ones_like(geo.rho_hires_norm) * 1e5
    )
    sigma = jnp.full_like(geo.rho_norm, 1e6)
    psi_sources = jnp.zeros_like(geo.rho_norm)
    phi_b_dot = jnp.asarray(2.5, dtype=jax_utils.get_dtype())
    psidot_zero = psi_calculations.calculate_psidot_from_psi_sources(
        psi_sources=psi_sources,
        sigma=sigma,
        psi=psi,
        geo=geo,
        phi_b_dot=jnp.zeros((), dtype=jax_utils.get_dtype()),
    )
    psidot_nonzero = psi_calculations.calculate_psidot_from_psi_sources(
        psi_sources=psi_sources,
        sigma=sigma,
        psi=psi,
        geo=geo,
        phi_b_dot=phi_b_dot,
    )
    expected_diff = 0.5 * geo.rho_norm / geo.Phi_b * psi.grad() * phi_b_dot
    np.testing.assert_allclose(
        psidot_nonzero - psidot_zero, expected_diff, atol=1e-6
    )


if __name__ == '__main__':
  absltest.main()
