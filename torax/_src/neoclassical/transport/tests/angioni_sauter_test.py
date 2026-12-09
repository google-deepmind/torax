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
import jax
from jax import numpy as jnp
import numpy as np
from torax._src.config import runtime_params as runtime_params_lib
from torax._src.core_profiles import core_profiles as core_profiles_lib
from torax._src.fvm import cell_variable
from torax._src.geometry import geometry
from torax._src.neoclassical.formulas import formulas
from torax._src.neoclassical.transport import angioni_sauter
from torax._src.test_utils import core_profile_helpers
from torax._src.torax_pydantic import config

_N_RHO = 10
_A_TOL = 1e-6
_R_TOL = 1e-6

# pylint: disable=invalid-name


class AngioniSauterTest(absltest.TestCase):

  def _get_reference_runtime_params_geo_and_core_profiles(
      self,
  ) -> tuple[
      runtime_params_lib.RuntimeParams,
      geometry.Geometry,
      core_profiles_lib.CoreProfiles,
  ]:
    torax_config = config.ToraxConfig.from_dict({
        'profile_conditions': {
            'I_p': 15e6,
            'I_p_source': 'geometry',
            'psi_source': 'geometry',
            'current_profile_nu': 3,
            'n_e_bar_is_f_GW': True,
            'normalize_n_e': True,
            'n_e_bar': 0.85,
            'n_e': {0: {0.0: 1.5, 1.0: 1.0}},
        },
        'numerics': {},
        'plasma_composition': {
            'Z_eff': 2.0,
        },
        'geometry': {
            'model_name': 'chease',
            'geometry_file': 'iterhybrid.mat2cols',
            'n_rho': _N_RHO,
        },
        'transport': {},
        'solver': {},
        'pedestal': {},
        'sources': {},
    })
    core_profiles, runtime_params, geo = (
        core_profile_helpers.make_initial_inputs(torax_config)
    )

    return runtime_params, geo, core_profiles

  def test_calculate_Lmn_ion_symmetry(self):
    _, geo, core_profiles = (
        self._get_reference_runtime_params_geo_and_core_profiles()
    )
    n_faces = geo.F_face.shape[0]
    Kmn_e = np.ones((n_faces, 4, 4))
    Kmn_i = np.ones((n_faces, 2, 2))
    log_lambda_ei = np.ones(n_faces)
    log_lambda_ii = np.ones(n_faces)

    _, Lmn_i = angioni_sauter._calculate_Lmn(
        Kmn_e=Kmn_e,
        Kmn_i=Kmn_i,
        geo=geo,
        core_profiles=core_profiles,
        log_lambda_ei=log_lambda_ei,
        log_lambda_ii=log_lambda_ii,
    )

    np.testing.assert_allclose(Lmn_i[:, 1, 0], -Lmn_i[:, 0, 1])
    self.assertTrue(np.all(Lmn_i[:, 1, 0] != 0.0))

  def test_angioni_sauter_transport_and_shaing_blending(self):
    _, geo, core_profiles = (
        self._get_reference_runtime_params_geo_and_core_profiles()
    )
    neoclassical_intermediates = formulas.compute_neoclassical_intermediates(
        geo, core_profiles, fast_ions=()
    )
    raw = angioni_sauter._calculate_angioni_sauter_transport(
        geometry=geo,
        core_profiles=core_profiles,
        neoclassical_intermediates=neoclassical_intermediates,
        Phi_b_dot=0.0,
    )
    for field in dataclasses.fields(raw):
      arr = getattr(raw, field.name)
      self.assertTrue(np.all(np.isfinite(arr)))
      np.testing.assert_allclose(arr[0], arr[1], atol=_A_TOL, rtol=_R_TOL)

    params_no_shaing = angioni_sauter.AngioniSauterModelConfig(
        use_shaing_ion_correction=False
    ).build_runtime_params()
    res_no_shaing = angioni_sauter.AngioniSauterModel()._call_implementation(
        params_no_shaing,
        geo,
        core_profiles,
        neoclassical_intermediates,
        Phi_b_dot=0.0,
    )
    for field in dataclasses.fields(raw):
      np.testing.assert_allclose(
          getattr(res_no_shaing, field.name),
          getattr(raw, field.name),
          atol=_A_TOL,
          rtol=_R_TOL,
      )

    params_shaing = angioni_sauter.AngioniSauterModelConfig(
        use_shaing_ion_correction=True
    ).build_runtime_params()
    res_shaing = angioni_sauter.AngioniSauterModel()._call_implementation(
        params_shaing,
        geo,
        core_profiles,
        neoclassical_intermediates,
        Phi_b_dot=0.0,
    )
    shaing = angioni_sauter._calculate_shaing_transport(
        runtime_params=params_shaing,
        geometry=geo,
        core_profiles=core_profiles,
        neoclassical_intermediates=neoclassical_intermediates,
    )
    alpha = angioni_sauter._calculate_blend_alpha(
        rho_face_norm=geo.rho_face_norm,
        start=params_shaing.shaing_blend_start,
        rate=params_shaing.shaing_blend_rate,
    )
    np.testing.assert_allclose(
        res_shaing.chi_face_ion,
        (1.0 - alpha) * shaing.chi_face_ion + alpha * raw.chi_face_ion,
        atol=_A_TOL,
        rtol=_R_TOL,
    )
    np.testing.assert_allclose(
        res_shaing.chi_face_el, raw.chi_face_el, atol=_A_TOL, rtol=_R_TOL
    )
    np.testing.assert_allclose(
        res_shaing.d_face_el, raw.d_face_el, atol=_A_TOL, rtol=_R_TOL
    )
    np.testing.assert_allclose(
        res_shaing.v_face_el, raw.v_face_el, atol=_A_TOL, rtol=_R_TOL
    )
    np.testing.assert_allclose(
        res_shaing.v_face_el_ware, raw.v_face_el_ware, atol=_A_TOL, rtol=_R_TOL
    )
    self.assertIsNotNone(raw.v_heat_face_ion)
    self.assertIsNotNone(raw.v_heat_face_el)
    self.assertIsNotNone(res_shaing.v_heat_face_ion)
    self.assertIsNotNone(res_shaing.v_heat_face_el)
    self.assertTrue(np.any(np.abs(raw.v_heat_face_ion[1:]) > 0.0))
    self.assertTrue(np.any(np.abs(raw.v_heat_face_el[1:]) > 0.0))
    np.testing.assert_allclose(
        res_shaing.v_heat_face_ion,
        alpha * raw.v_heat_face_ion,
        atol=_A_TOL,
        rtol=_R_TOL,
    )
    np.testing.assert_allclose(
        res_shaing.v_heat_face_el, raw.v_heat_face_el, atol=_A_TOL, rtol=_R_TOL
    )

  def test_calculate_Kmn_alpha_collisionality_dependence(self):
    ftrap = np.full(5, 0.5)
    ftrap_d = np.full(5, 0.4)
    Z_eff = np.full(5, 2.0)
    B2_avg_Bm2_avg = np.full(5, 1.1)
    nu_e_star = np.full(5, 0.1)
    nu_i_star = np.array([0.0, 0.01, 0.1, 1.0, 10.0])
    # alpha_I = n_I Z_I^2 / (n_i Z_i^2) for D plus a single Ne impurity.
    Z_I = 10.0
    alpha_I = Z_I * (Z_eff - 1.0) / (Z_I - Z_eff)

    _, Kmn_i = angioni_sauter._calculate_Kmn(
        ftrap=ftrap,
        ftrap_d=ftrap_d,
        Z_eff=Z_eff,
        B2_avg_Bm2_avg=B2_avg_Bm2_avg,
        nu_e_star=nu_e_star,
        nu_i_star=nu_i_star,
        alpha_I=alpha_I,
    )

    alpha_0 = (
        -(0.62 + 1.5 * alpha_I)
        / (0.53 + alpha_I)
        * ((1.0 - ftrap) / (1.0 - 0.22 * ftrap - 0.19 * ftrap**2))
    )
    expected_alpha = (
        (alpha_0 + 0.25 * (1.0 - ftrap**2) * np.sqrt(nu_i_star))
        / (1.0 + 0.5 * np.sqrt(nu_i_star))
        + 0.315 * nu_i_star**2 * ftrap**6
    ) / (1.0 + 0.15 * nu_i_star**2 * ftrap**6)

    np.testing.assert_allclose(
        -Kmn_i[:, 0, 1], expected_alpha, atol=_A_TOL, rtol=_R_TOL
    )
    np.testing.assert_allclose(
        Kmn_i[:, 1, 0], expected_alpha, atol=_A_TOL, rtol=_R_TOL
    )

  def test_calculate_Kmn_banana_limit_matches_K22e_0(self):
    ftrap = np.array([0.0, 0.2, 0.5])
    ftrap_d = np.array([0.0, 0.18, 0.45])
    Z_eff = np.full_like(ftrap, 2.0)
    B2_avg_Bm2_avg = np.full_like(ftrap, 1.05)
    nu_e_star = np.zeros_like(ftrap)
    nu_i_star = np.zeros_like(ftrap)
    # alpha_I = n_I Z_I^2 / (n_i Z_i^2) for D plus a single Ne impurity.
    Z_I = 10.0
    alpha_I = Z_I * (Z_eff - 1.0) / (Z_I - Z_eff)

    Kmn_e, _ = angioni_sauter._calculate_Kmn(
        ftrap=ftrap,
        ftrap_d=ftrap_d,
        Z_eff=Z_eff,
        B2_avg_Bm2_avg=B2_avg_Bm2_avg,
        nu_e_star=nu_e_star,
        nu_i_star=nu_i_star,
        alpha_I=alpha_I,
    )
    F_ftrap_d = angioni_sauter._Fmn_X(ftrap_d, Z_eff)
    expected_K22e_0 = (
        -(13.0 / 8.0 + 1.0 / (np.sqrt(2.0) * Z_eff)) * F_ftrap_d[:, 1, 1]
    )
    np.testing.assert_allclose(
        Kmn_e[:, 1, 1], expected_K22e_0, atol=_A_TOL, rtol=_R_TOL
    )
    self.assertTrue(np.all(Kmn_e[1:, 1, 1] < 0.0))

  def test_ware_pinch_subtracts_phi_b_dot_grid_motion(self):
    _, geo, core_profiles = (
        self._get_reference_runtime_params_geo_and_core_profiles()
    )
    intermediates = formulas.compute_neoclassical_intermediates(
        geo, core_profiles, fast_ions=()
    )
    Phi_b_dot = jnp.asarray(2.0)
    psi_slope = 3.0
    linear_psi = cell_variable.CellVariable(
        value=psi_slope * geo.rho_norm,
        face_centers=geo.rho_face_norm,
        left_face_constraint=jnp.array(0.0),
        left_face_grad_constraint=None,
        right_face_constraint=jnp.array(psi_slope),
        right_face_grad_constraint=None,
    )
    grid_motion_coeff = Phi_b_dot / (2.0 * geo.Phi_b) * psi_slope
    grid_motion_psidot = cell_variable.CellVariable(
        value=grid_motion_coeff * geo.rho_norm,
        face_centers=geo.rho_face_norm,
        left_face_constraint=jnp.array(0.0),
        left_face_grad_constraint=None,
        right_face_constraint=grid_motion_coeff,
        right_face_grad_constraint=None,
    )
    cp_grid_motion = dataclasses.replace(
        core_profiles,
        poloidal_flux=dataclasses.replace(
            core_profiles.poloidal_flux, psi=linear_psi
        ),
        psidot=grid_motion_psidot,
    )
    params = angioni_sauter.AngioniSauterModelConfig().build_runtime_params()
    res = angioni_sauter.AngioniSauterModel()(
        params,
        geo,
        cp_grid_motion,
        intermediates,
        Phi_b_dot=Phi_b_dot,
    )
    np.testing.assert_allclose(res.v_face_el_ware, 0.0, atol=1e-12)

  def test_angioni_sauter_heat_split_smooth_at_zero_temperature_gradient(self):
    _, geo, core_profiles = (
        self._get_reference_runtime_params_geo_and_core_profiles()
    )
    face_idx = 2

    def eval_transport(slope):
      t_cv = dataclasses.replace(
          core_profiles.kinetic.T_e,
          value=5.0 + slope * geo.rho_norm,
          right_face_constraint=5.0 + slope,
      )
      cp = dataclasses.replace(
          core_profiles,
          kinetic=dataclasses.replace(
              core_profiles.kinetic, T_e=t_cv, T_i=t_cv
          ),
      )
      inter = formulas.compute_neoclassical_intermediates(
          geo, cp, fast_ions=cp.fast_ions
      )
      out = angioni_sauter._calculate_angioni_sauter_transport(
          geo, cp, inter, Phi_b_dot=0.0
      )
      self.assertIsNotNone(out.v_heat_face_ion)
      self.assertIsNotNone(out.v_heat_face_el)
      return jnp.stack([
          out.chi_face_ion[face_idx],
          out.chi_face_el[face_idx],
          out.v_heat_face_ion[face_idx],
          out.v_heat_face_el[face_idx],
      ])

    vals = eval_transport(jnp.array(0.0))
    dvals = jax.jacfwd(eval_transport)(jnp.array(0.0))
    self.assertTrue(np.all(np.isfinite(vals)))
    self.assertTrue(np.all(np.isfinite(dvals)))
    self.assertGreater(float(vals[0]), 0.0)
    # Unlike the legacy 1/grad(T) form, diagonal chi stays O(1) while
    # off-diagonal flux flows through v_heat.
    self.assertBetween(float(vals[1]), 0.0, 10.0)
    self.assertGreater(abs(float(vals[3])), 0.0)

  def test_angioni_sauter_pure_diagonal_T_e_has_zero_v_heat_el(self):
    _, geo, core_profiles = (
        self._get_reference_runtime_params_geo_and_core_profiles()
    )
    flat_n = dataclasses.replace(
        core_profiles.kinetic.n_e,
        value=jnp.full_like(geo.rho_norm, 1e20),
        right_face_constraint=jnp.array(1e20),
    )
    flat_T_i = dataclasses.replace(
        core_profiles.kinetic.T_i,
        value=jnp.full_like(geo.rho_norm, 5.0),
        right_face_constraint=jnp.array(5.0),
    )
    zero_psidot = dataclasses.replace(
        core_profiles.psidot,
        value=jnp.zeros_like(geo.rho_norm),
        right_face_constraint=jnp.array(0.0),
        right_face_grad_constraint=None,
    )
    cp = dataclasses.replace(
        core_profiles,
        kinetic=dataclasses.replace(
            core_profiles.kinetic, n_e=flat_n, n_i=flat_n, T_i=flat_T_i
        ),
        psidot=zero_psidot,
    )
    inter = formulas.compute_neoclassical_intermediates(
        geo, cp, fast_ions=cp.fast_ions
    )
    out = angioni_sauter._calculate_angioni_sauter_transport(
        geo, cp, inter, Phi_b_dot=0.0
    )
    self.assertIsNotNone(out.v_heat_face_el)
    np.testing.assert_allclose(out.v_heat_face_el[1:], 0.0, atol=1e-12)

if __name__ == '__main__':
  absltest.main()
