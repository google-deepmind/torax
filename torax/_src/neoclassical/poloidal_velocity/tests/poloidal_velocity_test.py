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
"""Tests for neoclassical poloidal velocity models."""

from absl.testing import absltest
import jax
import numpy as np
from torax._src.neoclassical.formulas import formulas
from torax._src.neoclassical.poloidal_velocity import kim
from torax._src.neoclassical.poloidal_velocity import runtime_params as poloidal_velocity_runtime_params
from torax._src.neoclassical.poloidal_velocity import zeros
from torax._src.test_utils import core_profile_helpers
from torax._src.torax_pydantic import config

_A_TOL = 1e-6
_R_TOL = 1e-6

# Reference values from running test code in a notebook.
_POLOIDAL_VELOCITY_EXPECTED = np.array([
    0.0,
    -5606.425487,
    -6028.352136,
    -6177.900705,
    -6462.483484,
    -6834.67384,
    -7237.426366,
    -7712.734275,
    -8206.210268,
    -8352.36854,
    -5112.832874,
])


class PoloidalVelocityTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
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
            'n_rho': 10,
        },
        'transport': {},
        'solver': {},
        'pedestal': {},
        'sources': {},
    })
    self.core_profiles, self.runtime_params, self.geo = (
        core_profile_helpers.make_initial_inputs(torax_config)
    )
    self.neoclassical_intermediates = (
        formulas.compute_neoclassical_intermediates(
            self.geo, self.core_profiles, fast_ions=()
        )
    )

  def test_calculate_poloidal_velocity_values_are_correct(self):
    poloidal_velocity = kim._calculate_poloidal_velocity(
        T_i=self.core_profiles.kinetic.T_i,
        k_neo=self.neoclassical_intermediates.k_neo,
        Z_i=self.core_profiles.ions.Z_i_face,
        B_tor=np.ones_like(self.geo.rho_face_norm),
        B_total_squared=np.ones_like(self.geo.rho_face_norm),
        geo=self.geo,
    )
    np.testing.assert_allclose(
        _POLOIDAL_VELOCITY_EXPECTED,
        poloidal_velocity.poloidal_velocity_face,
        atol=_A_TOL,
        rtol=_R_TOL,
    )

    np.testing.assert_allclose(
        poloidal_velocity.poloidal_velocity.value,
        0.5
        * (_POLOIDAL_VELOCITY_EXPECTED[:-1] + _POLOIDAL_VELOCITY_EXPECTED[1:]),
        rtol=_R_TOL,
    )

  def test_kim_model_produces_expected_shapes_and_non_zero_velocity(self):
    model = kim.KimModel()
    output = model.calculate_poloidal_velocity(
        poloidal_velocity_runtime_params.RuntimeParams(),
        self.geo,
        self.core_profiles,
        self.neoclassical_intermediates,
    )
    self.assertEqual(
        output.poloidal_velocity.value.shape, self.geo.rho_norm.shape
    )
    self.assertEqual(
        output.poloidal_velocity_face.shape,
        self.geo.rho_face_norm.shape,
    )
    self.assertTrue(np.any(np.abs(output.poloidal_velocity_face) > 0.0))
    zeros_output = zeros.ZerosModel().calculate_poloidal_velocity(
        poloidal_velocity_runtime_params.RuntimeParams(),
        self.geo,
        self.core_profiles,
        self.neoclassical_intermediates,
    )
    self.assertEqual(
        jax.tree.structure(output), jax.tree.structure(zeros_output)
    )

  def test_zeros_model_returns_zero_poloidal_velocity(self):
    model = zeros.ZerosModel()
    output = model.calculate_poloidal_velocity(
        poloidal_velocity_runtime_params.RuntimeParams(),
        self.geo,
        self.core_profiles,
        self.neoclassical_intermediates,
    )
    np.testing.assert_allclose(
        output.poloidal_velocity.value, np.zeros_like(self.geo.rho_norm)
    )
    np.testing.assert_allclose(
        output.poloidal_velocity_face,
        np.zeros_like(self.geo.rho_face_norm),
    )


if __name__ == '__main__':
  absltest.main()
