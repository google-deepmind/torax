# Copyright 2025 DeepMind Technologies Limited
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
"""Tests for the rotation module."""

from absl.testing import absltest
import jax
import jax.numpy as jnp
import numpy as np
from torax._src.fvm import cell_variable
from torax._src.geometry import circular_geometry
from torax._src.physics import rotation
from torax._src.test_utils import core_profile_helpers


# pylint: disable=invalid-name
class RotationTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.geo = (
        circular_geometry.CircularConfig(n_rho=10, a_minor=1.0)
        .build_runtime_params(0.0)
        .geometry
    )

  def test_calculate_rotation_shapes_are_correct(self):
    rotation_output = rotation.calculate_rotation(
        psi=core_profile_helpers.make_constant_core_profile(
            geo=self.geo, value=1.0
        ),
        n_i=core_profile_helpers.make_constant_core_profile(self.geo, 1.0),
        Z_i_face=np.ones_like(self.geo.rho_face_norm),
        toroidal_angular_velocity=core_profile_helpers.make_constant_core_profile(
            self.geo, 0.0
        ),
        poloidal_velocity=core_profile_helpers.make_constant_core_profile(
            self.geo, 0.0
        ),
        pressure_total_i=core_profile_helpers.make_constant_core_profile(
            geo=self.geo, value=1.0
        ),
        geo=self.geo,
    )
    self.assertEqual(rotation_output.v_ExB.shape, self.geo.rho_face_norm.shape)
    self.assertEqual(
        rotation_output.Er.shape, self.geo.rho_face_norm.shape
    )

  def test_electric_field_is_zero_for_zero_velocities_and_constant_pressure(
      self,
  ):
    Er, _, _ = rotation._calculate_radial_electric_field(
        pressure_total_i=core_profile_helpers.make_constant_core_profile(
            geo=self.geo, value=1.0
        ),
        toroidal_angular_velocity=core_profile_helpers.make_constant_core_profile(
            self.geo, 0.0
        ),
        poloidal_velocity=core_profile_helpers.make_constant_core_profile(
            self.geo, 0.0
        ),
        n_i=core_profile_helpers.make_constant_core_profile(self.geo, 1e19),
        Z_i_face=1.0,
        B_pol_face=np.ones_like(self.geo.rho_face_norm),
        B_tor_face=np.ones_like(self.geo.rho_face_norm),
        geo=self.geo,
    )
    np.testing.assert_allclose(
        Er, np.zeros_like(self.geo.rho_face_norm), atol=1e-12
    )

  def test_electric_field_sign_for_toroidal_velocity(self):
    _, _, Er_tor_face = rotation._calculate_radial_electric_field(
        pressure_total_i=core_profile_helpers.make_constant_core_profile(
            geo=self.geo, value=1.0
        ),
        toroidal_angular_velocity=core_profile_helpers.make_constant_core_profile(
            self.geo, 1.0
        ),
        poloidal_velocity=core_profile_helpers.make_constant_core_profile(
            self.geo, 0.0
        ),
        n_i=core_profile_helpers.make_constant_core_profile(self.geo, 1.0),
        Z_i_face=1.0,
        B_pol_face=np.ones_like(self.geo.rho_face_norm),
        B_tor_face=np.ones_like(self.geo.rho_face_norm),
        geo=self.geo,
    )
    np.testing.assert_allclose(Er_tor_face, self.geo.R_major_profile_face)

  def test_electric_field_sign_for_poloidal_velocity(self):
    _, Er_pol_face, _ = rotation._calculate_radial_electric_field(
        pressure_total_i=core_profile_helpers.make_constant_core_profile(
            geo=self.geo, value=1.0
        ),
        toroidal_angular_velocity=core_profile_helpers.make_constant_core_profile(
            self.geo, 0.0
        ),
        poloidal_velocity=core_profile_helpers.make_constant_core_profile(
            self.geo, 1.0
        ),
        n_i=core_profile_helpers.make_constant_core_profile(self.geo, 1.0),
        Z_i_face=1.0,
        B_pol_face=np.ones_like(self.geo.rho_face_norm),
        B_tor_face=np.full_like(self.geo.rho_face_norm, 2.0),
        geo=self.geo,
    )
    np.testing.assert_allclose(
        Er_pol_face, np.full_like(self.geo.rho_face_norm, -2.0)
    )

  def test_electric_field_is_not_zero_for_non_constant_pressure(self):
    """Test that radial electric field is not zero for non-zero poloidal velocity."""
    Er, _, _ = rotation._calculate_radial_electric_field(
        pressure_total_i=cell_variable.CellVariable(
            value=np.linspace(1.0, 2.0, self.geo.rho_norm.size),
            face_centers=self.geo.rho_face_norm,
        ),
        toroidal_angular_velocity=core_profile_helpers.make_constant_core_profile(
            self.geo, 0.0
        ),
        poloidal_velocity=core_profile_helpers.make_constant_core_profile(
            self.geo, 0.0
        ),
        n_i=core_profile_helpers.make_constant_core_profile(self.geo, 1.0),
        Z_i_face=1.0,
        B_pol_face=np.ones_like(self.geo.rho_face_norm),
        B_tor_face=np.ones_like(self.geo.rho_face_norm),
        geo=self.geo,
    )
    self.assertTrue(np.any(np.abs(Er) > 1e-12))

  def test_v_ExB_is_sum_of_components(self):
    rotation_output = rotation.calculate_rotation(
        psi=cell_variable.CellVariable(
            value=np.linspace(0.1, 1.0, self.geo.rho_norm.size) ** 2,
            face_centers=self.geo.rho_face_norm,
        ),
        n_i=core_profile_helpers.make_constant_core_profile(self.geo, 1.0),
        Z_i_face=np.ones_like(self.geo.rho_face_norm),
        toroidal_angular_velocity=cell_variable.CellVariable(
            value=np.linspace(2.0, 1.0, self.geo.rho_norm.size),
            face_centers=self.geo.rho_face_norm,
        ),
        poloidal_velocity=core_profile_helpers.make_constant_core_profile(
            self.geo, 0.0
        ),
        pressure_total_i=cell_variable.CellVariable(
            value=np.linspace(2.0, 1.0, self.geo.rho_norm.size),
            face_centers=self.geo.rho_face_norm,
        ),
        geo=self.geo,
    )
    np.testing.assert_allclose(
        rotation_output.v_ExB,
        rotation_output.v_ExB_poloidal_and_pressure
        + rotation_output.v_ExB_toroidal,
    )

  def test_v_ExB_is_zero_for_zero_electric_field(self):
    """Test that v_ExB is zero for zero electric field."""
    v_ExB = rotation._calculate_v_ExB(
        Er=np.zeros_like(self.geo.rho_face_norm),
        B_total_face=np.ones_like(self.geo.rho_face_norm),
    )
    # v_ExB should be zero when Er is zero.
    np.testing.assert_allclose(
        v_ExB, np.zeros_like(self.geo.rho_face_norm), atol=1e-12
    )

  def test_v_ExB_is_not_zero_for_non_zero_electric_field(self):
    """Test that v_ExB is not zero for non-zero electric field."""
    v_ExB = rotation._calculate_v_ExB(
        Er=np.ones_like(self.geo.rho_face_norm),
        B_total_face=np.ones_like(self.geo.rho_face_norm),
    )
    # v_ExB should not be zero when Er is non-zero.
    self.assertTrue(np.any(np.abs(v_ExB) > 1e-12))

  def test_calculate_rotation_jvp_is_finite_on_axis(self):
    base_psi = jnp.linspace(0.1, 1.0, self.geo.rho_norm.size) ** 2

    def fn(scale):
      return rotation.calculate_rotation(
          psi=cell_variable.CellVariable(
              value=base_psi * scale,
              face_centers=self.geo.rho_face_norm,
          ),
          n_i=core_profile_helpers.make_constant_core_profile(self.geo, 1.0),
          Z_i_face=jnp.ones_like(self.geo.rho_face_norm),
          toroidal_angular_velocity=(
              core_profile_helpers.make_constant_core_profile(self.geo, 0.0)
          ),
          poloidal_velocity=core_profile_helpers.make_constant_core_profile(
              self.geo, 0.0
          ),
          pressure_total_i=core_profile_helpers.make_constant_core_profile(
              self.geo, 1.0
          ),
          geo=self.geo,
      ).v_ExB

    _, dv_ExB = jax.jvp(fn, (jnp.array(1.0),), (jnp.array(1.0),))
    self.assertTrue(np.all(np.isfinite(dv_ExB)))

  def test_calculate_rotation_two_point_mask_isolates_ibc_cliff(self):
    # Non-uniform grid (refined near edge) where a 3-point face_grad stencil at
    # the IBC boundary face would otherwise sample into the steep pedestal.
    linear = np.linspace(0.0, 1.0, 21)
    face_centers = 1.0 - (1.0 - linear) ** 1.5
    geo = (
        circular_geometry.CircularConfig(face_centers=face_centers, a_minor=1.0)
        .build_runtime_params(0.0)
        .geometry
    )
    ibc_start = 15
    two_point_mask = jnp.zeros(geo.rho_face_norm.shape, dtype=bool)
    two_point_mask = two_point_mask.at[ibc_start:-1].set(True)

    base_p = jnp.asarray(1e5 * (1.0 - geo.rho_norm))
    steep_p = base_p.at[ibc_start + 1 :].set(1e3)

    def _run_er(pressure_vals):
      return rotation.calculate_rotation(
          psi=core_profile_helpers.make_constant_core_profile(geo, 1.0),
          n_i=core_profile_helpers.make_constant_core_profile(geo, 1e20),
          Z_i_face=jnp.ones_like(geo.rho_face_norm),
          toroidal_angular_velocity=(
              core_profile_helpers.make_constant_core_profile(geo, 0.0)
          ),
          poloidal_velocity=core_profile_helpers.make_constant_core_profile(
              geo, 0.0
          ),
          pressure_total_i=cell_variable.CellVariable(
              value=pressure_vals,
              face_centers=geo.rho_face_norm,
              right_face_constraint=jnp.array(1e3),
              right_face_grad_constraint=None,
          ),
          geo=geo,
          two_point_mask=two_point_mask,
      ).Er

    er_base = _run_er(base_p)
    er_steep = _run_er(steep_p)
    np.testing.assert_allclose(
        er_steep[: ibc_start + 1], er_base[: ibc_start + 1], rtol=1e-12
    )

  def test_calculate_face_gradient_linear_and_ibc_isolation(self):
    r_mid_face = jnp.asarray(1.0 - (1.0 - np.linspace(0.0, 1.0, 21)) ** 1.5)
    slope = 3.5
    linear_vals = 2.0 + slope * r_mid_face
    ibc_face = 15
    two_point_mask = (
        jnp.zeros_like(r_mid_face, dtype=bool).at[ibc_face:-1].set(True)
    )

    grad_linear = rotation.calculate_face_gradient(
        linear_vals, r_mid_face, two_point_mask=two_point_mask
    )
    np.testing.assert_allclose(grad_linear[0], 0.0, atol=1e-12)
    np.testing.assert_allclose(
        grad_linear[1:], jnp.full(r_mid_face.size - 1, slope), rtol=1e-12
    )

    perturbed = linear_vals.at[ibc_face + 1 :].set(1e6)
    grad_perturbed = rotation.calculate_face_gradient(
        perturbed, r_mid_face, two_point_mask=two_point_mask
    )
    np.testing.assert_allclose(
        grad_perturbed[: ibc_face + 1],
        grad_linear[: ibc_face + 1],
        rtol=1e-12,
    )


if __name__ == "__main__":
  absltest.main()
