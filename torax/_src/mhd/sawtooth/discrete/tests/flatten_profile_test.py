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

from collections.abc import Callable
import dataclasses
import functools

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import numpy as jnp
import numpy as np
from torax._src import array_typing
from torax._src import math_utils
from torax._src.core_profiles import initialization
from torax._src.fvm import cell_variable
from torax._src.geometry import base as geometry_base
from torax._src.geometry import chease
from torax._src.geometry import circular_geometry
from torax._src.mhd.sawtooth.discrete import flatten_profile
from torax._src.physics import psi_calculations

_NRHO = 20  # Define grid size for tests


class FlattenProfileTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.geo = (
        circular_geometry.CircularConfig(n_rho=_NRHO)
        .build_runtime_params(0.0)
        .geometry
    )

  def _create_profile(
      self, values: array_typing.Array
  ) -> cell_variable.CellVariable:
    """Helper to create a CellVariable for testing."""
    return cell_variable.CellVariable(
        value=jnp.array(values),
        face_centers=self.geo.rho_face_norm,
        left_face_grad_constraint=jnp.array(0.0),
        left_face_constraint=None,
        right_face_grad_constraint=None,
        right_face_constraint=jnp.array(values[-1]),
    )

  def _get_redistribution_mask(
      self, rho_norm_mixing: float
  ) -> array_typing.BoolVector:
    """Helper to create a redistribution mask for testing."""
    idx_mixing = np.searchsorted(
        self.geo.rho_norm, rho_norm_mixing, side='left'
    )
    indices = np.arange(self.geo.rho_norm.shape[0])
    return jnp.asarray(indices < idx_mixing)

  # pylint: disable=g-unreachable-test-method
  def _check_conservation_within_mixing_radius(
      self,
      profile_before: array_typing.FloatVector,
      profile_after: array_typing.FloatVector,
      rho_norm_mixing: float,
      rtol: float = 1e-6,
  ):
    """Checks volume integral conservation within the mixing radius."""
    rho_norm = self.geo.rho_norm
    idx_mixing = jnp.searchsorted(rho_norm, rho_norm_mixing)
    redistribution_mask = jnp.arange(rho_norm.shape[0]) < idx_mixing

    integrand_before_masked = jnp.where(
        redistribution_mask, profile_before, 0.0
    )
    integral_before = math_utils.volume_integration(
        integrand_before_masked, self.geo
    )

    integrand_after_masked = jnp.where(redistribution_mask, profile_after, 0.0)
    integral_after = math_utils.volume_integration(
        integrand_after_masked, self.geo
    )

    np.testing.assert_allclose(
        integral_before,
        integral_after,
        rtol=rtol,
        err_msg='Integral conservation within mixing radius failed',
    )

  def _check_total_conservation(
      self,
      profile_before: array_typing.FloatVector,
      profile_after: array_typing.FloatVector,
      rtol: float = 1e-6,
  ):
    """Checks total volume integral conservation."""

    integral_before = math_utils.volume_integration(profile_before, self.geo)

    integral_after = math_utils.volume_integration(profile_after, self.geo)

    np.testing.assert_allclose(
        integral_before,
        integral_after,
        rtol=rtol,
        err_msg='Integral conservation failed',
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='monotonic_rising_profile_flattening=1.01',
          rho_norm_q1=0.3,
          rho_norm_mixing=0.5,
          flatten_factor=1.01,
          initial_values=1.0 + 4.0 * np.linspace(0, 1, _NRHO) ** 2,
      ),
      dict(
          testcase_name='monotonic_falling_profile_flattening=1.01',
          rho_norm_q1=0.3,
          rho_norm_mixing=0.5,
          flatten_factor=1.01,
          initial_values=5.0 - 4.0 * np.linspace(0, 1, _NRHO) ** 2,
      ),
      dict(
          testcase_name='monotonic_falling_profile_flattening=1.0',
          rho_norm_q1=0.3,
          rho_norm_mixing=0.5,
          flatten_factor=1.0,
          initial_values=5.0 - 4.0 * np.linspace(0, 1, _NRHO) ** 2,
      ),
      dict(
          testcase_name='hollow_profile_c=1.01',
          rho_norm_q1=0.4,
          rho_norm_mixing=0.6,
          flatten_factor=1.01,
          initial_values=2.0
          - 1.5 * np.exp(-(((np.linspace(0, 1, _NRHO) - 0.2) / 0.1) ** 2)),
      ),
      dict(
          testcase_name='q1_near_axis_c=1.01',
          rho_norm_q1=0.08,  # Close to axis
          rho_norm_mixing=0.2,
          flatten_factor=1.01,
          initial_values=5.0 - 4.0 * np.linspace(0, 1, _NRHO) ** 2,
      ),
      dict(
          testcase_name='mix_near_edge_c=1.01',
          rho_norm_q1=0.5,
          rho_norm_mixing=0.98,  # Close to edge
          flatten_factor=1.01,
          initial_values=5.0 - 4.0 * np.linspace(0, 1, _NRHO) ** 2,
      ),
      dict(
          testcase_name='large_flatten_factor',
          rho_norm_q1=0.3,
          rho_norm_mixing=0.5,
          flatten_factor=1.2,
          initial_values=5.0 - 4.0 * np.linspace(0, 1, _NRHO) ** 2,
      ),
      dict(
          testcase_name='mix_equals_q1',
          rho_norm_q1=0.4,
          rho_norm_mixing=0.4,
          flatten_factor=1.01,
          initial_values=5.0 - 4.0 * np.linspace(0, 1, _NRHO) ** 2,
      ),
  )
  def test_flatten_profile_logic_and_conservation(
      self,
      rho_norm_q1: float,
      rho_norm_mixing: float,
      flatten_factor: float,
      initial_values: np.ndarray,
  ):
    initial_profile = self._create_profile(initial_values)

    redistribution_mask = self._get_redistribution_mask(rho_norm_mixing)

    flattened_profile = flatten_profile.flatten_density_profile(
        rho_norm_q1=jnp.array(rho_norm_q1),
        rho_norm_mixing=jnp.array(rho_norm_mixing),
        redistribution_mask=jnp.array(redistribution_mask),
        flattening_factor=jnp.array(flatten_factor),
        original_density_profile=initial_profile,
        geo=self.geo,
    )

    # Basic verifications
    self.assertIsInstance(flattened_profile, cell_variable.CellVariable)
    self.assertEqual(flattened_profile.value.shape, initial_profile.value.shape)
    self.assertEqual(flattened_profile.value.shape, initial_profile.value.shape)
    self.assertFalse(
        np.allclose(initial_profile.value, flattened_profile.value)
    )

    with self.subTest('conservation_within_mixing_radius'):
      self._check_conservation_within_mixing_radius(
          initial_profile.value, flattened_profile.value, rho_norm_mixing
      )

    with self.subTest('total_conservation'):
      self._check_total_conservation(
          initial_profile.value, flattened_profile.value
      )

    # Detailed checks on profile shape
    rho_norm = self.geo.rho_norm
    idx_mixing = np.searchsorted(rho_norm, rho_norm_mixing)
    val_after = flattened_profile.value

    with self.subTest('outer_region_unchanged'):
      if idx_mixing < _NRHO:
        np.testing.assert_allclose(
            val_after[idx_mixing:],
            initial_profile.value[idx_mixing:],
            err_msg='Profile changed outside mixing radius',
        )

  # With rho_norm_q1 beyond the last cell center, the mixing radius clamps to
  # the last cell center and the last cell lies outside the mixing zone.
  @parameterized.parameters(0.99, 1.0)
  def test_density_conserved_when_q1_beyond_last_cell(self, rho_norm_q1: float):
    initial_profile = self._create_profile(
        5.0 - 4.0 * np.linspace(0, 1, _NRHO) ** 2
    )
    rho_norm_mixing = float(self.geo.rho_norm[-1])
    flattened_profile = flatten_profile.flatten_density_profile(
        rho_norm_q1=jnp.array(rho_norm_q1),
        rho_norm_mixing=jnp.array(rho_norm_mixing),
        redistribution_mask=self._get_redistribution_mask(rho_norm_mixing),
        flattening_factor=jnp.array(1.01),
        original_density_profile=initial_profile,
        geo=self.geo,
    )
    self._check_total_conservation(
        initial_profile.value, flattened_profile.value
    )

  @parameterized.named_parameters(
      dict(testcase_name='q1_equals_last_cell', rho_q1=None, rho_mix=None),
      dict(testcase_name='q1_zero_empty_mask', rho_q1=0.0, rho_mix=0.0),
      dict(testcase_name='q1_zero_active_mix', rho_q1=0.0, rho_mix=0.3),
  )
  def test_density_grad_finite_on_degenerate_zone_widths(
      self, rho_q1: float | None, rho_mix: float | None
  ):
    initial_profile = self._create_profile(
        5.0 - 4.0 * np.linspace(0, 1, _NRHO) ** 2
    )
    last_cell = float(self.geo.rho_norm[-1])
    q1_val = last_cell if rho_q1 is None else rho_q1
    mix_val = last_cell if rho_mix is None else rho_mix
    mask = self._get_redistribution_mask(mix_val)

    def loss_fn(values, q1):
      flattened = flatten_profile.flatten_density_profile(
          rho_norm_q1=q1,
          rho_norm_mixing=jnp.asarray(mix_val),
          redistribution_mask=mask,
          flattening_factor=jnp.asarray(1.01),
          original_density_profile=dataclasses.replace(
              initial_profile, value=values
          ),
          geo=self.geo,
      )
      return jnp.sum(flattened.value**2)

    grad_values, grad_q1 = jax.grad(loss_fn, argnums=(0, 1))(
        initial_profile.value, jnp.asarray(q1_val)
    )
    self.assertTrue(bool(jnp.all(jnp.isfinite(grad_values))))
    self.assertTrue(bool(jnp.isfinite(grad_q1)))

  @parameterized.named_parameters(
      dict(
          testcase_name='peaked_density_hollow_temperature',
          initial_density_values=3.0
          + 1.5 * np.exp(-((np.linspace(0, 1, _NRHO) / 0.2) ** 2)),
          initial_temperature_values=6.0
          - 3.0 * np.exp(-(((np.linspace(0, 1, _NRHO) - 0.3) / 0.15) ** 2)),
      ),
      dict(
          testcase_name='hollow_density_hollow_temperature',
          initial_density_values=3.0
          - 1.5 * np.exp(-(((np.linspace(0, 1, _NRHO) - 0.3) / 0.15) ** 2)),
          initial_temperature_values=6.0
          - 3.0 * np.exp(-(((np.linspace(0, 1, _NRHO) - 0.3) / 0.15) ** 2)),
      ),
      dict(
          testcase_name='peaked_density_peaked_temperature',
          initial_density_values=3.0
          + 1.5 * np.exp(-((np.linspace(0, 1, _NRHO) / 0.2) ** 2)),
          initial_temperature_values=6.0
          + 3.0 * np.exp(-((np.linspace(0, 1, _NRHO) / 0.2) ** 2)),
      ),
      dict(
          testcase_name='hollow_density_peaked_temperature',
          initial_density_values=3.0
          - 1.5 * np.exp(-(((np.linspace(0, 1, _NRHO) - 0.3) / 0.15) ** 2)),
          initial_temperature_values=6.0
          + 3.0 * np.exp(-((np.linspace(0, 1, _NRHO) / 0.2) ** 2)),
      ),
  )
  def test_temperature_profile_flattening_and_energy_conservation(
      self,
      initial_density_values: np.ndarray,
      initial_temperature_values: np.ndarray,
  ):
    initial_density_profile = self._create_profile(initial_density_values)
    initial_temperature_profile = self._create_profile(
        initial_temperature_values
    )
    rho_norm_q1 = 0.3
    rho_norm_mixing = 0.5
    flatten_factor = 1.01

    redistribution_mask = self._get_redistribution_mask(rho_norm_mixing)

    flattened_density_profile = flatten_profile.flatten_density_profile(
        rho_norm_q1=jnp.array(rho_norm_q1),
        rho_norm_mixing=jnp.array(rho_norm_mixing),
        redistribution_mask=jnp.array(redistribution_mask),
        flattening_factor=jnp.array(flatten_factor),
        original_density_profile=initial_density_profile,
        geo=self.geo,
    )

    flattened_temperature_profile = flatten_profile.flatten_temperature_profile(
        rho_norm_q1=jnp.array(rho_norm_q1),
        rho_norm_mixing=jnp.array(rho_norm_mixing),
        redistribution_mask=redistribution_mask,
        flattening_factor=jnp.array(flatten_factor),
        original_temperature_profile=initial_temperature_profile,
        original_density_profile=initial_density_profile,
        flattened_density_profile=flattened_density_profile,
        geo=self.geo,
    )

    initial_pressure_profile = self._create_profile(
        initial_temperature_profile.value * initial_density_profile.value
    )
    flattened_pressure_profile = self._create_profile(
        flattened_temperature_profile.value * flattened_density_profile.value
    )

    with self.subTest('conservation_within_mixing_radius'):
      self._check_conservation_within_mixing_radius(
          initial_pressure_profile.value,
          flattened_pressure_profile.value,
          rho_norm_mixing,
      )

    with self.subTest('total_conservation'):
      self._check_total_conservation(
          initial_pressure_profile.value, flattened_pressure_profile.value
      )

  # pylint: disable=invalid-name
  @parameterized.named_parameters(
      dict(
          testcase_name='circular_uniform_grid_ip_bc',
          geo_config_factory=functools.partial(
              circular_geometry.CircularConfig,
              face_centers=np.linspace(0.0, 1.0, _NRHO + 1),
          ),
          use_v_loop_bc=False,
      ),
      dict(
          testcase_name='circular_non_uniform_grid_ip_bc',
          geo_config_factory=functools.partial(
              circular_geometry.CircularConfig,
              face_centers=1.0 - (1.0 - np.linspace(0.0, 1.0, 26)) ** 1.5,
          ),
          use_v_loop_bc=False,
      ),
      dict(
          testcase_name='circular_non_uniform_grid_v_loop_bc',
          geo_config_factory=functools.partial(
              circular_geometry.CircularConfig,
              face_centers=1.0 - (1.0 - np.linspace(0.0, 1.0, 26)) ** 1.5,
          ),
          use_v_loop_bc=True,
      ),
      dict(
          testcase_name='chease_uniform_grid_ip_bc',
          geo_config_factory=functools.partial(
              chease.CheaseConfig,
              geometry_file='iterhybrid.mat2cols',
              face_centers=np.linspace(0.0, 1.0, _NRHO + 1),
          ),
          use_v_loop_bc=False,
      ),
      dict(
          testcase_name='chease_non_uniform_grid_v_loop_bc',
          geo_config_factory=functools.partial(
              chease.CheaseConfig,
              geometry_file='iterhybrid.mat2cols',
              face_centers=1.0 - (1.0 - np.linspace(0.0, 1.0, 26)) ** 1.5,
          ),
          use_v_loop_bc=True,
      ),
  )
  def test_flatten_current_profile(
      self,
      geo_config_factory: Callable[[], geometry_base.GeometryConfigBase],
      use_v_loop_bc: bool,
  ):
    """Tests current conservation and outer-region invariance on a q=1 grid."""
    geo = geo_config_factory().build_runtime_params(0.0).geometry
    I_p = 15e6  # A
    j_shape = (1.0 - geo.rho_norm**2) ** 2
    j_toroidal = (
        j_shape
        * I_p
        / jax.scipy.integrate.trapezoid(j_shape * geo.spr, geo.rho_norm)
    )
    j_hires = np.interp(geo.rho_hires_norm, geo.rho_norm, j_toroidal)
    original_psi = initialization.update_psi_from_j(
        I_p, geo, j_hires, use_v_loop_lcfs_boundary_condition=use_v_loop_bc  # pyrefly: ignore[bad-argument-type]
    )
    original_j, _, original_I_p_face = psi_calculations.calc_j_toroidal_total(
        geo, original_psi, min_rho_norm=0.01
    )
    original_q = psi_calculations.calc_q_face(geo, original_psi)

    rho_norm_q1 = float(np.interp(1.0, original_q, geo.rho_face_norm))
    rho_norm_mixing = rho_norm_q1 * 1.2
    idx_mixing = int(
        np.searchsorted(geo.rho_norm, rho_norm_mixing, side='left')
    )
    self.assertGreater(idx_mixing, 0)
    self.assertLess(idx_mixing, geo.rho_norm.shape[0])
    redistribution_mask = jnp.arange(geo.rho_norm.shape[0]) < idx_mixing

    redistributed_psi = flatten_profile.flatten_current_profile(
        rho_norm_q1=jnp.asarray(rho_norm_q1),
        rho_norm_mixing=jnp.asarray(rho_norm_mixing),
        redistribution_mask=redistribution_mask,
        flattening_factor=jnp.asarray(1.001),
        original_psi_profile=original_psi,
        original_j_toroidal_total_profile=original_j,
        geo=geo,
    )
    redistributed_j, _, redistributed_I_p_face = (
        psi_calculations.calc_j_toroidal_total(
            geo, redistributed_psi, min_rho_norm=0.01
        )
    )
    redistributed_q = psi_calculations.calc_q_face(geo, redistributed_psi)

    self.assertGreater(redistributed_q[0], original_q[0])
    np.testing.assert_allclose(
        math_utils.area_integration(redistributed_j, geo),
        math_utils.area_integration(original_j, geo),
        rtol=1e-6,
    )
    np.testing.assert_array_equal(
        redistributed_psi.value[idx_mixing:],
        original_psi.value[idx_mixing:],
    )
    np.testing.assert_array_equal(
        redistributed_psi.face_value()[-1],
        original_psi.face_value()[-1],
    )
    np.testing.assert_array_equal(
        redistributed_psi.face_grad()[-1],
        original_psi.face_grad()[-1],
    )
    np.testing.assert_array_equal(
        redistributed_I_p_face[idx_mixing:],
        original_I_p_face[idx_mixing:],
    )
    np.testing.assert_array_equal(
        redistributed_j[idx_mixing:],
        original_j[idx_mixing:],
    )

    # Low-conductivity edge psidot must stay unchanged outside mixing radius.
    sigma = 1e7 * (1.0 - 0.99 * geo.rho_norm**2) ** 1.5
    psi_sources = jnp.zeros_like(geo.rho_norm)
    psidot_before = psi_calculations.calculate_psidot_from_psi_sources(
        psi_sources=psi_sources,
        sigma=sigma,
        psi=original_psi,
        geo=geo,
        phi_b_dot=jnp.asarray(0.0),
    )
    psidot_after = psi_calculations.calculate_psidot_from_psi_sources(
        psi_sources=psi_sources,
        sigma=sigma,
        psi=redistributed_psi,
        geo=geo,
        phi_b_dot=jnp.asarray(0.0),
    )
    np.testing.assert_array_equal(
        psidot_after[idx_mixing:],
        psidot_before[idx_mixing:],
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='flatten_factor_1_0',
          flatten_factor=1.0,
      ),
      dict(
          testcase_name='flatten_factor_1_1',
          flatten_factor=1.1,
      ),
  )
  def test_positive_profile_redistribution_with_hollow_profile(
      self,
      flatten_factor: float,
  ):
    rho_norm_q1 = 0.4
    rho_norm_mixing = 0.6
    redistribution_mask = self._get_redistribution_mask(rho_norm_mixing)

    rho_norm = self.geo.rho_norm
    # Initial peaked density and temperature profiles
    n0 = 1.0 - 0.2 * (rho_norm**2)
    t0 = 5.0 - 4.0 * (rho_norm**2)
    a_bump = 3.0
    # Mimic a pellet injection density bump and corresponding temperature drop.
    dn = a_bump * jnp.exp(-((rho_norm - 0.30) ** 2) / (2 * 0.10**2))
    n_hollow = n0 + dn
    t_hollow = t0 * n0 / n_hollow

    cv_n_hol = self._create_profile(n_hollow)
    cv_t_hol = self._create_profile(t_hollow)

    flattened_density_profile = flatten_profile.flatten_density_profile(
        rho_norm_q1=jnp.array(rho_norm_q1),
        rho_norm_mixing=jnp.array(rho_norm_mixing),
        redistribution_mask=jnp.array(redistribution_mask),
        flattening_factor=jnp.array(flatten_factor),
        original_density_profile=cv_n_hol,
        geo=self.geo,
    )

    flattened_temperature_profile = flatten_profile.flatten_temperature_profile(
        rho_norm_q1=jnp.array(rho_norm_q1),
        rho_norm_mixing=jnp.array(rho_norm_mixing),
        redistribution_mask=redistribution_mask,
        flattening_factor=jnp.array(flatten_factor),
        original_temperature_profile=cv_t_hol,
        original_density_profile=cv_n_hol,
        flattened_density_profile=flattened_density_profile,
        geo=self.geo,
    )

    self.assertGreater(
        float(jnp.min(flattened_temperature_profile.value)),
        0.0,
        msg=(
            'Expected sawtooth redistribution to produce positive'
            ' temperature on a hollow profile'
        ),
    )

    initial_pressure = jnp.asarray(cv_t_hol.value * cv_n_hol.value)
    new_pressure = jnp.asarray(
        flattened_temperature_profile.value * flattened_density_profile.value
    )
    with self.subTest('conservation_within_mixing_radius'):
      self._check_conservation_within_mixing_radius(
          initial_pressure,
          new_pressure,
          rho_norm_mixing,
      )
    with self.subTest('total_conservation'):
      self._check_total_conservation(
          initial_pressure,
          new_pressure,
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='flat_core',
          flatten_factor=1.0,
      ),
      dict(
          testcase_name='peaked_core',
          flatten_factor=1.1,
      ),
  )
  def test_gradient_smoothness_at_boundaries(
      self,
      flatten_factor: float,
  ):
    """Tests gradient smoothness at q=1 and mixing radius boundaries.

    Uses a high-resolution grid for accurate numerical gradient estimates.
    The smoothstep core shape and cubic Hermite mixing spline guarantee:
    - Zero gradient at the q=1 surface.
    - Gradient matching the original profile at the mixing radius.
    """
    rho_norm_q1 = 0.3
    rho_norm_mixing = 0.5
    n_rho_hires = 500
    geo_hires = (
        circular_geometry.CircularConfig(n_rho=n_rho_hires)
        .build_runtime_params(0.0)
        .geometry
    )
    rho_norm = geo_hires.rho_norm
    initial_values = 5.0 - 4.0 * rho_norm**2

    profile = cell_variable.CellVariable(
        value=jnp.array(initial_values),
        face_centers=geo_hires.rho_face_norm,
        left_face_grad_constraint=jnp.array(0.0),
        left_face_constraint=None,
        right_face_grad_constraint=None,
        right_face_constraint=jnp.array(initial_values[-1]),
    )
    n_rho = rho_norm.shape[0]

    # Clamp mixing_radius to ensure at least one cell in the mixing zone,
    # mirroring simple_redistribution.py.
    idx_first_mixing_cell = np.searchsorted(rho_norm, rho_norm_q1, side='right')
    min_mixing_radius = float(
        rho_norm[min(idx_first_mixing_cell + 1, n_rho - 1)]
    )
    rho_norm_mixing = max(rho_norm_mixing, min_mixing_radius)
    idx_mixing = int(np.searchsorted(rho_norm, rho_norm_mixing, side='left'))
    redistribution_mask = jnp.arange(n_rho) < idx_mixing
    profile_val = jnp.asarray(profile.value)

    new_profile = flatten_profile._redistribute_profile(
        rho_norm_q1=jnp.array(rho_norm_q1),
        rho_norm_mixing=jnp.array(rho_norm_mixing),
        redistribution_mask=redistribution_mask,
        flattening_factor=jnp.array(flatten_factor),
        original_profile=profile_val,
        geo=geo_hires,
        pre_crash_weight=geo_hires.vpr,
        post_crash_weight=geo_hires.vpr,
    )

    grad_new = jnp.gradient(new_profile, rho_norm)
    grad_orig = jnp.gradient(profile_val, rho_norm)

    # Find the cell centers closest to the continuous boundary locations.
    idx_q1 = int(np.searchsorted(rho_norm, rho_norm_q1, side='left'))
    idx_mix = min(idx_mixing, n_rho - 1)
    grad_at_q1 = grad_new[idx_q1]
    grad_at_mixing = grad_new[idx_mix]
    grad_orig_at_mixing = grad_orig[idx_mix]

    # Tolerances account for O(h) central-difference artifacts at zone
    # boundaries where the second derivative is discontinuous.
    with self.subTest('zero_gradient_at_q1'):
      np.testing.assert_allclose(
          grad_at_q1,
          0.0,
          atol=0.08,
          err_msg='Gradient at q=1 surface should be approximately zero.',
      )

    with self.subTest('gradient_matching_at_mixing_radius'):
      np.testing.assert_allclose(
          grad_at_mixing,
          grad_orig_at_mixing,
          rtol=0.002,
          err_msg=(
              'Gradient at mixing radius should match original profile'
              ' gradient.'
          ),
      )


if __name__ == '__main__':
  absltest.main()
