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
# pylint: disable=invalid-name

import dataclasses
from typing import Literal

from absl.testing import absltest
from absl.testing import parameterized
import chex
import jax
from jax import numpy as jnp
import numpy as np
import pydantic
from torax._src import jax_utils
from torax._src.config import build_runtime_params
from torax._src.fvm import cell_variable
from torax._src.geometry import circular_geometry
from torax._src.mhd.sawtooth import continuous_sawtooth
from torax._src.mhd.sawtooth import runtime_params as sawtooth_runtime_params
from torax._src.orchestration import jit_run_loop
from torax._src.orchestration import step_function
from torax._src.physics import psi_calculations
from torax._src.sources import core_sources
from torax._src.test_utils import default_configs
from torax._src.torax_pydantic import config as torax_config_lib
from torax._src.torax_pydantic import interpolated_param_1d


def _make_runtime_params(
    *,
    q_target: float = 1.0,
    q_width: float = 0.02,
    q_clamping_gain: float = 15.0,
    chi_e_sawtooth: float = 2.0,
    chi_i_sawtooth: float = 2.0,
    D_e_sawtooth: float = 0.5,
    mixing_radius_multiplier: float = 1.3,
    mixing_width: float = 0.05,
) -> sawtooth_runtime_params.ContinuousSawtoothRuntimeParams:
  return sawtooth_runtime_params.ContinuousSawtoothRuntimeParams(
      q_target=jnp.asarray(q_target),
      q_width=jnp.asarray(q_width),
      q_clamping_gain=jnp.asarray(q_clamping_gain),
      chi_e_sawtooth=jnp.asarray(chi_e_sawtooth),
      chi_i_sawtooth=jnp.asarray(chi_i_sawtooth),
      D_e_sawtooth=jnp.asarray(D_e_sawtooth),
      mixing_radius_multiplier=jnp.asarray(mixing_radius_multiplier),
      mixing_width=jnp.asarray(mixing_width),
  )


def _make_sawtooth_dict(
    model_name: Literal['anomalous_resistivity', 'anomalous_psi_diffusion'] = (
        'anomalous_resistivity'
    ),
    **model_kwargs: float,
) -> dict[str, object]:
  return {
      'sawtooth_type': 'continuous',
      'model': {
          'model_name': model_name,
          'chi_e_sawtooth': 2.0,
          'chi_i_sawtooth': 2.0,
          'D_e_sawtooth': 0.5,
          'mixing_radius_multiplier': 1.3,
          **model_kwargs,
      },
  }


def _make_continuous_config(
    model_name: Literal['anomalous_resistivity', 'anomalous_psi_diffusion'] = (
        'anomalous_resistivity'
    ),
    **model_kwargs: float,
) -> continuous_sawtooth.ContinuousSawtoothConfig:
  return continuous_sawtooth.ContinuousSawtoothConfig.from_dict(
      _make_sawtooth_dict(model_name, **model_kwargs)
  )


class ContinuousSawtoothTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.geo = (
        circular_geometry.CircularConfig(n_rho=25)
        .build_runtime_params(0.0)
        .geometry
    )

  def test_softplus_q_multiplier_activates_below_target_without_saturation(
      self,
  ):
    q_target = jnp.asarray(1.0)
    q_width = jnp.asarray(0.02)
    gain = jnp.asarray(15.0)
    q = jnp.array([0.4, 0.9, 1.0, 1.8])
    mult = continuous_sawtooth.softplus_q_multiplier(q, q_target, q_width, gain)
    # Far above q_target: relaxes to 1.0.
    np.testing.assert_allclose(float(mult[3]), 1.0, atol=1e-6)
    # Exactly at q_target: M = 1 + g * q_width * ln(2).
    np.testing.assert_allclose(
        float(mult[2]), 1.0 + 15.0 * 0.02 * np.log(2.0), rtol=1e-6
    )
    # Well below q_target: matches linear ramp 1 + g * (q_target - q) with slope
    # dM/dq = -g (and -g / 2 at q_target).
    np.testing.assert_allclose(float(mult[0]), 1.0 + 15.0 * 0.6, rtol=1e-5)
    self.assertGreater(float(mult[1]), 2.0)
    dm_dq = jax.grad(
        lambda q_val: continuous_sawtooth.softplus_q_multiplier(
            q_val, q_target, q_width, gain
        )
    )
    np.testing.assert_allclose(float(dm_dq(jnp.asarray(0.4))), -15.0, rtol=1e-5)
    np.testing.assert_allclose(float(dm_dq(jnp.asarray(1.0))), -7.5, rtol=1e-5)

  def test_smooth_kinetic_transport_all_below_target_saturates_envelope(self):
    params = _make_runtime_params(mixing_radius_multiplier=1.0)
    ones = jnp.ones_like(self.geo.rho_face_norm)
    q_flat = jnp.full_like(self.geo.rho_face_norm, 0.7)
    transport = continuous_sawtooth.compute_smooth_kinetic_transport(
        params, self.geo, q_flat, ones
    )
    self.assertGreater(float(transport.chi_face_el[0]), 1.99)

  def test_smooth_kinetic_transport_continuous_across_flat_axis_crossing(self):
    params = _make_runtime_params()
    ones = jnp.ones_like(self.geo.rho_face_norm)

    def _chi_axis(q0: jax.Array) -> jax.Array:
      # Match psi_calculations.calc_q_face where q_face[0] == q_face[1].
      q_face = q0 + 3.0 * self.geo.rho_face_norm**2
      q_face = q_face.at[0].set(q_face[1])
      out = continuous_sawtooth.compute_smooth_kinetic_transport(
          params, self.geo, q_face, ones
      )
      return out.chi_face_el[0]

    # Crossing q_face[0] == q_face[1] = q_target must not jump discontinuously.
    chi_above = float(_chi_axis(jnp.asarray(1.0005)))
    chi_below = float(_chi_axis(jnp.asarray(0.9995)))
    self.assertLess(abs(chi_below - chi_above), 0.1)
    grad_at_crossing = float(jax.grad(_chi_axis)(jnp.asarray(1.0)))
    self.assertTrue(np.isfinite(grad_at_crossing))
    self.assertLess(grad_at_crossing, 0.0)

  @parameterized.named_parameters(
      dict(testcase_name='high_q', q0=1.8, edge_delta=2.0, atol=1e-12),
      dict(
          # q_face=1.05 yields q_driven = 1.05 / M(1.05) ~ 1.026, keeping the
          # sharpened sigmoid tail below 0.5% of chi_e_sawtooth = 2.0.
          testcase_name='marginal_q_above_target',
          q0=1.05,
          edge_delta=1.5,
          atol=1e-2,
      ),
  )
  def test_smooth_kinetic_transport_inactive_above_target(
      self, q0: float, edge_delta: float, atol: float
  ):
    params = _make_runtime_params()
    q_face = q0 + edge_delta * self.geo.rho_face_norm**2
    mult = continuous_sawtooth.softplus_q_multiplier(
        q_face, params.q_target, params.q_width, params.q_clamping_gain
    )
    transport = continuous_sawtooth.compute_smooth_kinetic_transport(
        params, self.geo, q_face, mult
    )
    np.testing.assert_allclose(transport.chi_face_el, 0.0, atol=atol)
    np.testing.assert_allclose(transport.chi_face_ion, 0.0, atol=atol)
    np.testing.assert_allclose(transport.d_face_el, 0.0, atol=atol)
    np.testing.assert_allclose(transport.v_face_el, 0.0, atol=1e-12)

  def test_smooth_kinetic_transport_grad_smoothness_over_q0_sweep(self):
    params = _make_runtime_params()
    ones = jnp.ones_like(self.geo.rho_face_norm)

    def _chi_integral(q0: jax.Array) -> jax.Array:
      q_face = q0 + 3.0 * self.geo.rho_face_norm**2
      transport = continuous_sawtooth.compute_smooth_kinetic_transport(
          params, self.geo, q_face, ones
      )
      chi_cell = 0.5 * (transport.chi_face_el[:-1] + transport.chi_face_el[1:])
      return jnp.sum(chi_cell * self.geo.drho_norm)

    grad_fn = jax.jit(jax.grad(_chi_integral))
    q0_vals = np.linspace(0.55, 0.75, 41)
    grads = np.array([float(grad_fn(jnp.asarray(q0))) for q0 in q0_vals])
    self.assertTrue(bool(np.all(np.isfinite(grads))))
    self.assertTrue(bool(np.all(grads < 0.0)))
    # Normalize by analytical d(rho_norm_q1)/dq0 ~ -1 / sqrt(1 - q0) to measure
    # grid-crossing staircasing ripple directly.
    normalized = grads * np.sqrt(1.0 - q0_vals)
    ripple = float(np.max(np.abs(normalized)) / np.min(np.abs(normalized)))
    self.assertLess(ripple, 1.25)

  def test_smooth_kinetic_transport_invariant_to_q_clamping_gain(self):
    q_driven = 0.5 + 3.5 * self.geo.rho_face_norm**2
    q_width = 0.02

    def _solve_clamped_q(gain: float) -> jax.Array:
      lo = jnp.full_like(q_driven, 0.01)
      hi = jnp.full_like(q_driven, 5.0)
      for _ in range(50):
        mid = 0.5 * (lo + hi)
        m_val = continuous_sawtooth.softplus_q_multiplier(
            mid, jnp.asarray(1.0), jnp.asarray(q_width), jnp.asarray(gain)
        )
        hi = jnp.where(mid > q_driven * m_val, mid, hi)
        lo = jnp.where(mid <= q_driven * m_val, mid, lo)
      return 0.5 * (lo + hi)

    chi_profiles = []
    for gain in (5.0, 15.0, 50.0, 100.0):
      params = _make_runtime_params(q_width=q_width, q_clamping_gain=gain)
      q_clamped = _solve_clamped_q(gain)
      mult = continuous_sawtooth.softplus_q_multiplier(
          q_clamped, params.q_target, params.q_width, params.q_clamping_gain
      )
      transport = continuous_sawtooth.compute_smooth_kinetic_transport(
          params, self.geo, q_clamped, mult
      )
      chi_profiles.append(np.asarray(transport.chi_face_el))

    for chi_e in chi_profiles:
      self.assertGreater(float(chi_e[0]), 1.9)
    np.testing.assert_allclose(chi_profiles[0], chi_profiles[-1], atol=0.15)

  @parameterized.named_parameters(
      dict(testcase_name='missing_chi_e', drop_field='chi_e_sawtooth'),
      dict(testcase_name='missing_chi_i', drop_field='chi_i_sawtooth'),
      dict(testcase_name='missing_d_e', drop_field='D_e_sawtooth'),
      dict(
          testcase_name='missing_mixing_radius_multiplier',
          drop_field='mixing_radius_multiplier',
      ),
  )
  def test_missing_required_field_raises(self, drop_field: str):
    kwargs = {
        'chi_e_sawtooth': 2.0,
        'chi_i_sawtooth': 2.0,
        'D_e_sawtooth': 0.5,
        'mixing_radius_multiplier': 1.3,
    }
    del kwargs[drop_field]
    with self.assertRaises(pydantic.ValidationError):
      continuous_sawtooth.AnomalousResistivityConfig(**kwargs)

  def test_anomalous_resistivity_reduces_core_sigma_and_activates_transport(
      self,
  ):
    cfg = _make_continuous_config('anomalous_resistivity', chi_i_sawtooth=3.0)
    q_face = 0.7 + (0.3 / 0.35**2) * self.geo.rho_face_norm**2
    out = cfg.build_models()(cfg.build_runtime_params(0.0), self.geo, q_face)

    self.assertIsInstance(out, continuous_sawtooth.AnomalousResistivityOutputs)
    assert isinstance(out, continuous_sawtooth.AnomalousResistivityOutputs)
    self.assertLess(float(out.sigma_multiplier_cell[0]), 0.25)
    np.testing.assert_allclose(
        float(out.sigma_multiplier_cell[-1]), 1.0, atol=1e-6
    )
    self.assertGreater(float(out.transport.chi_face_el[0]), 1.8)
    self.assertGreater(float(out.transport.chi_face_ion[0]), 2.7)
    self.assertGreater(float(out.transport.d_face_el[0]), 0.45)
    np.testing.assert_allclose(
        float(out.transport.chi_face_el[-1]), 0.0, atol=1e-3
    )

  def test_anomalous_psi_diffusion_increases_core_d_psi_and_pins_lcfs(self):
    cfg = _make_continuous_config('anomalous_psi_diffusion', q_width=0.1)
    # Even with very low q_edge near q_target, LCFS face multiplier stays 1.0.
    q_face = jnp.linspace(0.6, 1.05, self.geo.rho_face_norm.shape[0])
    out = cfg.build_models()(cfg.build_runtime_params(0.0), self.geo, q_face)

    self.assertIsInstance(out, continuous_sawtooth.AnomalousPsiDiffusionOutputs)
    assert isinstance(out, continuous_sawtooth.AnomalousPsiDiffusionOutputs)
    self.assertGreater(float(out.psi_diffusivity_multiplier_face[0]), 5.0)
    np.testing.assert_allclose(
        float(out.psi_diffusivity_multiplier_face[-1]), 1.0, atol=1e-12
    )
    self.assertGreater(float(out.transport.chi_face_el[0]), 1.8)

  @parameterized.named_parameters(
      dict(
          testcase_name='anomalous_resistivity',
          model_name='anomalous_resistivity',
      ),
      dict(
          testcase_name='anomalous_psi_diffusion',
          model_name='anomalous_psi_diffusion',
      ),
  )
  def test_evolve_current_false_preserves_psi_modifiers(
      self,
      model_name: Literal['anomalous_resistivity', 'anomalous_psi_diffusion'],
  ):
    cfg = _make_continuous_config(model_name, chi_i_sawtooth=3.0)
    q_face = 0.7 + (0.3 / 0.35**2) * self.geo.rho_face_norm**2
    out = cfg.build_models()(
        cfg.build_runtime_params(0.0), self.geo, q_face, evolve_current=False
    )
    if model_name == 'anomalous_resistivity':
      self.assertIsInstance(
          out, continuous_sawtooth.AnomalousResistivityOutputs
      )
      assert isinstance(out, continuous_sawtooth.AnomalousResistivityOutputs)
      np.testing.assert_allclose(out.sigma_multiplier_cell, 1.0, atol=1e-12)
      np.testing.assert_allclose(out.sigma_multiplier_face, 1.0, atol=1e-12)
    else:
      self.assertIsInstance(
          out, continuous_sawtooth.AnomalousPsiDiffusionOutputs
      )
      assert isinstance(out, continuous_sawtooth.AnomalousPsiDiffusionOutputs)
      np.testing.assert_allclose(
          out.psi_diffusivity_multiplier_face, 1.0, atol=1e-12
      )
    self.assertGreater(float(out.transport.chi_face_el[0]), 1.8)

  @parameterized.named_parameters(
      dict(
          testcase_name='anomalous_resistivity',
          model_name='anomalous_resistivity',
      ),
      dict(
          testcase_name='anomalous_psi_diffusion',
          model_name='anomalous_psi_diffusion',
      ),
  )
  def test_differentiable_wrt_q_and_runtime_params(
      self,
      model_name: Literal['anomalous_resistivity', 'anomalous_psi_diffusion'],
  ):
    cfg = _make_continuous_config(model_name)
    model = cfg.build_models()
    base_params = cfg.build_runtime_params(0.0)

    def _loss(q0: jax.Array, q_target: jax.Array, chi_e: jax.Array):
      q_face = q0 + 2.5 * self.geo.rho_face_norm**2
      params = dataclasses.replace(
          base_params, q_target=q_target, chi_e_sawtooth=chi_e
      )
      out = model(params, self.geo, q_face)
      if isinstance(out, continuous_sawtooth.AnomalousResistivityOutputs):
        psi_term = jnp.sum(out.sigma_multiplier_cell)
      else:
        assert isinstance(out, continuous_sawtooth.AnomalousPsiDiffusionOutputs)
        psi_term = jnp.sum(out.psi_diffusivity_multiplier_face)
      return psi_term + jnp.sum(out.transport.chi_face_el)

    args = (jnp.array(0.85), jnp.array(1.0), jnp.array(2.0))
    grads = jax.grad(_loss, argnums=(0, 1, 2))(*args)
    is_f64 = jax_utils.get_dtype() == jnp.float64
    eps = 1e-5 if is_f64 else 1e-3
    rtol = 1e-4 if is_f64 else 5e-2
    for idx, grad_ad in enumerate(grads):
      plus = tuple(a + (eps if i == idx else 0.0) for i, a in enumerate(args))
      minus = tuple(a - (eps if i == idx else 0.0) for i, a in enumerate(args))
      grad_fd = (_loss(*plus) - _loss(*minus)) / (2.0 * eps)
      self.assertTrue(bool(jnp.isfinite(grad_ad)))
      np.testing.assert_allclose(float(grad_ad), float(grad_fd), rtol=rtol)

  def test_j_parallel_anomalous_psi_diffusion_matches_psidot_operator(self):
    psi = cell_variable.CellVariable(
        value=0.5 * self.geo.rho_norm**2,
        face_centers=self.geo.rho_face_norm,
        right_face_grad_constraint=jnp.array(1.0),
    )
    q_face = 0.7 + (0.3 / 0.4**2) * self.geo.rho_face_norm**2
    sigma = jnp.full_like(self.geo.rho_norm, 1e7)

    resistivity_cfg = _make_continuous_config('anomalous_resistivity')
    resistivity_out = resistivity_cfg.build_models()(
        resistivity_cfg.build_runtime_params(0.0), self.geo, q_face
    )
    self.assertNotIsInstance(
        resistivity_out, continuous_sawtooth.AnomalousPsiDiffusionOutputs
    )

    psi_diff_cfg = _make_continuous_config('anomalous_psi_diffusion')
    psi_diff_out = psi_diff_cfg.build_models()(
        psi_diff_cfg.build_runtime_params(0.0), self.geo, q_face
    )
    self.assertIsInstance(
        psi_diff_out, continuous_sawtooth.AnomalousPsiDiffusionOutputs
    )
    assert isinstance(
        psi_diff_out, continuous_sawtooth.AnomalousPsiDiffusionOutputs
    )
    j_psi_diff = psi_calculations.calculate_j_parallel_anomalous_psi_diffusion(
        psi, self.geo, psi_diff_out.psi_diffusivity_multiplier_face
    )
    self.assertLess(float(j_psi_diff[0]), 0.0)
    self.assertGreater(float(jnp.max(j_psi_diff)), 0.0)

    psidot_via_diff = psi_calculations.calculate_psidot_from_psi_sources(
        psi_sources=jnp.zeros_like(self.geo.rho_norm),
        sigma=sigma,
        psi=psi,
        geo=self.geo,
        phi_b_dot=jnp.array(0.0),
        psi_diffusivity_multiplier_face=(
            psi_diff_out.psi_diffusivity_multiplier_face
        ),
    )
    psidot_via_source = psi_calculations.calculate_psidot_from_psi_sources(
        psi_sources=core_sources.j_parallel_to_psi_source(j_psi_diff, self.geo),
        sigma=sigma,
        psi=psi,
        geo=self.geo,
        phi_b_dot=jnp.array(0.0),
    )
    rtol = 1e-12 if jax_utils.get_dtype() == jnp.float64 else 1e-4
    np.testing.assert_allclose(psidot_via_diff, psidot_via_source, rtol=rtol)


def _make_low_q0_config_dict(
    sawtooth_config: dict[str, object],
    *,
    solver_type: Literal['newton_raphson', 'linear'],
) -> dict[str, object]:
  """Builds a fast circular-geometry config where q0 drops below 1."""
  cfg = default_configs.get_default_config_dict()
  cfg['profile_conditions'] = {
      'I_p': 15e6,
      'I_p_source': 'profile_conditions',
      'psi_source': 'j',
      'current_profile_nu': 3.0,
      'T_i': {0.0: {0.0: 10.0, 1.0: 1.0}},
      'T_i_right_bc': 1.0,
      'T_e': {0.0: {0.0: 10.0, 1.0: 1.0}},
      'T_e_right_bc': 1.0,
      'n_e_right_bc': 0.2e20,
      'n_e': {0.0: {0.0: 1.0e20, 1.0: 0.2e20}},
  }
  cfg['numerics'] = {
      'evolve_ion_heat': True,
      'evolve_electron_heat': True,
      'evolve_current': True,
      'evolve_density': False,
      'current_diffusion_time_reduction_factor': 200.0,
  }
  cfg['time_step_calculator'] = {
      'calculator_type': 'fixed',
      't_final': 0.4,
      'dt': 0.2,
  }
  cfg['geometry'] = {'model_name': 'circular', 'n_rho': 12}
  cfg['transport'] = {
      'core_transport_models': {
          'prescribed': {
              'model_name': 'prescribed',
              'chi_i': 1.0,
              'chi_e': 1.0,
          }
      }
  }
  cfg['sources'] = {
      'ohmic': {},
      'generic_heat': {
          'P_total': 20e6,
          'gaussian_location': 0.0,
          'gaussian_width': 0.25,
      },
  }
  if solver_type == 'newton_raphson':
    cfg['solver'] = {
        'solver_type': 'newton_raphson',
        'residual_coarse_tol': 1e-8,
    }
  else:
    cfg['solver'] = {
        'solver_type': 'linear',
        'use_fixed_point': True,
        'n_fixed_point_iterations': 8,
    }
  cfg['mhd'] = {'sawtooth': sawtooth_config}
  return cfg


class ContinuousSawtoothSimulationTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name='newton_anomalous_psi_diffusion',
          model_name='anomalous_psi_diffusion',
          solver_type='newton_raphson',
      ),
      dict(
          testcase_name='linear_anomalous_resistivity',
          model_name='anomalous_resistivity',
          solver_type='linear',
      ),
  )
  def test_end_to_end_jax_grad_through_simulation(
      self,
      model_name: Literal['anomalous_resistivity', 'anomalous_psi_diffusion'],
      solver_type: Literal['newton_raphson', 'linear'],
  ):
    torax_cfg = torax_config_lib.ToraxConfig.from_dict(
        _make_low_q0_config_dict(
            sawtooth_config=_make_sawtooth_dict(
                model_name, q_clamping_gain=10.0
            ),
            solver_type=solver_type,
        )
    )
    models = torax_cfg.build_models()
    runtime_params_provider = (
        build_runtime_params.RuntimeParamsProvider.from_config(torax_cfg)
    )
    step_fn = step_function.SimulationStepFn(
        solver=torax_cfg.solver.build_solver(models=models),
        time_step_calculator=(
            torax_cfg.time_step_calculator.build_time_step_calculator()
        ),
        runtime_params_provider=runtime_params_provider,
    )

    @jax.jit
    def loss_fn(q_target_val: jax.Array):
      overrides = runtime_params_provider.update_provider_from_mapping({
          'mhd.sawtooth.model.q_target': (
              interpolated_param_1d.TimeVaryingScalarUpdate(
                  time=jnp.array([0.0]), value=jnp.array([q_target_val])
              )
          )
      })
      states, _, final_i = jit_run_loop.run_loop_jit(
          step_fn=step_fn,
          max_steps=10,
          runtime_params_overrides=overrides,
      )
      q_final = states.core_profiles.poloidal_flux.q_face[final_i, 0]
      te_final = states.core_profiles.kinetic.T_e.value[final_i, 0]
      error_states = states.solver_numeric_outputs.solver_error_state
      return q_final + 0.1 * te_final, (error_states, final_i)

    q_target_0 = jnp.array(1.0)
    grad_ad, aux = jax.jit(jax.grad(loss_fn, has_aux=True))(q_target_0)
    is_f64 = jax_utils.get_dtype() == jnp.float64
    eps = 1e-4
    val_p, aux_p = loss_fn(q_target_0 + eps)
    val_m, aux_m = loss_fn(q_target_0 - eps)
    grad_fd = (val_p - val_m) / (2.0 * eps)

    for error_states, final_i in (aux, aux_p, aux_m):
      chex.assert_trees_all_equal(
          error_states[: final_i + 1],
          jnp.zeros_like(error_states[: final_i + 1]),
      )
    self.assertTrue(bool(jnp.isfinite(grad_ad)))
    self.assertGreater(abs(float(grad_ad)), 1e-2)
    chex.assert_trees_all_close(grad_ad, grad_fd, rtol=1e-3 if is_f64 else 0.1)


if __name__ == '__main__':
  absltest.main()
