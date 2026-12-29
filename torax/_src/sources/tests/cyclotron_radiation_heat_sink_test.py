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
from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from torax._src.sources import cyclotron_radiation_heat_sink
from torax._src.sources.tests import test_lib
from torax._src.test_utils import core_profile_helpers
from torax._src.test_utils import default_configs
from torax._src.torax_pydantic import config


class CyclotronRadiationHeatSinkTest(test_lib.SingleProfileSourceTestCase):
  """Unit tests for CyclotronRadiationHeatSink."""

  source_name = (
      cyclotron_radiation_heat_sink.CyclotronRadiationHeatSink.SOURCE_ID
  )
  source_config_class = (
      cyclotron_radiation_heat_sink.CyclotronRadiationHeatSinkConfig
  )

  @parameterized.product(
      alpha_expected=[0.5, 1.5, 2.5, 3.5, 4.5, 5.5],
      beta=[0.5, 1.5, 2.5, 3.5, 4.5, 5.5],
      profile_edge_value=[0.3, 1.0],
      profile_core_multiplier=[5.0, 10.0],
  )
  def test_alpha_closed_form(
      self,
      alpha_expected,
      beta,
      profile_edge_value,
      profile_core_multiplier,
  ):
    """Test _alpha_closed_form in cyclotron_radiation_heat_sink."""

    rho_norm = jnp.linspace(0.0, 1.0, 25)
    profile_data = (
        profile_core_multiplier * (1 - rho_norm**beta) ** alpha_expected
        + profile_edge_value
    )

    alpha_closed_form_jitted = jax.jit(
        cyclotron_radiation_heat_sink._alpha_closed_form
    )

    # Calculate alpha with closed form formula.
    alpha = alpha_closed_form_jitted(
        beta=beta,
        rho_norm=rho_norm,
        profile_data=profile_data,
        profile_edge_value=profile_edge_value,
    )

    # Check that alpha is as expected
    np.testing.assert_allclose(alpha, alpha_expected, atol=1e-3)

  @parameterized.product(
      alpha=[0.5, 1.5, 2.5, 3.5, 4.5, 5.5],
      beta=[0.5, 1.5, 2.5, 3.5, 4.5, 5.5],
      profile_edge_value=[0.3, 1.0],
      profile_core_multiplier=[5.0, 10.0],
      beta_scan_parameters=[(0.5, 8, 32), (0.4, 6, 16)],
  )
  def test_solve_alpha_t_beta_t_grid_search(
      self,
      alpha,
      beta,
      profile_edge_value,
      profile_core_multiplier,
      beta_scan_parameters,
  ):
    """Test _solve_alpha_t_beta_t_grid_search in cyclotron_radiation_heat_sink."""

    beta_trials = jnp.linspace(
        beta_scan_parameters[0],
        beta_scan_parameters[1],
        beta_scan_parameters[2],
    )
    beta_expected = beta_trials[jnp.argmin(jnp.abs(beta_trials - beta))]

    rho_norm = jnp.linspace(0.0, 1.0, 25)
    profile_data = (
        profile_core_multiplier * (1 - rho_norm**beta) ** alpha
        + profile_edge_value
    )

    solve_alpha_t_beta_t_grid_search_jitted = jax.jit(
        cyclotron_radiation_heat_sink._solve_alpha_t_beta_t_grid_search,
        static_argnames=["beta_scan_parameters"],
    )

    # Calculate alpha with closed form formula.
    _, beta_grid_search = solve_alpha_t_beta_t_grid_search_jitted(
        rho_norm=rho_norm,
        te_data=profile_data,
        beta_scan_parameters=beta_scan_parameters,
    )

    # Check that beta is as expected
    np.testing.assert_allclose(beta_grid_search, beta_expected, atol=1e-7)

  @parameterized.named_parameters(
      dict(
          testcase_name="hollow_te_with_cold_edge",
          te_profile={0.0: 1.0, 0.9: 4.0, 1.0: 0.1},
          ne_profile={0.0: 1.5e20, 1.0: 0.8e20},
      ),
      dict(
          testcase_name="inverted_te_and_ne",
          te_profile={0.0: 1.0, 1.0: 5.0},
          ne_profile={0.0: 0.5e20, 1.0: 4.0e20},
      ),
      dict(
          testcase_name="flat_te_and_ne",
          te_profile={0.0: 2.0, 1.0: 2.0},
          ne_profile={0.0: 1.5e20, 1.0: 1.5e20},
      ),
  )
  def test_cyclotron_radiation_albajar_with_inverted_profiles(
      self,
      te_profile,
      ne_profile,
  ):
    config_dict = default_configs.get_default_config_dict()
    config_dict["sources"] = {
        cyclotron_radiation_heat_sink.CyclotronRadiationHeatSink.SOURCE_ID: {}
    }
    config_dict["profile_conditions"] = {
        "I_p": 15e6,
        "I_p_source": "profile_conditions",
        "psi_source": "j",
        "T_e": {0.0: te_profile},
        "n_e": {0.0: ne_profile},
        "n_e_bar_is_f_GW": False,
        "normalize_n_e": False,
    }
    torax_config = config.ToraxConfig.from_dict(config_dict)
    core_profiles, runtime_params, geo = (
        core_profile_helpers.make_initial_inputs(torax_config)
    )
    alpha_n = cyclotron_radiation_heat_sink._alpha_closed_form(
        beta=2.0,
        rho_norm=geo.rho_face_norm,
        profile_data=core_profiles.kinetic.n_e.face_value() / 1e20,
        profile_edge_value=0.0,
    )
    alpha_t, _ = (
        cyclotron_radiation_heat_sink._solve_alpha_t_beta_t_grid_search(
            rho_norm=geo.rho_face_norm,
            te_data=core_profiles.kinetic.T_e.face_value(),
            beta_scan_parameters=(0.5, 8.0, 32),
        )
    )
    self.assertGreaterEqual(float(alpha_n), 0.0)
    self.assertGreaterEqual(float(alpha_t), 0.0)
    source = cyclotron_radiation_heat_sink.CyclotronRadiationHeatSink()
    output, _ = source.get_value(
        runtime_params=runtime_params,
        geo=geo,
        solver_profiles=core_profiles,
        source_state=source.initial_state(runtime_params),
    )
    q_cycl = output.power_density_e
    assert q_cycl is not None
    self.assertFalse(np.any(np.isnan(q_cycl)))  # pyrefly: ignore[no-matching-overload]
    self.assertTrue(np.all(np.isfinite(q_cycl)))  # pyrefly: ignore[no-matching-overload]
    self.assertTrue(np.all(q_cycl <= 0.0))

  def test_alpha_closed_form_jvp_with_zero_beta_tangent_is_finite(self):
    rho_norm = jnp.linspace(0.0, 1.0, 21)
    te_peaked = 5.0 * (1.0 - rho_norm**1.5) ** 2.0 + 0.2

    def alpha_fn(te_profile, beta):
      return cyclotron_radiation_heat_sink._alpha_closed_form(
          beta=beta,
          rho_norm=rho_norm,
          profile_data=te_profile,
          profile_edge_value=te_profile[-1],
      )

    _, jvp_val = jax.jvp(
        alpha_fn,
        (te_peaked, jnp.asarray(0.5)),
        (jnp.ones_like(te_peaked), jnp.asarray(0.0)),
    )
    self.assertTrue(bool(jnp.isfinite(jvp_val)))

  @parameterized.named_parameters(
      ("peaked", lambda r: 5.0 * (1.0 - r**1.5) ** 2.0 + 0.2),
      ("hollow", lambda r: 1.0 + 0.5 * r - 0.8 * r**4),
  )
  def test_grid_search_ad_is_finite(self, profile_fn):
    rho_norm = jnp.linspace(0.0, 1.0, 21)
    profile = profile_fn(rho_norm)

    def best_alpha(te_profile):
      alpha_t, _ = (
          cyclotron_radiation_heat_sink._solve_alpha_t_beta_t_grid_search(
              rho_norm=rho_norm,
              te_data=te_profile,
              beta_scan_parameters=(0.5, 8.0, 32),
          )
      )
      return alpha_t

    _, jvp_val = jax.jvp(best_alpha, (profile,), (jnp.ones_like(profile),))
    grad_val = jax.grad(best_alpha)(profile)
    self.assertTrue(bool(jnp.isfinite(jvp_val)))
    self.assertTrue(bool(jnp.all(jnp.isfinite(grad_val))))


if __name__ == "__main__":
  absltest.main()
