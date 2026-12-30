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

from typing import Final, Sequence
from absl.testing import absltest
import imas
import numpy as np
import torax
from torax._src.imas_tools.input import core_profiles as input_core_profiles
from torax._src.imas_tools.input import loader
from torax._src.imas_tools.output import core_profiles as output_core_profiles
from torax._src.orchestration import run_simulation
from torax._src.output_tools import output_keys
from torax._src.test_utils import default_configs
from torax._src.test_utils import sim_test_case
from torax._src.torax_pydantic import config

_ALL_PROFILES: Final[Sequence[str]] = (
    output_keys.T_I,
    output_keys.T_E,
    output_keys.PSI,
    output_keys.Q,
    output_keys.N_E,
)


# pylint: disable=invalid-name
class CoreProfilesTest(sim_test_case.SimTestCase):

  def test_save_profiles_to_IMAS(self):
    """Test to check that multiple time slice can be saved into an IDS."""
    config_dict = default_configs.get_fast_sim_config_dict(geometry="chease")
    config_dict["plasma_composition"] = {
        "main_ion": {"D": 0.5, "T": 0.5},
    }
    torax_config = config.ToraxConfig.from_dict(config_dict)
    state_history = torax.run_simulation(
        torax_config,
        log_timestep_info=False,
        progress_bar=False,
    )
    # Save output profiles to both core_profiles and plasma_profiles IDSs.
    post_processed_outputs = state_history.post_processed_outputs
    core_profiles = state_history.core_profiles
    core_sources = state_history.core_sources
    geometry = state_history.geometries
    times = state_history.times
    for ids_name, ids_out in (
        ("core_profiles", imas.IDSFactory().core_profiles()),
        ("plasma_profiles", imas.IDSFactory().plasma_profiles()),
    ):
      with self.subTest(ids_out=ids_name):
        filled_ids = output_core_profiles.core_profiles_to_IMAS(
            torax_config,
            post_processed_outputs,
            core_profiles,
            core_sources,
            geometry,
            times,
            ids_out,
        )
        filled_ids.validate()

  def test_b0_and_v_loop_signs_follow_imas_cocos(self):
    """Checks B0 and v_loop are sign-flipped like Ip in the written IDS."""
    config_dict = self._get_config_dict(
        "test_iterhybrid_predictor_corrector.py"
    )
    torax_config = config.ToraxConfig.from_dict(config_dict)
    (
        initial_state,
        post_processed_outputs,
        _,
    ) = run_simulation.prepare_simulation(torax_config)
    filled_ids = output_core_profiles.core_profiles_to_IMAS(
        torax_config,
        [post_processed_outputs],
        [initial_state.core_profiles],
        [initial_state.core_sources],
        [initial_state.geometry],
        [initial_state.t],  # pyrefly: ignore[bad-argument-type]
    )
    # TORAX internal convention has positive B0 and Ip. IMAS (COCOS 11/17) for
    # ITER has both negative, so that sign(q) = sign(Ip * B0) > 0.
    b0 = np.asarray(filled_ids.vacuum_toroidal_field.b0)
    ip = np.asarray(filled_ids.global_quantities.ip)
    self.assertEqual(np.sign(b0[0]), -np.sign(initial_state.geometry.B_0))
    self.assertEqual(np.sign(b0[0]), np.sign(ip[0]))
    np.testing.assert_allclose(
        np.asarray(filled_ids.global_quantities.v_loop)[0],
        -1 * initial_state.core_profiles.v_loop_lcfs,
    )

  def test_round_trip_with_IMAS_profiles(
      self,
  ):
    """Tests a round trip of TORAX simulation with IMAS IDS.

    The test:
        -Runs once with test_iterhybrid_extended_physics config,
        -Outputs the initial time slice into a core_profiles IDS,
        -Updates the initial config from the IDS profiles,
        -Runs the simulation again and compare the 2 runs.
    """
    # test_iterhybrid_extended_physics uses QLKNN, where float32 rounding
    # differences can grow over the run.
    rtol = 5e-2
    atol = 0
    # Input core_profiles reading and config loading
    config_dict = self._get_config_dict(
        "test_iterhybrid_extended_physics.py"
    )
    torax_config = config.ToraxConfig.from_dict(config_dict)
    # Run Sim
    (
        initial_state,
        post_processed_outputs,
        _,
    ) = run_simulation.prepare_simulation(torax_config)
    # Fill an IDS with the output of the simulation, from the initial time step.
    core_profiles = [initial_state.core_profiles]
    core_sources = [initial_state.core_sources]
    geometry = [initial_state.geometry]
    times = [initial_state.t]
    post_processed_outputs = [post_processed_outputs]
    filled_ids = output_core_profiles.core_profiles_to_IMAS(
        torax_config,
        post_processed_outputs,
        core_profiles,
        core_sources,
        geometry,
        times,  # pyrefly: ignore[bad-argument-type]
    )
    # Modifying the input config profiles_conditions class with the IDS filled
    # from the previous simulation. Preserve toroidal_angular_velocity since
    # core_profiles_to_IMAS does not serialize rotation.
    core_profiles_conditions = input_core_profiles.profile_conditions_from_IMAS(
        filled_ids
    )
    config_dict["profile_conditions"] = {
        **core_profiles_conditions,
        "toroidal_angular_velocity": config_dict["profile_conditions"][
            "toroidal_angular_velocity"
        ],
    }
    new_torax_config = config.ToraxConfig.from_dict(config_dict)
    ref_profiles, ref_time = self._get_refs(
        "test_iterhybrid_extended_physics.nc", _ALL_PROFILES
    )
    # Running simulation again with the new config
    imas_results = torax.run_simulation(
        new_torax_config, progress_bar=False, max_steps=len(ref_time) * 2
    )
    imas_xr = imas_results.simulation_output_to_xr()

    self.assertEqual(imas_results.sim_error, torax.SimError.NO_ERROR)

    self._check_profiles_on_time_grid(
        imas_xr,
        ref_time=ref_time,
        ref_profiles=ref_profiles,
        rtol=rtol,
        atol=atol,
    )

  def test_round_trip_IMAS_TORAX_IMAS(
      self,
  ):
    """Tests a round trip of TORAX simulation with IMAS IDS.

    The test:
        -Initializes a TORAX simulation with profiles from an IMAS IDS,
        -Outputs the initial time slice into a core_profiles IDS,
        -Compares the profiles of the TORAX output with the initial IMAS IDS
         profiles.
    """
    rtol = 1e-10
    atol = 0

    # Input core_profiles reading and config loading
    config_dict = default_configs.get_fast_sim_config_dict(
        geometry="chease", n_rho=25
    )
    # path = "core_profiles_15MA_DT_50_50_flat_top_slice.nc"
    path = "core_profiles_ddv4_iterhybrid_rampup_conditions.nc"
    initial_core_profiles = loader.load_imas_data(path, "core_profiles")
    rhon_in = initial_core_profiles.profiles_1d[0].grid.rho_tor_norm
    for i in range(len(initial_core_profiles.profiles_1d)):
      initial_core_profiles.profiles_1d[i].ion.resize(3)
      initial_core_profiles.profiles_1d[i].ion[0].name = "D"
      initial_core_profiles.profiles_1d[i].ion[1].name = "T"
      initial_core_profiles.profiles_1d[i].ion[2].name = "He"
      initial_core_profiles.profiles_1d[i].ion[0].density = (
          0.48 * initial_core_profiles.profiles_1d[i].electrons.density
      )
      initial_core_profiles.profiles_1d[i].ion[1].density = (
          0.48 * initial_core_profiles.profiles_1d[i].electrons.density
      )
      initial_core_profiles.profiles_1d[i].ion[2].density = (
          0.02 * initial_core_profiles.profiles_1d[i].electrons.density
      )
      Z_eff = 2 * 0.48 + 0.02 * 2**2
      initial_core_profiles.profiles_1d[i].zeff = np.full_like(rhon_in, Z_eff)
      initial_core_profiles.profiles_1d[i].n_i_total_over_n_e = np.sum(
          [
              initial_core_profiles.profiles_1d[i].ion[j].density
              / initial_core_profiles.profiles_1d[i].electrons.density
              for j in range(3)
          ],
          axis=0,
      )

    # Modifying the input config profiles_conditions class
    core_profiles_conditions = input_core_profiles.profile_conditions_from_IMAS(
        initial_core_profiles,
        t_initial=0.0,
    )
    plasma_composition = input_core_profiles.plasma_composition_from_IMAS(
        initial_core_profiles,
        t_initial=0.0,
        main_ions_symbols=["D", "T"],
    )
    config_dict["profile_conditions"] = core_profiles_conditions
    config_dict["plasma_composition"] = plasma_composition

    # Init sim from config
    torax_config = config.ToraxConfig.from_dict(config_dict)
    (
        initial_state,
        post_processed_outputs,
        _,
    ) = run_simulation.prepare_simulation(torax_config)

    # Fill an IDS with the output of the simulation, from the initial time step.
    core_profiles = [initial_state.core_profiles]
    core_sources = [initial_state.core_sources]
    geometry = [initial_state.geometry]
    times = [initial_state.t]
    post_processed_outputs = [post_processed_outputs]
    torax_output_core_profiles_ids = output_core_profiles.core_profiles_to_IMAS(
        torax_config,
        post_processed_outputs,
        core_profiles,
        core_sources,
        geometry,
        times,  # pyrefly: ignore[bad-argument-type]
    )
    rhon_out = torax_output_core_profiles_ids.profiles_1d[0].grid.rho_tor_norm
    np.testing.assert_allclose(
        initial_core_profiles.profiles_1d[0].n_i_total_over_n_e,
        np.interp(
            rhon_in,
            rhon_out,
            torax_output_core_profiles_ids.profiles_1d[0].n_i_total_over_n_e,
        ),
        rtol=rtol,
        atol=atol,
        err_msg="Inconstent n_i_total_over_n_e",
    )
    np.testing.assert_allclose(
        initial_core_profiles.profiles_1d[0].zeff,
        np.interp(
            rhon_in,
            rhon_out,
            torax_output_core_profiles_ids.profiles_1d[0].zeff,
        ),
        rtol=rtol,
        atol=atol,
        err_msg="Inconsistent Zeff",
    )


if __name__ == "__main__":
  absltest.main()
