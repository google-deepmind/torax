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
from torax._src.torax_pydantic import config

_ALL_PROFILES: Final[Sequence[str]] = (
    output_keys.T_I,
    output_keys.T_E,
    output_keys.PSI,
    output_keys.Q,
    output_keys.N_E,
    output_keys.Z_EFF,
    output_keys.N_IMPURITY_TOTAL,
    output_keys.J_PARALLEL_BOOTSTRAP,
)


# pylint: disable=invalid-name
class CoreProfilesTest(absltest.TestCase):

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

  def test_round_trip_with_IMAS_profiles(self):
    """Verifies IMAS profile and composition round-tripping on a 4-PDE run."""
    config_dict = default_configs.get_fast_sim_config_dict(
        geometry="chease", n_rho=15
    )
    config_dict["numerics"] = {
        "evolve_ion_heat": True,
        "evolve_electron_heat": True,
        "evolve_current": True,
        "evolve_density": True,
    }
    config_dict["plasma_composition"] = {
        "main_ion": {"D": 0.5, "T": 0.5},
        "impurity": {
            "impurity_mode": "n_e_ratios",
            "species": {"Ne": 0.01, "W": 1e-5},
        },
    }
    config_dict["profile_conditions"].update({
        "psi_source": "geometry",
        "n_e_bar_is_f_GW": True,
        "normalize_n_e": True,
        "n_e_bar": 0.8,
    })
    config_dict["neoclassical"] = {
        "bootstrap_current": {},
    }
    config_dict["sources"].update({
        "ohmic": {},
        "ei_exchange": {},
        "generic_current": {
            "fraction_of_total_current": 0.2,
            "gaussian_width": 0.05,
            "gaussian_location": 0.4,
        },
        "generic_particle": {
            "S_total": 2.0e20,
            "deposition_location": 0.3,
            "particle_width": 0.25,
        },
    })
    config_dict["pedestal"] = {
        "structure_model": {
            "model_name": "set_T_top_n_top",
            "T_i_top": 4.5,
            "T_e_top": 4.5,
            "n_e_top": 0.62e20,
            "rho_norm_top": 0.9,
        },
    }
    torax_config = config.ToraxConfig.from_dict(config_dict)
    ref_results = torax.run_simulation(
        torax_config,
        log_timestep_info=False,
        progress_bar=False,
    )
    self.assertIs(ref_results.sim_error, torax.SimError.NO_ERROR)

    filled_ids = output_core_profiles.core_profiles_to_IMAS(
        torax_config,
        ref_results.post_processed_outputs[:1],
        ref_results.core_profiles[:1],
        ref_results.core_sources[:1],
        ref_results.geometries[:1],
        ref_results.times[:1],
    )
    filled_ids.validate()
    config_dict["profile_conditions"] = (
        input_core_profiles.profile_conditions_from_IMAS(filled_ids)
    )
    config_dict["plasma_composition"] = (
        input_core_profiles.plasma_composition_from_IMAS(
            filled_ids,
            main_ions_symbols=["D", "T"],
        )
    )
    new_torax_config = config.ToraxConfig.from_dict(config_dict)
    imas_results = torax.run_simulation(
        new_torax_config,
        log_timestep_info=False,
        progress_bar=False,
    )
    self.assertIs(imas_results.sim_error, torax.SimError.NO_ERROR)

    ref_xr = ref_results.simulation_output_to_xr()
    imas_xr = imas_results.simulation_output_to_xr()
    np.testing.assert_allclose(imas_xr.time.values, ref_xr.time.values)
    ref_profiles = ref_xr.children[output_keys.PROFILES].dataset
    imas_profiles = imas_xr.children[output_keys.PROFILES].dataset
    for profile_name in _ALL_PROFILES:
      np.testing.assert_allclose(
          imas_profiles[profile_name].to_numpy(),
          ref_profiles[profile_name].to_numpy(),
          rtol=1e-9,
          atol=0,
          err_msg=f"Mismatch for {profile_name}",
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
