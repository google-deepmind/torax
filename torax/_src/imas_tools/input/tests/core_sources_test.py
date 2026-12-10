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
import pathlib

from absl.testing import absltest
import imas
import numpy as np
import torax
from torax._src.imas_tools.input import core_sources
from torax._src.imas_tools.input import loader
from torax._src.sources import core_sources as core_sources_lib
from torax._src.test_utils import default_configs
from torax._src.torax_pydantic import config

# pylint: disable=invalid-name


class CoreSourcesTest(absltest.TestCase):

  def test_combine_same_type_sources(self):
    """Tests the addition method of SourceCollection when receiving an already existing source."""
    # Generates dummy profiles for 2 ec sources.
    time = np.array([0.0, 1.0])
    rho_norm = np.array([0.0, 0.5, 1.0])
    ec1_heat = np.array([[100.0, 100.0, 100.0], [100.0, 100.0, 100.0]])
    ec1_curr = np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
    ec2_heat = np.array([[50.0, 50.0, 50.0], [50.0, 50.0, 50.0]])
    ec2_curr = np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])

    ecrh_populated_outputs = (
        core_sources_lib.PopulatedSourceOutput.POWER_DENSITY_E,
        core_sources_lib.PopulatedSourceOutput.J_PARALLEL,
    )
    profiles1 = {
        core_sources_lib.PopulatedSourceOutput.POWER_DENSITY_E: ec1_heat,
        core_sources_lib.PopulatedSourceOutput.J_PARALLEL: ec1_curr,
    }
    profiles2 = {
        core_sources_lib.PopulatedSourceOutput.POWER_DENSITY_E: ec2_heat,
        core_sources_lib.PopulatedSourceOutput.J_PARALLEL: ec2_curr,
    }
    ec1 = core_sources._SourceProfiles(
        time=time,  # pyrefly: ignore[bad-argument-type]
        rho_norm=rho_norm,  # pyrefly: ignore[bad-argument-type]
        populated_outputs=ecrh_populated_outputs,
        profiles=profiles1,  # pyrefly: ignore[bad-argument-type]
    )
    ec2 = core_sources._SourceProfiles(
        time=time,  # pyrefly: ignore[bad-argument-type]
        rho_norm=rho_norm,  # pyrefly: ignore[bad-argument-type]
        populated_outputs=ecrh_populated_outputs,
        profiles=profiles2,  # pyrefly: ignore[bad-argument-type]
    )
    collection = core_sources._SourceCollection()
    collection.add("ecrh", ec1)
    # Adding another ecrh source should trigger the combine method.
    collection.add("ecrh", ec2)

    # Checks the output is properly built.
    result_dict = collection.to_dict()
    ecrh_data = result_dict["ecrh"]["prescribed_values"]
    assert len(ecrh_data) == 2
    total_heat = ecrh_data["power_density_e"][2]
    expected_heat = ec1_heat + ec2_heat
    np.testing.assert_allclose(total_heat, expected_heat)
    total_current = ecrh_data["j_parallel"][2]
    expected_current = ec1_curr + ec2_curr
    np.testing.assert_allclose(total_current, expected_current)

  def test_sources_from_IMAS(self):
    """Test to check config can be built from IMAS sources.

    The IMAS netCDF file comes from the same METIS ITER baseline scenario as
    core_profiles_15MA_DT_50_50_flat_top_slice.nc in data/third_party/imas, and
    was converted to DD version 4.0.0
    """
    config_dict = default_configs.get_fast_sim_config_dict(geometry="chease")
    directory = pathlib.Path(__file__).parent
    path = "core_sources_ddv4.nc"
    ids_name = "core_sources"
    ids_in = loader.load_imas_data(path, ids_name, directory=directory)
    sources = core_sources.sources_from_IMAS(ids_in, None, False)
    self.assertIn("nbi", sources)
    config_dict["sources"] |= sources
    # Checks the config can be built properly with input sources.
    torax_config = config.ToraxConfig.from_dict(config_dict)
    state_history = torax.run_simulation(torax_config, progress_bar=False)
    self.assertIs(state_history.sim_error, torax.SimError.NO_ERROR)

  def _make_nbi_ids(self, num_sources: int = 1):
    ids = imas.IDSFactory().core_sources()
    ids.source.resize(num_sources)
    for i in range(num_sources):
      src = ids.source[i]
      src.identifier.name = "nbi"
      src.profiles_1d.resize(1)
      src.profiles_1d[0].time = 0.0
      src.profiles_1d[0].grid.rho_tor_norm = [0.0, 0.5, 1.0]
      src.profiles_1d[0].total_ion_energy = [1e5, 5e4, 0.0]
      src.profiles_1d[0].electrons.energy = [5e4, 2.5e4, 0.0]
      src.profiles_1d[0].j_parallel = [-1e4, -5e3, 0.0]
      src.profiles_1d[0].electrons.particles = [1e19, 5e18, 0.0]
    return ids

  def test_nbi_source_profiles_and_external_filter(self):
    ids = self._make_nbi_ids()
    sources = core_sources.sources_from_IMAS(
        ids, load_only_external_sources=True
    )
    self.assertEqual(sources["nbi"]["mode"], "prescribed")
    prescribed = sources["nbi"]["prescribed_values"]
    self.assertCountEqual(
        prescribed.keys(),
        [
            "power_density_i",
            "power_density_e",
            "j_parallel",
            "particle_source_e",
        ],
    )
    np.testing.assert_allclose(
        prescribed["power_density_i"][2][0], [1e5, 5e4, 0.0]
    )
    np.testing.assert_allclose(
        prescribed["power_density_e"][2][0], [5e4, 2.5e4, 0.0]
    )
    np.testing.assert_allclose(prescribed["j_parallel"][2][0], [1e4, 5e3, 0.0])
    np.testing.assert_allclose(
        prescribed["particle_source_e"][2][0], [1e19, 5e18, 0.0]
    )

  def test_combine_multiple_nbi_sources(self):
    ids = self._make_nbi_ids(num_sources=2)
    sources = core_sources.sources_from_IMAS(ids)
    prescribed = sources["nbi"]["prescribed_values"]
    np.testing.assert_allclose(
        prescribed["power_density_i"][2][0], [2e5, 1e5, 0.0]
    )
    np.testing.assert_allclose(
        prescribed["power_density_e"][2][0], [1e5, 5e4, 0.0]
    )
    np.testing.assert_allclose(prescribed["j_parallel"][2][0], [2e4, 1e4, 0.0])
    np.testing.assert_allclose(
        prescribed["particle_source_e"][2][0], [2e19, 1e19, 0.0]
    )

  def test_get_particle_profile(self):
    """Tests that particle profile is extracted correctly.

    Test that profiles is extracted from either electrons or ions when
    available, and raise an error if none of them is filled.
    """
    core_source = imas.IDSFactory().core_sources()
    core_source.source.resize(4)
    core_source.source[0].profiles_1d.resize(1)
    core_source.source[1].profiles_1d.resize(1)
    core_source.source[2].profiles_1d.resize(1)
    core_source.source[3].profiles_1d.resize(1)
    core_source.source[0].profiles_1d[0].electrons.particles = [1.0, 2.0]
    core_source.source[1].profiles_1d[0].ion.resize(1)
    core_source.source[1].profiles_1d[0].ion[0].element.resize(1)
    core_source.source[1].profiles_1d[0].ion[0].particles = [1.0, 2.0]
    core_source.source[1].profiles_1d[0].ion[0].element[0].z_n = 1.0
    core_source.source[3].profiles_1d[0].ion.resize(2)
    core_source.source[3].profiles_1d[0].ion[1].element.resize(1)
    core_source.source[3].profiles_1d[0].ion[1].element[0].z_n = 1.0
    with self.subTest(name="electrons"):
      res = core_sources._get_particle_source_profile(
          core_source.source[0].profiles_1d
      )
      np.testing.assert_allclose(res[0], [1.0, 2.0])
    with self.subTest(name="ions"):
      res = core_sources._get_particle_source_profile(
          core_source.source[1].profiles_1d
      )
      np.testing.assert_allclose(res[0], [1.0, 2.0])
    with self.subTest(name="Missing ion structure"):
      with self.assertRaisesRegex(ValueError, "Expected particle source"):
        core_sources._get_particle_source_profile(
            core_source.source[2].profiles_1d
        )
    with self.subTest(name="Missing profiles"):
      with self.assertRaisesRegex(ValueError, "Expected particle source"):
        core_sources._get_particle_source_profile(
            core_source.source[3].profiles_1d
        )


if __name__ == "__main__":
  absltest.main()
