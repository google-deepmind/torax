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
from typing import Callable, Mapping

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np
from torax._src import constants
from torax._src.physics import fusion
from torax._src.sources import fusion_heat_source
from torax._src.sources.tests import test_lib
from torax._src.test_utils import core_profile_helpers
from torax._src.test_utils import torax_refs


# pylint: disable=invalid-name


class FusionHeatSourceTest(test_lib.MultipleProfileSourceTestCase):
  """Tests for FusionHeatSource."""

  source_name = fusion_heat_source.FusionHeatSource.SOURCE_ID
  source_config_class = fusion_heat_source.FusionHeatSourceConfig
  needs_source_models = True

  def _evaluate_fusion_source(self, torax_config):
    core_profiles, runtime_params, geo = (
        core_profile_helpers.make_initial_inputs(torax_config)
    )
    source_models = torax_config.sources.build_models()
    source = source_models.standard_sources[self.source_name]
    assert isinstance(source, fusion_heat_source.FusionHeatSource)
    output, _ = source.get_value(
        runtime_params=runtime_params,
        geo=geo,
        solver_profiles=core_profiles,
        source_state=source.initial_state(runtime_params),
    )
    assert output.power_density_i is not None
    assert output.power_density_e is not None
    return output.power_density_i, output.power_density_e, core_profiles

  @parameterized.parameters([
      dict(references_getter=torax_refs.circular_references),
      dict(references_getter=torax_refs.chease_references_I_p_from_chease),
      dict(
          references_getter=torax_refs.chease_references_I_p_from_runtime_params
      ),
  ])
  def test_calc_fusion(
      self, references_getter: Callable[[], torax_refs.References]
  ):
    references = references_getter()
    references.torax_config.update_fields({'sources.fusion': {}})
    Pfus_i, Pfus_e, core_profiles = self._evaluate_fusion_source(
        references.torax_config
    )
    DT_rate = fusion.calculate_DT_fusion_rate_density(
        T_i=core_profiles.kinetic.T_i,
        n_i=core_profiles.kinetic.n_i,
        main_ion_fractions=core_profiles.ions.main_ion_fractions,
    )
    expected_alpha_power = 3560.9 * constants.CONSTANTS.keV_to_J * DT_rate
    np.testing.assert_allclose(Pfus_i + Pfus_e, expected_alpha_power)
    self.assertTrue(bool(np.all(Pfus_i > 0.0)))
    self.assertTrue(bool(np.all(Pfus_e > 0.0)))

  @parameterized.named_parameters(
      ('no_fusion_D', {'D': 1.0}, 0.0),
      ('no_fusion_T', {'T': 1.0}, 0.0),
      ('no_fusion_HT', {'H': 0.5, 'T': 0.5}, 0.0),
      ('25-75-DT', {'D': 0.25, 'T': 0.75}, 0.75),
  )
  def test_calc_fusion_scaling_relative_to_50_50_DT(
      self,
      main_ion_input: Mapping[str, float],
      expected_fusion_factor: float,
  ):
    base_refs = torax_refs.chease_references_I_p_from_chease()
    base_refs.torax_config.update_fields({
        'plasma_composition.main_ion': {'D': 0.5, 'T': 0.5},
        'sources.fusion': {},
    })
    base_i, base_e, _ = self._evaluate_fusion_source(base_refs.torax_config)

    references = torax_refs.chease_references_I_p_from_chease()
    references.torax_config.update_fields({
        'plasma_composition.main_ion': main_ion_input,
        'sources.fusion': {},
    })
    Pfus_i, Pfus_e, _ = self._evaluate_fusion_source(references.torax_config)

    np.testing.assert_allclose(Pfus_i, expected_fusion_factor * base_i)
    np.testing.assert_allclose(Pfus_e, expected_fusion_factor * base_e)


if __name__ == '__main__':
  absltest.main()
