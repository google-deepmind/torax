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
"""Smoke tests for default_configs helpers."""

from typing import Literal

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np
from torax._src.orchestration import run_simulation
from torax._src.orchestration import sim_error
from torax._src.test_utils import default_configs
from torax._src.torax_pydantic import config as torax_pydantic_config


class DefaultConfigsTest(parameterized.TestCase):

  @parameterized.parameters('circular', 'chease')
  def test_fast_sim_config_runs(self, geometry: Literal['circular', 'chease']):
    config_dict = default_configs.get_fast_sim_config_dict(geometry=geometry)
    torax_config = torax_pydantic_config.ToraxConfig.from_dict(config_dict)

    state_history = run_simulation.run_simulation(torax_config, max_steps=10)

    self.assertIs(state_history.sim_error, sim_error.SimError.NO_ERROR)
    self.assertLen(state_history.times, 3)
    final_profiles = state_history.core_profiles[-1]
    self.assertTrue(np.all(np.isfinite(final_profiles.kinetic.T_e.value)))  # pyrefly: ignore[no-matching-overload]
    self.assertTrue(np.all(np.isfinite(final_profiles.kinetic.T_i.value)))  # pyrefly: ignore[no-matching-overload]
    self.assertTrue(np.all(np.isfinite(final_profiles.kinetic.n_e.value)))  # pyrefly: ignore[no-matching-overload]
    self.assertTrue(np.all(np.isfinite(final_profiles.poloidal_flux.psi.value)))  # pyrefly: ignore[no-matching-overload]

  def test_fast_sim_config_rejects_unknown_geometry(self):
    with self.assertRaisesRegex(ValueError, 'Unsupported geometry'):
      default_configs.get_fast_sim_config_dict(
          geometry='invalid'  # pyrefly: ignore[bad-argument-type]
      )


if __name__ == '__main__':
  absltest.main()
