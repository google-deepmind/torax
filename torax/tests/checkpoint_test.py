# Copyright 2027 DeepMind Technologies Limited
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

import copy
import os

from absl.testing import absltest
import numpy as np
from torax._src.orchestration import run_simulation
from torax._src.output_tools import output
from torax._src.torax_pydantic import config
from torax.examples import basic_config


class CheckpointTest(absltest.TestCase):

  def _run(self, **updates):
    raw = copy.deepcopy(basic_config.CONFIG)
    raw['numerics'] = {}
    raw['time_step_calculator'] = {
        'calculator_type': 'fixed',
        't_final': 1.0,
        'dt': 0.2,
    }
    raw.update(updates)
    return run_simulation.run_simulation(
        config.ToraxConfig.from_dict(raw), progress_bar=False
    ).simulation_output_to_xr()

  def test_checkpoint_holds_last_saved_step_and_restarts(self):
    path = os.path.join(self.create_tempdir().full_path, 'ckpt.nc')
    full = self._run(checkpoint={'path': path, 'every_n_steps': 2})

    # 5 steps with a checkpoint every 2: the last one is step 4.
    saved = output.load_state_file(path)
    np.testing.assert_allclose(saved.time.values, [0.8])
    np.testing.assert_allclose(
        saved.profiles.T_e.values[0], full.profiles.T_e.values[4]
    )
    self.assertFalse(os.path.exists(path + '.tmp'))

    restarted = self._run(
        restart={
            'filename': path,
            'time': 0.8,
            'do_restart': True,
            'stitch': False,
        }
    )
    np.testing.assert_allclose(
        restarted.profiles.T_e.values[-1],
        full.profiles.T_e.values[-1],
        rtol=1e-5,
    )


if __name__ == '__main__':
  absltest.main()
