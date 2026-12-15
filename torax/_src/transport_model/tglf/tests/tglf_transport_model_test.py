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

"""Tests for the TGLF transport model."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
from torax._src.config import build_runtime_params
from torax._src.internal_boundary_conditions import (
    internal_boundary_conditions as internal_boundary_conditions_lib,
)
from torax._src.pedestal_model import (
    pedestal_model_output as pedestal_model_output_lib,
)
from torax._src.test_utils import core_profile_helpers
from torax._src.test_utils import default_configs
from torax._src.torax_pydantic import config
from torax._src.transport_model.tglf import tglf2py
# Internal import.


@absltest.skipIf(
    tglf2py.tglf2py_lib is None,
    "TGLF extension module 'tglf2py_lib' is not compiled/installed.",
)
class TGLFTransportModelTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("with_jit", True),
      ("without_jit", False),
  )
  def test_call(self, jit: bool):
    """Tests that the model can be called and executes real TGLF calculations."""
    # Build initial profiles with default prescribed transport so TGLF is only
    # evaluated once in the test call below.
    base_config = config.ToraxConfig.from_dict(
        default_configs.get_default_config_dict()
    )
    core_profiles, _, geo = core_profile_helpers.make_initial_inputs(
        base_config
    )

    config_dict = default_configs.get_default_config_dict()
    config_dict["transport"] = {
        "core_transport_models": {
            "tglf": {
                "model_name": "tglf",
                "n_processes": 2,
                "n_cores_per_process": 1,
            }
        },
    }
    torax_config = config.ToraxConfig.from_dict(config_dict)
    transport_model = torax_config.transport.build_transport_model()
    runtime_params = build_runtime_params.RuntimeParamsProvider.from_config(
        torax_config
    )(t=0.0)

    model_call = (
        jax.jit(transport_model.__call__) if jit else transport_model.__call__
    )
    outputs, _ = model_call(
        runtime_params,
        geo,
        core_profiles,
        pedestal_model_output_lib.IBCPedestalModelOutput.empty(),
        internal_boundary_conditions_lib.InternalBoundaryConditions.empty(geo),
        transport_state=transport_model.initial_state(runtime_params),
    )
    self.assertIsNotNone(outputs.total.chi_face_ion)
    self.assertIsNotNone(outputs.total.chi_face_el)


if __name__ == "__main__":
  absltest.main()
