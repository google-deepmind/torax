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
from unittest import mock

from absl.testing import absltest
import jax
import jax.numpy as jnp
import numpy.testing as npt
import pydantic
from torax._src.test_utils import core_profile_helpers
from torax._src.test_utils import default_configs
from torax._src.torax_pydantic import config as torax_config_lib
from torax._src.transport_model import config
from torax._src.transport_model import tglfnn_ukaea_transport_model


class TglfnnUkaeaTransportModelTest(absltest.TestCase):

  def test_hash_and_eq_same(self):
    model1 = tglfnn_ukaea_transport_model.TGLFNNukaeaTransportModel(
        machine='multimachine'
    )
    model2 = tglfnn_ukaea_transport_model.TGLFNNukaeaTransportModel(
        machine='multimachine'
    )

    self.assertEqual(hash(model1), hash(model2))
    self.assertEqual(model1, model2)

  def test_multimachine_input_ranges_match_model_labels(self):
    model = tglfnn_ukaea_transport_model.TGLFNNukaeaTransportModel(
        machine='multimachine'
    )
    input_ranges = tglfnn_ukaea_transport_model.MULTIMACHINE_INPUT_RANGES
    self.assertEqual(
        tuple(input_ranges.keys()),
        model.model.input_labels,
    )
    for lower, upper in input_ranges.values():
      self.assertLess(lower, upper)

  def test_clip_inputs(self):
    input_ranges = {
        'a': (0.0, 10.0),
        'b': (2.0, 10.0),
        'c': (-4.0, 4.0),
        'd': (-2.0, 0.0),
        'e': (-float('inf'), float('inf')),
    }
    raw_inputs = jnp.array([
        [-5.0, 1.0, -10.0, -5.0, -100.0],
        [15.0, 5.0, 10.0, 5.0, 100.0],
    ])
    clipped = tglfnn_ukaea_transport_model.clip_inputs(
        inputs=raw_inputs,
        input_ranges=input_ranges,
    )
    expected = jnp.array([
        [0.0, 2.0, -4.0, -2.0, -100.0],
        [10.0, 5.0, 4.0, 0.0, 100.0],
    ])
    npt.assert_allclose(clipped, expected)

  def test_clip_inputs_with_step_raises(self):
    with self.assertRaisesRegex(pydantic.ValidationError, 'multimachine'):
      config.TGLFNNukaeaTransportModelConfig(machine='step', clip_inputs=True)


class TglfnnUkaeaCallImplementationClippingTest(absltest.TestCase):
  """Tests input clipping in `call_implementation`."""

  def setUp(self):
    super().setUp()
    torax_config = torax_config_lib.ToraxConfig.from_dict(
        default_configs.get_default_config_dict()
    )
    self.core_profiles, self.runtime_params, self.geo = (
        core_profile_helpers.make_initial_inputs(torax_config)
    )
    n_face = self.geo.rho_face_norm.shape[0]
    self.two_point_mask = jnp.zeros(n_face, dtype=bool)
    self.model = tglfnn_ukaea_transport_model.TGLFNNukaeaTransportModel(
        machine='multimachine'
    )
    self.state = self.model.initial_state(self.runtime_params)
    self.unclipped_params = config.TGLFNNukaeaTransportModelConfig(
        DV_effective=True
    ).build_runtime_params(t=0.0)

    self.fake_predictions = {
        name: jnp.ones((n_face, 2)) for name in ('efi_gb', 'efe_gb', 'pfi_gb')
    }

  def _call_with_fake_predict(self, transport):
    """Returns the transport coefficients and the inputs passed to predict."""
    with mock.patch.object(
        type(self.model.model),
        'predict',
        autospec=True,
        return_value=self.fake_predictions,
    ) as mock_predict:
      coeffs, _ = self.model.call_implementation(
          transport=transport,
          runtime_params=self.runtime_params,
          geo=self.geo,
          core_profiles=self.core_profiles,
          two_point_mask=self.two_point_mask,
          component_state=self.state,
      )
    return coeffs, mock_predict.call_args.args[1]

  def test_clip_inputs_clips_model_inputs(self):
    clipped_params = config.TGLFNNukaeaTransportModelConfig(
        DV_effective=True, clip_inputs=True
    ).build_runtime_params(t=0.0)

    _, unclipped_inputs = self._call_with_fake_predict(self.unclipped_params)
    _, clipped_inputs = self._call_with_fake_predict(clipped_params)

    expected_clipped_inputs = tglfnn_ukaea_transport_model.clip_inputs(
        unclipped_inputs,
        input_ranges=tglfnn_ukaea_transport_model.MULTIMACHINE_INPUT_RANGES,
    )
    self.assertFalse(jnp.allclose(unclipped_inputs, expected_clipped_inputs))
    npt.assert_allclose(clipped_inputs, expected_clipped_inputs)

  def test_jit_with_static_clip_inputs(self):
    clipped_params = config.TGLFNNukaeaTransportModelConfig(
        DV_effective=True,
        clip_inputs=True,
    ).build_runtime_params(t=0.0)

    # Uses the real predict to check that the static flag compiles under jit.
    jitted_coeffs, _ = jax.jit(self.model.call_implementation)(
        clipped_params,
        self.runtime_params,
        self.geo,
        self.core_profiles,
        self.two_point_mask,
        self.state,
    )
    self.assertTrue(bool(jnp.all(jnp.isfinite(jitted_coeffs.chi_face_ion))))
    self.assertTrue(bool(jnp.all(jnp.isfinite(jitted_coeffs.chi_face_el))))

  def test_clip_inputs_with_step_in_call_implementation_raises(self):
    clipped_params = config.TGLFNNukaeaTransportModelConfig(
        DV_effective=True, clip_inputs=True
    ).build_runtime_params(t=0.0)
    step_model = tglfnn_ukaea_transport_model.TGLFNNukaeaTransportModel(
        machine='multimachine'
    )
    object.__setattr__(step_model, 'machine', 'step')
    with self.assertRaisesRegex(ValueError, 'multimachine'):
      step_model.call_implementation(
          transport=clipped_params,
          runtime_params=self.runtime_params,
          geo=self.geo,
          core_profiles=self.core_profiles,
          two_point_mask=self.two_point_mask,
          component_state=self.state,
      )


if __name__ == '__main__':
  absltest.main()
