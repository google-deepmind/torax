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
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy.testing as npt
import pydantic
from torax._src.test_utils import core_profile_helpers
from torax._src.test_utils import default_configs
from torax._src.torax_pydantic import config as torax_config_lib
from torax._src.transport_model import config
from torax._src.transport_model import tglfnn_ukaea_transport_model


class TglfnnUkaeaTransportModelTest(parameterized.TestCase):

  def test_hash_and_eq_same(self):
    model1 = tglfnn_ukaea_transport_model.TGLFNNukaeaTransportModel(
        machine='multimachine'
    )
    model2 = tglfnn_ukaea_transport_model.TGLFNNukaeaTransportModel(
        machine='multimachine'
    )

    self.assertEqual(hash(model1), hash(model2))
    self.assertEqual(model1, model2)

  @parameterized.parameters('multimachine', 'step')
  def test_input_ranges_match_model_labels(self, machine):
    model = tglfnn_ukaea_transport_model.TGLFNNukaeaTransportModel(
        machine=machine
    )
    self.assertEqual(
        tuple(model.input_ranges.keys()),
        model.model.input_labels,
    )
    for lo, hi in model.input_ranges.values():
      self.assertLess(lo, hi)

  @parameterized.named_parameters(
      dict(
          testcase_name='with_margin',
          clip_margin=0.95,
          # 2.0 + 0.05*2.0 = 2.1; 10.0 - 0.05*10.0 = 9.5; +-4.0*0.95 = +-3.8;
          # -2.0 + 0.05*2.0 = -1.9.
          expected=[
              [0.0, 2.1, -3.8, -1.9, -100.0],
              [9.5, 5.0, 3.8, 0.0, 100.0],
          ],
      ),
      dict(
          testcase_name='margin_one_exact_bounds',
          clip_margin=1.0,
          expected=[
              [0.0, 2.0, -4.0, -2.0, -100.0],
              [10.0, 5.0, 4.0, 0.0, 100.0],
          ],
      ),
  )
  def test_clip_inputs(self, clip_margin, expected):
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
        clip_margin=clip_margin,
        input_ranges=input_ranges,
    )
    npt.assert_allclose(clipped, jnp.array(expected))

  @parameterized.parameters(0.0, 0.7, 1.1)
  def test_invalid_clip_margin_raises(self, clip_margin):
    with self.assertRaises(pydantic.ValidationError):
      config.TGLFNNukaeaTransportModelConfig(
          machine='multimachine', clip_margin=clip_margin
      )

  def test_call_implementation_clipping(self):
    torax_config = torax_config_lib.ToraxConfig.from_dict(
        default_configs.get_default_config_dict()
    )
    core_profiles, runtime_params, geo = (
        core_profile_helpers.make_initial_inputs(torax_config)
    )
    n_face = geo.rho_face_norm.shape[0]
    two_point_mask = jnp.zeros(n_face, dtype=bool)
    model = tglfnn_ukaea_transport_model.TGLFNNukaeaTransportModel(
        machine='multimachine'
    )
    state = model.initial_state(runtime_params)
    unclipped_params = config.TGLFNNukaeaTransportModelConfig(
        DV_effective=True
    ).build_runtime_params(t=0.0)
    clipped_params = config.TGLFNNukaeaTransportModelConfig(
        DV_effective=True,
        clip_inputs=True,
        clip_margin=0.95,
        clip_heat_fluxes=True,
    ).build_runtime_params(t=0.0)

    # Alternating negative and positive heat fluxes, plus negative particle
    # flux (inward pinch) that must remain unclipped.
    sign = jnp.where(jnp.arange(n_face) % 2 == 0, -2.0, 3.0)
    fake_predictions = {
        'efi_gb': jnp.stack([sign, jnp.full(n_face, 0.1)], axis=-1),
        'efe_gb': jnp.stack([-sign, jnp.full(n_face, 0.1)], axis=-1),
        'pfi_gb': jnp.stack(
            [jnp.full(n_face, -1.5), jnp.full(n_face, 0.1)], axis=-1
        ),
    }

    with mock.patch.object(
        type(model.model),
        'predict',
        autospec=True,
        return_value=fake_predictions,
    ) as mock_predict:
      unclipped_coeffs, _ = model.call_implementation(
          transport=unclipped_params,
          runtime_params=runtime_params,
          geo=geo,
          core_profiles=core_profiles,
          two_point_mask=two_point_mask,
          component_state=state,
      )
      unclipped_inputs = mock_predict.call_args.args[1]

      clipped_coeffs, _ = model.call_implementation(
          transport=clipped_params,
          runtime_params=runtime_params,
          geo=geo,
          core_profiles=core_profiles,
          two_point_mask=two_point_mask,
          component_state=state,
      )
      clipped_inputs = mock_predict.call_args.args[1]

    expected_clipped_inputs = tglfnn_ukaea_transport_model.clip_inputs(
        unclipped_inputs, clip_margin=0.95, input_ranges=model.input_ranges
    )
    self.assertFalse(jnp.allclose(unclipped_inputs, expected_clipped_inputs))
    npt.assert_allclose(clipped_inputs, expected_clipped_inputs)

    # Unclipped negative heat fluxes produce negative chi; clipped ones >= 0.
    self.assertTrue(bool(jnp.any(unclipped_coeffs.chi_face_ion[1:] < 0.0)))
    self.assertTrue(bool(jnp.any(unclipped_coeffs.chi_face_el[1:] < 0.0)))
    self.assertTrue(bool(jnp.all(clipped_coeffs.chi_face_ion >= 0.0)))
    self.assertTrue(bool(jnp.all(clipped_coeffs.chi_face_el >= 0.0)))
    # Particle flux (with DV_effective=True) is untouched by clip_heat_fluxes.
    npt.assert_allclose(clipped_coeffs.d_face_el, unclipped_coeffs.d_face_el)
    npt.assert_allclose(clipped_coeffs.v_face_el, unclipped_coeffs.v_face_el)

    # Verify JAX JIT compilation with real predict and static clip flags.
    jitted_coeffs, _ = jax.jit(model.call_implementation)(
        clipped_params,
        runtime_params,
        geo,
        core_profiles,
        two_point_mask,
        state,
    )
    self.assertTrue(bool(jnp.all(jnp.isfinite(jitted_coeffs.chi_face_ion))))
    self.assertTrue(bool(jnp.all(jnp.isfinite(jitted_coeffs.chi_face_el))))


if __name__ == '__main__':
  absltest.main()
