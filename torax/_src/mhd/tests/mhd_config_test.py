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
import numpy as np
import pydantic
from torax._src import jax_utils
from torax._src.config import build_runtime_params
from torax._src.mhd import config as mhd_config
from torax._src.mhd import runtime_params as mhd_runtime_params
from torax._src.mhd.sawtooth.discrete import config as discrete_sawtooth_config
from torax._src.mhd.sawtooth.discrete import prescribed_trigger
from torax._src.mhd.sawtooth.discrete import runtime_params as discrete_sawtooth_runtime_params
from torax._src.neoclassical import neoclassical_model as neoclassical_model_lib
from torax._src.pedestal_model import pedestal_model as pedestal_model_lib
from torax._src.sources import source_models as source_models_lib
from torax._src.test_utils import default_configs
from torax._src.torax_pydantic import config
from torax._src.transport_model import component


class MHDConfigTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.transport_model = mock.Mock(spec=component.ComponentTransportModel)
    self.source_models = mock.Mock(spec=source_models_lib.SourceModels)
    self.pedestal_model = mock.Mock(spec=pedestal_model_lib.PedestalModel)
    self.neoclassical_model = mock.Mock(
        spec=neoclassical_model_lib.NeoclassicalModel
    )

  def test_no_mhd_config_makes_empty_runtime_params(self):
    torax_config = config.ToraxConfig.from_dict(
        default_configs.get_default_config_dict()
    )

    self.assertIsInstance(torax_config.mhd, mhd_config.MHDConfig)
    provider = build_runtime_params.RuntimeParamsProvider.from_config(
        torax_config
    )
    runtime_params = provider(t=0.0)
    self.assertIsInstance(runtime_params.mhd, mhd_runtime_params.RuntimeParams)
    self.assertIs(runtime_params.mhd.discrete_sawtooth, None)

  def test_empty_mhd_config(self):
    """Tests the case where 'mhd' key exists but is an empty dict."""
    config_dict = default_configs.get_default_config_dict()
    config_dict['mhd'] = {}
    torax_config = config.ToraxConfig.from_dict(config_dict)

    self.assertIsInstance(torax_config.mhd, mhd_config.MHDConfig)
    assert isinstance(torax_config.mhd, mhd_config.MHDConfig)
    mhd_models = torax_config.mhd.build_mhd_models()
    self.assertIs(mhd_models.discrete_sawtooth, None)
    self.assertIs(torax_config.mhd.discrete_sawtooth, None)
    provider = build_runtime_params.RuntimeParamsProvider.from_config(
        torax_config
    )
    runtime_params = provider(t=0.0)
    self.assertIsInstance(runtime_params.mhd, mhd_runtime_params.RuntimeParams)
    self.assertIs(runtime_params.mhd.discrete_sawtooth, None)

  def test_mhd_config_update_fields_defaults_sawtooth_type(self):
    torax_config = config.ToraxConfig.from_dict(
        default_configs.get_default_config_dict()
    )
    torax_config.update_fields({
        'mhd.sawtooth': {
            'trigger_model': {
                'model_name': 'simple',
                'minimum_radius': 0.08,
            },
            'redistribution_model': {'model_name': 'simple'},
        }
    })
    assert isinstance(
        torax_config.mhd.sawtooth,
        discrete_sawtooth_config.DiscreteSawtoothConfig,
    )
    self.assertEqual(torax_config.mhd.sawtooth.sawtooth_type, 'discrete')

  @parameterized.named_parameters(
      dict(
          testcase_name='implicit_discrete_default',
          include_sawtooth_type=False,
      ),
      dict(testcase_name='explicit_discrete', include_sawtooth_type=True),
  )
  def test_mhd_config_with_sawtooth(self, include_sawtooth_type: bool):
    """Tests the case with a valid discrete sawtooth configuration."""
    config_dict = default_configs.get_default_config_dict()
    sawtooth_dict = {
        'trigger_model': {
            'model_name': 'simple',
            'minimum_radius': 0.06,
        },
        'redistribution_model': {'model_name': 'simple'},
    }
    if include_sawtooth_type:
      sawtooth_dict['sawtooth_type'] = 'discrete'
    config_dict['mhd'] = {'sawtooth': sawtooth_dict}
    torax_config = config.ToraxConfig.from_dict(config_dict)

    self.assertIsInstance(torax_config.mhd, mhd_config.MHDConfig)
    assert isinstance(
        torax_config.mhd.sawtooth,
        discrete_sawtooth_config.DiscreteSawtoothConfig,
    )
    self.assertEqual(torax_config.mhd.sawtooth.sawtooth_type, 'discrete')
    self.assertIs(torax_config.mhd.discrete_sawtooth, torax_config.mhd.sawtooth)
    mhd_models = torax_config.mhd.build_mhd_models()
    self.assertIsNotNone(mhd_models.discrete_sawtooth)

    provider = build_runtime_params.RuntimeParamsProvider.from_config(
        torax_config
    )
    runtime_params = provider(t=0.0)
    sawtooth_params = runtime_params.mhd.discrete_sawtooth
    assert isinstance(
        sawtooth_params, discrete_sawtooth_runtime_params.RuntimeParams
    )
    self.assertEqual(sawtooth_params.trigger_params.minimum_radius, 0.06)

  def test_mhd_model_under_jit(self):
    mhd_model = mhd_config.MHDConfig.from_dict({
        'sawtooth': {
            'trigger_model': {
                'model_name': 'simple',
                'minimum_radius': 0.06,
            },
            'redistribution_model': {'model_name': 'simple'},
        }
    })

    @jax.jit
    def f(x: mhd_config.MHDConfig):
      return x.build_runtime_params(t=0.0)

    with self.subTest('first_jit_compiles_and_returns_expected_value'):
      output = f(mhd_model)
      self.assertIsInstance(output, mhd_runtime_params.RuntimeParams)
      assert output.discrete_sawtooth is not None
      self.assertEqual(
          output.discrete_sawtooth.trigger_params.minimum_radius, 0.06
      )
      self.assertEqual(jax_utils.get_number_of_compiles(f), 1)

    with self.subTest('second_jit_updates_value_without_recompile'):
      mhd_model._update_fields({'sawtooth.trigger_model.minimum_radius': 0.07})
      output = f(mhd_model)
      assert output.discrete_sawtooth is not None
      self.assertEqual(
          output.discrete_sawtooth.trigger_params.minimum_radius, 0.07
      )
      self.assertEqual(jax_utils.get_number_of_compiles(f), 1)

  @parameterized.named_parameters(
      dict(testcase_name='zero', crash_step_duration=0.0),
      dict(testcase_name='negative', crash_step_duration=-1e-5),
      dict(testcase_name='nan', crash_step_duration=float('nan')),
      dict(testcase_name='inf', crash_step_duration=float('inf')),
  )
  def test_invalid_crash_step_duration_raises(self, crash_step_duration: float):
    with self.assertRaises(pydantic.ValidationError):
      discrete_sawtooth_config.DiscreteSawtoothConfig.from_dict({
          'trigger_model': {'model_name': 'simple'},
          'redistribution_model': {'model_name': 'simple'},
          'crash_step_duration': crash_step_duration,
      })

  @parameterized.named_parameters(
      dict(
          testcase_name='crash_step_duration_too_small',
          crash_times=[0.5],
          crash_step_duration=2e-7,
          error_regex='crash_step_duration must be strictly greater',
      ),
      dict(
          testcase_name='spacing_too_small',
          crash_times=[0.1, 0.1 + 1.01e-5],
          crash_step_duration=1e-5,
          error_regex=r'crash_step_duration \+ 2 \* tolerance',
      ),
  )
  def test_prescribed_trigger_invalid_config_raises(
      self,
      crash_times: list[float],
      crash_step_duration: float,
      error_regex: str,
  ):
    sawtooth_dict = {
        'trigger_model': {
            'model_name': 'prescribed',
            'crash_times': crash_times,
        },
        'redistribution_model': {'model_name': 'simple'},
        'crash_step_duration': crash_step_duration,
    }
    with self.assertRaisesRegex(pydantic.ValidationError, error_regex):
      discrete_sawtooth_config.DiscreteSawtoothConfig.from_dict(sawtooth_dict)

  def test_prescribed_trigger_updates_crash_times_without_recompile(self):
    mhd_model = mhd_config.MHDConfig.from_dict({
        'sawtooth': {
            'trigger_model': {
                'model_name': 'prescribed',
                'crash_times': [0.5, 1.0, 1.5],
            },
            'redistribution_model': {'model_name': 'simple'},
        }
    })

    @jax.jit
    def f(x: mhd_config.MHDConfig):
      return x.build_runtime_params(t=0.0)

    for crash_times in ([0.5, 1.0, 1.5], [0.6, 1.1, 1.6]):
      mhd_model._update_fields(
          {'sawtooth.trigger_model.crash_times': crash_times}
      )
      out = f(mhd_model)
      assert out.discrete_sawtooth is not None
      assert isinstance(
          out.discrete_sawtooth.trigger_params, prescribed_trigger.RuntimeParams
      )
      np.testing.assert_allclose(
          out.discrete_sawtooth.trigger_params.crash_times, crash_times
      )
    self.assertEqual(jax_utils.get_number_of_compiles(f), 1)


if __name__ == '__main__':
  absltest.main()
