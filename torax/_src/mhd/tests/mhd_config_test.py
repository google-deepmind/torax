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
from torax._src import jax_utils
from torax._src.config import build_runtime_params
from torax._src.mhd import config as mhd_config
from torax._src.mhd import runtime_params as mhd_runtime_params
from torax._src.mhd.sawtooth import config as sawtooth_config
from torax._src.mhd.sawtooth import continuous_sawtooth
from torax._src.mhd.sawtooth import runtime_params as sawtooth_runtime_params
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
    self.assertIs(mhd_models.discrete_sawtooth_models, None)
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
        torax_config.mhd.sawtooth, sawtooth_config.DiscreteSawtoothConfig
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
        torax_config.mhd.sawtooth, sawtooth_config.DiscreteSawtoothConfig
    )
    self.assertEqual(torax_config.mhd.sawtooth.sawtooth_type, 'discrete')
    self.assertIs(torax_config.mhd.discrete_sawtooth, torax_config.mhd.sawtooth)
    mhd_models = torax_config.mhd.build_mhd_models()
    self.assertIsNotNone(mhd_models.discrete_sawtooth_models)

    provider = build_runtime_params.RuntimeParamsProvider.from_config(
        torax_config
    )
    runtime_params = provider(t=0.0)
    sawtooth_params = runtime_params.mhd.discrete_sawtooth
    assert isinstance(
        sawtooth_params, sawtooth_runtime_params.DiscreteSawtoothRuntimeParams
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

  def test_mhd_config_with_continuous_sawtooth(self):
    config_dict = default_configs.get_default_config_dict()
    config_dict['mhd'] = {
        'sawtooth': {
            'sawtooth_type': 'continuous',
            'model': {
                'model_name': 'anomalous_resistivity',
                'q_target': 1.02,
                'chi_e_sawtooth': 3.5,
                'chi_i_sawtooth': 2.0,
                'D_e_sawtooth': 0.5,
                'mixing_radius_multiplier': 1.3,
            },
        }
    }
    torax_config = config.ToraxConfig.from_dict(config_dict)

    self.assertIsInstance(
        torax_config.mhd.sawtooth, continuous_sawtooth.ContinuousSawtoothConfig
    )
    self.assertIs(torax_config.mhd.discrete_sawtooth, None)
    mhd_models = torax_config.mhd.build_mhd_models()
    self.assertIsInstance(
        mhd_models.continuous_sawtooth_model,
        continuous_sawtooth.AnomalousResistivityModel,
    )
    self.assertIs(mhd_models.discrete_sawtooth_models, None)
    provider = build_runtime_params.RuntimeParamsProvider.from_config(
        torax_config
    )
    runtime_params = provider(t=0.0)
    self.assertIs(runtime_params.mhd.discrete_sawtooth, None)
    continuous = runtime_params.mhd.continuous_sawtooth
    self.assertIsInstance(
        continuous,
        sawtooth_runtime_params.ContinuousSawtoothRuntimeParams,
    )
    assert continuous is not None
    self.assertEqual(continuous.q_target, 1.02)
    self.assertEqual(continuous.chi_e_sawtooth, 3.5)

  def test_update_fields_preserves_continuous_sawtooth_type(self):
    config_dict = default_configs.get_default_config_dict()
    config_dict['mhd'] = {
        'sawtooth': {
            'sawtooth_type': 'continuous',
            'model': {
                'model_name': 'anomalous_resistivity',
                'chi_e_sawtooth': 3.0,
                'chi_i_sawtooth': 2.0,
                'D_e_sawtooth': 0.5,
                'mixing_radius_multiplier': 1.3,
            },
        }
    }
    torax_config = config.ToraxConfig.from_dict(config_dict)
    # Omitting sawtooth_type on partial update must preserve 'continuous'
    # rather than falling back to default_discriminator_value='discrete'.
    torax_config.update_fields({
        'mhd.sawtooth': {
            'model': {
                'model_name': 'anomalous_resistivity',
                'chi_e_sawtooth': 4.5,
                'chi_i_sawtooth': 2.0,
                'D_e_sawtooth': 0.5,
                'mixing_radius_multiplier': 1.3,
            },
        }
    })
    assert isinstance(
        torax_config.mhd.sawtooth,
        continuous_sawtooth.ContinuousSawtoothConfig,
    )
    self.assertEqual(
        torax_config.mhd.sawtooth.model.chi_e_sawtooth.get_value(0), 4.5
    )


if __name__ == '__main__':
  absltest.main()
