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
"""Tests for the geometry model registration."""

import dataclasses
from typing import Annotated, Literal

from absl.testing import absltest
from torax._src.geometry import circular_geometry
from torax._src.geometry import geometry
from torax._src.geometry import geometry_model
from torax._src.geometry import register_model
from torax._src.test_utils import default_configs
from torax._src.torax_pydantic import config
from torax._src.torax_pydantic import torax_pydantic


@dataclasses.dataclass(frozen=True, eq=False)
class DummyGeometryModel(geometry_model.PrescribedGeometryModel):
  """Stands in for a state-dependent geometry model."""


class DummyGeometryConfig(circular_geometry.CircularConfig):
  model_name: Annotated[  # pyrefly: ignore[bad-override]
      Literal['dummy_geometry'], torax_pydantic.JAX_STATIC
  ] = 'dummy_geometry'

  @property
  def geometry_type(self) -> geometry.GeometryType:
    return geometry.GeometryType.CIRCULAR

  def build_geometry_model(self) -> DummyGeometryModel:
    return DummyGeometryModel()


class RegisterGeometryModelTest(absltest.TestCase):

  def test_registered_model_in_config(self):
    register_model.register_geometry_model(DummyGeometryConfig)

    config_dict = default_configs.get_default_config_dict()
    config_dict['geometry'] = {'model_name': 'dummy_geometry', 'n_rho': 4}
    torax_config = config.ToraxConfig.from_dict(config_dict)
    self.assertIsInstance(torax_config.geometry, DummyGeometryConfig)
    self.assertIsInstance(
        torax_config.geometry.build_geometry_model(), DummyGeometryModel
    )

  def test_builtin_models_still_available(self):
    register_model.register_geometry_model(DummyGeometryConfig)

    config_dict = default_configs.get_default_config_dict()
    torax_config = config.ToraxConfig.from_dict(config_dict)
    self.assertIsInstance(
        torax_config.geometry, circular_geometry.CircularConfig
    )
    self.assertNotIsInstance(torax_config.geometry, DummyGeometryConfig)


if __name__ == '__main__':
  absltest.main()
