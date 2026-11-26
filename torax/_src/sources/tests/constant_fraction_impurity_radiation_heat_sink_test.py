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
import chex
import jax.numpy as jnp
from torax._src import math_utils
from torax._src.config import runtime_params as runtime_params_lib
from torax._src.geometry import circular_geometry
from torax._src.sources import core_sources
from torax._src.sources import generic_ion_el_heat_source
from torax._src.sources import runtime_params as sources_runtime_params_lib
from torax._src.sources import source_state as source_state_lib
from torax._src.sources.impurity_radiation_heat_sink import impurity_radiation_constant_fraction
from torax._src.sources.impurity_radiation_heat_sink import impurity_radiation_heat_sink as impurity_radiation_heat_sink_lib
from torax._src.sources.tests import test_lib


class ImpurityRadiationConstantFractionTest(
    test_lib.SingleProfileSourceTestCase
):

  source_config_class = (
      impurity_radiation_constant_fraction.ImpurityRadiationHeatSinkConstantFractionConfig
  )
  source_name = (
      impurity_radiation_heat_sink_lib.ImpurityRadiationHeatSink.SOURCE_ID
  )
  model_name = 'P_in_scaled_flat_profile'
  needs_source_models = True
  can_be_explicit = False
  extra_source_config_kwargs = {'fraction_P_heating': 0.1}

  def test_source_value(self):
    heat_name = (
        generic_ion_el_heat_source.GenericIonElectronHeatSource.SOURCE_ID
    )
    impurity_name = (
        impurity_radiation_heat_sink_lib.ImpurityRadiationHeatSink.SOURCE_ID
    )

    impurity_radiation_params = (
        impurity_radiation_constant_fraction.RuntimeParams(
            prescribed_values=mock.ANY,
            mode=sources_runtime_params_lib.Mode.MODEL_BASED,
            is_explicit=False,
            fraction_P_heating=0.5,
        )
    )

    heat_params = generic_ion_el_heat_source.RuntimeParams(
        prescribed_values=mock.ANY,
        gaussian_location=0.0,
        gaussian_width=0.25,
        P_total=120e6,
        electron_heat_fraction=0.66666,
        absorption_fraction=1.0,
        mode=sources_runtime_params_lib.Mode.MODEL_BASED,
        is_explicit=False,
    )

    runtime_params = mock.create_autospec(
        runtime_params_lib.RuntimeParams,
        sources={
            heat_name: heat_params,
            impurity_name: impurity_radiation_params,
        },
    )

    heat_source = generic_ion_el_heat_source.GenericIonElectronHeatSource()

    geo = circular_geometry.CircularConfig().build_runtime_params(0.0).geometry
    heat_source_output, _ = heat_source.get_value(
        runtime_params,
        geo,
        mock.ANY,
        source_state=source_state_lib.SourceState(),
    )
    ion = heat_source_output.power_density_i
    el = heat_source_output.power_density_e
    assert ion is not None
    assert el is not None

    impurity_radiation_sink = (
        impurity_radiation_constant_fraction.ConstantFractionImpurityRadiationHeatSink()
    )

    impurity_output, _ = impurity_radiation_sink.get_value(
        runtime_params=runtime_params,
        geo=geo,
        core_profiles=mock.ANY,
        calculated_core_sources=core_sources.CoreSources(
            bootstrap_current=mock.ANY,
            qei=mock.ANY,
            sources={
                'foo': core_sources.SourceOutput(
                    power_density_e=jnp.asarray(el)
                ),
                'bremsstrahlung': core_sources.SourceOutput(
                    power_density_e=-0.3 * jnp.asarray(el)
                ),
                'cyclotron_radiation': core_sources.SourceOutput(
                    power_density_e=-0.2 * jnp.asarray(el)
                ),
                'foo_source': core_sources.SourceOutput(
                    power_density_i=jnp.asarray(ion)
                ),
            },
        ),
        source_state=source_state_lib.SourceState(),
    )

    impurity_radiation_heat_sink_power_density = impurity_output.power_density_e
    assert impurity_radiation_heat_sink_power_density is not None
    # The value should be equal to fraction * sum of the (TEMP_EL+TEMP_ION)
    # sources, minus P_ei and P_brems.
    # In this case, that is only the generic_ion_el_heat_source.
    impurity_radiation_heat_sink_power = math_utils.volume_integration(
        impurity_radiation_heat_sink_power_density, geo
    )
    assert heat_params.P_total is not None
    assert impurity_radiation_params.fraction_P_heating is not None
    chex.assert_trees_all_close(
        impurity_radiation_heat_sink_power,
        heat_params.P_total * -impurity_radiation_params.fraction_P_heating,
        rtol=1e-2,  # TODO(b/382682284): this rtol seems v. high
    )

  def test_negative_net_input_power_clamps_radiation_to_zero(self):
    impurity_name = (
        impurity_radiation_heat_sink_lib.ImpurityRadiationHeatSink.SOURCE_ID
    )
    impurity_radiation_params = (
        impurity_radiation_constant_fraction.RuntimeParams(
            prescribed_values=mock.ANY,
            mode=sources_runtime_params_lib.Mode.MODEL_BASED,
            is_explicit=False,
            fraction_P_heating=0.5,
        )
    )
    runtime_params = mock.create_autospec(
        runtime_params_lib.RuntimeParams,
        sources={impurity_name: impurity_radiation_params},
    )
    geo = circular_geometry.CircularConfig().build_runtime_params(0.0).geometry
    impurity_radiation_sink = (
        impurity_radiation_constant_fraction.ConstantFractionImpurityRadiationHeatSink()
    )
    impurity_output, _ = impurity_radiation_sink.get_value(
        runtime_params=runtime_params,
        geo=geo,
        core_profiles=mock.ANY,
        calculated_core_sources=core_sources.CoreSources(
            bootstrap_current=mock.ANY,
            qei=mock.ANY,
            sources={
                'ohmic': core_sources.SourceOutput(
                    power_density_e=-1e5 * jnp.ones_like(geo.rho)
                ),
            },
        ),
        source_state=source_state_lib.SourceState(),
    )
    assert impurity_output.power_density_e is not None
    chex.assert_trees_all_close(
        impurity_output.power_density_e,
        jnp.zeros_like(geo.rho),
        atol=1e-12,
    )


if __name__ == '__main__':
  absltest.main()
