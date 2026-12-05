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

"""Unit tests for torax.plotting.plotruns_lib."""

import os

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np
import plotly.graph_objects as go
from torax._src import path_utils
from torax._src.config import config_loader
from torax._src.plotting import plotruns_lib
from torax._src.test_utils import paths
import xarray as xr


def _generate_all_test_cases():
  """Generates test cases for all configs and all test data files."""
  torax_base_path = path_utils.torax_path()
  test_data_dir = torax_base_path / 'tests' / 'test_data'

  data_files = [f.name for f in test_data_dir.glob('*.nc')]

  config_names = [
      'default_plot_config',
      'global_params_plot_config',
      'simple_plot_config',
      'sources_plot_config',
  ]
  test_cases = []
  for config_name in config_names:
    for data_file in data_files:
      test_cases.append({
          'testcase_name': f'_{config_name}_{data_file}',
          'config_name': config_name,
          'data_file': data_file,
      })
  return test_cases


class PlotrunsLibTest(parameterized.TestCase):

  def test_data_loading(self):
    test_data_dir = paths.test_data_dir()
    data_file = 'test_iterhybrid_rampup.nc'
    test_data_path = os.path.join(test_data_dir, data_file)
    plotruns_lib.load_data(test_data_path)

  @parameterized.named_parameters(_generate_all_test_cases())
  def test_plot_config_all(self, config_name: str, data_file: str):
    test_data_dir = paths.test_data_dir()
    config_path = path_utils.torax_path().joinpath(
        'plotting', 'configs', config_name + '.py'
    )
    self.assertTrue(
        config_path.is_file(), msg=f'Path {config_path} is not a file.'
    )
    plot_config = config_loader.import_module(config_path)['PLOT_CONFIG']
    test_data_path = test_data_dir / data_file
    fig = plotruns_lib.plot_run(
        plot_config, {'Data 1': str(test_data_path)}, interactive=False
    )
    self.assertIsInstance(
        fig, go.Figure, msg=f'Plotting of {test_data_path.name} failed'
    )

  def test_get_limit_with_one_timepoint(self):
    profiles_ds = xr.Dataset({
        'T_i': (('time', 'rho'), [[1.0, 2.0]]),
    })
    top_level_ds = xr.Dataset({'time': [0.0]})
    data_tree = xr.DataTree(
        dataset=top_level_ds,
        children={
            'profiles': xr.DataTree(dataset=profiles_ds),
            'scalars': xr.DataTree(dataset=xr.Dataset()),
            'numerics': xr.DataTree(dataset=xr.Dataset()),
        },
    )
    plot_data = plotruns_lib.PlotData(data_tree=data_tree)

    limit = plotruns_lib._get_limit(
        plot_data, ('T_i',), 100.0, include_first_timepoint=False
    )
    self.assertEqual(limit, 2.0)

  def test_get_limit_with_empty_dataset(self):
    profiles_ds = xr.Dataset({
        'T_i': (('time', 'rho'), np.empty((0, 2))),
    })
    top_level_ds = xr.Dataset({'time': []})
    data_tree = xr.DataTree(
        dataset=top_level_ds,
        children={
            'profiles': xr.DataTree(dataset=profiles_ds),
            'scalars': xr.DataTree(dataset=xr.Dataset()),
            'numerics': xr.DataTree(dataset=xr.Dataset()),
        },
    )
    plot_data = plotruns_lib.PlotData(data_tree=data_tree)

    with self.assertRaisesRegex(ValueError, 'No timepoints found'):
      plotruns_lib._get_limit(
          plot_data, ('T_i',), 100.0, include_first_timepoint=False
      )

  def test_get_limit_with_empty_attribute_data(self):
    profiles_ds = xr.Dataset({
        'T_i': (('time', 'rho'), np.empty((1, 0))),
    })
    top_level_ds = xr.Dataset({'time': [0.0]})
    data_tree = xr.DataTree(
        dataset=top_level_ds,
        children={
            'profiles': xr.DataTree(dataset=profiles_ds),
            'scalars': xr.DataTree(dataset=xr.Dataset()),
            'numerics': xr.DataTree(dataset=xr.Dataset()),
        },
    )
    plot_data = plotruns_lib.PlotData(data_tree=data_tree)

    with self.assertRaisesRegex(ValueError, 'No data supplied'):
      plotruns_lib._get_limit(
          plot_data, ('T_i',), 100.0, include_first_timepoint=False
      )


class FigurePropertiesTest(absltest.TestCase):

  def test_validation_raises_error(self):
    """Tests that ValueError is raised if axes exceed grid spots."""

    # Create a dummy PlotProperties object
    dummy_plot_properties = plotruns_lib.PlotProperties(
        attrs=('temp',), labels=('Temperature',), ylabel='T'
    )

    with self.assertRaisesRegex(ValueError, r'more than rows \* columns'):
      plotruns_lib.FigureProperties(
          rows=1,
          cols=1,
          # 2 plots for a 1x1 grid
          axes=(dummy_plot_properties, dummy_plot_properties),
      )

  def test_contains_spatial_plot_type(self):
    spatial_plot = plotruns_lib.PlotProperties(
        attrs=('temp',),
        labels=('T',),
        ylabel='T',
        plot_type=plotruns_lib.PlotType.SPATIAL,
    )
    time_plot = plotruns_lib.PlotProperties(
        attrs=('time_var',),
        labels=('t',),
        ylabel='t',
        plot_type=plotruns_lib.PlotType.TIME_SERIES,
    )

    config_spatial = plotruns_lib.FigureProperties(
        rows=1,
        cols=1,
        axes=(spatial_plot,),
    )
    self.assertTrue(config_spatial.contains_spatial_plot_type)

    config_time = plotruns_lib.FigureProperties(
        rows=1,
        cols=1,
        axes=(time_plot,),
    )
    self.assertFalse(config_time.contains_spatial_plot_type)


class PlotDataTest(absltest.TestCase):
  """Unit tests for the PlotData wrapper class."""

  def setUp(self):
    super().setUp()

    # Create standard profile variables
    self.profiles_ds = xr.Dataset({
        'chi_turb_i': (('time', 'rho'), [[1.0, 1.0], [1.0, 1.0]]),
        'chi_neo_i': (('time', 'rho'), [[2.0, 2.0], [2.0, 2.0]]),
        'rho_cell_norm': (
            'rho',
            [0.1, 0.5],
        ),  # Needed for zero-fill logic
    })

    # Create scalar variables
    self.scalars_ds = xr.Dataset({
        'P_bremsstrahlung_e': ('time', [-10.0, -10.0]),
        'P_impurity_radiation_e': ('time', [-5.0, -5.0]),
        'P_cyclotron_radiation_e': ('time', [-2.0, -2.0]),
        'I_p': ('time', [15.0, 15.0]),
    })

    self.top_level_ds = xr.Dataset({'time': [0.0, 1.0]})
    self.numerics_ds = xr.Dataset({})

    self.data_tree = xr.DataTree(
        dataset=self.top_level_ds,
        children={
            'profiles': xr.DataTree(dataset=self.profiles_ds),
            'scalars': xr.DataTree(dataset=self.scalars_ds),
            'numerics': xr.DataTree(dataset=self.numerics_ds),
        },
    )

    self.plot_data = plotruns_lib.PlotData(
        data_tree=self.data_tree,
    )

  def test_derived_properties_summation(self):
    """Test that properties like chi_total_i sum their components correctly."""
    expected = np.array([[3.0, 3.0], [3.0, 3.0]])
    np.testing.assert_array_equal(self.plot_data.chi_total_i, expected)

  def test_derived_properties_include_continuous_sawtooth_transport(self):
    profiles_ds = self.profiles_ds.assign({
        'chi_turb_e': (('time', 'rho'), [[1.0, 1.0], [1.0, 1.0]]),
        'chi_neo_e': (('time', 'rho'), [[0.5, 0.5], [0.5, 0.5]]),
        'D_turb_e': (('time', 'rho'), [[0.2, 0.2], [0.2, 0.2]]),
        'D_neo_e': (('time', 'rho'), [[0.1, 0.1], [0.1, 0.1]]),
    })
    sawtooth_ds = xr.Dataset({
        'chi_sawtooth_i': (('time', 'rho'), [[0.0, 0.0], [2.0, 0.0]]),
        'chi_sawtooth_e': (('time', 'rho'), [[1.5, 0.0], [1.5, 0.0]]),
        'D_sawtooth_e': (('time', 'rho'), [[0.4, 0.0], [0.4, 0.0]]),
    })
    data_tree = xr.DataTree(
        dataset=self.top_level_ds,
        children={
            'profiles': xr.DataTree(dataset=profiles_ds),
            'scalars': xr.DataTree(dataset=self.scalars_ds),
            'numerics': xr.DataTree(dataset=self.numerics_ds),
            'auxiliary': xr.DataTree(
                children={'sawtooth': xr.DataTree(dataset=sawtooth_ds)}
            ),
        },
    )
    plot_data = plotruns_lib.PlotData(data_tree=data_tree)
    np.testing.assert_allclose(
        plot_data.chi_total_i, np.array([[3.0, 3.0], [5.0, 3.0]])
    )
    np.testing.assert_allclose(
        plot_data.chi_total_e, np.array([[3.0, 1.5], [3.0, 1.5]])
    )
    np.testing.assert_allclose(
        plot_data.D_total_e, np.array([[0.7, 0.3], [0.7, 0.3]])
    )

  def test_transform_data_scales_j_toroidal_anomalous_psi_diffusion(self):
    sawtooth_ds = xr.Dataset({
        'j_toroidal_anomalous_psi_diffusion': (
            ('time', 'rho'),
            [[0.0, 0.0], [-2.5e6, 1.5e6]],
        ),
    })
    data_tree = xr.DataTree(
        dataset=self.top_level_ds,
        children={
            'profiles': xr.DataTree(dataset=self.profiles_ds),
            'scalars': xr.DataTree(dataset=self.scalars_ds),
            'numerics': xr.DataTree(dataset=self.numerics_ds),
            'auxiliary': xr.DataTree(
                children={'sawtooth': xr.DataTree(dataset=sawtooth_ds)}
            ),
        },
    )
    plot_data = plotruns_lib._data_tree_to_plot_data(data_tree)
    np.testing.assert_allclose(
        plot_data.j_toroidal_anomalous_psi_diffusion,
        np.array([[0.0, 0.0], [-2.5, 1.5]]),
    )

  def test_p_sink_summation(self):
    expected = np.array([-17.0, -17.0])
    np.testing.assert_array_equal(self.plot_data.P_sink, expected)

  def test_optional_attributes_default_to_zero(self):
    """Tests that missing optional attributes return a zero array."""
    # 's_pellet' is in _OPTIONAL_PROFILE_ATTRS but not in our mock datasets
    result = self.plot_data.s_pellet

    # Should be shape (time_steps, spatial_steps) -> (2, 2) based on mock data
    expected_shape = (2, 2)
    self.assertEqual(result.shape, expected_shape)
    np.testing.assert_array_equal(result, np.zeros(expected_shape))

  def test_missing_attribute_raises_error(self):
    """Test that accessing a non-existent variable raises AttributeError."""
    with self.assertRaisesRegex(
        AttributeError, "has no attribute 'non_existent_var'"
    ):
      _ = self.plot_data.non_existent_var


class SliderFramesTest(absltest.TestCase):
  """Tests that the slider animates prebuilt frames instead of carrying data."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    data_path = paths.test_data_dir() / 'test_iterhybrid_rampup.nc'
    config_path = path_utils.torax_path().joinpath(
        'plotting', 'configs', 'default_plot_config.py'
    )
    plot_config = config_loader.import_module(config_path)['PLOT_CONFIG']
    cls.plot_data = plotruns_lib.load_data(str(data_path))
    cls.fig = plotruns_lib.plot_run(
        plot_config, {'Data 1': str(data_path)}, interactive=False
    )

  def test_slider_steps_animate_to_existing_frames(self):
    frame_names = {frame.name for frame in self.fig.frames}
    self.assertLen(frame_names, len(self.plot_data.t))

    for step in self.fig.layout.sliders[0].steps:
      self.assertEqual(step.method, 'animate')
      # Steps only reference a frame and the animation options: no data.
      frame_names_arg, animation_opts = step.args
      self.assertIn(frame_names_arg[0], frame_names)
      self.assertEqual(animation_opts['mode'], 'immediate')
      self.assertFalse(animation_opts['frame']['redraw'])
      self.assertEqual(animation_opts['transition']['duration'], 0)

  def test_frames_carry_profiles_without_static_x(self):
    # The first trace of default_plot_config is the T_e profile.
    self.assertIsNotNone(self.fig.data[0].x)
    for frame_idx, frame in enumerate(self.fig.frames):
      self.assertEqual(frame.traces[0], 0)
      np.testing.assert_array_equal(
          frame.data[0].y, self.plot_data.T_e[frame_idx, :]
      )
      # x is static for the profiles, so it stays on the trace itself.
      self.assertFalse(frame.data[0].x)

  def test_frames_move_the_current_time_lines(self):
    line_indices = [
        idx
        for idx, trace in enumerate(self.fig.data)
        if trace.name == 'Current Time'
    ]
    self.assertNotEmpty(line_indices)

    for frame_idx, frame in enumerate(self.fig.frames):
      t_val = self.plot_data.t[frame_idx]
      for line_idx in line_indices:
        frame_data = frame.data[frame.traces.index(line_idx)]
        np.testing.assert_array_equal(frame_data.x, [t_val, t_val])
        # The line spans the full y range of its subplot, which never changes.
        self.assertFalse(frame_data.y)

  def test_both_slider_modes_share_the_same_frames(self):
    frame_names = {frame.name for frame in self.fig.frames}
    buttons = self.fig.layout.updatemenus[0].buttons
    self.assertLen(buttons, 2)

    for button in buttons:
      trace_update, layout_update, trace_indices = button.args
      steps = layout_update['sliders[0].steps']
      self.assertLen(steps, len(frame_names))
      for step in steps:
        self.assertEqual(step['method'], 'animate')
        self.assertIn(step['args'][0][0], frame_names)

      # Switching mode resets the figure to the first timepoint.
      self.assertEqual(layout_update['sliders[0].active'], 0)
      self.assertEqual(trace_indices[0], 0)
      np.testing.assert_array_equal(
          trace_update['y'][0], self.plot_data.T_e[0, :]
      )


if __name__ == '__main__':
  absltest.main()
