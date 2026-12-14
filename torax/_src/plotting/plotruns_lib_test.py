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

import dataclasses
import os
from typing import Final

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np
import plotly.graph_objects as go
from torax._src import path_utils
from torax._src.config import config_loader
from torax._src.output_tools import output
from torax._src.output_tools import output_keys
from torax._src.plotting import plotruns_lib
from torax._src.test_utils import paths
import xarray as xr

_PLOT_CONFIG_NAMES: Final[tuple[str, ...]] = (
    'default_plot_config',
    'global_params_plot_config',
    'simple_plot_config',
    'sources_plot_config',
    'transport_plot_config',
)

# Schema-covering subset of reference .nc files for full Plotly figure builds.
# All .nc files in test_data are additionally validated for loadability and
# plot-config variable compatibility in
# test_data_file_compatible_with_plot_configs.
_REPRESENTATIVE_DATA_FILES: Final[tuple[str, ...]] = (
    'test_iterhybrid_rampup.nc',
    'test_psichease_prescribed_jtot.nc',
    'test_iterhybrid_predictor_corrector_mavrin_n_e_ratios_lengyel.nc',
    'test_iterhybrid_rampup_sawtooth.nc',
    'test_iterhybrid_predictor_corrector_Lmode_combined.nc',
    'test_iterhybrid_predictor_corrector_eqdsk.nc',
    'test_imas_profiles_and_geo.nc',
    'test_iterhybrid_predictor_corrector_rotation.nc',
    'test_circular_physics_combo.nc',
)

_MAX_PLOT_TIMESTEPS: Final[int] = 3


def _slice_data_tree_time(
    data_tree: xr.DataTree, max_timesteps: int
) -> xr.DataTree:
  """Slices datasets with a time dimension to at most max_timesteps entries."""
  return xr.map_over_datasets(
      lambda ds: (
          ds.isel({output_keys.TIME: slice(0, max_timesteps)})
          if output_keys.TIME in ds.dims
          else ds
      ),
      data_tree,
  )


def _generate_representative_test_cases():
  """Generates test cases for all plot configs and representative data files."""
  test_cases = []
  for config_name in _PLOT_CONFIG_NAMES:
    for data_file in _REPRESENTATIVE_DATA_FILES:
      test_cases.append({
          'testcase_name': f'_{config_name}_{data_file}',
          'config_name': config_name,
          'data_file': data_file,
      })
  return test_cases


def _generate_all_data_file_test_cases():
  """Generates one schema-check test case per reference .nc file."""
  test_data_dir = path_utils.torax_path() / 'tests' / 'test_data'
  data_files = sorted(test_data_dir.glob('*.nc'))
  if not data_files:
    raise FileNotFoundError(f'No .nc files found in {test_data_dir}.')
  return [
      {'testcase_name': f'_{f.name}', 'data_file': f.name} for f in data_files
  ]


def _make_plot_data(**profiles: np.ndarray) -> plotruns_lib.PlotData:
  profiles_ds = xr.Dataset(
      {name: (('time', 'rho'), values) for name, values in profiles.items()}
  )
  return plotruns_lib.PlotData(
      data_tree=xr.DataTree(
          dataset=xr.Dataset({'time': [0.0]}),
          children={
              'profiles': xr.DataTree(dataset=profiles_ds),
              'scalars': xr.DataTree(dataset=xr.Dataset()),
              'numerics': xr.DataTree(dataset=xr.Dataset()),
          },
      )
  )


class PlotrunsLibTest(parameterized.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls._plot_configs = {}
    for config_name in _PLOT_CONFIG_NAMES:
      config_path = path_utils.torax_path().joinpath(
          'plotting', 'configs', config_name + '.py'
      )
      if not config_path.is_file():
        raise FileNotFoundError(f'Path {config_path} is not a file.')
      cls._plot_configs[config_name] = config_loader.import_module(config_path)[
          'PLOT_CONFIG'
      ]

    required_attrs: set[str] = set()
    for plot_config in cls._plot_configs.values():
      for axis_cfg in plot_config.axes:
        required_attrs.update(axis_cfg.attrs)
    cls._required_attrs = frozenset(required_attrs)
    cls._representative_data_trees: dict[str, xr.DataTree] = {}

  @classmethod
  def _get_representative_data_tree(cls, data_file: str) -> xr.DataTree:
    if data_file not in cls._representative_data_trees:
      data_path = paths.test_data_dir() / data_file
      cls._representative_data_trees[data_file] = _slice_data_tree_time(
          output.load_state_file(str(data_path)),
          _MAX_PLOT_TIMESTEPS,
      )
    return cls._representative_data_trees[data_file]

  def test_data_loading(self):
    test_data_dir = paths.test_data_dir()
    data_file = 'test_iterhybrid_rampup.nc'
    test_data_path = os.path.join(test_data_dir, data_file)
    plotruns_lib.load_data(test_data_path)

  @parameterized.named_parameters(_generate_representative_test_cases())
  def test_plot_config_representative(self, config_name: str, data_file: str):
    fig = plotruns_lib.plot_run_from_data_tree(
        self._plot_configs[config_name],
        {'Data 1': self._get_representative_data_tree(data_file)},
        interactive=False,
    )
    self.assertIsInstance(fig, go.Figure, msg=f'Plotting of {data_file} failed')

  @parameterized.named_parameters(_generate_all_data_file_test_cases())
  def test_data_file_compatible_with_plot_configs(self, data_file: str):
    data_path = paths.test_data_dir() / data_file
    plot_data = plotruns_lib.load_data(str(data_path))
    available_vars = plot_data.available_variables()
    missing_attrs = self._required_attrs - available_vars
    self.assertEmpty(
        missing_attrs,
        msg=f'{data_file} missing plot config attrs: {missing_attrs}',
    )
    for attr in self._required_attrs:
      _ = getattr(plot_data, attr)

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

  def test_get_y_limits_excludes_suppressed_zero_attrs(self):
    plot_data = _make_plot_data(
        T_i=np.array([[1.0, 2.0, 3.0, 10.0]]),
        T_e=np.zeros((1, 4)),
    )
    cfg = plotruns_lib.PlotProperties(
        attrs=('T_i', 'T_e'),
        labels=('T_i', 'T_e'),
        ylabel='T',
        lower_percentile=2.0,
        upper_percentile=98.0,
        ylim_min_zero=False,
        suppress_zero_values=True,
    )
    expected = plotruns_lib._get_y_limits(
        [plot_data], dataclasses.replace(cfg, attrs=('T_i',), labels=('T_i',))
    )
    actual = plotruns_lib._get_y_limits([plot_data], cfg)
    np.testing.assert_allclose(actual, expected)
    self.assertGreater(actual[0], 0.0)

  @parameterized.named_parameters(
      dict(
          testcase_name='all_zero_suppressed_falls_back',
          values=np.zeros((1, 4)),
          suppress_zero_values=True,
          expected=(-0.1, 0.0),
      ),
      dict(
          testcase_name='negative_upper_bound_pads_outward',
          values=np.array([[-10.0, -5.0, -2.0]]),
          suppress_zero_values=False,
          expected=(-10.0 * 1.05, -2.0 / 1.05),
      ),
  )
  def test_get_y_limits_edge_cases(
      self, values, suppress_zero_values, expected
  ):
    plot_data = _make_plot_data(V_heat_turb_e=values)
    cfg = plotruns_lib.PlotProperties(
        attrs=('V_heat_turb_e',),
        labels=('V',),
        ylabel='V',
        lower_percentile=0.0,
        upper_percentile=100.0,
        ylim_min_zero=False,
        suppress_zero_values=suppress_zero_values,
    )
    np.testing.assert_allclose(
        plotruns_lib._get_y_limits([plot_data], cfg), expected
    )

  def test_get_y_limits_empty_attrs_raises(self):
    plot_data = _make_plot_data(T_i=np.array([[1.0, 2.0]]))
    cfg = plotruns_lib.PlotProperties(attrs=(), labels=(), ylabel='T')
    with self.assertRaisesRegex(ValueError, 'No attributes provided'):
      plotruns_lib._get_y_limits([plot_data], cfg)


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
        'rho_face_norm': (
            'rho_face',
            [0.0, 0.5, 1.0],
        ),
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

  def test_v_heat_optional_zero_fallback_and_totals(self):
    expected_zeros = np.zeros((2, 3))
    np.testing.assert_array_equal(self.plot_data.V_heat_total_i, expected_zeros)
    np.testing.assert_array_equal(self.plot_data.V_heat_total_e, expected_zeros)

    profiles_with_v_heat = self.profiles_ds.assign(
        V_heat_turb_i=(
            ('time', 'rho_face'),
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        ),
        V_heat_neo_i=(
            ('time', 'rho_face'),
            [[0.5, -0.5, 1.0], [-1.0, 0.5, 0.0]],
        ),
        V_heat_turb_e=(
            ('time', 'rho_face'),
            [[-1.0, 0.0, 2.0], [0.0, 1.0, -2.0]],
        ),
        V_heat_neo_e=(
            ('time', 'rho_face'),
            [[0.2, 0.3, -0.5], [0.5, -0.5, 1.0]],
        ),
    )
    dt = xr.DataTree(
        dataset=self.top_level_ds,
        children={
            'profiles': xr.DataTree(dataset=profiles_with_v_heat),
            'scalars': xr.DataTree(dataset=self.scalars_ds),
            'numerics': xr.DataTree(dataset=self.numerics_ds),
        },
    )
    plot_data = plotruns_lib.PlotData(data_tree=dt)
    np.testing.assert_allclose(
        plot_data.V_heat_total_i, [[1.5, 1.5, 4.0], [3.0, 5.5, 6.0]]
    )
    np.testing.assert_allclose(
        plot_data.V_heat_total_e, [[-0.8, 0.3, 1.5], [0.5, 0.5, -1.0]]
    )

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
