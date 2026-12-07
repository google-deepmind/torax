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

"""Utilities for plotting outputs of Torax runs.

Public API:
  plot_run: Main entry point. Loads data from files and returns a plotly Figure.
  plot_run_from_data_tree: Plots from in-memory xr.DataTrees. Accepts a
    mapping of named DataTrees, enabling comparison of arbitrarily many runs
    with user-specified legend labels.
  PlotData: Data container exposing all output variables as attributes.
  FigureProperties: Configuration for the overall figure layout.
  PlotProperties: Configuration for an individual subplot.
  PlotType: Enum for spatial vs time-series plot types.
"""

import dataclasses
import enum
import inspect
import itertools
from os import path
import re
from typing import Any, Final, Iterable, Mapping, Sequence

import immutabledict
import numpy as np
from plotly import subplots
import plotly.colors as pcolors
import plotly.graph_objects as go
from torax._src.output_tools import output
from torax._src.output_tools import output_keys
import xarray as xr

# Internal import.
# Internal import.

_LEGEND_X: Final[float] = 1.02
# Rough estimate of the "Legend" annotation's rendered width, as a fraction
# of figure width. Plotly cannot report the actual value at figure-build
# time.
_LEGEND_LABEL_WIDTH_ESTIMATE: Final[float] = 0.04
# The legend's top edge is shunted down from the plot's top edge (y=1) to
# leave headroom above it for the "Legend" label and run-visibility
# dropdown, which sit centered in that headroom at `_CONTROLS_ROW_Y`.
_LEGEND_Y: Final[float] = 0.95
_CONTROLS_ROW_Y: Final[float] = 1.0
# Dash patterns cycled when plotting multiple datasets.
_DASH_PATTERNS: Final[tuple[str, ...]] = (
    'solid',
    'dash',
    'dot',
    'dashdot',
    'longdash',
    'longdashdot',
)


# For some use-cases it is useful to compare simulations where one will have
# a given source (e.g. p_icrh) and the other does not. However, the simulation
# without the source will not have that variable existing in the profile child
# data tree. To avoid confusion in the plots, it's sometimes useful to
# explicitly display the zero values of the source profile in the simulation
# where that source is off or non-existent. We thus need to return zero profiles
# in the PlotData getattr when that attribute is not initialized from the xarray
# object. The set of profiles for which this is done, is determined by the
# _OPTIONAL_PROFILE_ATTRS dictionary. The key is the variable name. The value
# indicates the appropriate grid type via the _GridType enum.
class _GridType(enum.Enum):
  """Enum for grid types."""

  CELL = enum.auto()
  FACE = enum.auto()


_OPTIONAL_PROFILE_ATTRS: Final[Mapping[str, _GridType]] = (
    immutabledict.immutabledict({
        output_keys.CHI_SAWTOOTH_I: _GridType.FACE,
        output_keys.CHI_SAWTOOTH_E: _GridType.FACE,
        output_keys.D_SAWTOOTH_E: _GridType.FACE,
        output_keys.J_TOROIDAL_ANOMALOUS_PSI_DIFFUSION: _GridType.CELL,
        'j_toroidal_ecrh': _GridType.CELL,
        'j_toroidal_generic_current': _GridType.CELL,
        'j_toroidal_nbi': _GridType.CELL,
        'p_icrh_i': _GridType.CELL,
        'p_icrh_e': _GridType.CELL,
        'p_nbi_i': _GridType.CELL,
        'p_nbi_e': _GridType.CELL,
        'p_generic_heat_i': _GridType.CELL,
        'p_generic_heat_e': _GridType.CELL,
        'p_ecrh_e': _GridType.CELL,
        'p_alpha_i': _GridType.CELL,
        'p_alpha_e': _GridType.CELL,
        'p_ohmic_e': _GridType.CELL,
        'p_ei_exchange_i': _GridType.CELL,
        'p_ei_exchange_e': _GridType.CELL,
        'p_bremsstrahlung_e': _GridType.CELL,
        'p_cyclotron_radiation_e': _GridType.CELL,
        'p_impurity_radiation_e': _GridType.CELL,
        's_gas_puff': _GridType.CELL,
        's_generic_particle': _GridType.CELL,
        's_nbi': _GridType.CELL,
        's_pellet': _GridType.CELL,
    })
)


class PlotType(enum.Enum):
  """Enum for plot types.

  SPATIAL: Spatial plots, e.g., 1D profiles as a function of toroidal flux
  coordinate. Plots change with time, and are modified by the slider.
  TIME_SERIES: Time series plots. 0D profiles plotting as a function of time.
  These plots are not modified by the slider.
  """

  SPATIAL = 1
  TIME_SERIES = 2


@dataclasses.dataclass
class PlotProperties:
  """Dataclass for individual plot properties."""

  attrs: tuple[str, ...]
  labels: tuple[str, ...]
  ylabel: str
  legend_fontsize: int | None = None  # None reverts to default value
  colors: Iterable[str] = tuple(pcolors.qualitative.Plotly)
  upper_percentile: float = 100.0
  lower_percentile: float = 0.0
  include_first_timepoint: bool = True
  ylim_min_zero: bool = True
  plot_type: PlotType = PlotType.SPATIAL
  suppress_zero_values: bool = False  # If True, all-zero-data is not plotted
  # Use this time index for single profile plotting or the initial timepoint for
  # spatial plots in interactive plotting.
  profile_time_index: int = 0
  title: str | None = None
  include_legend: bool = True


@dataclasses.dataclass
class FigureProperties:
  """Dataclass for all figure related data.

  Attributes:
    rows: Number of rows in the subplot grid.
    cols: Number of columns in the subplot grid.
    axes: Configuration for each subplot.
    font_family: Font family for all text in the figure.
    title_size: Font size for the main figure title.
    subplot_title_size: Font size for subplot titles.
    tick_size: Font size for axis ticks.
    nticks_time: Number of x-axis ticks for the time series plots.
    tickvals_rho: Values of x-axis ticks for the spatial plots.
    height: Height of the figure in pixels. If None, autosize is used.
    legend_spacing: Spacing between legend entries.
    margin: Margin around the figure. A dict with keys l, r, t and b for left,
      right, top and bottom margins respectively.
    figure_title: Title of the figure. If None, a title is generated from input
      file names.
  """

  rows: int
  cols: int
  axes: tuple[PlotProperties, ...]
  font_family: str = 'Arial, sans-serif'
  title_size: int = 16
  subplot_title_size: int = 12
  tick_size: int = 8
  nticks_time: int = 6
  tickvals_rho: tuple[float, ...] = (0, 0.2, 0.4, 0.6, 0.8, 1.0)
  height: int | None = None
  legend_spacing: int = 10
  margin: dict[str, int] = dataclasses.field(
      default_factory=lambda: dict(l=40, r=40, t=80, b=40)
  )
  figure_title: str | None = None

  def __post_init__(self):
    if len(self.axes) > self.rows * self.cols:
      raise ValueError('len(axes) in plot_config is more than rows * columns.')

  @property
  def contains_spatial_plot_type(self) -> bool:
    """Checks if any plot is a spatial plottype."""
    return any(
        plot_properties.plot_type == PlotType.SPATIAL
        for plot_properties in self.axes
    )


# pylint: disable=invalid-name
class PlotData:
  """Class for all plot related data with dynamic variable access.

  All variables from the output file datasets are accessible as attributes.
  """

  def __init__(
      self,
      data_tree: xr.DataTree,
  ):
    """Initialize PlotData with TORAX output DataTree."""
    self._top_level_dataset = data_tree.dataset
    if output_keys.TIME not in self._top_level_dataset:
      raise ValueError('Time variable not found in top-level dataset.')
    self._scalars_dataset = data_tree.children[output_keys.SCALARS].dataset
    self._profiles_dataset = data_tree.children[output_keys.PROFILES].dataset
    self._numerics_dataset = data_tree.children[output_keys.NUMERICS].dataset
    auxiliary_tree = data_tree.children.get(output_keys.AUXILIARY)
    sawtooth_tree = (
        auxiliary_tree.children.get(output_keys.SAWTOOTH)
        if auxiliary_tree is not None
        else None
    )
    self._sawtooth_dataset = (
        sawtooth_tree.dataset if sawtooth_tree is not None else None
    )

  def _sawtooth_transport(self, key: str) -> np.ndarray | float:
    if self._sawtooth_dataset is not None and key in self._sawtooth_dataset:
      return self._sawtooth_dataset[key].to_numpy()
    return 0.0

  @property
  def chi_total_i(self) -> np.ndarray:
    return (
        self.chi_turb_i
        + self.chi_neo_i
        + self._sawtooth_transport(output_keys.CHI_SAWTOOTH_I)
    )

  @property
  def chi_total_e(self) -> np.ndarray:
    return (
        self.chi_turb_e
        + self.chi_neo_e
        + self._sawtooth_transport(output_keys.CHI_SAWTOOTH_E)
    )

  @property
  def D_total_e(self) -> np.ndarray:
    return (
        self.D_turb_e
        + self.D_neo_e
        + self._sawtooth_transport(output_keys.D_SAWTOOTH_E)
    )

  @property
  def line_average_Z_eff(self) -> np.ndarray:
    """Line average effective charge."""
    return self._profiles_dataset['Z_eff'].to_numpy().mean(axis=1)

  @property
  def V_neo_total_e(self) -> np.ndarray:
    return self.V_neo_e + self.V_neo_ware_e

  @property
  def V_total_e(self) -> np.ndarray:
    return self.V_turb_e + self.V_neo_total_e

  @property
  def P_sink(self) -> np.ndarray:
    """Total electron heating sink power [MW].

    Calculated as sum of bremsstrahlung, radiation, and cyclotron losses.
    """
    return (
        self._scalars_dataset['P_bremsstrahlung_e'].to_numpy()
        + self._scalars_dataset['P_impurity_radiation_e'].to_numpy()
        + self._scalars_dataset['P_cyclotron_radiation_e'].to_numpy()
    )

  @property
  def P_auxiliary(self) -> np.ndarray:
    """Total auxiliary power [MW]."""
    return self._scalars_dataset['P_aux_total'].to_numpy()

  @property
  def t(self) -> np.ndarray:
    """Accessor for the time coordinate."""
    return self._top_level_dataset[output_keys.TIME].to_numpy()

  def __getattr__(self, name: str) -> np.ndarray:
    """Dynamically access variables from the output datasets.

    Args:
      name: Name of the variable to access.

    Returns:
      A numpy array containing the variable data.
    """
    # 1. Search in profiles dataset
    if self._profiles_dataset is not None and name in self._profiles_dataset:
      return self._profiles_dataset[name].to_numpy()

    # 2. Search in scalars dataset
    if self._scalars_dataset is not None and name in self._scalars_dataset:
      return self._scalars_dataset[name].to_numpy()

    # 3. Search in top-level dataset (for coordinates etc)
    if self._top_level_dataset is not None and name in self._top_level_dataset:
      return self._top_level_dataset[name].to_numpy()

    # 4. Search in numerics dataset
    if self._numerics_dataset is not None and name in self._numerics_dataset:
      return self._numerics_dataset[name].to_numpy()

    # 5. Search in auxiliary/sawtooth dataset
    if self._sawtooth_dataset is not None and name in self._sawtooth_dataset:
      return self._sawtooth_dataset[name].to_numpy()

    # 6. Check if it is a known optional variable that defaults to zero
    if name in _OPTIONAL_PROFILE_ATTRS:
      return self._get_zero_profile(name, _OPTIONAL_PROFILE_ATTRS[name])

    raise AttributeError(
        f"'{type(self).__name__}' object has no attribute '{name}'. "
        f"Variable '{name}' not found in output file datasets."
    )

  def _get_zero_profile(self, name: str, grid_type: _GridType) -> np.ndarray:
    """Generates a zero-filled array with the correct shape."""
    time_steps = len(self.t)
    match grid_type:
      case _GridType.CELL:
        spatial_steps = len(self.rho_cell_norm)
      case _GridType.FACE:
        spatial_steps = len(self.rho_face_norm)
      case _:
        raise ValueError(f"Unknown grid type '{grid_type}' for {name}")
    return np.zeros((time_steps, spatial_steps))

  def available_variables(self) -> set[str]:
    """Returns a set of all available attribute names for validation."""
    attrs = set()

    # Add all properties (from the class definition)
    for name, _ in inspect.getmembers(
        type(self), lambda x: isinstance(x, property)
    ):
      attrs.add(name)

    datasets = [
        self._profiles_dataset,
        self._scalars_dataset,
        self._top_level_dataset,
        self._numerics_dataset,
        self._sawtooth_dataset,
    ]

    for ds in datasets:
      if ds is not None:
        for var in ds.data_vars:
          attrs.add(str(var))

    for name in _OPTIONAL_PROFILE_ATTRS:
      attrs.add(name)

    return attrs


def _transform_data(ds: xr.Dataset) -> xr.Dataset:
  """Transforms dataset variables to plotting units."""
  # TODO(b/414755419)
  ds = ds.copy()

  transformations = {
      output_keys.J_TOROIDAL_TOTAL: 1e6,  # A/m^2 to MA/m^2
      output_keys.J_TOROIDAL_OHMIC: 1e6,  # A/m^2 to MA/m^2
      output_keys.J_TOROIDAL_ANOMALOUS_PSI_DIFFUSION: 1e6,  # A/m^2 to MA/m^2
      output_keys.J_TOROIDAL_BOOTSTRAP: 1e6,  # A/m^2 to MA/m^2
      output_keys.J_TOROIDAL_EXTERNAL: 1e6,  # A/m^2 to MA/m^2
      output_keys.J_TOROIDAL_GENERIC_CURRENT: 1e6,  # A/m^2 to MA/m^2
      output_keys.I_BOOTSTRAP: 1e6,  # A to MA
      output_keys.I_P_PROFILE: 1e6,  # A to MA
      output_keys.I_P: 1e6,  # A to MA
      output_keys.J_TOROIDAL_ECRH: 1e6,  # A/m^2 to MA/m^2
      output_keys.J_TOROIDAL_NBI: 1e6,  # A/m^2 to MA/m^2
      'p_icrh_i': 1e6,  # W/m^3 to MW/m^3
      'p_icrh_e': 1e6,  # W/m^3 to MW/m^3
      'p_nbi_i': 1e6,  # W/m^3 to MW/m^3
      'p_nbi_e': 1e6,  # W/m^3 to MW/m^3
      'p_generic_heat_i': 1e6,  # W/m^3 to MW/m^3
      'p_generic_heat_e': 1e6,  # W/m^3 to MW/m^3
      'p_ecrh_e': 1e6,  # W/m^3 to MW/m^3
      'p_alpha_i': 1e6,  # W/m^3 to MW/m^3
      'p_alpha_e': 1e6,  # W/m^3 to MW/m^3
      'p_ohmic_e': 1e6,  # W/m^3 to MW/m^3
      'p_bremsstrahlung_e': 1e6,  # W/m^3 to MW/m^3
      'p_cyclotron_radiation_e': 1e6,  # W/m^3 to MW/m^3
      'p_impurity_radiation_e': 1e6,  # W/m^3 to MW/m^3
      'p_ei_exchange_i': 1e6,  # W/m^3 to MW/m^3
      'p_ei_exchange_e': 1e6,  # W/m^3 to MW/m^3
      'P_ohmic_e': 1e6,  # W to MW
      'P_aux_total': 1e6,  # W to MW
      'P_alpha_total': 1e6,  # W to MW
      'P_bremsstrahlung_e': 1e6,  # W to MW
      'P_cyclotron_radiation_e': 1e6,  # W to MW
      'P_ecrh_e': 1e6,  # W to MW
      output_keys.P_NBI_I: 1e6,  # W to MW
      output_keys.P_NBI_E: 1e6,  # W to MW
      output_keys.P_NBI_TOTAL: 1e6,  # W to MW
      'P_impurity_radiation_e': 1e6,  # W to MW
      'I_ecrh': 1e6,  # A to MA
      'I_generic_current': 1e6,  # A to MA
      output_keys.I_NBI: 1e6,  # A to MA
      'W_thermal_total': 1e6,  # J to MJ
      output_keys.N_E: 1e20,  # m^-3 to 10^{20} m^-3
      output_keys.N_I: 1e20,  # m^-3 to 10^{20} m^-3
      output_keys.N_IMPURITY_TOTAL: 1e20,  # m^-3 to 10^{20} m^-3
      output_keys.N_IMPURITY_BUNDLED: 1e20,  # m^-3 to 10^{20} m^-3
  }

  for var_name, scale in transformations.items():
    if var_name in ds:
      ds[var_name] /= scale

  return ds


def _data_tree_to_plot_data(data_tree: xr.DataTree) -> PlotData:
  """Converts an xr.DataTree to a PlotData object with unit transformations."""
  return PlotData(
      xr.map_over_datasets(_transform_data, data_tree.copy(deep=True))
  )


def load_data(filename: str) -> PlotData:
  """Loads an xr.Dataset from a file, handling coordinate name changes."""

  data_tree = output.load_state_file(filename)
  return _data_tree_to_plot_data(data_tree)


def _get_file_path(outfile: str) -> str:
  """Gets the absolute path to the file."""
  possible_paths = [outfile]
  path_check_fns = [path.exists]

  for path_check_fn, possible_path in zip(
      path_check_fns, possible_paths, strict=True
  ):
    if path_check_fn(possible_path):
      return possible_path

  raise ValueError(f'Could not find {outfile}. Tried {possible_paths}.')


def _get_title_from_paths(paths: Mapping[str, str]) -> str:
  """Gets the title for the plot."""
  names = [
      f'({i+1}) {path.basename(filepath)}'
      for i, filepath in enumerate(paths.values())
  ]
  return '  &  '.join(names)


def plot_run(
    plot_config: FigureProperties,
    outfiles: Mapping[str, str],
    interactive: bool = True,
) -> go.Figure:
  """Plots one or more runs from output files.

  Args:
    plot_config: Configuration for the figure layout and subplots.
    outfiles: A mapping ``{label: filepath}`` where *label* is the string that
      will appear in the plot legend and *filepath* is the path to the output
      ``.nc`` file.
    interactive: If True, calls ``fig.show()`` before returning.

  Returns:
    A plotly ``go.Figure``.
  """
  fig_title = plot_config.figure_title or _get_title_from_paths(outfiles)

  named_data_trees: dict[str, xr.DataTree] = {
      name: output.load_state_file(_get_file_path(filepath))
      for name, filepath in outfiles.items()
  }
  return plot_run_from_data_tree(
      plot_config,
      named_data_trees,
      interactive=interactive,
      fig_title=fig_title,
  )


def plot_run_from_data_tree(
    plot_config: FigureProperties,
    data_trees: Mapping[str, xr.DataTree],
    interactive: bool = True,
    fig_title: str = 'Torax Simulation Results',
) -> go.Figure:
  """Plots one or more runs from in-memory DataTrees.

  Args:
    plot_config: Configuration for the figure layout and subplots.
    data_trees: A mapping ``{label: xr.DataTree}`` where *label* is the string
      that will appear in the plot legend for that dataset.
    interactive: If True, calls ``fig.show()`` before returning.
    fig_title: Title of the figure.

  Returns:
    A plotly ``go.Figure``.
  """
  named_plot_data: dict[str, PlotData] = {
      name: _data_tree_to_plot_data(dt) for name, dt in data_trees.items()
  }

  for name, plotdata in named_plot_data.items():
    available_vars = plotdata.available_variables()
    for cfg in plot_config.axes:
      for attr in cfg.attrs:
        if attr not in available_vars:
          raise ValueError(
              f"Attribute '{attr}' in plot_config was not found in "
              f'output file: {name}'
          )

  fig = create_plotly_figure(plot_config, named_plot_data, title=fig_title)
  if interactive:
    fig.show()

  return fig


def _latex_to_html(latex_str: str) -> str:
  """Convert 'text $math$' -> 'html_str'."""

  # 1. Strip math delimiters and tildes.
  html = latex_str.replace('$', '').replace('~', ' ')
  html = re.sub(r'\\mathrm', '', html)

  # 2. Handle Braced Subscripts/Superscripts.
  # Matches _{text} or ^{text}
  html = re.sub(r'_\{([^}]*)\}', r'<sub>\1</sub>', html)
  html = re.sub(r'\^\{([^}]*)\}', r'<sup>\1</sup>', html)

  # 3. Handle Single Character Subscripts/Superscripts.
  # Matches _x or ^x (where x is any alphanumeric)
  html = re.sub(r'_([a-zA-Z0-9])', r'<sub>\1</sub>', html)
  html = re.sub(r'\^([a-zA-Z0-9])', r'<sup>\1</sup>', html)

  # 4. Greek Letter Map.
  greek_map = {r'\psi': 'ψ', r'\chi': 'χ'}

  for latex_char, html_entity in greek_map.items():
    html = html.replace(latex_char, html_entity)

  html = re.sub(r'\\dot\{([^}]*)\}', r'\1&#775;', html)
  html = re.sub(r'\\hat\{([^}]*)\}', r'\1&#770;', html)
  html = re.sub(r'\\langle', '<', html)
  html = re.sub(r'\\rangle', '>', html)
  return html


def _transform_string(input_str: str) -> str:
  """Convert 'text $math$' -> 'html_str'."""

  match_grp = re.match(
      r'^(?!(?:\s*)\$[^$]+\$(?:\s*)$)(?=.*[a-zA-Z0-9]).*\$.+\$.*$', input_str
  )
  if match_grp:
    return _latex_to_html(input_str)
  else:
    return input_str


def _subplot_prefix(idx: int) -> str:
  result = ''

  # 97 is the ASCII code for the letter 'a'. Loop to handle scaling past 26
  # For example, 26 -> aa, 27 -> ab, etc.
  while True:
    result = chr(97 + (idx % 26)) + result
    idx = (idx // 26) - 1
    if idx < 0:
      break

  return f'({result})'


def _setup_subplots(plot_config: FigureProperties) -> go.Figure:
  """Setup subplots for the figure."""

  subplot_titles = []
  rows, cols = plot_config.rows, plot_config.cols
  axes = plot_config.axes
  for i in range(rows * cols):
    if i < len(axes):
      is_spatial = axes[i].plot_type == PlotType.SPATIAL
      x_label = 'Radius (ρ<sub>norm</sub>)' if is_spatial else 'Time [s]'

      # TODO(b/323504363): Make plot axes labels in html instead of manual
      # conversion from latex to html.
      prefix = _subplot_prefix(i)
      subplot_title = (
          f'{prefix} {_transform_string(axes[i].ylabel)} vs {x_label}'
      )
      subplot_titles.append(subplot_title)
    else:
      subplot_titles.append('')

  fig = subplots.make_subplots(
      rows=rows,
      cols=cols,
      subplot_titles=subplot_titles,
  )
  fig.update_annotations(
      font=dict(
          family=plot_config.font_family, size=plot_config.subplot_title_size
      )
  )
  return fig


def _get_limit(
    plotdata: PlotData,
    attrs: tuple[str, ...],
    percentile: float,
    include_first_timepoint: bool,
) -> float:
  """Gets the limit for a set of attributes based a histogram percentile."""
  time_steps = len(plotdata.t)
  if time_steps == 0:
    raise ValueError('No timepoints found in dataset.')

  if include_first_timepoint or time_steps == 1:
    values = np.concatenate(
        [getattr(plotdata, attr).flatten() for attr in attrs]
    )
  else:
    values = np.concatenate(
        [getattr(plotdata, attr)[1:, :].flatten() for attr in attrs]
    )

  if values.size == 0:
    raise ValueError(f'No data supplied for attributes {attrs}.')

  return np.percentile(values, percentile)


def _get_y_limits(
    datasets: Sequence[PlotData],
    cfg: PlotProperties,
) -> tuple[float, float]:
  """Gets the y limits for a set of attributes."""
  if not datasets:
    raise ValueError('No datasets provided.')
  attrs, lower_percentile, upper_percentile, include_first_timepoint = (
      cfg.attrs,
      cfg.lower_percentile,
      cfg.upper_percentile,
      cfg.include_first_timepoint,
  )
  ymin = np.inf
  ymax = -np.inf

  for dataset in datasets:
    ymin = min(
        ymin,
        _get_limit(dataset, attrs, lower_percentile, include_first_timepoint),
    )
    ymax = max(
        ymax,
        _get_limit(dataset, attrs, upper_percentile, include_first_timepoint),
    )

  lower_bound = ymin / 1.05 if ymin > 0 else ymin * 1.05
  if cfg.ylim_min_zero:
    lower_bound = min(lower_bound, 0)
  if lower_bound == 0:
    lower_bound = -0.1
  upper_bound = ymax * 1.05

  return lower_bound, upper_bound


def _add_traces_and_update_axes(
    fig: go.Figure,
    plot_config: FigureProperties,
    named_datasets: Mapping[str, PlotData],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, list[int]]]:
  """Adds traces to the figure and updates axes."""
  spatial_traces_info = []
  timestamp_line_info = []
  dataset_trace_indices = {ds_name: [] for ds_name in named_datasets}
  trace_count = 0
  datasets = list(named_datasets.values())

  for i, axis_config in enumerate(plot_config.axes):
    row, col = (i // plot_config.cols) + 1, (i % plot_config.cols) + 1
    is_spatial = axis_config.plot_type == PlotType.SPATIAL
    prefix = _subplot_prefix(i)
    colors = itertools.cycle(axis_config.colors)

    for attr, label in zip(axis_config.attrs, axis_config.labels):

      color = next(colors)
      for idx, (ds_name, dataset) in enumerate(named_datasets.items()):
        if axis_config.suppress_zero_values and np.all(
            getattr(dataset, attr) == 0
        ):
          continue

        if is_spatial:
          x = get_rho(dataset, attr)
          y = getattr(dataset, attr)[axis_config.profile_time_index, :]

          # Record this trace so the slider can find it later
          spatial_traces_info.append({
              'trace_idx': trace_count,
              'attr': attr,
              'dataset': dataset,
              'x': x,
          })
        else:
          # Time series plots (static)
          x = dataset.t
          y = getattr(dataset, attr)

        label_html = f"{prefix} {_transform_string(f'{label} ({ds_name})')}"
        dash = _DASH_PATTERNS[idx % len(_DASH_PATTERNS)]
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode='lines',
                name=label_html,
                showlegend=True,
                legendgroup=prefix,
                line=dict(color=color, dash=dash),
            ),
            row=row,
            col=col,
        )
        dataset_trace_indices[ds_name].append(trace_count)
        trace_count += 1

    # Add vertical line to denote current slider time for time series plots
    if not is_spatial:
      ylow, yhigh = _get_y_limits(datasets, axis_config)
      fig.add_trace(
          go.Scatter(
              x=[datasets[0].t[0], datasets[0].t[0]],
              y=[ylow, yhigh],
              mode='lines',
              name='Current Time',
              showlegend=False,
              line=dict(color='gray', width=1, dash='dot'),
          ),
          row=row,
          col=col,
      )
      timestamp_line_info.append({
          'trace_idx': trace_count,
          'y': [ylow, yhigh],
      })
      trace_count += 1

    # Update Axes Labels
    x_axis_kwargs = dict(
        tickfont=dict(
            family=plot_config.font_family, size=plot_config.tick_size
        ),
        row=row,
        col=col,
    )
    if is_spatial:
      x_axis_kwargs['tickvals'] = list(plot_config.tickvals_rho)  # pyrefly: ignore[bad-assignment]
      x_axis_kwargs['range'] = [  # pyrefly: ignore[bad-assignment]
          min(plot_config.tickvals_rho),
          max(plot_config.tickvals_rho),
      ]
    else:
      x_axis_kwargs['nticks'] = plot_config.nticks_time
    fig.update_xaxes(**x_axis_kwargs)
    ylow, yhigh = _get_y_limits(datasets, axis_config)
    fig.update_yaxes(
        tickfont=dict(
            family=plot_config.font_family, size=plot_config.tick_size
        ),
        row=row,
        col=col,
        range=(ylow, yhigh),
    )

  return spatial_traces_info, timestamp_line_info, dataset_trace_indices


# Animation options used by the slider steps. 'immediate' jumps straight to the
# requested frame, and redraw=False updates the traces in place instead of
# re-rendering the whole figure, which dominates the cost of a slider move.
_ANIMATION_ARGS: Final[dict[str, Any]] = {
    'mode': 'immediate',
    'frame': {'duration': 0, 'redraw': False},
    'transition': {'duration': 0},
}


def _get_trace_update(
    t_val: float,
    spatial_traces_info: list[dict[str, Any]],
    timestamp_line_info: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[int]]:
  """Returns the (restyle args, trace indices) showing a single timepoint."""
  y_updates = []
  x_updates = []
  trace_indices = []

  for info in spatial_traces_info:
    # Find the nearest time index in this dataset for the target time.
    dataset_t = info['dataset'].t
    nearest_t_idx = int(np.argmin(np.abs(dataset_t - t_val)))
    val_array = getattr(info['dataset'], info['attr'])
    y_updates.append(val_array[nearest_t_idx, :])
    x_updates.append(info['x'])
    trace_indices.append(info['trace_idx'])

  for info in timestamp_line_info:
    y_updates.append(info['y'])
    x_updates.append([t_val, t_val])
    trace_indices.append(info['trace_idx'])

  return {'y': y_updates, 'x': x_updates}, trace_indices


def _build_frames(
    data: PlotData,
    spatial_traces_info: list[dict[str, Any]],
    timestamp_line_info: list[dict[str, Any]],
) -> list[go.Frame]:
  """Builds one animation frame per timestep of the master clock.

  Slider steps animate to these frames rather than carrying the data
  themselves, so that each timepoint is stored once and moving the slider
  updates the traces in place instead of re-rendering the whole figure.

  Args:
    data: The dataset used as the master clock for the frames.
    spatial_traces_info: Info on the traces updated by the slider.
    timestamp_line_info: Info on the vertical lines marking the current time.

  Returns:
    A list of frames, named by their index in ``data1.t``.
  """
  # Fetch each profile once rather than per frame, since attribute access on
  # PlotData converts the underlying xarray variable to a numpy array.
  spatial_data = [
      (info['dataset'].t, getattr(info['dataset'], info['attr']))
      for info in spatial_traces_info
  ]

  frames = []
  for frame_idx, t_val in enumerate(data.t):
    frame_data = []
    trace_indices = []

    for info, (dataset_t, val_array) in zip(
        spatial_traces_info, spatial_data, strict=True
    ):
      # Find the nearest time index in this dataset for the target time.
      nearest_t_idx = int(np.argmin(np.abs(dataset_t - t_val)))
      # x is static for spatial traces, so only y is carried by the frame.
      frame_data.append({'y': val_array[nearest_t_idx, :]})
      trace_indices.append(info['trace_idx'])

    for info in timestamp_line_info:
      frame_data.append({'x': [t_val, t_val]})
      trace_indices.append(info['trace_idx'])

    frames.append(
        go.Frame(
            name=str(frame_idx),
            data=frame_data,
            traces=trace_indices,
        )
    )
  return frames


def _get_slider_steps(
    data: PlotData,
    linear_time: bool = False,
) -> list[dict[str, Any]]:
  """Generates slider steps animating to the frames built by _build_frames.

  Args:
    data: The dataset used as the master clock for the frames.
    linear_time: If True, the slider ticks will be linearly spaced in time.
      Otherwise, the slider ticks will follow the timesteps taken by the sim.
      Ticks will always use data as the master clock.

  Returns:
    A list of slider steps.
  """
  if linear_time:
    t_min = np.min(data.t)
    t_max = np.max(data.t)
    num_steps = len(data.t)
    t_vals = np.linspace(t_min, t_max, num_steps)

  else:
    t_vals = data.t

  steps = []
  for t_val in t_vals:
    # Both slider modes share the same frames, and thus the same data.
    frame_idx = int(np.argmin(np.abs(data.t - t_val)))
    steps.append({
        'method': 'animate',
        'label': f'{t_val:.3f}s',
        'args': [[str(frame_idx)], _ANIMATION_ARGS],
    })
  return steps


def _build_slider(
    fig: go.Figure,
    data1: PlotData,
    spatial_traces_info: list[dict[str, Any]],
    timestamp_line_info: list[dict[str, Any]],
    plot_config: FigureProperties,
) -> None:
  """Builds the slider for spatial plots."""
  if not spatial_traces_info and not timestamp_line_info:
    return

  # Increase bottom margin to create whitespace for slider and dropdown.
  current_margin = plot_config.margin
  new_margin = dict(current_margin) if current_margin else {}
  new_margin['b'] = new_margin.get('b', 50) + 100
  fig.update_layout(margin=new_margin)

  fig.frames = _build_frames(data1, spatial_traces_info, timestamp_line_info)

  steps_timesteps = _get_slider_steps(data1, linear_time=False)
  steps_linear_time = _get_slider_steps(data1, linear_time=True)

  # Switching slider mode resets the figure to the first timepoint, which the
  # buttons apply directly since a button cannot both relayout and animate.
  first_trace_update, first_trace_indices = _get_trace_update(
      data1.t[0], spatial_traces_info, timestamp_line_info
  )

  slider_linear_time = {
      'active': 0,
      'currentvalue': {'prefix': 'Time: ', 'suffix': ' s'},
      'steps': steps_linear_time,
      'len': 0.85,
      'x': 0.0,
      'y': -0.1,
      'yanchor': 'middle',
  }

  fig.update_layout(sliders=[slider_linear_time])

  fig.update_layout(
      updatemenus=list(fig.layout.updatemenus)
      + [
          dict(
              type='buttons',
              direction='right',
              active=0,
              buttons=[
                  dict(
                      args=[
                          first_trace_update,
                          {
                              'sliders[0].steps': steps_linear_time,
                              'sliders[0].active': 0,
                          },
                          first_trace_indices,
                      ],
                      label='Plasma time',
                      method='update',
                  ),
                  dict(
                      args=[
                          first_trace_update,
                          {
                              'sliders[0].steps': steps_timesteps,
                              'sliders[0].active': 0,
                          },
                          first_trace_indices,
                      ],
                      label='Simulation steps',
                      method='update',
                  ),
              ],
              showactive=True,
              x=0.9,
              xanchor='left',
              y=-0.15,
              yanchor='middle',
              pad={'t': 2, 'b': 2, 'l': 5, 'r': 5},
          )
      ]
  )

  fig.add_annotation(
      text='Slider mode',
      x=0.9,
      y=-0.095,
      xref='paper',
      yref='paper',
      showarrow=False,
      xanchor='left',
      yanchor='bottom',
      font=dict(
          family=plot_config.font_family, size=plot_config.subplot_title_size
      ),
  )


def _update_global_layout(
    fig: go.Figure,
    plot_config: FigureProperties,
    title_override: str | None = None,
) -> None:
  """Updates the global layout of the figure."""
  layout_args = {
      'title': {
          'text': title_override or plot_config.figure_title,
          'x': 0.5,
          'font': {'size': plot_config.title_size},
      },
      'margin': plot_config.margin,
      'showlegend': True,
      'legend': dict(
          tracegroupgap=plot_config.legend_spacing,
          groupclick='toggleitem',
          x=_LEGEND_X,
          xanchor='left',
          y=_LEGEND_Y,
          yanchor='top',
      ),
      'font': dict(family=plot_config.font_family),
  }

  if plot_config.height:
    layout_args['height'] = plot_config.height  # pyrefly: ignore[bad-assignment]
  else:
    layout_args['autosize'] = True

  fig.update_layout(**layout_args)
  fig.update_annotations(
      font=dict(
          family=plot_config.font_family, size=plot_config.subplot_title_size
      )
  )


def _run_combinations(names: Sequence[str]) -> list[tuple[str, ...]]:
  """Lists the run subsets to offer in the visibility dropdown.

  For up to 5 runs, every non-empty combination is offered (so any subset of
  runs can be selected). Beyond that the combinations would explode
  (2**n - 1 options), so only "all runs" and each run in isolation are
  offered.

  Args:
    names: The run names to generate combinations for.

  Returns:
    A list of tuples, each representing a subset of run names. Ordered from
    largest to smallest subset size.
  """
  if len(names) > 5:
    return [tuple(names)] + [(name,) for name in names]
  combos = []
  for size in range(len(names), 0, -1):
    combos.extend(itertools.combinations(names, size))
  return combos


def _build_run_visibility_dropdown(
    fig: go.Figure,
    plot_config: FigureProperties,
    dataset_trace_indices: Mapping[str, list[int]],
) -> None:
  """Adds a dropdown to select which runs' traces are shown.

  Each option is a precomputed combination of runs (e.g. "All", a single run,
  or a "+"-joined pair) that is applied in full on click.

  The dropdown is placed above the legend (which is top-anchored at y=1).

  Args:
    fig: The figure to add the dropdown to.
    plot_config: Configuration for the figure layout and subplots.
    dataset_trace_indices: A mapping ``{dataset_label: trace_indices}`` giving
      the indices in ``fig.data`` of all traces belonging to each run.
  """
  names = list(dataset_trace_indices.keys())
  if len(names) < 2:
    return

  all_indices = sorted(
      itertools.chain.from_iterable(dataset_trace_indices.values())
  )

  options = []
  for combo in _run_combinations(names):
    visible_indices = set(
        itertools.chain.from_iterable(
            dataset_trace_indices[name] for name in combo
        )
    )
    visibility = [
        True if idx in visible_indices else 'legendonly' for idx in all_indices
    ]
    label = 'All' if len(combo) == len(names) else ' + '.join(combo)
    options.append(
        dict(
            label=label,
            method='restyle',
            args=[{'visible': visibility}, all_indices],
        )
    )

  # "Legend" is left-aligned with the legend's left edge, and the dropdown's
  # left edge is placed immediately after the "Legend" label's right edge.
  # Plotly cannot report the label's actual rendered width at figure-build
  # time, so `_LEGEND_LABEL_WIDTH_ESTIMATE` is a rough estimate that may need
  # adjustment. The two elements share the same y and use yanchor='middle',
  # so they are exactly vertically centered with respect to each other.
  dropdown_x = _LEGEND_X + _LEGEND_LABEL_WIDTH_ESTIMATE
  label_y = _CONTROLS_ROW_Y
  fig.add_annotation(
      text='Legend',
      x=_LEGEND_X,
      y=label_y,
      xref='paper',
      yref='paper',
      showarrow=False,
      xanchor='left',
      yanchor='middle',
      font=dict(
          family=plot_config.font_family, size=plot_config.subplot_title_size
      ),
  )
  fig.update_layout(
      updatemenus=list(fig.layout.updatemenus)
      + [
          dict(
              type='dropdown',
              direction='down',
              x=dropdown_x,
              xanchor='left',
              y=label_y,
              yanchor='middle',
              showactive=True,
              active=0,
              buttons=options,
          )
      ]
  )


def create_plotly_figure(
    plot_config: FigureProperties,
    datasets: Mapping[str, PlotData],
    title: str = 'Torax Simulation Results',
) -> go.Figure:
  """Create a plotly figure.

  Args:
    plot_config: Configuration for the figure layout and subplots.
    datasets: A mapping ``{label: PlotData}`` where *label* is the string that
      will appear in the plot legend for that dataset.
    title: Title of the figure.

  Returns:
    A plotly ``go.Figure``.
  """
  fig = _setup_subplots(plot_config)

  spatial_traces_info, timestamp_line_info, dataset_trace_indices = (
      _add_traces_and_update_axes(fig, plot_config, datasets)
  )

  # Use the first dataset's time as the master clock for the slider.
  first_dataset = next(iter(datasets.values()))
  _update_global_layout(fig, plot_config, title)
  _build_run_visibility_dropdown(fig, plot_config, dataset_trace_indices)
  _build_slider(
      fig, first_dataset, spatial_traces_info, timestamp_line_info, plot_config
  )

  return fig


def get_rho(
    plotdata: PlotData,
    data_attr: str,
) -> np.ndarray:
  """Gets the correct rho coordinate for the data."""
  datalen = len(getattr(plotdata, data_attr)[0, :])
  if datalen == len(plotdata.rho_cell_norm):
    return plotdata.rho_cell_norm
  elif datalen == len(plotdata.rho_face_norm):
    return plotdata.rho_face_norm
  elif datalen == len(plotdata.rho_norm):
    return plotdata.rho_norm
  else:
    raise ValueError(
        f'Data {datalen} does not coincide with either the cell or face grids.'
    )
