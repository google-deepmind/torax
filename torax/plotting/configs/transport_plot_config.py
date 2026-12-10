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

"""Plotting configuration for Torax runs focusing on transport coefficients."""

from torax._src.output_tools import output_keys
from torax._src.plotting import plotruns_lib

PLOT_CONFIG = plotruns_lib.FigureProperties(
    rows=2,
    cols=4,
    axes=(
        plotruns_lib.PlotProperties(
            attrs=(
                output_keys.CHI_TURB_E,
                output_keys.CHI_TURB_I,
            ),
            labels=(
                r'$\chi_\mathrm{turb,e}$',
                r'$\chi_\mathrm{turb,i}$',
            ),
            ylabel=r'Turbulent heat conductivity $[m^2/s]$',
            upper_percentile=98.0,
            include_first_timepoint=False,
            ylim_min_zero=False,
        ),
        plotruns_lib.PlotProperties(
            attrs=(
                output_keys.V_HEAT_TURB_E,
                output_keys.V_HEAT_TURB_I,
            ),
            labels=(
                r'$V_\mathrm{heat,turb,e}$',
                r'$V_\mathrm{heat,turb,i}$',
            ),
            ylabel=r'Turbulent heat convectivity $[m/s]$',
            upper_percentile=98.0,
            lower_percentile=2.0,
            include_first_timepoint=False,
            ylim_min_zero=False,
            suppress_zero_values=True,
        ),
        plotruns_lib.PlotProperties(
            attrs=(output_keys.D_TURB_E,),
            labels=(r'$D_\mathrm{turb,e}$',),
            ylabel=r'Turbulent particle diffusivity $[m^2/s]$',
            upper_percentile=98.0,
            lower_percentile=2.0,
            include_first_timepoint=False,
            ylim_min_zero=False,
        ),
        plotruns_lib.PlotProperties(
            attrs=(output_keys.V_TURB_E,),
            labels=(r'$V_\mathrm{turb,e}$',),
            ylabel=r'Turbulent particle convectivity $[m/s]$',
            upper_percentile=98.0,
            lower_percentile=2.0,
            include_first_timepoint=False,
            ylim_min_zero=False,
        ),
        plotruns_lib.PlotProperties(
            attrs=(
                output_keys.CHI_NEO_E,
                output_keys.CHI_NEO_I,
            ),
            labels=(
                r'$\chi_\mathrm{neo,e}$',
                r'$\chi_\mathrm{neo,i}$',
            ),
            ylabel=r'Neoclassical heat conductivity $[m^2/s]$',
            upper_percentile=98.0,
            include_first_timepoint=False,
            ylim_min_zero=False,
            suppress_zero_values=True,
        ),
        plotruns_lib.PlotProperties(
            attrs=(
                output_keys.V_HEAT_NEO_E,
                output_keys.V_HEAT_NEO_I,
            ),
            labels=(
                r'$V_\mathrm{heat,neo,e}$',
                r'$V_\mathrm{heat,neo,i}$',
            ),
            ylabel=r'Neoclassical heat convectivity $[m/s]$',
            upper_percentile=98.0,
            lower_percentile=2.0,
            include_first_timepoint=False,
            ylim_min_zero=False,
            suppress_zero_values=True,
        ),
        plotruns_lib.PlotProperties(
            attrs=(output_keys.D_NEO_E,),
            labels=(r'$D_\mathrm{neo,e}$',),
            ylabel=r'Neoclassical particle diffusivity $[m^2/s]$',
            upper_percentile=98.0,
            lower_percentile=2.0,
            include_first_timepoint=False,
            ylim_min_zero=False,
            suppress_zero_values=True,
        ),
        plotruns_lib.PlotProperties(
            attrs=(
                'V_neo_total_e',
                output_keys.V_NEO_E,
                output_keys.V_NEO_WARE_E,
            ),
            labels=(
                r'$V_\mathrm{neo,e}+V_\mathrm{ware,e}$',
                r'$V_\mathrm{neo,e}$',
                r'$V_\mathrm{ware,e}$',
            ),
            ylabel=r'Neoclassical particle convectivity $[m/s]$',
            upper_percentile=98.0,
            lower_percentile=2.0,
            include_first_timepoint=False,
            ylim_min_zero=False,
            suppress_zero_values=True,
        ),
    ),
)
