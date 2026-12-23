# Copyright 2025 DeepMind Technologies Limited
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

"""Tests combined multi-slice IMAS geometry and profiles.

Loads multi-slice IMAS equilibrium geometry (with trapped_fraction_source='file'
and prescribed psi from geometry), IMAS profile conditions, IMAS impurity
composition in n_e_ratios_Z_eff mode, and Mavrin impurity radiation.
"""
import copy

from torax._src.imas_tools.input import core_profiles
from torax._src.imas_tools.input import loader
from torax.tests.test_data import iterhybrid_base

imas_profiles1 = loader.load_imas_data(
    "core_profiles_ddv4_iterhybrid_rampup_conditions.nc", "core_profiles"
)
imas_profiles2 = loader.load_imas_data(
    "core_profiles_15MA_DT_50_50_flat_top_slice.nc", "core_profiles"
)
imas_data1 = core_profiles.profile_conditions_from_IMAS(imas_profiles1)
imas_data2 = core_profiles.plasma_composition_from_IMAS(
    imas_profiles2,
    t_initial=0.0,
    excluded_impurities=["Sn", "B"],
    main_ions_symbols=["D", "T"],
)

CONFIG = copy.deepcopy(iterhybrid_base.CONFIG)
CONFIG["geometry"] = {
    "model_name": "imas",
    "imas_filepath": "ITERhybrid_rampup_11_time_slices_COCOS17_IDS_ddv4.nc",
    "trapped_fraction_source": "file",
}
CONFIG["numerics"]["evolve_current"] = False
CONFIG["time_step_calculator"] = {
    "calculator_type": "fixed",
    "dt": 2.0,
    "t_final": 10.0,
}
# Dump all profile_conditions from the first IDS loaded.
CONFIG["profile_conditions"] = {
    **imas_data1,
    "I_p_source": "geometry",
    "psi": None,
    "psi_source": "geometry",
}
# Load just a specific key from the other IDS: impurity species dict.
CONFIG["plasma_composition"] = {
    "main_ion": {"D": 0.5, "T": 0.5},  # (bundled isotope average)
    "impurity": {
        "species": {
            **imas_data2["impurity"]["species"],
            "He3": None,
        },
        # Manually set one impurity ratio to None to agree with
        # the n_e_ratios_Z_eff impurity mode.
        "impurity_mode": "n_e_ratios_Z_eff",
    },
    "Z_eff": 1.6,  # sets impurity density
}
CONFIG["sources"]["impurity_radiation"] = {
    "model_name": "mavrin_fit",
}
# Use rampup-scale heating and pedestal values to match the rampup IMAS
# equilibrium and profiles.
CONFIG["sources"]["generic_heat"]["P_total"] = 10.0e6
CONFIG["pedestal"]["structure_model"].update({
    "T_i_top": 1.0,
    "T_e_top": 1.0,
    "n_e_top": 0.3e20,
})
