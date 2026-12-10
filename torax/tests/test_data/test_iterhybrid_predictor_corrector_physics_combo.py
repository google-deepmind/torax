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

"""Combined ITER-hybrid predictor-corrector test covering orthogonal physics.

Combines cyclotron radiation, Lin-Liu ECRH/ECCD, time-dependent D/T isotope
mix, radial Z_eff profile, set_p_top_n_top pedestal, and QLKNN clip_inputs in
a single simulation to preserve full feature coverage with one compilation.
"""

import copy

import numpy as np
from torax.tests.test_data import test_iterhybrid_predictor_corrector

CONFIG = copy.deepcopy(test_iterhybrid_predictor_corrector.CONFIG)

# Replace generic current drive and electron heating with Lin-Liu ECRH/ECCD.
CONFIG['sources'].pop('generic_current')
CONFIG['sources']['generic_heat']['electron_heat_fraction'] = 0.0
CONFIG['sources']['generic_heat']['P_total'] = 16.32e6
CONFIG['sources']['ecrh'] = {
    'current_drive_efficiency': 2.0,
    'gaussian_width': 0.075,
    'gaussian_location': 0.36,
    'P_total': 34.68e6,
}

# Add cyclotron radiation heat sink.
CONFIG['sources']['cyclotron_radiation'] = {}

# Time-varying D/T isotope mix and parabolic radial Z_eff profile.
assert isinstance(CONFIG['plasma_composition'], dict)
CONFIG['plasma_composition']['main_ion'] = {
    'D': {0: 0.5, 2: 0.5, 3.5: 0.0, 5: 0.5},
    'T': {0: 0.5, 2: 0.5, 3.5: 1.0, 5: 0.5},
}
rhon = np.linspace(0, 1, 50)
zeff_min = 1.2
zeff_max = 2.8
zeff_diff = zeff_max - zeff_min
zeff = -4 * zeff_diff * rhon**2 + 4 * zeff_diff * rhon + zeff_min
CONFIG['plasma_composition']['Z_eff'] = (rhon, zeff)

# Constant pressure pedestal model (set_p_top_n_top).
CONFIG['pedestal'] = {
    'structure_model': {
        'model_name': 'set_p_top_n_top',
        'T_i_T_e_ratio': 1.0,
        'p_top': 89300.0,
        'n_e_top': 0.62e20,
        'rho_norm_top': 0.9,
    },
}

# Clipped QLKNN inputs.
CONFIG['transport']['core_transport_models']['qlknn']['clip_inputs'] = True
