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

"""Low-density L-mode hollow-T_e ITER scenario with off-axis ECH and TGLFNNukaea.

Stresses Newton-Raphson across flat and inverted electron temperature gradients
where turbulent heat flux splits between diffusive (`chi_e`) and convective
(`V_heat_turb_e`) channels, with low density so T_e / T_i ~ 2.
"""

import copy

from torax.tests.test_data import test_iterhybrid_predictor_corrector

CONFIG = copy.deepcopy(test_iterhybrid_predictor_corrector.CONFIG)

# L-mode (no pedestal) so temperature decays smoothly to the edge BC.
CONFIG['pedestal'] = {}

# Low-density ITER rampup/L-mode conditions for decoupled T_e / T_i ~ 2.
CONFIG['profile_conditions']['n_e_bar'] = 0.35
CONFIG['profile_conditions']['n_e_right_bc'] = 0.12e20
CONFIG['profile_conditions']['T_e'] = {0.0: {0.0: 3.0, 0.50: 7.0, 1.0: 0.2}}
CONFIG['profile_conditions']['T_i'] = {0.0: {0.0: 3.0, 1.0: 0.2}}

# Off-axis electron heating driving a sustained hollow T_e profile.
CONFIG['sources']['generic_heat'] = {
    'P_total': 30.0e6,
    'gaussian_location': 0.50,
    'gaussian_width': 0.08,
    'electron_heat_fraction': 1.0,
}
CONFIG['sources']['gas_puff']['S_total'] = 1.5e21
CONFIG['sources'].pop('generic_particle', None)
CONFIG['sources'].pop('pellet', None)
CONFIG['sources'].pop('fusion', None)
CONFIG['sources'].pop('impurity_radiation', None)

CONFIG['transport'] = {
    'core_transport_models': {
        'inner_patch': {
            'model_name': 'prescribed',
            'rho_max': 0.10,
            'chi_i': 1.0,
            'chi_e': 1.0,
            'D_e': 0.25,
            'V_e': 0.0,
        },
        'tglfnn_ukaea': {
            'model_name': 'tglfnn_ukaea',
            'machine': 'multimachine',
            'DV_effective': True,
            'rho_min': 0.10,
            'rho_max': 0.90,
        },
        'outer_patch': {
            'model_name': 'prescribed',
            'rho_min': 0.90,
            'rho_max': 1.0,
            'chi_i': 6.0,
            'chi_e': 6.0,
            'D_e': 0.3,
            'V_e': -0.3,
        },
    },
    'chi_min': 0.05,
    'chi_max': 100.0,
    'D_e_min': 0.05,
    # Temporarily 0.1 to avoid Forge float32 backtracking flakiness until
    # At_min=0.5 removes the remaining heat-channel backtracks.
    'smoothing_width': 0.1,
}

CONFIG['solver'] = {
    'solver_type': 'newton_raphson',
    'use_pereverzev': True,
    'residual_coarse_tol': 1e-4
}

CONFIG['time_step_calculator'] = {
    'calculator_type': 'chi',
    'chi_timestep_prefactor': 200.0,
    't_initial': 0.0,
    't_final': 4.0,
    'max_steps': 150,
}
