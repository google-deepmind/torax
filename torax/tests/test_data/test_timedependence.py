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

"""Tests time dependent boundary conditions and sources.

I_p from parameters. implicit + pereverzev-corrigan, T_i+T_e+Psi, Pei standard
dens, pedestal, chi from QLKNN. Internal boundary conditions for T_i and T_e.
Includes time dependent I_p, P_total, and pedestal, mocking up current-overshoot
and an LH transition.
"""

CONFIG = {
    'profile_conditions': {
        'I_p_source': 'profile_conditions',
        'psi_source': 'geometry',
        'T_i': {0.0: {0.0: 10.0, 1.0: 1.0}},
        'T_e': {0.0: {0.0: 10.0, 1.0: 1.0}},
        'I_p': {0: 5e6, 4: 15e6, 6: 12e6, 8: 12e6},
        'n_e_right_bc': 0.5e20,
        'n_e_bar_is_f_GW': True,
        'normalize_n_e': True,
        'n_e_bar': 0.85,
        'n_e': {0: {0.0: 1.5, 1.0: 1.0}},
        'internal_boundary_conditions': {
            'model_name': 'prescribed',
            'T_i': {
                0.0: {(0.8, 1.0): {0.8: 2.0, 1.0: 1.0}},
                4.0: {(0.8, 1.0): {0.8: 4.0, 1.0: 1.0}},
            },
            'T_e': {
                0.0: {(0.8, 1.0): {0.8: 2.0, 1.0: 1.0}},
                4.0: {(0.8, 1.0): {0.8: 4.0, 1.0: 1.0}},
            },
        },
    },
    'numerics': {
        'evolve_current': True,
        # to shorten current diffusion time for the test
        'current_diffusion_time_reduction_factor': 50,
    },
    'plasma_composition': {},
    'geometry': {
        'model_name': 'chease',
        'geometry_file': 'iterhybrid.mat2cols',
    },
    'sources': {
        'generic_heat': {
            'gaussian_width': 0.18202270915319393,
            'P_total': {
                0: 20e6,
                9: 20e6,
                10: 120e6,
                15: 120e6,
            },  # in W
            'gaussian_location': 0.0,
        },
        'ei_exchange': {},
        'generic_current': {
            'fraction_of_total_current': 0.2,
            'gaussian_width': 0.05,
            'gaussian_location': 0.4,
        },
    },
    'pedestal': {
        'explicit_pedestal': False,
        'structure_model': {
            'model_name': 'set_T_top_n_top',
            'T_i_top': {0: 2, 4: 2, 6: 5, 8: 4},
            'T_e_top': {0: 2, 4: 2, 6: 5, 8: 4},
        },
        'formation_model': {
            'model_name': 'prescribed',
            'pedestal_active': ({0: False, 4: True}, 'step'),
        },
    },
    'transport': {
        'core_transport_models': {
            'qlknn': {
                'model_name': 'qlknn',
                'rho_min': 0.3,
            },
            'inner_patch': {
                'model_name': 'prescribed',
                'chi_i': 2.0,
                'chi_e': 2.0,
                'D_e': 0.2,
                'V_e': 0.0,
                'rho_max': 0.3,
            },
        },
        'smoothing_zones': [
            {
                'rho_min': 0.3,
                'rho_max': 1.0,
                'smoothing_width': 0.1,
            },
        ],
    },
    'solver': {
        'solver_type': 'linear',
        'use_fixed_point': False,
        'use_pereverzev': True,
    },
    'time_step_calculator': {
        'calculator_type': 'chi',
        'chi_timestep_prefactor': 150,
        'max_dt': 0.5,
        't_final': 10,
    },
}
