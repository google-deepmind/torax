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

"""Cheap circular-geometry config with anomalous_psi_diffusion sawtooth."""

CONFIG = {
    'profile_conditions': {
        'I_p': 12e6,
        'I_p_source': 'profile_conditions',
        'psi_source': 'j',
        'current_profile_nu': 3.0,
        'T_i': {0.0: {0.0: 10.0, 1.0: 1.0}},
        'T_i_right_bc': 1.0,
        'T_e': {0.0: {0.0: 10.0, 1.0: 1.0}},
        'T_e_right_bc': 1.0,
        'n_e': {0.0: {0.0: 1.0e20, 1.0: 0.2e20}},
        'n_e_right_bc': 0.2e20,
    },
    'plasma_composition': {},
    'geometry': {
        'model_name': 'circular',
        'n_rho': 25,
    },
    'sources': {
        'ohmic': {},
        'generic_heat': {
            'P_total': 40e6,
            'gaussian_location': 0.0,
            'gaussian_width': 0.25,
        },
        'generic_current': {
            'fraction_of_total_current': 0.15,
            'gaussian_location': 0.0,
            'gaussian_width': 0.2,
        },
        'generic_particle': {
            'S_total': 1e22,
            'particle_width': 0.25,
            'deposition_location': 0.0,
        },
        'ei_exchange': {},
    },
    'pedestal': {},
    'transport': {
        'core_transport_models': {
            'prescribed': {
                'model_name': 'prescribed',
                'chi_i': 1.0,
                'chi_e': 1.0,
                'D_e': 0.5,
                'V_e': -0.2,
            }
        }
    },
    'solver': {
        'solver_type': 'newton_raphson',
    },
    'numerics': {
        'evolve_ion_heat': True,
        'evolve_electron_heat': True,
        'evolve_current': True,
        'evolve_density': True,
        'current_diffusion_time_reduction_factor': 50.0,
    },
    'time_step_calculator': {
        'calculator_type': 'fixed',
        't_final': 5.0,
        'dt': 0.5,
    },
    'mhd': {
        'sawtooth': {
            'sawtooth_type': 'continuous',
            'model': {
                'model_name': 'anomalous_psi_diffusion',
                'q_target': 1.0,
                'q_width': 0.02,
                'q_clamping_gain': 15.0,
                'chi_e_sawtooth': 2.0,
                'chi_i_sawtooth': 2.0,
                'D_e_sawtooth': 0.5,
                'mixing_radius_multiplier': 1.3,
            },
        }
    },
}
