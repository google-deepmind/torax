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

"""Combined circular-geometry integration test covering orthogonal features.

Exercises combined transport (prescribed inner patch + Bohm-GyroBohm + CGM with
chi_D_ratio and time-dependent VR_D_ratio + prescribed pedestal transport +
explicit smoothing_zones), prescribed time-varying generic_current and fast
ions, relativistic bremsstrahlung with time-dependent Z_eff and Z_override, all
particle sources, bootstrap_multiplier=0, and linear solver with D_pereverzev=0.
"""

import numpy as np


def _gaussian(
    r: np.ndarray, center: float, width: float, amplitude: float
) -> np.ndarray:
  return amplitude * np.exp(-((r - center) ** 2) / (2 * width**2))


_TIMES = np.array([0.0, 2.0])
_GAUSS_R = np.linspace(0.0, 1.0, 32)
_GENERIC_CURRENT_PROFILES = np.array([
    _gaussian(_GAUSS_R, center=0.35, width=0.05, amplitude=1e6),
    _gaussian(_GAUSS_R, center=0.15, width=0.1, amplitude=1e6),
])
_FAST_ION_N = 1e18 * (1.0 - _GAUSS_R**2)
_FAST_ION_T = 50.0 * (1.0 - _GAUSS_R**2)

CONFIG = {
    'plasma_composition': {
        'Z_eff': {0: {0: 3.0, 1: 3.0}, 1: {0: 5.0, 1: 5.0}},
        'impurity': {
            'impurity_mode': 'fractions',
            'Z_override': {0: 10.0, 1: 30.0},
        },
    },
    'profile_conditions': {
        'I_p': 15e6,
        'I_p_source': 'profile_conditions',
        'psi_source': 'j',
        'n_e_bar': 0.8,
        'n_e_right_bc': 0.5,
        'n_e_right_bc_is_f_GW': True,
        'n_e_bar_is_f_GW': True,
        'normalize_n_e': True,
        'current_profile_nu': 0,
        'fast_ions': [{
            'source': 'nbi',
            'species': 'D',
            'n': {
                0.0: (_GAUSS_R, _FAST_ION_N * 0.0),
                2.0: (_GAUSS_R, _FAST_ION_N),
            },
            'n_right_bc': 0.0,
            'T': {
                0.0: (_GAUSS_R, _FAST_ION_T * 0.0),
                2.0: (_GAUSS_R, _FAST_ION_T),
            },
            'T_right_bc': 0.0,
        }],
    },
    'numerics': {
        'evolve_ion_heat': True,
        'evolve_electron_heat': True,
        'evolve_density': True,
        'evolve_current': True,
        'enable_fast_ions': True,
        'current_diffusion_time_reduction_factor': 100,
    },
    'geometry': {
        'model_name': 'circular',
    },
    'neoclassical': {
        'bootstrap_current': {
            'bootstrap_multiplier': 0.0,
        },
    },
    'sources': {
        'generic_current': {
            'mode': 'prescribed',
            'prescribed_values': {
                'j_parallel': (_TIMES, _GAUSS_R, _GENERIC_CURRENT_PROFILES),
            },
        },
        'generic_particle': {
            'S_total': 1e22,
            'particle_width': 0.25,
            'deposition_location': 0.0,
        },
        'gas_puff': {
            'S_total': 1e22,
            'puff_decay_length': 0.05,
        },
        'pellet': {
            'S_total': 2e22,
            'pellet_width': 0.1,
            'pellet_deposition_location': 0.85,
        },
        'generic_heat': {
            'P_total': 120e6,
            'gaussian_width': 0.25,
            'gaussian_location': 0.0,
        },
        'bremsstrahlung': {
            'use_relativistic_correction': True,
        },
        'ohmic': {},
        'ei_exchange': {},
    },
    'pedestal': {
        'structure_model': {
            'model_name': 'set_T_top_n_top',
            'n_e_top': 0.8,
            'n_e_top_is_f_GW': True,
        },
    },
    'transport': {
        'core_transport_models': {
            'inner_patch': {
                'model_name': 'prescribed',
                'chi_i': 1.0,
                'chi_e': 1.0,
                'D_e': 0.2,
                'V_e': 0.0,
                'rho_max': 0.3,
            },
            'bohm_gyrobohm': {
                'model_name': 'bohm_gyrobohm',
                'rho_min': 0.1,
                'rho_max': 0.9,
            },
            'cgm': {
                'model_name': 'cgm',
                'rho_min': 0.1,
                'rho_max': 0.9,
                'chi_D_ratio': 8,
                'VR_D_ratio': {0: -3.0, 1: 0.0},
            },
        },
        'pedestal_transport_models': {
            'prescribed': {
                'model_name': 'prescribed',
                'chi_i': 0.5,
                'chi_e': 0.5,
                'D_e': 0.2,
                'V_e': 0.0,
            },
        },
        'smoothing_zones': [
            {'rho_min': 0.0, 'rho_max': 0.5, 'smoothing_width': 0.05},
        ],
    },
    'solver': {
        'solver_type': 'linear',
        'use_fixed_point': False,
        'use_pereverzev': True,
        'D_pereverzev': 0.0,
    },
    'time_step_calculator': {
        'calculator_type': 'chi',
        't_final': 2,
    },
}
