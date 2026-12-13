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

Exercises combined transport (prescribed inner patch, Bohm-GyroBohm, CGM with
chi_D_ratio and time-dependent VR_D_ratio, overwrite edge particle patch,
prescribed pedestal transport, and explicit smoothing_zones), prescribed
time-varying generic_current and fast ions, fusion and relativistic
bremsstrahlung with time-dependent D/T isotopes, time-varying radial Z_eff,
and Z_override, set_p_top_n_top pedestal, psi initialized from j_ohmic,
sinusoidal v_loop BC, all particle sources, bootstrap_multiplier=0, and
tolerance-based fixed-point linear solver with D_pereverzev=0.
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
_ZEFF_PARABOLIC_T0 = 1.2 + 6.4 * _GAUSS_R * (1.0 - _GAUSS_R)
_ZEFF_PARABOLIC_T1 = 2.0 + 8.0 * _GAUSS_R * (1.0 - _GAUSS_R)
_VLOOP_TIMES = np.linspace(0.0, 2.0, 100)
_VLOOP_LCFS = 0.087 + 0.1 * np.sin(2 * np.pi * _VLOOP_TIMES)

CONFIG = {
    'plasma_composition': {
        'main_ion': {
            'D': {0.0: 0.5, 1.0: 0.25, 2.0: 0.5},
            'T': {0.0: 0.5, 1.0: 0.75, 2.0: 0.5},
        },
        'Z_eff': {
            0.0: (_GAUSS_R, _ZEFF_PARABOLIC_T0),
            1.0: (_GAUSS_R, _ZEFF_PARABOLIC_T1),
        },
        'impurity': {
            'impurity_mode': 'fractions',
            'Z_override': {0: 10.0, 1: 30.0},
        },
    },
    'profile_conditions': {
        'I_p': 15e6,
        'I_p_source': 'profile_conditions',
        'psi_source': 'j',
        'initial_j_is_total_current': False,
        'psi_bc_source': 'v_loop',
        'v_loop_lcfs': (_VLOOP_TIMES, _VLOOP_LCFS),
        'n_e_bar': 0.8,
        'n_e_right_bc': 0.5,
        'n_e_right_bc_is_f_GW': True,
        'n_e_bar_is_f_GW': True,
        'normalize_n_e': True,
        'current_profile_nu': 2,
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
        'fusion': {},
        'ohmic': {},
        'ei_exchange': {},
    },
    'pedestal': {
        'structure_model': {
            'model_name': 'set_p_top_n_top',
            'T_i_T_e_ratio': 1.0,
            'p_top': 89300.0,
            'n_e_top': 0.8,
            'n_e_top_is_f_GW': True,
            'rho_norm_top': 0.9,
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
            'edge_particle_patch': {
                'model_name': 'prescribed',
                'rho_min': 0.8,
                'rho_max': 0.9,
                'merge_mode': 'overwrite',
                'D_e': 0.1,
                'V_e': -0.05,
                'disable_chi_i': True,
                'disable_chi_e': True,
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
        'use_fixed_point': True,
        'n_fixed_point_iterations': 20,
        'fixed_point_rtol': 1e-4,
        'fixed_point_termination_criterion': 'tolerance',
        'use_pereverzev': True,
        'D_pereverzev': 0.0,
    },
    'time_step_calculator': {
        'calculator_type': 'chi',
        't_final': 2,
    },
}
