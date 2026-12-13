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

"""Extended-physics ITER hybrid scenario with Newton-Raphson solver.

CHEASE/QLKNN scenario combining Lin-Liu ECRH/ECCD, cyclotron and Mavrin
impurity radiation (Ne+W via n_e_ratios), ExB rotation with Kim poloidal
velocity, Angioni-Sauter neoclassical transport, and forward Extended Lengyel
edge coupling.
"""

# Reference angular velocity used for Mach number and ExB shear calculations:
# omega_ref ~ sqrt(2 * T_i / m_i) / R_major ~ 1.5e5 rad/s.
_OMEGA_REF = 1.5e5

CONFIG = {
    'plasma_composition': {
        'main_ion': {'D': 0.5, 'T': 0.5},
        'impurity': {
            'impurity_mode': 'n_e_ratios',
            'species': {'Ne': 0.01, 'W': 1e-5},
        },
    },
    'profile_conditions': {
        'I_p': 10.5e6,
        'I_p_source': 'profile_conditions',
        'psi_source': 'geometry',
        'T_i': {0.0: {0.0: 15.0, 1.0: 0.2}},
        'T_i_right_bc': 0.2,
        'T_e': {0.0: {0.0: 15.0, 1.0: 0.2}},
        'T_e_right_bc': 0.2,
        'n_e_right_bc': 0.25e20,
        'n_e_bar_is_f_GW': True,
        'normalize_n_e': True,
        'n_e_bar': 0.8,
        'n_e': {0: {0.0: 1.5, 1.0: 1.0}},
        'toroidal_angular_velocity': {
            0.0: 0.25 * _OMEGA_REF,
            1.0: 0.0,
        },
    },
    'numerics': {
        'current_diffusion_time_reduction_factor': 200,
        'evolve_ion_heat': True,
        'evolve_electron_heat': True,
        'evolve_current': True,
        'evolve_density': True,
    },
    'geometry': {
        'model_name': 'chease',
        'geometry_file': 'iterhybrid.mat2cols',
        'R_major': 6.2,
        'a_minor': 2.0,
        'B_0': 5.3,
    },
    'sources': {
        'ecrh': {
            'current_drive_efficiency': 2.0,
            'gaussian_width': 0.075,
            'gaussian_location': 0.36,
            'P_total': 34.68e6,
        },
        'generic_heat': {
            'gaussian_location': 0.12741589640723575,
            'gaussian_width': 0.07280908366127758,
            'P_total': 16.32e6,
            'electron_heat_fraction': 0.0,
        },
        'generic_particle': {
            'S_total': 2.05e20,
            'deposition_location': 0.3,
            'particle_width': 0.25,
        },
        'gas_puff': {
            'puff_decay_length': 0.3,
            'S_total': 6.0e21,
        },
        'pellet': {
            'S_total': 0.0e22,
            'pellet_width': 0.1,
            'pellet_deposition_location': 0.85,
        },
        'ohmic': {},
        'fusion': {},
        'ei_exchange': {
            'Qei_multiplier': 1.0,
        },
        'cyclotron_radiation': {},
        'impurity_radiation': {
            'model_name': 'mavrin_fit',
        },
    },
    'neoclassical': {
        'bootstrap_current': {
            'bootstrap_multiplier': 1.0,
        },
        'transport': {
            'model_name': 'angioni_sauter',
        },
        'poloidal_velocity': {
            'poloidal_velocity_multiplier': 1.0,
        },
    },
    'edge': {
        'model_name': 'extended_lengyel',
        'computation_mode': 'forward',
        'fixed_impurity_concentrations': {'Ne': 0.01, 'W': 1e-5},
        'impurity_sot': 'core',
        'connection_length_target': 30.0,
        'connection_length_divertor': 10.0,
        'angle_of_incidence_target': 3.0,
        'ratio_bpol_omp_to_bpol_avg': 4.0 / 3.0,
        'toroidal_flux_expansion': 1.0,
        'use_enrichment_model': True,
        'diverted': True,
    },
    'pedestal': {
        'structure_model': {
            'model_name': 'set_T_top_n_top',
            'T_i_top': 4.5,
            'T_e_top': 4.5,
            'n_e_top': 0.62e20,
            'rho_norm_top': 0.9,
        },
    },
    'transport': {
        'core_transport_models': {
            'qlknn': {
                'model_name': 'qlknn',
                'DV_effective': True,
                'clip_inputs': True,
                'include_ITG': True,
                'include_TEM': True,
                'include_ETG': True,
                'avoid_big_negative_s': True,
                'ITG_flux_ratio_correction': 1,
                'output_mode_contributions': True,
                'rotation_mode': 'half_radius',
                'rotation_multiplier': 1.0,
                'rho_min': 0.15,
                'rho_max': 0.95,
            },
            'inner_patch': {
                'model_name': 'prescribed',
                'chi_i': 1.0,
                'chi_e': 1.0,
                'D_e': 0.25,
                'V_e': 0.0,
                'rho_max': 0.15,
            },
            'outer_patch': {
                'model_name': 'prescribed',
                'chi_i': 2.0,
                'chi_e': 2.0,
                'D_e': 0.1,
                'V_e': 0.0,
                'rho_min': 0.95,
                'rho_max': 1.0,
            },
        },
        'chi_min': 0.05,
        'chi_max': 100,
        'D_e_min': 0.05,
        'smoothing_width': 0.1,
    },
    'solver': {
        'solver_type': 'newton_raphson',
        'use_pereverzev': True,
        'vmap_linesearch': True,
    },
    'time_step_calculator': {
        'calculator_type': 'fixed',
        'dt': 0.2,
        'dt_backtracking_factor': 3,
        't_final': 5.0,
    },
}
