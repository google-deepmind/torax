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

"""EQDSK geometry (I_p from geometry) with TGLFNNukaea rotation and radiation."""

import copy

from torax.tests.test_data import iterhybrid_base

# Note: This simulation uses a D-T plasma, but TGLFNNukaea is currently
# only designed for D only.
CONFIG = copy.deepcopy(iterhybrid_base.CONFIG)

CONFIG['geometry'] = {
    'model_name': 'eqdsk',
    'geometry_file': 'iterhybrid_cocos11.eqdsk',
    'last_surface_factor': 0.99,
    'n_surfaces': 100,
    'cocos': 11,
}
CONFIG['profile_conditions']['I_p_source'] = 'geometry'
CONFIG['profile_conditions']['n_e_bar'] = 0.7
CONFIG['pedestal']['structure_model']['n_e_top'] = 0.55e20
CONFIG['sources']['gas_puff']['S_total'] = 2.5e21
CONFIG['sources']['generic_particle']['S_total'] = 1.0e20
CONFIG['sources']['cyclotron_radiation'] = {}
CONFIG['sources']['bremsstrahlung'] = {}

CONFIG['transport'] = {
    'core_transport_models': {
        'tglfnn_ukaea': {
            'model_name': 'tglfnn_ukaea',
            'machine': 'multimachine',
            'DV_effective': True,
            'use_rotation': True,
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
}

# Reference angular velocity used for mach number calculations:
# omega_ref ~ sqrt(2 * T_i / m_i) / R_major ~ 1.5e5 rad/s.
_omega_ref = 1.5e5
CONFIG['profile_conditions']['toroidal_angular_velocity'] = {
    0.0: 0.4 * _omega_ref,
    1.0: 0.0,
}
