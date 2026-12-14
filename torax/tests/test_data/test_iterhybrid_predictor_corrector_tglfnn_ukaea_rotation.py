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

"""TGLFNNukaea transport with rotation enabled."""

import copy

from torax.tests.test_data import test_iterhybrid_predictor_corrector

# Note: This simulation uses a D-T plasma, but TGLFNNukaea is currently
# only designed for D only
CONFIG = copy.deepcopy(test_iterhybrid_predictor_corrector.CONFIG)

# Set to use TGLFNN with rotation enabled.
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
        # Inner patch
        'inner_patch': {
            'model_name': 'prescribed',
            'chi_i': 1.0,
            'chi_e': 1.0,
            'D_e': 0.25,
            'V_e': 0.0,
            'rho_max': 0.15,
        },
        # Outer patch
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
    # allowed chi and diffusivity bounds
    'chi_min': 0.05,
    'chi_max': 100,
    'D_e_min': 0.05,
    'smoothing_width': 0.1,
}

# Reference angular velocity used for mach number calculations.
# omega_ref ~ sqrt(2 * T_i/ m_i) / R_major
# We use T_i ~20 keV, R_major=6.2 and m_i = m_DT which gives v_ref ~1.5e5
_omega_ref = 1.5e5
CONFIG['profile_conditions']['toroidal_angular_velocity'] = {
    0.0: 1.8 * _omega_ref,
    1.0: 0.0,
}
