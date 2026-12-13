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

"""An ITER hybrid config with INTERNAL_BOUNDARY_CONDITION pedestal and LH transition.

Based on test_iterhybrid_lh_transition, using INTERNAL_BOUNDARY_CONDITION mode
with a compressed heating ramp so the simulation crosses L-mode, the 2-second
L-H transition, and established H-mode within 15 seconds. Uses overwrite mode
for the L-mode edge transport patch on top of full-radius QLKNN.
"""

import copy

from torax.tests.test_data import test_iterhybrid_lh_transition

CONFIG = copy.deepcopy(test_iterhybrid_lh_transition.CONFIG)

# Run QLKNN to the LCFS and overwrite the L-mode edge region with edge_patch.
_core_models = CONFIG['transport']['core_transport_models']
_core_models['qlknn']['rho_max'] = 1.0
_core_models['edge_patch']['merge_mode'] = 'overwrite'

# Switch pedestal mode from ADAPTIVE_TRANSPORT to INTERNAL_BOUNDARY_CONDITION.
CONFIG['pedestal']['mode'] = 'internal_boundary_condition'
CONFIG['pedestal']['transition_time_width'] = 2.0
CONFIG['sources']['generic_heat']['P_total'] = {0.0: 2e6, 12.0: 6e7}
CONFIG['time_step_calculator']['t_final'] = 15.0
