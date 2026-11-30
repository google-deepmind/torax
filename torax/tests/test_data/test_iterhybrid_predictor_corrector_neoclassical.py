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

"""Identical to test_iterhybrid_predictor_corrector but with neoclassical transport."""
import copy

from torax.tests.test_data import test_iterhybrid_predictor_corrector

CONFIG = copy.deepcopy(test_iterhybrid_predictor_corrector.CONFIG)
CONFIG['neoclassical']['transport'] = {'model_name': 'angioni_sauter'}
# Use stronger Pereverzev damping with multi-iteration fixed-point convergence
# to eliminate stiff inner-core ITG oscillations without introducing Pereverzev
# lag.
CONFIG['solver']['chi_pereverzev'] = 50
CONFIG['solver']['n_fixed_point_iterations'] = 20
CONFIG['solver']['fixed_point_termination_criterion'] = 'tolerance'
