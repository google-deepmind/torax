# Copyright 2025 DeepMind Technologies Limited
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

"""Tests for the extended Lengyel collisional radiative cooling integrals."""

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np
from torax._src.edge.extended_lengyel import collisional_radiative_models

# pylint: disable=invalid-name


class CollisionalRadiativeModelsTest(parameterized.TestCase):

  def test_calculate_L_INT(self):
    """Tests the _calculate_L_INT function against a reference value."""
    start_temp = 0.01  # keV
    stop_temp = 0.02  # keV
    n_e_tau = 0.5e17
    ion_symbol = 'N'

    # Reference value taken from running the same routine in
    # https://github.com/cfs-energy/extended-lengyel
    expected_L_INT = 2.144797293548036e-30

    calculated_L_INT = collisional_radiative_models._calculate_L_INT(
        start_temp=start_temp,
        stop_temp=stop_temp,
        n_e_tau=n_e_tau,
        ion_symbol=ion_symbol,
    )

    np.testing.assert_allclose(
        calculated_L_INT,
        expected_L_INT,
        rtol=1e-2,
        err_msg='Lint calculation does not match the reference value.',
    )

  def test_calculate_weighted_L_INT(self):
    """Tests the calculate_weighted_L_INT function against a reference value."""
    start_temp = 6.167578954082415e-3  # keV
    stop_temp = 55.02789988290978e-3  # keV
    n_e_tau = 0.5e17
    impurity_map = {'N': 1.0, 'Ar': 0.05}

    # Upstream https://github.com/cfs-energy/extended-lengyel gives 7.09255e-30;
    # smooth Mavrin knot blending shifts the discrete integral by -1.45e-4.
    expected_weighted_L_INT = 7.091522e-30

    calculated_weighted_L_INT = (
        collisional_radiative_models.calculate_weighted_L_INT(
            impurity_map=impurity_map,
            start_temp=start_temp,
            stop_temp=stop_temp,
            n_e_tau=n_e_tau,
        )
    )

    np.testing.assert_allclose(
        calculated_weighted_L_INT,
        expected_weighted_L_INT,
        rtol=1e-5,
        err_msg=(
            'Weighted L_INT calculation does not match the reference value.'
        ),
    )


if __name__ == '__main__':
  absltest.main()
