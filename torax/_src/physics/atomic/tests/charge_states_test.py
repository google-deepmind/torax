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

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np
from torax._src import constants
from torax._src.physics.atomic import charge_states
from torax._src.physics.atomic.mavrin import noncoronal_charge_states as mavrin_noncoronal_charge_states


# pylint: disable=invalid-name
class ChargeStatesTest(parameterized.TestCase):

  @parameterized.product(
      ion_symbol=[
          'C',
          'N',
          'O',
          'Ne',
          'Ar',
          'Kr',
          'Xe',
          'W',
      ],
      temperature=[[0.1], [1.0], [10.0, 20.0], [90.0]],
  )
  def test_calculate_average_charge_state_with_impurity(
      self, ion_symbol, temperature
  ):
    """Test with valid ions and within temperature range."""
    T_e = np.array(temperature)
    Z_calculated = charge_states.calculate_average_charge_state_single_species(
        T_e, ion_symbol
    )
    np.testing.assert_equal(
        Z_calculated.shape,
        T_e.shape,
        err_msg=(
            f'Z and T shapes not equal for {ion_symbol} at temperature {T_e}. Z'
            f' = {Z_calculated}, Z.shape = {Z_calculated.shape}, T_e.shape ='
            f' {T_e.shape}.'
        ),
    )
    # Physical sanity checking
    np.testing.assert_array_less(
        Z_calculated,
        np.ones_like(Z_calculated) * constants.ION_PROPERTIES_DICT[ion_symbol].Z
        + 1e-6,
        err_msg=(
            f'Z is not less than Z_max for {ion_symbol} at temperature {T_e}. Z'
            f' = {Z_calculated}, Z_max ='
            f' {constants.ION_PROPERTIES_DICT[ion_symbol].Z}.'
        ),
    )

    np.testing.assert_array_less(
        0.0,
        Z_calculated,
        err_msg=(
            f'Unphysical negative Z for {ion_symbol} at temperature {T_e}. '
            f'Z = {Z_calculated}.'
        ),
    )

  @parameterized.product(
      ion_symbol=[
          'H',
          'D',
          'T',
          'He3',
          'He4',
      ],
      temperature=[0.1, 1.0, 10.0],
  )
  def test_calculate_average_charge_state_with_low_Z_ion(
      self, ion_symbol, temperature
  ):
    """Test with valid ions and within temperature range."""
    T_e = np.array([temperature])
    Z_calculated = charge_states.calculate_average_charge_state_single_species(
        T_e, ion_symbol
    )
    Z_expected = np.ones_like(T_e) * constants.ION_PROPERTIES_DICT[ion_symbol].Z
    np.testing.assert_allclose(
        Z_calculated,
        Z_expected,
        err_msg=(
            f'Low-Z full ionization not as expected for {ion_symbol} for'
            f' T_e={T_e}, Z_calculated = {Z_calculated},'
            f' Z_expected={Z_expected}'
        ),
    )

  @parameterized.named_parameters(
      ('T_e_low_input', 0.05, 0.1),
      ('T_e_high_input', 150.0, 100.0),
  )
  def test_temperature_clipping(self, T_e_input, T_e_clipped):
    """Test with valid ions and within temperature range."""
    ion_symbol = 'W'
    Z_calculated = charge_states.calculate_average_charge_state_single_species(
        np.array([T_e_input]), ion_symbol
    )
    Z_expected = charge_states.calculate_average_charge_state_single_species(
        np.array([T_e_clipped]),
        ion_symbol,
    )

    np.testing.assert_allclose(
        Z_calculated,
        Z_expected,
        err_msg=(
            f'T_e clipping not working as expected for T_e_input={T_e_input},'
            f' Z_calculated = {Z_calculated}, Z_expected={Z_expected}'
        ),
    )

  def test_calculate_average_charge_state_invalid_ion(self):
    """Test that an invalid ion symbol raises an error."""
    with self.assertRaisesRegex(ValueError, 'Invalid ion symbol'):
      charge_states.calculate_average_charge_state_single_species(
          np.array([1.0]), 'Xx'
      )

  @parameterized.named_parameters(
      ('Carbon', {'C': 1.0}, [0.1, 2, 10], [5.2862, 6.0, 6.0]),
      ('Nitrogen', {'N': 1.0}, [0.1, 2, 10], [5.32042, 7.0, 7.0]),
      ('Oxygen', {'O': 1.0}, [0.1, 2, 10], [6.0341, 8.0, 8.0]),
      ('Neon', {'Ne': 1.0}, [0.1, 2, 10], [7.9777, 9.98704209, 10.0]),
      ('Argon', {'Ar': 1.0}, [0.1, 2, 10], [8.6427, 16.606264, 17.9163]),
      ('Krypton', {'Kr': 1.0}, [0.1, 2, 10], [12.66, 27.6349, 33.8548]),
      ('Xenon', {'Xe': 1.0}, [0.1, 2, 10], [12.0, 35.382961, 46.965]),
      ('Tungsten', {'W': 1.0}, [0.1, 2, 10], [13.453, 33.65923, 54.447]),
      (
          'Mixture',
          {
              'C': 0.2,
              'N': 0.2,
              'O': 0.1,
              'Ne': 0.1,
              'Ar': 0.1,
              'Kr': 0.1,
              'Xe': 0.1,
              'W': 0.1,
          },
          [0.1, 2, 10],
          # Calculated by calculating (in a Colab) <Z^2>/<Z> based on the
          # non-mixture expected values, and provided mixture fractions
          [9.42307536, 23.895752, 35.35459338],
      ),
  )
  def test_get_bundled_charge_state(
      self,
      species,
      T_e,
      expected_Z,
  ):
    T_e = np.array(T_e)
    expected_Z = np.array(expected_Z)
    Z_per_species = charge_states.get_average_charge_state_per_species(
        T_e, tuple(species.keys())
    )
    Z_calculated = charge_states.get_bundled_charge_state(
        Z_per_species,
        species,
    )

    np.testing.assert_allclose(Z_calculated, expected_Z, rtol=1e-5)

  def test_get_average_charge_state_mixture(self):
    species = {'C': 0.5, 'Ne': 0.5}
    T_e = np.array([10.0])
    Z_per_species = charge_states.get_average_charge_state_per_species(
        T_e, tuple(species.keys())
    )
    Z_calculated = charge_states.get_average_charge_state(
        Z_per_species,
        species,
    )
    np.testing.assert_allclose(Z_calculated, np.array([8.0]), rtol=1e-5)

  def test_Z_override_in_get_average_charge_state_per_species(self):
    species = {'C': 0.5, 'W': 0.5}
    T_e = np.array([0.1, 2.0, 10.0])
    Z_override = 50.0
    expected_profile = np.array([50.0, 50.0, 50.0])
    Z_per_species = charge_states.get_average_charge_state_per_species(
        T_e,
        tuple(species.keys()),
        Z_override,
    )
    for ion_symbol in species:
      np.testing.assert_allclose(Z_per_species[ion_symbol], expected_profile)

  def test_noncoronal_temperature_clipping(self):
    """Tests that T_e is correctly clipped to the noncoronal validity range."""
    ion_symbol = 'Ar'
    n_e_tau = 5e16
    min_temp_keV = (
        mavrin_noncoronal_charge_states.MIN_TEMPERATURES[ion_symbol] / 1e3
    )
    max_temp_keV = (
        mavrin_noncoronal_charge_states.MAX_TEMPERATURES[ion_symbol] / 1e3
    )

    T_e_low = np.array([min_temp_keV / 2.0])
    val_low = charge_states.calculate_mavrin_noncoronal_charge_state(
        T_e_low, n_e_tau, ion_symbol
    )
    val_min_ref = charge_states.calculate_mavrin_noncoronal_charge_state(
        np.array([min_temp_keV]), n_e_tau, ion_symbol
    )
    np.testing.assert_allclose(val_low, val_min_ref)

    T_e_high = np.array([max_temp_keV * 2.0])
    val_high = charge_states.calculate_mavrin_noncoronal_charge_state(
        T_e_high, n_e_tau, ion_symbol
    )
    val_max_ref = charge_states.calculate_mavrin_noncoronal_charge_state(
        np.array([max_temp_keV]), n_e_tau, ion_symbol
    )
    np.testing.assert_allclose(val_high, val_max_ref)

  def test_noncoronal_n_e_tau_clipping(self):
    """Tests that n_e_tau is correctly capped at the coronal limit."""
    ion_symbol = 'C'
    T_e = np.array([1.0])
    n_e_tau_high = 2e19
    n_e_tau_limit = charge_states._N_E_TAU_CORONAL_LIMIT  # pylint: disable=protected-access

    val_high = charge_states.calculate_mavrin_noncoronal_charge_state(
        T_e, n_e_tau_high, ion_symbol
    )
    val_limit = charge_states.calculate_mavrin_noncoronal_charge_state(
        T_e, n_e_tau_limit, ion_symbol
    )
    np.testing.assert_allclose(val_high, val_limit)

  @parameterized.named_parameters(
      dict(testcase_name='Carbon', ion_symbol='C'),
      dict(testcase_name='Nitrogen', ion_symbol='N'),
      dict(testcase_name='Oxygen', ion_symbol='O'),
      dict(testcase_name='Neon', ion_symbol='Ne'),
      dict(testcase_name='Argon', ion_symbol='Ar'),
  )
  def test_noncoronal_coronal_limit_vs_2018_model(self, ion_symbol):
    """Compares noncoronal model in coronal limit to 2018 coronal model."""
    n_e_tau = charge_states._N_E_TAU_CORONAL_LIMIT  # pylint: disable=protected-access
    T_e_keV = np.array([0.1, 0.2, 0.5, 0.9, 1.5, 9.0])

    z_edge_model = charge_states.calculate_mavrin_noncoronal_charge_state(
        T_e_keV, n_e_tau, ion_symbol
    )
    z_core_model = charge_states.calculate_average_charge_state_single_species(
        T_e_keV, ion_symbol
    )

    np.testing.assert_allclose(
        z_edge_model,
        z_core_model,
        rtol=3e-2,
        err_msg=f'Mismatch for {ion_symbol}',
    )

  def test_noncoronal_helium_isotope_equivalence(self):
    """Tests that He3 and He4 produce identical results to He."""
    T_e_keV = np.array([0.005, 0.01, 0.1])
    n_e_tau = 1e17
    val_He = charge_states.calculate_mavrin_noncoronal_charge_state(
        T_e_keV, n_e_tau, 'He'
    )
    val_He3 = charge_states.calculate_mavrin_noncoronal_charge_state(
        T_e_keV, n_e_tau, 'He3'
    )
    val_He4 = charge_states.calculate_mavrin_noncoronal_charge_state(
        T_e_keV, n_e_tau, 'He4'
    )

    np.testing.assert_allclose(val_He3, val_He, err_msg='He3 != He')
    np.testing.assert_allclose(val_He4, val_He, err_msg='He4 != He')

  @parameterized.named_parameters(
      dict(
          testcase_name='Helium',
          ion_symbol='He',
          expected_z_values=np.array([
              8.324989e-04,
              9.753990e-01,
              1.872604e00,
              1.988668e00,
              1.997732e00,
              1.996799e00,
              1.997318e00,
              1.996017e00,
              1.997188e00,
              1.995265e00,
          ]),
      ),
      dict(
          testcase_name='Lithium',
          ion_symbol='Li',
          expected_z_values=np.array([
              1.095361,
              0.968953,
              1.783344,
              2.780949,
              2.968104,
              2.985503,
              2.995818,
              2.987124,
              2.989245,
              2.984395,
          ]),
      ),
      dict(
          testcase_name='Beryllium',
          ion_symbol='Be',
          expected_z_values=np.array([
              1.267926,
              1.994181,
              2.017934,
              2.904112,
              3.704038,
              3.923132,
              3.963963,
              3.966999,
              3.966429,
              3.939733,
          ]),
      ),
      dict(
          testcase_name='Carbon',
          ion_symbol='C',
          expected_z_values=np.array([
              0.951205,
              2.092229,
              3.702464,
              3.922132,
              4.299599,
              5.172242,
              5.712655,
              5.828535,
              5.882577,
              5.869976,
          ]),
      ),
      dict(
          testcase_name='Nitrogen',
          ion_symbol='N',
          expected_z_values=np.array([
              0.658709,
              1.791184,
              3.956604,
              4.917214,
              5.014153,
              5.632296,
              6.45795,
              6.651093,
              6.748325,
              6.790535,
          ]),
      ),
      dict(
          testcase_name='Oxygen',
          ion_symbol='O',
          expected_z_values=np.array([
              0.357494,
              1.545742,
              3.618413,
              5.550328,
              5.928382,
              6.236587,
              7.067014,
              7.371705,
              7.593031,
              7.69121,
          ]),
      ),
      dict(
          testcase_name='Neon',
          ion_symbol='Ne',
          expected_z_values=np.array([
              0.017778,
              1.552201,
              3.319961,
              5.796926,
              7.299495,
              7.718165,
              8.501275,
              8.906104,
              9.153739,
              9.284849,
          ]),
      ),
      dict(
          testcase_name='Argon',
          ion_symbol='Ar',
          expected_z_values=np.array([
              0.120285,
              2.045676,
              4.446644,
              7.253697,
              8.129242,
              10.443711,
              13.497581,
              14.484606,
              14.90374,
              15.590451,
          ]),
      ),
  )
  def test_noncoronal_Z_hardcoded_values(self, ion_symbol, expected_z_values):
    """Compares noncoronal model output against hard-coded values."""
    T_e_keV = np.array([
        0.0015,
        0.005,
        0.015,
        0.04,
        0.09,
        0.2,
        0.5,
        0.9,
        1.5,
        9.0,
    ])
    n_e_tau = 1e17

    calculated_z = charge_states.calculate_mavrin_noncoronal_charge_state(
        T_e_keV, n_e_tau, ion_symbol
    )

    np.testing.assert_allclose(
        calculated_z,
        expected_z_values,
        err_msg=f'Mismatch for {ion_symbol}',
        atol=1e-5,
        rtol=1e-5,
    )


if __name__ == '__main__':
  absltest.main()
