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

from unittest import mock

from absl.testing import absltest
import jax
import jax.numpy as jnp
import numpy as np
from torax._src.core_profiles import core_profiles as core_profiles_lib
from torax._src.geometry import circular_geometry
from torax._src.internal_boundary_conditions import (
    internal_boundary_conditions as internal_boundary_conditions_lib,
)
from torax._src.pedestal_model import (
    pedestal_model_output as pedestal_model_output_lib,
)
from torax._src.pedestal_model import (
    runtime_params as pedestal_runtime_params_lib,
)
from torax._src.pedestal_model.structure import pedestal_structure
from torax._src.transport_model import pereverzev as pereverzev_lib
from torax._src.transport_model import transport_coefficients_builder
from torax._src.transport_model import transport_coeffs
from torax._src.transport_model import transport_model as transport_model_lib
from torax._src.transport_model import transport_state as transport_state_lib


class TransportCoefficientsBuilderTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.enterContext(jax.disable_jit())
    self.geo = (
        circular_geometry.CircularConfig(n_rho=4)
        .build_runtime_params(0.0)
        .geometry
    )
    self.n_face = len(self.geo.rho_face_norm)
    self.core_profiles = mock.create_autospec(
        core_profiles_lib.CoreProfiles, instance=True
    )

    # Dummy turbulent transport output.
    self.turbulent_total = transport_coeffs.TransportCoeffs(
        chi_face_ion=jnp.ones(self.n_face) * 2.0,
        chi_face_el=jnp.ones(self.n_face) * 3.0,
        d_face_el=jnp.ones(self.n_face) * 0.5,
        v_face_el=jnp.zeros(self.n_face),
    )
    self.turbulent_transport = transport_coeffs.TurbulentTransport(
        core=self.turbulent_total,
        pedestal=transport_coeffs.TransportCoeffs.zeros(self.geo),
        core_components={'mock': self.turbulent_total},
        pedestal_components={},
    )
    self.transport_state = transport_state_lib.TransportState()
    self.transport_model = mock.create_autospec(
        transport_model_lib.TransportModel, instance=True
    )
    self.transport_model.return_value = (
        self.turbulent_transport,
        self.transport_state,
    )

    # Dummy neoclassical transport output.
    self.neoclassical_transport = transport_coeffs.NeoclassicalTransport(
        chi_face_ion=jnp.ones(self.n_face) * 0.1,
        chi_face_el=jnp.ones(self.n_face) * 0.05,
        d_face_el=jnp.ones(self.n_face) * 0.02,
        v_face_el=jnp.zeros(self.n_face),
        v_face_el_ware=jnp.zeros(self.n_face),
    )

    self.empty_ibc = (
        internal_boundary_conditions_lib.InternalBoundaryConditions.empty(
            self.geo
        )
    )

    # Mock runtime params.
    self.runtime_params = mock.Mock()
    self.runtime_params.pedestal.mode = None

    # Pedestal structure and outputs.
    self.pedestal_structure = pedestal_structure.PedestalStructure(
        rho_norm_top=jnp.asarray(0.7),
        T_i_top=jnp.asarray(4.0),
        T_e_top=jnp.asarray(4.0),
        n_e_top=jnp.asarray(0.6e20),
    )
    self.ibc_pedestal_output = (
        pedestal_model_output_lib.IBCPedestalModelOutput(
            structure=self.pedestal_structure,
            confinement_mode=jnp.asarray(
                pedestal_runtime_params_lib.ConfinementMode.L_MODE
            ),
        )
    )

    # Dummy Pereverzev transport output.
    self.pereverzev_transport = transport_coeffs.PereverzevTransport(
        chi_face_ion=jnp.ones(self.n_face) * 10.0,
        chi_face_el=jnp.ones(self.n_face) * 10.0,
        full_v_heat_face_ion=jnp.ones(self.n_face) * 5.0,
        full_v_heat_face_el=jnp.ones(self.n_face) * 4.0,
        d_face_el=jnp.ones(self.n_face) * 2.0,
        v_face_el=jnp.ones(self.n_face) * -1.0,
    )

  def test_combines_turbulent_and_neoclassical_without_pereverzev(self):
    result, new_state = (
        transport_coefficients_builder.calculate_all_transport_coeffs(
            transport_model=self.transport_model,
            transport_state=self.transport_state,
            neoclassical_transport=self.neoclassical_transport,
            internal_boundary_conditions=self.empty_ibc,
            runtime_params=self.runtime_params,
            geo=self.geo,
            core_profiles=self.core_profiles,
            pedestal_model_output=self.ibc_pedestal_output,
            use_pereverzev=False,
        )
    )

    self.assertIsNone(result.pereverzev)
    self.assertEqual(result.turbulent, self.turbulent_transport)
    self.assertEqual(result.neoclassical, self.neoclassical_transport)
    self.assertEqual(new_state, self.transport_state)
    expected_total = transport_coeffs.sum_transport_coeffs(
        self.turbulent_total, self.neoclassical_transport
    )
    np.testing.assert_allclose(
        result.total.chi_face_ion, expected_total.chi_face_ion
    )
    np.testing.assert_allclose(
        result.total.chi_face_el, expected_total.chi_face_el
    )
    np.testing.assert_allclose(result.total.d_face_el, expected_total.d_face_el)
    np.testing.assert_allclose(result.total.v_face_el, expected_total.v_face_el)

  def test_includes_pereverzev_transport_when_enabled(self):
    with mock.patch.object(
        pereverzev_lib,
        'calculate_pereverzev_transport',
        return_value=self.pereverzev_transport,
    ) as mock_calc_pereverzev:
      result, _ = transport_coefficients_builder.calculate_all_transport_coeffs(
          transport_model=self.transport_model,
          transport_state=self.transport_state,
          neoclassical_transport=self.neoclassical_transport,
          internal_boundary_conditions=self.empty_ibc,
          runtime_params=self.runtime_params,
          geo=self.geo,
          core_profiles=self.core_profiles,
          pedestal_model_output=self.ibc_pedestal_output,
          use_pereverzev=True,
      )

    mock_calc_pereverzev.assert_called_once_with(
        self.runtime_params,
        self.geo,
        self.core_profiles,
    )
    self.assertIsNotNone(result.pereverzev)
    expected_total = transport_coeffs.sum_transport_coeffs(
        self.turbulent_total,
        self.neoclassical_transport,
        self.pereverzev_transport,
    )
    np.testing.assert_allclose(
        result.total.chi_face_ion, expected_total.chi_face_ion
    )
    np.testing.assert_allclose(
        result.total.chi_face_el, expected_total.chi_face_el
    )
    np.testing.assert_allclose(result.total.d_face_el, expected_total.d_face_el)
    np.testing.assert_allclose(result.total.v_face_el, expected_total.v_face_el)

  def test_masks_pereverzev_in_pedestal_when_ibc_is_active(self):
    h_mode_ibc_output = pedestal_model_output_lib.IBCPedestalModelOutput(
        structure=self.pedestal_structure,
        confinement_mode=jnp.asarray(
            pedestal_runtime_params_lib.ConfinementMode.H_MODE
        ),
    )
    ped_mask = self.geo.rho_face_norm >= 0.7
    core_mask = ~ped_mask

    with mock.patch.object(
        pereverzev_lib,
        'calculate_pereverzev_transport',
        return_value=self.pereverzev_transport,
    ):
      result, _ = transport_coefficients_builder.calculate_all_transport_coeffs(
          transport_model=self.transport_model,
          transport_state=self.transport_state,
          neoclassical_transport=self.neoclassical_transport,
          internal_boundary_conditions=self.empty_ibc,
          runtime_params=self.runtime_params,
          geo=self.geo,
          core_profiles=self.core_profiles,
          pedestal_model_output=h_mode_ibc_output,
          use_pereverzev=True,
      )

    # Pedestal faces must be zeroed out across all channels.
    np.testing.assert_allclose(result.pereverzev.chi_face_ion[ped_mask], 0.0)  # pyrefly: ignore[missing-attribute]
    np.testing.assert_allclose(result.pereverzev.chi_face_el[ped_mask], 0.0)  # pyrefly: ignore[missing-attribute]
    np.testing.assert_allclose(result.pereverzev.d_face_el[ped_mask], 0.0)  # pyrefly: ignore[missing-attribute]
    np.testing.assert_allclose(result.pereverzev.v_face_el[ped_mask], 0.0)  # pyrefly: ignore[missing-attribute]
    np.testing.assert_allclose(
        result.pereverzev.full_v_heat_face_ion[ped_mask], 0.0  # pyrefly: ignore[missing-attribute]
    )
    np.testing.assert_allclose(
        result.pereverzev.full_v_heat_face_el[ped_mask], 0.0  # pyrefly: ignore[missing-attribute]
    )

    # Core faces must remain unmasked.
    np.testing.assert_allclose(
        result.pereverzev.chi_face_ion[core_mask],  # pyrefly: ignore[missing-attribute]
        self.pereverzev_transport.chi_face_ion[core_mask],
    )

  def test_does_not_mask_pereverzev_when_ibc_is_inactive(self):
    ped_mask = self.geo.rho_face_norm >= 0.7

    with mock.patch.object(
        pereverzev_lib,
        'calculate_pereverzev_transport',
        return_value=self.pereverzev_transport,
    ):
      result, _ = transport_coefficients_builder.calculate_all_transport_coeffs(
          transport_model=self.transport_model,
          transport_state=self.transport_state,
          neoclassical_transport=self.neoclassical_transport,
          internal_boundary_conditions=self.empty_ibc,
          runtime_params=self.runtime_params,
          geo=self.geo,
          core_profiles=self.core_profiles,
          pedestal_model_output=self.ibc_pedestal_output,
          use_pereverzev=True,
      )

    np.testing.assert_allclose(
        result.pereverzev.chi_face_ion[ped_mask],  # pyrefly: ignore[missing-attribute]
        self.pereverzev_transport.chi_face_ion[ped_mask],
    )

  def test_applies_adaptive_transport_modification_in_adaptive_mode(self):
    mock_modified_transport = mock.create_autospec(
        transport_coeffs.CoreTransport, instance=True
    )
    mock_ped_output = mock.create_autospec(
        pedestal_model_output_lib.AdaptiveTransportPedestalModelOutput,
        instance=True,
    )
    mock_ped_output.modify_core_transport.return_value = mock_modified_transport

    result, _ = transport_coefficients_builder.calculate_all_transport_coeffs(
        transport_model=self.transport_model,
        transport_state=self.transport_state,
        neoclassical_transport=self.neoclassical_transport,
        internal_boundary_conditions=self.empty_ibc,
        runtime_params=self.runtime_params,
        geo=self.geo,
        core_profiles=self.core_profiles,
        pedestal_model_output=mock_ped_output,
        use_pereverzev=False,
    )

    self.assertEqual(result, mock_modified_transport)
    mock_ped_output.modify_core_transport.assert_called_once()

  def test_does_not_modify_core_transport_when_not_adaptive_mode(self):
    result, _ = transport_coefficients_builder.calculate_all_transport_coeffs(
        transport_model=self.transport_model,
        transport_state=self.transport_state,
        neoclassical_transport=self.neoclassical_transport,
        internal_boundary_conditions=self.empty_ibc,
        runtime_params=self.runtime_params,
        geo=self.geo,
        core_profiles=self.core_profiles,
        pedestal_model_output=self.ibc_pedestal_output,
        use_pereverzev=False,
    )
    expected_total = transport_coeffs.sum_transport_coeffs(
        self.turbulent_total, self.neoclassical_transport
    )
    np.testing.assert_allclose(
        result.total.chi_face_ion, expected_total.chi_face_ion
    )

  def test_masks_pereverzev_on_ibc_only_faces(self):
    # n_rho = 4 -> 5 faces. IBC active on cells 2 and 3 (IBC-only faces 3, 4).
    ibc_values = jnp.array([0.0, 0.0, 2.0, 1.0])
    ibc = internal_boundary_conditions_lib.InternalBoundaryConditions(
        T_i=ibc_values,
        T_e=ibc_values,
        n_e=ibc_values,
    )
    with mock.patch.object(
        pereverzev_lib,
        'calculate_pereverzev_transport',
        return_value=self.pereverzev_transport,
    ):
      result, _ = transport_coefficients_builder.calculate_all_transport_coeffs(
          transport_model=self.transport_model,
          transport_state=self.transport_state,
          neoclassical_transport=self.neoclassical_transport,
          internal_boundary_conditions=ibc,
          runtime_params=self.runtime_params,
          geo=self.geo,
          core_profiles=self.core_profiles,
          pedestal_model_output=self.ibc_pedestal_output,
          use_pereverzev=True,
      )

    # Face 2 (between evolved cell 1 and IBC cell 2) stays active; IBC-only
    # faces 3 and 4 are zeroed across all Pereverzev channels.
    expected_active = jnp.array([True, True, True, False, False])
    expected = jax.tree.map(
        lambda x: jnp.where(expected_active, x, 0.0),
        self.pereverzev_transport,
    )
    jax.tree.map(np.testing.assert_allclose, result.pereverzev, expected)

  def test_includes_mhd_transport_when_provided(self):
    mhd_transport = transport_coeffs.TransportCoeffs(
        chi_face_ion=jnp.ones(self.n_face) * 3.0,
        chi_face_el=jnp.ones(self.n_face) * 4.0,
        d_face_el=jnp.ones(self.n_face) * 0.5,
        v_face_el=jnp.zeros(self.n_face),
    )
    result, _ = transport_coefficients_builder.calculate_all_transport_coeffs(
        transport_model=self.transport_model,
        transport_state=self.transport_state,
        neoclassical_transport=self.neoclassical_transport,
        internal_boundary_conditions=self.empty_ibc,
        runtime_params=self.runtime_params,
        geo=self.geo,
        core_profiles=self.core_profiles,
        pedestal_model_output=self.ibc_pedestal_output,
        use_pereverzev=False,
        mhd_transport=mhd_transport,
    )
    self.assertEqual(result.mhd, mhd_transport)
    expected_total = transport_coeffs.sum_transport_coeffs(
        self.turbulent_transport.total,
        self.neoclassical_transport,
        mhd_transport,
    )
    jax.tree.map(np.testing.assert_allclose, result.total, expected_total)


if __name__ == '__main__':
  absltest.main()
