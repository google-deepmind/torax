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
from jax import numpy as jnp
import numpy as np
from torax._src.geometry import circular_geometry
from torax._src.output_tools import output_grid_context
from torax._src.output_tools import output_keys
from torax._src.transport_model import transport_coeffs


class TransportCoeffsTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.geo = (
        circular_geometry.CircularConfig(n_rho=10)
        .build_runtime_params(0.0)
        .geometry
    )
    self.times = np.array([0.0])
    self.context = output_grid_context.OutputGridContext(
        times=self.times,
        rho_face_norm=self.geo.rho_face_norm,
        rho_cell_norm=self.geo.rho_norm,
        rho_cell_plus_boundaries_norm=np.concatenate(
            [[0.0], self.geo.rho_norm, [1.0]]
        ),
    )
    self.n_face = self.geo.rho_face_norm.size

  def test_zeros(self):
    coeffs = transport_coeffs.TransportCoeffs.zeros(self.geo)
    np.testing.assert_allclose(coeffs.chi_face_ion, np.zeros(self.n_face))
    np.testing.assert_allclose(coeffs.chi_face_el, np.zeros(self.n_face))
    np.testing.assert_allclose(coeffs.d_face_el, np.zeros(self.n_face))
    np.testing.assert_allclose(coeffs.v_face_el, np.zeros(self.n_face))

  def test_addition(self):
    c1 = transport_coeffs.TransportCoeffs(
        chi_face_ion=jnp.ones(self.n_face) * 1.0,
        chi_face_el=jnp.ones(self.n_face) * 2.0,
        d_face_el=jnp.ones(self.n_face) * 0.5,
        v_face_el=jnp.ones(self.n_face) * -0.1,
    )
    c2 = transport_coeffs.TransportCoeffs(
        chi_face_ion=jnp.ones(self.n_face) * 0.5,
        chi_face_el=jnp.ones(self.n_face) * 0.3,
        d_face_el=jnp.ones(self.n_face) * 0.1,
        v_face_el=jnp.ones(self.n_face) * -0.2,
    )
    c_sum = c1 + c2
    np.testing.assert_allclose(c_sum.chi_face_ion, np.ones(self.n_face) * 1.5)
    np.testing.assert_allclose(c_sum.chi_face_el, np.ones(self.n_face) * 2.3)
    np.testing.assert_allclose(c_sum.d_face_el, np.ones(self.n_face) * 0.6)
    np.testing.assert_allclose(c_sum.v_face_el, np.ones(self.n_face) * -0.3)

  def _make_coeffs(
      self,
      v_heat_ion: float | None = None,
      v_heat_el: float | None = None,
  ) -> transport_coeffs.TransportCoeffs:
    ones = jnp.ones(self.n_face)
    return transport_coeffs.TransportCoeffs(
        chi_face_ion=ones,
        chi_face_el=ones,
        d_face_el=ones,
        v_face_el=ones,
        v_heat_face_ion=None if v_heat_ion is None else ones * v_heat_ion,
        v_heat_face_el=None if v_heat_el is None else ones * v_heat_el,
    )

  def test_optional_v_heat_addition_preserves_none(self):
    res = self._make_coeffs() + self._make_coeffs()
    self.assertIsNone(res.v_heat_face_ion)
    self.assertIsNone(res.v_heat_face_el)

  def test_add_optional_v_heat(self):
    c_none = self._make_coeffs(None, None)
    c_arr = self._make_coeffs(2.0, -1.0)
    res = c_none + c_arr
    self.assertIsNotNone(res.v_heat_face_ion)
    self.assertIsNotNone(res.v_heat_face_el)
    np.testing.assert_allclose(res.v_heat_face_ion, jnp.full(self.n_face, 2.0))
    np.testing.assert_allclose(res.v_heat_face_el, jnp.full(self.n_face, -1.0))

  def test_sum_transport_coeffs_optional_v_heat(self):
    res = transport_coeffs.sum_transport_coeffs(
        self._make_coeffs(None, None),
        self._make_coeffs(2.0, -1.0),
        self._make_coeffs(3.0, 0.5),
    )
    self.assertIsNotNone(res.v_heat_face_ion)
    self.assertIsNotNone(res.v_heat_face_el)
    np.testing.assert_allclose(res.v_heat_face_ion, jnp.full(self.n_face, 5.0))
    np.testing.assert_allclose(res.v_heat_face_el, jnp.full(self.n_face, -0.5))

  def test_sum_transport_coeffs(self):
    c1 = transport_coeffs.TransportCoeffs(
        chi_face_ion=jnp.ones(self.n_face) * 1.0,
        chi_face_el=jnp.ones(self.n_face) * 2.0,
        d_face_el=jnp.ones(self.n_face) * 0.5,
        v_face_el=jnp.ones(self.n_face) * -0.1,
    )
    c2 = transport_coeffs.TransportCoeffs(
        chi_face_ion=jnp.ones(self.n_face) * 0.5,
        chi_face_el=jnp.ones(self.n_face) * 0.3,
        d_face_el=jnp.ones(self.n_face) * 0.1,
        v_face_el=jnp.ones(self.n_face) * -0.2,
    )
    c3 = transport_coeffs.TransportCoeffs(
        chi_face_ion=jnp.ones(self.n_face) * 0.2,
        chi_face_el=jnp.ones(self.n_face) * 0.1,
        d_face_el=jnp.ones(self.n_face) * 0.05,
        v_face_el=jnp.ones(self.n_face) * 0.05,
    )
    c_sum = transport_coeffs.sum_transport_coeffs(c1, c2, c3)
    np.testing.assert_allclose(c_sum.chi_face_ion, np.ones(self.n_face) * 1.7)
    np.testing.assert_allclose(c_sum.chi_face_el, np.ones(self.n_face) * 2.4)
    np.testing.assert_allclose(c_sum.d_face_el, np.ones(self.n_face) * 0.65)
    np.testing.assert_allclose(c_sum.v_face_el, np.ones(self.n_face) * -0.25)

  def test_sum_transport_coeffs_empty_raises(self):
    with self.assertRaises(ValueError):
      transport_coeffs.sum_transport_coeffs()

  def test_sum_transport_coeffs_different_types(self):
    c_base = transport_coeffs.TransportCoeffs(
        chi_face_ion=jnp.ones(self.n_face) * 1.0,
        chi_face_el=jnp.ones(self.n_face) * 2.0,
        d_face_el=jnp.ones(self.n_face) * 0.5,
        v_face_el=jnp.ones(self.n_face) * -0.1,
    )
    c_neo = transport_coeffs.NeoclassicalTransport(
        chi_face_ion=jnp.ones(self.n_face) * 0.5,
        chi_face_el=jnp.ones(self.n_face) * 0.3,
        d_face_el=jnp.ones(self.n_face) * 0.1,
        v_face_el=jnp.ones(self.n_face) * -0.2,
        v_face_el_ware=jnp.ones(self.n_face) * -0.05,
    )
    c_per = transport_coeffs.PereverzevTransport(
        chi_face_ion=jnp.ones(self.n_face) * 0.2,
        chi_face_el=jnp.ones(self.n_face) * 0.1,
        d_face_el=jnp.ones(self.n_face) * 0.05,
        v_face_el=jnp.ones(self.n_face) * 0.05,
        full_v_heat_face_ion=jnp.ones(self.n_face) * 0.15,
        full_v_heat_face_el=jnp.ones(self.n_face) * 0.25,
    )
    c_sum = transport_coeffs.sum_transport_coeffs(c_base, c_neo, c_per)
    self.assertIs(type(c_sum), transport_coeffs.TransportCoeffs)
    np.testing.assert_allclose(c_sum.chi_face_ion, np.ones(self.n_face) * 1.7)
    np.testing.assert_allclose(c_sum.chi_face_el, np.ones(self.n_face) * 2.4)
    np.testing.assert_allclose(c_sum.d_face_el, np.ones(self.n_face) * 0.65)
    np.testing.assert_allclose(c_sum.v_face_el, np.ones(self.n_face) * -0.25)

  def test_chi_max(self):
    coeffs = transport_coeffs.TransportCoeffs(
        chi_face_ion=jnp.ones(self.n_face) * 1.0,
        chi_face_el=jnp.ones(self.n_face) * 2.5,
        d_face_el=jnp.ones(self.n_face) * 0.5,
        v_face_el=jnp.ones(self.n_face) * -0.1,
    )
    chi_max = coeffs.chi_max(self.geo)
    expected = jnp.max(2.5 * self.geo.g1_over_vpr2_face)
    np.testing.assert_allclose(chi_max, expected)

  def test_chi_max_includes_v_heat(self):
    zeros = jnp.zeros(self.n_face)
    ones = jnp.ones(self.n_face)
    coeffs = transport_coeffs.TransportCoeffs(
        chi_face_ion=ones * 0.1,
        chi_face_el=zeros,
        d_face_el=zeros,
        v_face_el=zeros,
        v_heat_face_ion=ones * -10.0,
        v_heat_face_el=ones * 20.0,
    )
    min_drho = jnp.min(self.geo.drho_norm)
    expected = jnp.maximum(
        jnp.max(
            0.1 * self.geo.g1_over_vpr2_face
            + 0.5 * 10.0 * self.geo.g0_over_vpr_face * min_drho
        ),
        jnp.max(0.5 * 20.0 * self.geo.g0_over_vpr_face * min_drho),
    )
    np.testing.assert_allclose(coeffs.chi_max(self.geo), expected, rtol=1e-12)

  def test_to_output_dict_base(self):
    coeffs = transport_coeffs.TransportCoeffs(
        chi_face_ion=jnp.ones((1, self.n_face)) * 1.0,
        chi_face_el=jnp.ones((1, self.n_face)) * 2.0,
        d_face_el=jnp.ones((1, self.n_face)) * 0.5,
        v_face_el=jnp.ones((1, self.n_face)) * -0.1,
    )
    out = coeffs.to_output_dict(self.context)
    self.assertIn(output_keys.CHI_TURB_I, out)
    self.assertIn(output_keys.CHI_TURB_E, out)
    self.assertIn(output_keys.D_TURB_E, out)
    self.assertIn(output_keys.V_TURB_E, out)
    self.assertNotIn(output_keys.V_HEAT_TURB_I, out)
    self.assertNotIn(output_keys.V_HEAT_TURB_E, out)

  def test_to_output_dict_includes_v_heat_when_present(self):
    zeros = jnp.zeros((1, self.n_face))
    ones = jnp.ones((1, self.n_face))
    turb_out = transport_coeffs.TransportCoeffs(
        chi_face_ion=zeros,
        chi_face_el=zeros,
        d_face_el=zeros,
        v_face_el=zeros,
        v_heat_face_ion=ones * 0.3,
        v_heat_face_el=ones * -0.4,
    ).to_output_dict(self.context)
    neo_out = transport_coeffs.NeoclassicalTransport(
        chi_face_ion=zeros,
        chi_face_el=zeros,
        d_face_el=zeros,
        v_face_el=zeros,
        v_face_el_ware=zeros,
        v_heat_face_ion=ones * 0.15,
        v_heat_face_el=ones * -0.25,
    ).to_output_dict(self.context)
    for out, key, expected in (
        (turb_out, output_keys.V_HEAT_TURB_I, 0.3),
        (turb_out, output_keys.V_HEAT_TURB_E, -0.4),
        (neo_out, output_keys.V_HEAT_NEO_I, 0.15),
        (neo_out, output_keys.V_HEAT_NEO_E, -0.25),
    ):
      dims, data, attrs = out[key]
      self.assertEqual(dims, (output_keys.TIME, output_keys.RHO_FACE_NORM))
      np.testing.assert_allclose(data, np.ones((1, self.n_face)) * expected)
      self.assertEqual(attrs, {'units': output_keys.Units.METER_PER_SECOND})

  def test_to_xr_datatree_empty(self):
    turb = transport_coeffs.TurbulentTransport.zeros(self.geo)
    tree = turb.to_xr_datatree(self.context)
    self.assertIsNone(tree)

  def test_to_xr_datatree_core_and_pedestal_overlapping_keys(self):
    core_prescribed = transport_coeffs.TransportCoeffs(
        chi_face_ion=jnp.ones((1, self.n_face)) * 1.0,
        chi_face_el=jnp.ones((1, self.n_face)) * 2.0,
        d_face_el=jnp.ones((1, self.n_face)) * 0.5,
        v_face_el=jnp.ones((1, self.n_face)) * -0.1,
    )
    pedestal_prescribed = transport_coeffs.TransportCoeffs(
        chi_face_ion=jnp.ones((1, self.n_face)) * 0.25,
        chi_face_el=jnp.ones((1, self.n_face)) * 0.5,
        d_face_el=jnp.ones((1, self.n_face)) * 0.1,
        v_face_el=jnp.ones((1, self.n_face)) * -0.05,
    )
    turb = transport_coeffs.TurbulentTransport(
        core=core_prescribed,
        pedestal=pedestal_prescribed,
        core_components={'prescribed': core_prescribed},
        pedestal_components={'prescribed': pedestal_prescribed},
    )
    tree = turb.to_xr_datatree(self.context)
    self.assertIsNotNone(tree)
    self.assertIn(output_keys.CORE, tree.children)
    self.assertIn(output_keys.PEDESTAL, tree.children)
    self.assertIn('prescribed', tree.children[output_keys.CORE].children)
    self.assertIn('prescribed', tree.children[output_keys.PEDESTAL].children)
    core_ds = tree.children[output_keys.CORE].children['prescribed'].dataset
    ped_ds = tree.children[output_keys.PEDESTAL].children['prescribed'].dataset
    np.testing.assert_allclose(
        core_ds[output_keys.CHI_TURB_I].values, np.ones((1, self.n_face)) * 1.0
    )
    np.testing.assert_allclose(
        ped_ds[output_keys.CHI_TURB_I].values, np.ones((1, self.n_face)) * 0.25
    )
    self.assertCountEqual(
        list(core_ds.coords.keys()),
        [output_keys.TIME, output_keys.RHO_FACE_NORM],
    )

  def test_turbulent_transport_zeros(self):
    turb = transport_coeffs.TurbulentTransport.zeros(self.geo)
    np.testing.assert_allclose(turb.core.chi_face_ion, np.zeros(self.n_face))
    np.testing.assert_allclose(
        turb.pedestal.chi_face_ion, np.zeros(self.n_face)
    )
    np.testing.assert_allclose(turb.total.chi_face_ion, np.zeros(self.n_face))

  def test_turbulent_transport_core_pedestal_and_total(self):
    core = transport_coeffs.TransportCoeffs(
        chi_face_ion=jnp.ones(self.n_face) * 1.0,
        chi_face_el=jnp.ones(self.n_face) * 2.0,
        d_face_el=jnp.ones(self.n_face) * 0.5,
        v_face_el=jnp.ones(self.n_face) * -0.1,
    )
    pedestal = transport_coeffs.TransportCoeffs(
        chi_face_ion=jnp.ones(self.n_face) * 0.25,
        chi_face_el=jnp.ones(self.n_face) * 0.5,
        d_face_el=jnp.ones(self.n_face) * 0.1,
        v_face_el=jnp.ones(self.n_face) * -0.05,
    )
    turb = transport_coeffs.TurbulentTransport(
        core=core,
        pedestal=pedestal,
    )
    np.testing.assert_allclose(
        turb.total.chi_face_ion, np.ones(self.n_face) * 1.25
    )
    np.testing.assert_allclose(
        turb.total.chi_face_el, np.ones(self.n_face) * 2.5
    )
    np.testing.assert_allclose(turb.total.d_face_el, np.ones(self.n_face) * 0.6)
    np.testing.assert_allclose(
        turb.total.v_face_el, np.ones(self.n_face) * -0.15
    )


class CoreTransportTest(parameterized.TestCase):

  def test_core_transport_to_output_dict(self):
    geo = (
        circular_geometry.CircularConfig(n_rho=10)
        .build_runtime_params(0.0)
        .geometry
    )
    times = np.array([0.0, 1.0])
    context = output_grid_context.OutputGridContext(
        times=times,
        rho_face_norm=geo.rho_face_norm,
        rho_cell_norm=geo.rho_norm,
        rho_cell_plus_boundaries_norm=np.concatenate(
            [[0.0], geo.rho_norm, [1.0]]
        ),
    )
    n_face = geo.rho_face_norm.size
    turbulent_core = transport_coeffs.TransportCoeffs(
        chi_face_ion=jnp.ones((2, n_face)) * 1.5,
        chi_face_el=jnp.ones((2, n_face)) * 2.0,
        d_face_el=jnp.ones((2, n_face)) * 0.5,
        v_face_el=jnp.ones((2, n_face)) * -0.2,
    )
    turbulent_pedestal = transport_coeffs.TransportCoeffs(
        chi_face_ion=jnp.zeros((2, n_face)),
        chi_face_el=jnp.zeros((2, n_face)),
        d_face_el=jnp.zeros((2, n_face)),
        v_face_el=jnp.zeros((2, n_face)),
    )
    turbulent = transport_coeffs.TurbulentTransport(
        core=turbulent_core,
        pedestal=turbulent_pedestal,
        core_components={},
        pedestal_components={},
    )
    neoclassical = transport_coeffs.NeoclassicalTransport(
        chi_face_ion=jnp.ones((2, n_face)) * 0.1,
        chi_face_el=jnp.ones((2, n_face)) * 0.05,
        d_face_el=jnp.ones((2, n_face)) * 0.01,
        v_face_el=jnp.ones((2, n_face)) * -0.03,
        v_face_el_ware=jnp.ones((2, n_face)) * -0.01,
    )
    pereverzev = transport_coeffs.PereverzevTransport(
        chi_face_ion=jnp.ones((2, n_face)) * 0.05,
        chi_face_el=jnp.ones((2, n_face)) * 0.04,
        full_v_heat_face_ion=jnp.ones((2, n_face)) * 0.02,
        full_v_heat_face_el=jnp.ones((2, n_face)) * 0.01,
        d_face_el=jnp.ones((2, n_face)) * 0.005,
        v_face_el=jnp.ones((2, n_face)) * -0.001,
    )
    total = transport_coeffs.sum_transport_coeffs(
        turbulent.total, neoclassical, pereverzev
    )
    core_transport = transport_coeffs.CoreTransport(
        total=total,
        turbulent=turbulent,
        neoclassical=neoclassical,
        pereverzev=pereverzev,
    )
    out_dict = core_transport.to_output_dict(context)

    # Verify turbulent keys.
    self.assertIn(output_keys.CHI_TURB_I, out_dict)
    self.assertIn(output_keys.CHI_TURB_E, out_dict)
    self.assertIn(output_keys.D_TURB_E, out_dict)
    self.assertIn(output_keys.V_TURB_E, out_dict)

    # Verify neoclassical keys.
    self.assertIn(output_keys.CHI_NEO_I, out_dict)
    self.assertIn(output_keys.CHI_NEO_E, out_dict)
    self.assertIn(output_keys.D_NEO_E, out_dict)
    self.assertIn(output_keys.V_NEO_E, out_dict)
    self.assertIn(output_keys.V_NEO_WARE_E, out_dict)

    # Check dimensions and data for sample channels.
    dims, data, attrs = out_dict[output_keys.CHI_TURB_I]
    self.assertEqual(dims, (output_keys.TIME, output_keys.RHO_FACE_NORM))
    np.testing.assert_allclose(data, np.ones((2, n_face)) * 1.5)
    self.assertEqual(
        attrs, {'units': output_keys.Units.SQUARE_METER_PER_SECOND}
    )

  def test_core_transport_total_chi_max(self):
    geo = (
        circular_geometry.CircularConfig(n_rho=10)
        .build_runtime_params(0.0)
        .geometry
    )
    core_transport = transport_coeffs.CoreTransport.zeros(geo)
    chi_max = core_transport.total.chi_max(geo)
    self.assertEqual(chi_max.shape, ())


if __name__ == '__main__':
  absltest.main()
