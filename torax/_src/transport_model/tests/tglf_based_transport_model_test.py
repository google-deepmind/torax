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
from collections.abc import Mapping
import dataclasses
from typing import Annotated, Any, Literal

from absl.testing import absltest
from absl.testing import parameterized
import jax.numpy as jnp
import numpy as np
import pydantic
from torax._src import array_typing
from torax._src import constants
from torax._src.config import runtime_params as runtime_params_lib
from torax._src.core_profiles import core_profiles as core_profiles_lib
from torax._src.fvm import cell_variable
from torax._src.geometry import geometry
from torax._src.internal_boundary_conditions import (
    internal_boundary_conditions as internal_boundary_conditions_lib,
)
from torax._src.pedestal_model import (
    pedestal_model_output as pedestal_model_output_lib,
)
from torax._src.test_utils import core_profile_helpers
from torax._src.test_utils import default_configs
from torax._src.torax_pydantic import config
from torax._src.torax_pydantic import torax_pydantic
from torax._src.transport_model import register_model
from torax._src.transport_model import runtime_params as transport_params
from torax._src.transport_model import tglf_based_transport_model
from torax._src.transport_model import transport_coeffs
from torax._src.transport_model import transport_state as transport_state_lib
from torax._src.transport_model.tglf import tglf2py

# pylint: disable=invalid-name


def _get_config_and_model_inputs(
    transport: Mapping[str, Any],
):
  """Returns the model inputs for testing."""
  config_dict = default_configs.get_default_config_dict()
  config_dict["transport"] = transport
  torax_config = config.ToraxConfig.from_dict(config_dict)
  core_profiles, runtime_params, geo = core_profile_helpers.make_initial_inputs(
      torax_config
  )
  ibc = internal_boundary_conditions_lib.InternalBoundaryConditions.empty(geo)
  transport_model = torax_config.transport.build_transport_model()
  return torax_config, (
      runtime_params,
      geo,
      core_profiles,
      pedestal_model_output_lib.IBCPedestalModelOutput.empty(),
      ibc,
      transport_model.initial_state(runtime_params),
  )


def setUpModule():
  # This model isn't registered by default as it's actually a base class.
  register_model.register_transport_model(TGLFBasedTransportModelConfig)


class TGLFTransportModelTest(parameterized.TestCase):

  @absltest.skipIf(
      tglf2py.tglf2py_lib is None,
      "TGLF extension module 'tglf2py_lib' is not compiled/installed.",
  )
  def test_tglf_based_transport_model_output_shapes(self):
    """Tests that the core transport output has the right shapes."""
    torax_config, model_inputs = _get_config_and_model_inputs({
        "core_transport_models": {
            "tglf_based": {
                "model_name": "tglf_based",
            },
        },
    })
    transport_model = torax_config.transport.build_transport_model()

    core_transport, _ = transport_model(*model_inputs)
    expected_shape = model_inputs[1].rho_face_norm.shape
    self.assertEqual(core_transport.total.chi_face_ion.shape, expected_shape)
    self.assertEqual(core_transport.total.chi_face_el.shape, expected_shape)
    self.assertEqual(core_transport.total.d_face_el.shape, expected_shape)
    self.assertEqual(core_transport.total.v_face_el.shape, expected_shape)

  def test_tglf_based_transport_model_prepare_tglf_inputs_shapes(self):
    """Tests that the tglf inputs have the expected shapes."""
    torax_config, model_inputs = _get_config_and_model_inputs({
        "core_transport_models": {
            "tglf_based": {
                "model_name": "tglf_based",
            },
        },
    })
    transport_model = (
        torax_config.transport.build_transport_model().core_transport_models[
            "tglf_based"
        ]
    )
    assert isinstance(
        transport_model, tglf_based_transport_model.TGLFBasedTransportModel
    )
    runtime_params, geo, core_profiles, _, ibc, _ = model_inputs
    two_point_mask = ibc.get_two_point_face_mask(geo)
    tglf_params = runtime_params.transport.core_transport_model_params[
        "tglf_based"
    ]
    assert isinstance(tglf_params, tglf_based_transport_model.RuntimeParams)
    tglf_inputs = transport_model._prepare_tglf_inputs(
        transport=tglf_params,
        geo=geo,
        core_profiles=core_profiles,
        two_point_mask=two_point_mask,
    )
    expected_length = geo.rho_face_norm.shape[0]
    for key in tglf_inputs.__dict__.keys():
      self.assertEqual(getattr(tglf_inputs, key).shape, (expected_length,))

  def test_max_normalized_collisionality_caps_xnue(self):
    """Tests that max_normalized_collisionality clamps XNUE."""
    max_normalized_collisionality = 0.5
    # Get uncapped inputs (max_normalized_collisionality=inf).
    torax_config, uncapped_inputs = _get_config_and_model_inputs({
        "core_transport_models": {
            "tglf_based": {
                "model_name": "tglf_based",
            },
        },
    })
    # Get capped inputs.
    _, capped_inputs = _get_config_and_model_inputs({
        "core_transport_models": {
            "tglf_based": {
                "model_name": "tglf_based",
                "max_normalized_collisionality": max_normalized_collisionality,
            },
        },
    })
    transport_model = (
        torax_config.transport.build_transport_model().core_transport_models[
            "tglf_based"
        ]
    )
    assert isinstance(
        transport_model, tglf_based_transport_model.TGLFBasedTransportModel
    )
    runtime_uncapped, geo, core_profiles, _, ibc, _ = uncapped_inputs
    two_point_mask = ibc.get_two_point_face_mask(geo)
    runtime_capped = capped_inputs[0]

    tglf_params_uncapped = (
        runtime_uncapped.transport.core_transport_model_params["tglf_based"]
    )
    tglf_params_capped = runtime_capped.transport.core_transport_model_params[
        "tglf_based"
    ]
    assert isinstance(
        tglf_params_uncapped, tglf_based_transport_model.RuntimeParams
    )
    assert isinstance(
        tglf_params_capped, tglf_based_transport_model.RuntimeParams
    )

    uncapped = transport_model._prepare_tglf_inputs(
        transport=tglf_params_uncapped,
        geo=geo,
        core_profiles=core_profiles,
        two_point_mask=two_point_mask,
    )
    capped = transport_model._prepare_tglf_inputs(
        transport=tglf_params_capped,
        geo=geo,
        core_profiles=core_profiles,
        two_point_mask=two_point_mask,
    )

    # Precondition: some uncapped values must exceed the cap.
    above_cap = uncapped.XNUE > max_normalized_collisionality
    self.assertTrue(jnp.any(above_cap))
    # Where uncapped exceeds cap, capped should equal the cap.
    np.testing.assert_allclose(
        capped.XNUE[above_cap],
        jnp.full_like(capped.XNUE[above_cap], max_normalized_collisionality),
    )
    # Where uncapped is at or below cap, capped should be unchanged.
    np.testing.assert_allclose(
        capped.XNUE[~above_cap],
        uncapped.XNUE[~above_cap],
    )

  def test_vexb_shear_is_invariant_to_rigid_toroidal_rotation(self):
    # GACODE normalizes rotation to B_pol, so rigid toroidal rotation maps onto
    # a constant omega_0 = E_r / (R B_pol) and adds no ExB shear.
    _, (_, geo, core_profiles, _, ibc, _) = _get_config_and_model_inputs({
        "core_transport_models": {
            "tglf_based": {
                "model_name": "tglf_based",
            },
        },
    })
    two_point_mask = ibc.get_two_point_face_mask(geo)
    tglf_config = TGLFBasedTransportModelConfig()
    transport_model = tglf_config.build_transport_model()
    tglf_params = tglf_config.build_runtime_params(t=0.0)
    omega = 1e5  # [rad/s]
    rigidly_rotating_core_profiles = dataclasses.replace(
        core_profiles,
        kinetic=dataclasses.replace(
            core_profiles.kinetic,
            toroidal_angular_velocity=cell_variable.CellVariable(
                value=jnp.full_like(geo.rho_norm, omega),
                face_centers=geo.rho_face_norm,
                right_face_constraint=jnp.array(omega),
                right_face_grad_constraint=None,
            ),
        ),
    )

    reference = transport_model._prepare_tglf_inputs(
        transport=tglf_params,
        geo=geo,
        core_profiles=core_profiles,
        two_point_mask=two_point_mask,
    )
    rotating = transport_model._prepare_tglf_inputs(
        transport=tglf_params,
        geo=geo,
        core_profiles=rigidly_rotating_core_profiles,
        two_point_mask=two_point_mask,
    )

    np.testing.assert_allclose(
        rotating.VEXB_SHEAR, reference.VEXB_SHEAR, rtol=1e-6, atol=1e-10
    )

  def test_tglf_based_transport_model_dv_effective(self):
    """Tests that DV_effective switches between effective D/V and scaled D."""
    torax_config_false, model_inputs_false = _get_config_and_model_inputs({
        "core_transport_models": {
            "tglf_based": {
                "model_name": "tglf_based",
                "DV_effective": False,
            },
        },
    })
    transport_model_false = torax_config_false.transport.build_transport_model()
    core_transport_false, _ = transport_model_false(*model_inputs_false)

    torax_config_true, model_inputs_true = _get_config_and_model_inputs({
        "core_transport_models": {
            "tglf_based": {
                "model_name": "tglf_based",
                "DV_effective": True,
            },
        },
    })
    transport_model_true = torax_config_true.transport.build_transport_model()
    core_transport_true, _ = transport_model_true(*model_inputs_true)

    # With DV_effective=False (scaled D), d_face_el is set equal to chi_face_el.
    np.testing.assert_allclose(
        core_transport_false.total.d_face_el,
        core_transport_false.total.chi_face_el,
    )
    # With DV_effective=True, effective D/V differs from scaled D.
    self.assertFalse(
        np.allclose(
            core_transport_true.total.d_face_el,
            core_transport_false.total.d_face_el,
        )
    )

  @parameterized.named_parameters(
      dict(testcase_name="scaled_d", DV_effective=False),
      dict(testcase_name="dv_effective", DV_effective=True),
  )
  def test_make_transport_coeffs_conserves_fluxes_in_shaped_geometry(
      self, DV_effective: bool
  ):
    config_dict = default_configs.get_default_config_dict()
    config_dict["geometry"] = {
        "model_name": "chease",
        "geometry_file": "iterhybrid.mat2cols",
    }
    config_dict["transport"] = {
        "core_transport_models": {
            "tglf_based": {
                "model_name": "tglf_based",
                "DV_effective": DV_effective,
            },
        },
    }
    torax_config = config.ToraxConfig.from_dict(config_dict)
    core_profiles, runtime_params, geo = (
        core_profile_helpers.make_initial_inputs(torax_config)
    )
    two_point_mask = np.zeros_like(geo.rho_face_norm, dtype=bool)
    transport_model = (
        torax_config.transport.build_transport_model().core_transport_models[
            "tglf_based"
        ]
    )
    assert isinstance(
        transport_model, tglf_based_transport_model.TGLFBasedTransportModel
    )
    tglf_params = runtime_params.transport.core_transport_model_params[
        "tglf_based"
    ]
    assert isinstance(tglf_params, tglf_based_transport_model.RuntimeParams)
    tglf_inputs = transport_model._prepare_tglf_inputs(
        transport=tglf_params,
        geo=geo,
        core_profiles=core_profiles,
        two_point_mask=two_point_mask,
    )

    Q_e_GB = jnp.full_like(geo.rho_face_norm, 0.5)
    Q_i_GB = jnp.full_like(geo.rho_face_norm, 0.4)
    Gamma_e_GB = jnp.full_like(geo.rho_face_norm, 1.6)
    coeffs = transport_model._make_transport_coeffs(
        electron_heat_flux_GB=Q_e_GB,
        ion_heat_flux_GB=Q_i_GB,
        electron_particle_flux_GB=Gamma_e_GB,
        tglf_inputs=tglf_inputs,
        transport=tglf_params,
        geo=geo,
        core_profiles=core_profiles,
        two_point_mask=two_point_mask,
    )

    drho_dr = jnp.gradient(geo.rho_face, geo.r_mid_face)
    # Precondition: shaped CHEASE geometry has dρ/dr appreciably != 1.
    self.assertFalse(np.allclose(drho_dr[1:], 1.0, rtol=0.05))

    dV_dr = (geo.vpr_face / geo.rho_b) * drho_dr
    P_e_expected = Q_e_GB * tglf_inputs.Q_GB * dV_dr
    P_i_expected = Q_i_GB * tglf_inputs.Q_GB * dV_dr
    Phi_n_expected = Gamma_e_GB * tglf_inputs.GAMMA_GB * dV_dr

    dT_e_drhon = (
        core_profiles.kinetic.T_e.face_grad(two_point_mask=two_point_mask)
        * constants.CONSTANTS.keV_to_J
    )
    dT_i_drhon = (
        core_profiles.kinetic.T_i.face_grad(two_point_mask=two_point_mask)
        * constants.CONSTANTS.keV_to_J
    )
    dn_e_drhon = core_profiles.kinetic.n_e.face_grad(
        two_point_mask=two_point_mask
    )

    self.assertIsNotNone(coeffs.v_heat_face_el)
    self.assertIsNotNone(coeffs.v_heat_face_ion)
    P_e_torax = (
        -coeffs.chi_face_el
        * core_profiles.kinetic.n_e.face_value()
        * dT_e_drhon
        * geo.g1_over_vpr_face
        + coeffs.v_heat_face_el
        * core_profiles.kinetic.n_e.face_value()
        * core_profiles.kinetic.T_e.face_value()
        * constants.CONSTANTS.keV_to_J
        * geo.g0_face
    )
    P_i_torax = (
        -coeffs.chi_face_ion
        * core_profiles.kinetic.n_i.face_value()
        * dT_i_drhon
        * geo.g1_over_vpr_face
        + coeffs.v_heat_face_ion
        * core_profiles.kinetic.n_i.face_value()
        * core_profiles.kinetic.T_i.face_value()
        * constants.CONSTANTS.keV_to_J
        * geo.g0_face
    )
    Phi_n_torax = (
        -coeffs.d_face_el * dn_e_drhon * geo.g1_over_vpr_face
        + coeffs.v_face_el
        * core_profiles.kinetic.n_e.face_value()
        * geo.g0_face
    )

    np.testing.assert_allclose(P_e_torax[1:], P_e_expected[1:], rtol=1e-6)
    np.testing.assert_allclose(P_i_torax[1:], P_i_expected[1:], rtol=1e-6)
    np.testing.assert_allclose(Phi_n_torax[1:], Phi_n_expected[1:], rtol=1e-6)

  @parameterized.named_parameters(
      ("inside_band", -0.05, False),
      ("upgradient_hollow", 2.0, True),
  )
  def test_make_transport_coeffs_heat_split_conserves_power(
      self, slope: float, pure_convective: bool
  ):
    torax_config, (runtime_params, geo, core_profiles, _, _, _) = (
        _get_config_and_model_inputs({
            "core_transport_models": {
                "tglf_based": {"model_name": "tglf_based"},
            },
        })
    )
    two_point_mask = np.zeros_like(geo.rho_face_norm, dtype=bool)
    model = (
        torax_config.transport.build_transport_model().core_transport_models[
            "tglf_based"
        ]
    )
    self.assertIsInstance(
        model, tglf_based_transport_model.TGLFBasedTransportModel
    )
    tglf_params = runtime_params.transport.core_transport_model_params[
        "tglf_based"
    ]
    self.assertIsInstance(tglf_params, tglf_based_transport_model.RuntimeParams)
    cp = dataclasses.replace(
        core_profiles,
        kinetic=dataclasses.replace(
            core_profiles.kinetic,
            T_i=dataclasses.replace(
                core_profiles.kinetic.T_i,
                value=5.0 + slope * geo.rho_norm,
                right_face_constraint=5.0 + slope,
            ),
            T_e=dataclasses.replace(
                core_profiles.kinetic.T_e,
                value=7.5 + 1.2 * slope * geo.rho_norm,
                right_face_constraint=7.5 + 1.2 * slope,
            ),
        ),
    )
    tglf_inputs = model._prepare_tglf_inputs(
        transport=tglf_params,
        geo=geo,
        core_profiles=cp,
        two_point_mask=two_point_mask,
    )
    q_i_gb, q_e_gb = 0.4, 0.5
    coeffs = model._make_transport_coeffs(
        electron_heat_flux_GB=jnp.full_like(geo.rho_face_norm, q_e_gb),
        ion_heat_flux_GB=jnp.full_like(geo.rho_face_norm, q_i_gb),
        electron_particle_flux_GB=jnp.full_like(geo.rho_face_norm, 1.6),
        tglf_inputs=tglf_inputs,
        transport=tglf_params,
        geo=geo,
        core_profiles=cp,
        two_point_mask=two_point_mask,
    )
    self.assertIsNotNone(coeffs.v_heat_face_ion)
    self.assertIsNotNone(coeffs.v_heat_face_el)
    dV_dr = (geo.vpr_face / geo.rho_b) * jnp.gradient(
        geo.rho_face, geo.r_mid_face
    )
    keV_to_J = constants.CONSTANTS.keV_to_J
    for chi, v_heat, n_cv, t_cv, q_gb in (
        (
            coeffs.chi_face_ion,
            coeffs.v_heat_face_ion,
            cp.kinetic.n_i,
            cp.kinetic.T_i,
            q_i_gb,
        ),
        (
            coeffs.chi_face_el,
            coeffs.v_heat_face_el,
            cp.kinetic.n_e,
            cp.kinetic.T_e,
            q_e_gb,
        ),
    ):
      n_face = n_cv.face_value()
      power = (
          -chi
          * n_face
          * t_cv.face_grad(two_point_mask=two_point_mask)
          * keV_to_J
          * geo.g1_over_vpr_face
          + v_heat * n_face * t_cv.face_value() * keV_to_J * geo.g0_face
      )
      self.assertTrue(np.all(np.isfinite(v_heat)))  # pyrefly: ignore[no-matching-overload]
      np.testing.assert_allclose(
          power[1:], (q_gb * tglf_inputs.Q_GB * dV_dr)[1:], rtol=1e-6
      )
      if pure_convective:
        np.testing.assert_allclose(chi[1:], 0.0, atol=1e-15)
        self.assertTrue(np.all(v_heat[1:] > 0.0))
      else:
        self.assertTrue(np.all(chi[1:] > 0.0))
        self.assertTrue(np.all(v_heat[1:] > 0.0))


@dataclasses.dataclass(frozen=True, eq=False)
class FakeTGLFBasedTransportModel(
    tglf_based_transport_model.TGLFBasedTransportModel
):
  """Fake TGLFBasedTransportModel for testing purposes."""

  def call_implementation(
      self,
      transport_runtime_params: transport_params.ComponentRuntimeParams,
      runtime_params: runtime_params_lib.RuntimeParams,
      geo: geometry.Geometry,
      core_profiles: core_profiles_lib.CoreProfiles,
      two_point_mask: array_typing.BoolVectorFace,
      component_state: transport_state_lib.ComponentTransportState,
  ) -> tuple[
      transport_coeffs.TransportCoeffs,
      transport_state_lib.ComponentTransportState,
  ]:
    # Assert required for pytype.
    assert isinstance(
        transport_runtime_params,
        tglf_based_transport_model.RuntimeParams,
    )

    tglf_inputs = self._prepare_tglf_inputs(
        transport=transport_runtime_params,
        geo=geo,
        core_profiles=core_profiles,
        two_point_mask=two_point_mask,
    )
    return (
        self._make_transport_coeffs(
            ion_heat_flux_GB=jnp.ones(geo.rho_face_norm.shape) * 0.4,
            electron_heat_flux_GB=jnp.ones(geo.rho_face_norm.shape) * 0.5,
            electron_particle_flux_GB=jnp.ones(geo.rho_face_norm.shape) * 1.6,
            tglf_inputs=tglf_inputs,
            transport=transport_runtime_params,
            geo=geo,
            core_profiles=core_profiles,
            two_point_mask=two_point_mask,
        ),
        component_state,
    )


class TGLFBasedTransportModelConfig(
    tglf_based_transport_model.TGLFBasedTransportModelConfig
):
  """Model for testing the TGLF-based transport model."""

  model_name: Annotated[Literal["tglf_based"], torax_pydantic.JAX_STATIC] = (
      "tglf_based"
  )
  DV_effective_smooth_width: pydantic.NonNegativeFloat = 0.01
  use_rotation: Annotated[bool, torax_pydantic.JAX_STATIC] = True

  def build_transport_model(
      self,
  ) -> FakeTGLFBasedTransportModel:
    return FakeTGLFBasedTransportModel()


if __name__ == "__main__":
  absltest.main()
