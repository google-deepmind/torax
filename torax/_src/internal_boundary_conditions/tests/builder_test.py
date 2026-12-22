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

"""Unit tests for internal boundary conditions builder."""

from unittest import mock
from absl.testing import absltest
from absl.testing import parameterized
import jax.numpy as jnp
import numpy as np
from torax._src.config import runtime_params as runtime_params_lib
from torax._src.core_profiles import core_profiles as core_profiles_lib
from torax._src.core_profiles import (
    runtime_params as core_profile_runtime_params,
)
from torax._src.geometry import circular_geometry
from torax._src.internal_boundary_conditions import base_model
from torax._src.internal_boundary_conditions import builder
from torax._src.internal_boundary_conditions import (
    internal_boundary_conditions as ibc_lib,
)
from torax._src.pedestal_model import pedestal_model_output
from torax._src.pedestal_model import pedestal_state as pedestal_state_lib
from torax._src.pedestal_model import (
    runtime_params as pedestal_runtime_params_lib,
)
from torax._src.pedestal_model.structure import pedestal_structure
from torax._src.sources import core_sources as core_sources_lib
from torax._src.test_utils import core_profile_helpers
from torax._src.test_utils import default_configs
from torax._src.torax_pydantic import config

# pylint: disable=invalid-name


class BuilderTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.geo = (
        circular_geometry.CircularConfig(n_rho=20)
        .build_runtime_params(0.0)
        .geometry
    )
    self.core_profiles = mock.create_autospec(
        core_profiles_lib.CoreProfiles, instance=True
    )
    self.source_profiles = mock.create_autospec(
        core_sources_lib.CoreSources, instance=True
    )
    self.inboard_mask = self.geo.rho_norm <= 0.3
    self.ped_cell = int(jnp.argmin(jnp.abs(self.geo.rho_norm - 0.9)))
    self.profile_conditions_ibc = ibc_lib.InternalBoundaryConditions(
        T_i=jnp.zeros_like(self.geo.rho_norm),
        T_e=jnp.where(self.inboard_mask, 10.0, 0.0),
        n_e=jnp.zeros_like(self.geo.rho_norm),
    )
    self.ibc_model = mock.create_autospec(
        base_model.InternalBoundaryConditionModel, instance=True
    )
    self.ibc_model.side_effect = lambda **kwargs: self.profile_conditions_ibc
    self.ibc_model.get_active_cell_mask.return_value = self.inboard_mask

  def _make_runtime_params(
      self,
      profile_conditions_ibc: ibc_lib.InternalBoundaryConditions | None = None,
      pedestal_profile_form: pedestal_runtime_params_lib.PedestalProfileForm = (
          pedestal_runtime_params_lib.PedestalProfileForm.SET_AT_TOP
      ),
  ) -> runtime_params_lib.RuntimeParams:
    structure = mock.create_autospec(
        pedestal_runtime_params_lib.StructureRuntimeParams,
        instance=True,
        pedestal_profile_form=pedestal_profile_form,
    )
    pedestal = mock.create_autospec(
        pedestal_runtime_params_lib.RuntimeParams,
        instance=True,
        mode=pedestal_runtime_params_lib.Mode.INTERNAL_BOUNDARY_CONDITION,
        transition_time_width=1.0,
        structure=structure,
    )
    profile_conditions = mock.create_autospec(
        core_profile_runtime_params.RuntimeParams,
        instance=True,
        internal_boundary_conditions=profile_conditions_ibc,
    )
    return mock.create_autospec(
        runtime_params_lib.RuntimeParams,
        instance=True,
        t=0.0,
        pedestal=pedestal,
        profile_conditions=profile_conditions,
    )

  def _make_ibc_pedestal_output(
      self,
      confinement_mode: pedestal_runtime_params_lib.ConfinementMode,
      T_e_top: float = 2.0,
  ) -> pedestal_model_output.IBCPedestalModelOutput:
    output = pedestal_structure.PedestalStructure(
        T_i_top=2.0,
        T_e_top=T_e_top,
        n_e_top=1e19,
        rho_norm_top=0.9,
    )
    return pedestal_model_output.IBCPedestalModelOutput(
        structure=output,
        confinement_mode=jnp.asarray(confinement_mode),
    )

  def test_l_mode_preserves_profile_conditions_ibc(self):
    runtime_params = self._make_runtime_params(
        profile_conditions_ibc=self.profile_conditions_ibc
    )
    l_mode_output = self._make_ibc_pedestal_output(
        confinement_mode=pedestal_runtime_params_lib.ConfinementMode.L_MODE
    )
    built_ibc_l = builder.build_internal_boundary_conditions(
        runtime_params=runtime_params,
        geo=self.geo,
        core_profiles=self.core_profiles,
        pedestal_model_output=l_mode_output,
        internal_boundary_condition_model=self.ibc_model,
        source_profiles=self.source_profiles,
    )
    # Profile conditions IBC pins cell values in rho_norm <= 0.3 to 10.0 keV.
    self.assertTrue(jnp.any(built_ibc_l.T_e[self.inboard_mask] == 10.0))
    # Pedestal location (0.9) is unpinned (0.0) in L-mode.
    self.assertEqual(built_ibc_l.T_e[self.ped_cell], 0.0)

  def test_h_mode_pedestal_ibc_disables_profile_conditions_ibc(self):
    runtime_params = self._make_runtime_params(
        profile_conditions_ibc=self.profile_conditions_ibc
    )
    h_mode_output = self._make_ibc_pedestal_output(
        confinement_mode=pedestal_runtime_params_lib.ConfinementMode.H_MODE,
        T_e_top=2.0,
    )
    built_ibc_h = builder.build_internal_boundary_conditions(
        runtime_params=runtime_params,
        geo=self.geo,
        core_profiles=self.core_profiles,
        pedestal_model_output=h_mode_output,
        internal_boundary_condition_model=self.ibc_model,
        source_profiles=self.source_profiles,
    )
    # Profile conditions IBC region is turned off (0.0) in H-mode.
    self.assertTrue(jnp.all(built_ibc_h.T_e[self.inboard_mask] == 0.0))
    # Pedestal top cell is pinned to pedestal height (2.0).
    self.assertEqual(built_ibc_h.T_e[self.ped_cell], 2.0)

  def test_adaptive_transport_h_mode_preserves_profile_conditions_ibc(self):
    runtime_params = self._make_runtime_params(
        profile_conditions_ibc=self.profile_conditions_ibc
    )
    structure = pedestal_structure.PedestalStructure(
        T_i_top=2.0,
        T_e_top=2.0,
        n_e_top=1e19,
        rho_norm_top=0.9,
    )
    adaptive_output = (
        pedestal_model_output.AdaptiveTransportPedestalModelOutput(
            structure=structure,
            confinement_mode=jnp.asarray(
                pedestal_runtime_params_lib.ConfinementMode.H_MODE
            ),
        )
    )
    built_ibc = builder.build_internal_boundary_conditions(
        runtime_params=runtime_params,
        geo=self.geo,
        core_profiles=self.core_profiles,
        pedestal_model_output=adaptive_output,
        internal_boundary_condition_model=self.ibc_model,
        source_profiles=self.source_profiles,
    )
    # Since AdaptiveTransport produces no pedestal IBC, profile conditions IBC
    # remains active (10.0 keV) in rho_norm <= 0.3.
    self.assertTrue(jnp.any(built_ibc.T_e[self.inboard_mask] == 10.0))
    # Pedestal location (0.9) is unpinned (0.0).
    self.assertEqual(built_ibc.T_e[self.ped_cell], 0.0)

  def test_unconfigured_profile_conditions_ibc_returns_empty_ibc_in_l_mode(
      self,
  ):
    runtime_params = self._make_runtime_params(profile_conditions_ibc=None)
    l_mode_output = self._make_ibc_pedestal_output(
        confinement_mode=pedestal_runtime_params_lib.ConfinementMode.L_MODE
    )
    empty_ibc_model = mock.create_autospec(
        base_model.InternalBoundaryConditionModel, instance=True
    )
    empty_ibc_model.side_effect = (
        lambda **kwargs: ibc_lib.InternalBoundaryConditions.empty(self.geo)
    )
    built_ibc = builder.build_internal_boundary_conditions(
        runtime_params=runtime_params,
        geo=self.geo,
        core_profiles=self.core_profiles,
        pedestal_model_output=l_mode_output,
        internal_boundary_condition_model=empty_ibc_model,
        source_profiles=self.source_profiles,
    )
    self.assertTrue(jnp.all(built_ibc.T_e == 0.0))
    self.assertTrue(jnp.all(built_ibc.T_i == 0.0))
    self.assertTrue(jnp.all(built_ibc.n_e == 0.0))

  def test_build_internal_boundary_conditions_with_model(self):
    torax_config = config.ToraxConfig.from_dict(
        dict(
            numerics=dict(),
            plasma_composition=dict(),
            profile_conditions=dict(
                I_p=15e6,
                I_p_source='profile_conditions',
                psi_source='j',
                internal_boundary_conditions=dict(
                    model_name='prescribed',
                    T_i={0.0: {(0.0, 0.3): 10.0}},
                    T_e={0.0: {(0.0, 0.3): 10.0}},
                ),
            ),
            geometry=dict(model_name='circular', n_rho=20),
            pedestal=dict(),
            sources=dict(),
            solver=dict(use_fixed_point=False),
            transport=dict(),
            time_step_calculator=dict(),
        )
    )
    core_profiles, runtime_params, geo = (
        core_profile_helpers.make_initial_inputs(torax_config)
    )
    models = torax_config.build_models()
    l_mode_output = pedestal_model_output.IBCPedestalModelOutput.empty()

    built_ibc = builder.build_internal_boundary_conditions(
        runtime_params=runtime_params,
        geo=geo,
        core_profiles=core_profiles,
        pedestal_model_output=l_mode_output,
        internal_boundary_condition_model=(
            models.internal_boundary_condition_model
        ),
        source_profiles=self.source_profiles,
    )
    inboard_mask = geo.rho_norm <= 0.3
    self.assertTrue(jnp.any(built_ibc.T_e[inboard_mask] == 10.0))

  @parameterized.named_parameters(
      ('no_pedestal_state', None, None),
      (
          'ibc_l_mode',
          pedestal_state_lib.IBCPedestalState,
          {
              'confinement_mode': (
                  pedestal_runtime_params_lib.ConfinementMode.L_MODE
              ),
              'rho_norm_top': 0.9,
          },
      ),
      (
          'adaptive_h_mode',
          pedestal_state_lib.AdaptiveTransportPedestalState,
          {
              'confinement_mode': (
                  pedestal_runtime_params_lib.ConfinementMode.H_MODE
              ),
          },
      ),
  )
  def test_build_two_point_face_mask_preserves_config_mask(
      self, state_cls, state_kwargs
  ):
    state = state_cls(**state_kwargs) if state_cls is not None else None
    mask = builder.build_two_point_face_mask(
        runtime_params=self._make_runtime_params(),
        geo=self.geo,
        internal_boundary_condition_model=self.ibc_model,
        pedestal_state=state,
    )
    expected = ibc_lib.two_point_face_mask_from_cell_mask(self.inboard_mask)
    np.testing.assert_array_equal(mask, expected)

  # self.geo has n_rho=20 (drho=0.05), so cell 17 spans [0.85, 0.90].
  @parameterized.named_parameters(
      (
          'set_at_top_explicit_overrides_state',
          pedestal_runtime_params_lib.PedestalProfileForm.SET_AT_TOP,
          0.7,
          pedestal_structure.PedestalStructure(
              rho_norm_top=0.88,
              T_i_top=2.0,
              T_e_top=2.0,
              n_e_top=1e19,
          ),
          (17,),
      ),
      (
          'set_at_top_falls_back_to_state',
          pedestal_runtime_params_lib.PedestalProfileForm.SET_AT_TOP,
          0.88,
          None,
          (17,),
      ),
      (
          'set_at_top_inf_inactive',
          pedestal_runtime_params_lib.PedestalProfileForm.SET_AT_TOP,
          np.inf,
          None,
          (),
      ),
      (
          'mtanh_active',
          pedestal_runtime_params_lib.PedestalProfileForm.MTANH,
          0.88,
          None,
          (17, 18, 19),
      ),
  )
  def test_build_two_point_face_mask_active_ibc_pedestal(
      self, profile_form, state_rho_top, explicit_structure, expected_cells
  ):
    state = pedestal_state_lib.IBCPedestalState(
        confinement_mode=pedestal_runtime_params_lib.ConfinementMode.H_MODE,
        rho_norm_top=jnp.asarray(state_rho_top),
    )
    mask = builder.build_two_point_face_mask(
        runtime_params=self._make_runtime_params(
            pedestal_profile_form=profile_form
        ),
        geo=self.geo,
        internal_boundary_condition_model=self.ibc_model,
        pedestal_state=state,
        explicit_pedestal_structure=explicit_structure,
    )
    expected = np.zeros(self.geo.n_rho + 1, dtype=bool)
    expected[list(expected_cells)] = True
    np.testing.assert_array_equal(mask, expected)

  @parameterized.named_parameters(
      (
          'prescribed_l_mode',
          {
              'model_name': 'prescribed',
              'T_i': {0.0: {(0.0, 0.3): 10.0}},
              'T_e': {0.0: {(0.0, 0.3): 10.0}},
          },
          pedestal_runtime_params_lib.PedestalProfileForm.SET_AT_TOP,
          pedestal_runtime_params_lib.ConfinementMode.L_MODE,
          0.9,
      ),
      (
          'beta_poloidal_prime_l_mode',
          {
              'model_name': 'beta_poloidal_prime',
              'rho_norm_edge': 0.7,
              'beta_poloidal_prime': 1.5,
              'T_i_T_e_ratio': 1.0,
              'n_e_edge': 2.0e19,
          },
          pedestal_runtime_params_lib.PedestalProfileForm.SET_AT_TOP,
          pedestal_runtime_params_lib.ConfinementMode.L_MODE,
          0.9,
      ),
      (
          'set_at_top_h_mode_overrides_prescribed',
          {
              'model_name': 'prescribed',
              'T_i': {0.0: {(0.0, 0.3): 10.0}},
              'T_e': {0.0: {(0.0, 0.3): 10.0}},
          },
          pedestal_runtime_params_lib.PedestalProfileForm.SET_AT_TOP,
          pedestal_runtime_params_lib.ConfinementMode.H_MODE,
          0.88,
      ),
      (
          'mtanh_h_mode',
          {'model_name': 'no_ibc'},
          pedestal_runtime_params_lib.PedestalProfileForm.MTANH,
          pedestal_runtime_params_lib.ConfinementMode.H_MODE,
          0.88,
      ),
  )
  def test_build_two_point_face_mask_matches_build_internal_boundary_conditions(
      self, ibc_config, profile_form, confinement_mode, rho_norm_top
  ):
    config_dict = default_configs.get_fast_sim_config_dict()
    config_dict['geometry'] = {'model_name': 'circular', 'n_rho': 20}
    config_dict['profile_conditions'][
        'internal_boundary_conditions'
    ] = ibc_config
    config_dict['pedestal'] = {
        'structure_model': {
            'model_name': 'set_T_top_n_top',
            'T_i_top': 2.0,
            'T_e_top': 2.0,
            'n_e_top': 1e19,
            'rho_norm_top': rho_norm_top,
            'pedestal_profile_form': profile_form.value,
        },
    }
    torax_config = config.ToraxConfig.from_dict(config_dict)
    core_profiles, runtime_params, geo = (
        core_profile_helpers.make_initial_inputs(torax_config)
    )
    models = torax_config.build_models()
    structure = pedestal_structure.PedestalStructure(
        T_i_top=2.0,
        T_e_top=2.0,
        n_e_top=1e19,
        rho_norm_top=rho_norm_top,
    )
    pedestal_output = pedestal_model_output.IBCPedestalModelOutput(
        structure=structure,
        confinement_mode=jnp.asarray(confinement_mode),
    )
    pedestal_state = pedestal_state_lib.IBCPedestalState(
        confinement_mode=jnp.asarray(confinement_mode),
        rho_norm_top=jnp.asarray(rho_norm_top),
    )
    built_ibc = builder.build_internal_boundary_conditions(
        runtime_params=runtime_params,
        geo=geo,
        core_profiles=core_profiles,
        pedestal_model_output=pedestal_output,
        internal_boundary_condition_model=(
            models.internal_boundary_condition_model
        ),
        source_profiles=self.source_profiles,
    )
    mask = builder.build_two_point_face_mask(
        runtime_params=runtime_params,
        geo=geo,
        internal_boundary_condition_model=(
            models.internal_boundary_condition_model
        ),
        pedestal_state=pedestal_state,
        explicit_pedestal_structure=structure,
    )
    self.assertTrue(np.any(mask))
    np.testing.assert_array_equal(mask, built_ibc.get_two_point_face_mask())


if __name__ == '__main__':
  absltest.main()
