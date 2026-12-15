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

"""Tests for the ExtendedLengyelModel integration."""

import dataclasses
import os
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from torax._src import jax_utils
from torax._src import math_utils
from torax._src.config import build_runtime_params
from torax._src.config import runtime_params as runtime_params_lib
from torax._src.core_profiles import core_profiles as core_profiles_lib
from torax._src.core_profiles.plasma_composition import electron_density_ratios
from torax._src.core_profiles.plasma_composition import plasma_composition as plasma_composition_lib
from torax._src.edge import base as edge_base
from torax._src.edge import edge_state as edge_state_lib
from torax._src.edge import runtime_params as edge_runtime_params_lib
from torax._src.edge.extended_lengyel import config as extended_lengyel_config
from torax._src.edge.extended_lengyel import divertor_sol_1d
from torax._src.edge.extended_lengyel import extended_lengyel_defaults
from torax._src.edge.extended_lengyel import extended_lengyel_enums
from torax._src.edge.extended_lengyel import extended_lengyel_formulas
from torax._src.edge.extended_lengyel import extended_lengyel_model
from torax._src.edge.extended_lengyel import extended_lengyel_solvers
from torax._src.edge.extended_lengyel import extended_lengyel_standalone
from torax._src.fvm import cell_variable
from torax._src.geometry import chease
from torax._src.geometry import geometry
from torax._src.geometry import standard_geometry
from torax._src.neoclassical.bootstrap_current import base as bootstrap_current_base
from torax._src.orchestration import run_simulation
from torax._src.orchestration import sim_error
from torax._src.output_tools import output
from torax._src.output_tools import output_grid_context
from torax._src.output_tools import output_keys
from torax._src.solver import jax_root_finding
from torax._src.sources import core_sources as core_sources_lib
from torax._src.sources import formulas
from torax._src.test_utils import default_configs
from torax._src.torax_pydantic import config as torax_pydantic_config
import xarray as xr

# pylint: disable=invalid-name


def _set_psi_norm_face(core_profiles: mock.MagicMock) -> None:
  """Sets psi_norm_face on a mocked CoreProfiles from its mocked psi."""
  core_profiles.psi_norm_face = (
      core_profiles_lib.CoreProfiles.psi_norm_face.func(core_profiles)
  )


class ExtendedLengyelModelTest(parameterized.TestCase):

  def _make_dummy_outputs(
      self,
  ) -> extended_lengyel_standalone.ExtendedLengyelOutputs:
    dtype = jax_utils.get_dtype()
    return extended_lengyel_standalone.ExtendedLengyelOutputs(
        T_i_right_bc=jnp.array(0.08, dtype=dtype),
        T_e_right_bc=jnp.array(0.12, dtype=dtype),
        n_e_right_bc=jnp.array(2e19, dtype=dtype),
        impurity_right_bc={},
        q_parallel=jnp.array(1e7, dtype=dtype),
        q_perpendicular_target=jnp.array(1e6, dtype=dtype),
        T_e_separatrix=jnp.array(0.1, dtype=dtype),
        T_e_target=jnp.array(10.0, dtype=dtype),
        pressure_neutral_divertor=jnp.array(2.0, dtype=dtype),
        alpha_t=jnp.array(1.0, dtype=dtype),
        kappa_e=jnp.array(2000.0, dtype=dtype),
        c_z_prefactor=jnp.array(0.01, dtype=dtype),
        Z_eff_separatrix=jnp.array(1.5, dtype=dtype),
        seed_impurity_concentrations={},
        solver_status=extended_lengyel_solvers.ExtendedLengyelSolverStatus(
            physics_outcome=extended_lengyel_solvers.PhysicsOutcome.SUCCESS,
            numerics_outcome=extended_lengyel_solvers.FixedPointOutcome.SUCCESS,
        ),
        calculated_enrichment={},
        valid_for_core_update=jnp.array(True, dtype=jnp.bool_),
    )

  def test_call_inverse_mode(self):
    """Tests that ExtendedLengyelModel.__call__ works correctly in inverse mode.

    This test uses the same physical parameters as the standalone test
    `test_run_extended_lengyel_model_inverse_mode_fixed_point` in
    `extended_lengyel_standalone_test.py` and verifies it matches the expected
    outputs when called through the model adapter with TORAX state objects.
    """

    # --- 1. Setup Mock TORAX State Objects ---
    # Set up TORAX state objects with the same physical parameters as the
    # standalone test, i.e.
    # 'power_crossing_separatrix': 5.5e6,
    # 'separatrix_electron_density': 3.3e19,
    # 'main_ion_charge': 1.0,
    # 'mean_ion_charge_state': 1.0,
    # 'magnetic_field_on_axis': 2.5,
    # 'plasma_current': 1.0e6,
    # 'major_radius': 1.65,
    # 'minor_radius': 0.5,
    # 'elongation_psi95': 1.6,
    # 'triangularity_psi95': 0.3,
    # 'average_ion_mass': 2.0,

    n_rho = 10
    mock_geo = mock.MagicMock(spec=standard_geometry.StandardGeometry)
    mock_geo.geometry_type = geometry.GeometryType.MEQ
    # Mock geo quantities that are needed for the test.
    mock_geo.R_major = np.array(1.65)
    mock_geo.a_minor = np.array(0.5)
    mock_geo.B_0 = np.array(2.5)
    mock_geo.elongation_face = np.array([1.6] * (n_rho + 1))
    mock_geo.delta_face = np.array([0.3] * (n_rho + 1))
    mock_geo.rho_face_norm = np.linspace(0, 1.0, (n_rho + 1))
    mock_geo.rho_norm = np.linspace(
        1.0 / (2 * n_rho), 1.0 - 1.0 / (2 * n_rho), n_rho
    )
    mock_geo.rho = mock_geo.rho_norm * mock_geo.a_minor
    mock_geo.drho_norm = np.ones(n_rho) / n_rho
    mock_geo.vpr = np.linspace(0, 100, n_rho)
    mock_geo.connection_length_target = None
    mock_geo.connection_length_divertor = None
    mock_geo.angle_of_incidence_target = None
    mock_geo.R_target = None
    mock_geo.R_OMP = None
    mock_geo.B_pol_OMP = None
    mock_geo.diverted = np.bool(True)

    # Mock CoreProfiles
    mock_core_profiles = mock.MagicMock(spec=core_profiles_lib.CoreProfiles)
    mock_core_profiles.poloidal_flux = mock.MagicMock()
    mock_core_profiles.ions = mock.MagicMock()
    mock_core_profiles.kinetic = mock.MagicMock()
    mock_core_profiles.poloidal_flux.I_p_profile_face = np.linspace(
        0.0, 1.0e6, (n_rho + 1)
    )
    mock_core_profiles.ions.A_i = np.array(2.0)
    mock_core_profiles.ions.A_impurity_face = np.array([10.0] * (n_rho + 1))
    mock_core_profiles.ions.Z_i_face = np.array([1.0] * (n_rho + 1))

    mock_psi = mock.MagicMock(spec=cell_variable.CellVariable)
    mock_psi.face_value.return_value = np.linspace(0, 1.0, (n_rho + 1))
    mock_core_profiles.poloidal_flux.psi = mock_psi
    _set_psi_norm_face(mock_core_profiles)

    mock_n_e = mock.MagicMock(spec=cell_variable.CellVariable)
    mock_n_e.face_value.return_value = np.array([3.3e19] * (n_rho + 1))
    mock_n_e.right_face_value = mock_n_e.face_value.return_value[-1:]
    mock_core_profiles.kinetic.n_e = mock_n_e

    mock_n_i = mock.MagicMock(spec=cell_variable.CellVariable)
    mock_n_i.face_value.return_value = np.array([3.3e19] * (n_rho + 1))
    mock_n_i.right_face_value = mock_n_i.face_value.return_value[-1:]
    mock_core_profiles.kinetic.n_i = mock_n_i

    mock_n_impurity = mock.MagicMock(spec=cell_variable.CellVariable)
    mock_n_impurity.face_value.return_value = np.zeros((n_rho + 1))
    mock_n_impurity.right_face_value = mock_n_impurity.face_value.return_value[
        -1:
    ]
    mock_core_profiles.kinetic.n_impurity_total = mock_n_impurity

    # Set up CoreSources to give P_SOL_total = 5.5e6 W.
    target_P_SOL = 5.5e6

    profile = formulas.gaussian_profile(
        mock_geo,
        center=0.5,
        width=0.2,
        total=target_P_SOL,
    )
    ion_heat = profile * 0.3
    el_heat = profile * 0.7

    mock_core_sources = core_sources_lib.CoreSources(
        bootstrap_current=bootstrap_current_base.BootstrapCurrent.zeros(
            mock_geo
        ),
        qei=core_sources_lib.QeiInfo.zeros(mock_geo),
        sources={
            'generic_heat': core_sources_lib.SourceOutput(
                power_density_e=el_heat,
                power_density_i=ion_heat,
            ),
        },
    )

    # Verify that the mock sources integrate to the target power.
    dP_e_drho = mock_core_sources.total_sources('power_density_e', mock_geo)
    dP_i_drho = mock_core_sources.total_sources('power_density_i', mock_geo)

    integrated_P_SOL = math_utils.cell_integration(
        dP_e_drho + dP_i_drho, mock_geo
    )
    np.testing.assert_allclose(
        integrated_P_SOL,
        target_P_SOL,
        rtol=1e-6,
        err_msg='Mock sources do not integrate to the expected target P_SOL.',
    )

    # --- 2. Configure Edge Model ---
    # Provide the remaining parameters via the edge config.
    edge_config = extended_lengyel_config.ExtendedLengyelConfig.from_dict({
        'model_name': 'extended_lengyel',
        'computation_mode': extended_lengyel_enums.ComputationMode.INVERSE,
        'solver_mode': extended_lengyel_enums.SolverMode.FIXED_POINT,
        'impurity_sot': extended_lengyel_enums.FixedImpuritySourceOfTruth.CORE,
        'T_e_target': 2.34,
        'connection_length_target': 20.0,
        'connection_length_divertor': 5.0,
        'angle_of_incidence_target': 3.0,
        'ratio_bpol_omp_to_bpol_avg': 4.0 / 3.0,
        'toroidal_flux_expansion': 1.0,
        'seed_impurity_weights': {'N': 1.0, 'Ar': 0.05},
        'fixed_impurity_concentrations': {'He': 0.01},
        'enrichment_factor': {'N': 1.0, 'Ar': 1.0, 'He': 1.0},
        'use_enrichment_model': False,
    })
    edge_runtime_params = edge_config.build_runtime_params(t=0.0)

    # Mock full RuntimeParams to hold the edge params
    mock_runtime_params = mock.MagicMock(spec=runtime_params_lib.RuntimeParams)
    mock_runtime_params.edge = edge_runtime_params
    mock_plasma_composition = mock.MagicMock(
        spec=plasma_composition_lib.RuntimeParams
    )
    mock_impurity_params = mock.MagicMock(
        spec=electron_density_ratios.RuntimeParams
    )
    # The standalone test has fixed He concentration of 0.01.
    # With enrichment=1.0, the core ratio at the edge should be 0.01.
    mock_impurity_params.n_e_ratios_face = {
        'He': np.array([0.01] * (n_rho + 1))
    }
    mock_plasma_composition.impurity = mock_impurity_params
    mock_runtime_params.plasma_composition = mock_plasma_composition

    # --- 3. Run Model and Assert ---
    model = edge_config.build_edge_model()
    seed_state = model.initial_state(edge_runtime_params)
    outputs, _ = model(
        edge_runtime_params,
        mock_runtime_params,
        mock_geo,
        mock_core_profiles,
        mock_core_sources,
        edge_state=seed_state,
    )
    assert isinstance(
        outputs, extended_lengyel_standalone.ExtendedLengyelOutputs
    )

    # Expected values from standalone reference case in:
    # https://github.com/cfs-energy/extended-lengyel
    _RTOL = 5e-4
    expected_outputs = {
        'pressure_neutral_divertor': 1.737773924511501,
        'alpha_t': 0.35908862950459736,
        'q_parallel': 3.64822996e8,
        'q_perpendicular_target': 7.92853e5,
        'T_e_separatrix': 0.1028445648,  # in keV
        'Z_eff_separatrix': 1.8621973566614212,
        'seed_impurity_concentrations': {
            'N': 0.038397305226362526,
            'Ar': 0.0019198652613181264,
        },
    }

    self.assertEqual(
        outputs.solver_status.physics_outcome,
        extended_lengyel_solvers.PhysicsOutcome.SUCCESS,
    )
    self.assertEqual(
        outputs.solver_status.numerics_outcome,
        extended_lengyel_solvers.FixedPointOutcome.SUCCESS,
    )
    for key, value in expected_outputs.items():
      if key == 'seed_impurity_concentrations':
        assert isinstance(value, dict)
        for impurity, conc in value.items():
          self.assertIn(impurity, outputs.seed_impurity_concentrations)
          np.testing.assert_allclose(
              outputs.seed_impurity_concentrations[impurity],
              conc,
              rtol=_RTOL,
              err_msg=f'Impurity concentration for {impurity} does not match.',
          )
      else:
        np.testing.assert_allclose(getattr(outputs, key), value, rtol=_RTOL)  # pyrefly: ignore[no-matching-overload]

  @mock.patch.object(
      extended_lengyel_standalone, 'run_extended_lengyel_standalone'
  )
  def test_fixed_impurity_update_from_core(self, mock_run_standalone):
    """Tests that fixed impurities are updated from core when source_of_truth is CORE."""
    mock_run_standalone.return_value = self._make_dummy_outputs()
    # Setup parameters
    n_rho = 10
    c_core_edge = 0.01
    enrichment = 2.0
    expected_c_edge = c_core_edge * enrichment

    # 1. Mock Geometry
    mock_geo = mock.MagicMock(spec=standard_geometry.StandardGeometry)
    mock_geo.geometry_type = geometry.GeometryType.MEQ
    mock_geo.rho_face_norm = np.linspace(0, 1.0, (n_rho + 1))
    mock_geo.rho_norm = np.linspace(0, 1, n_rho)
    mock_geo.drho_norm = np.ones(n_rho) / n_rho
    # Need minimal attributes for _resolve_geometric_parameters
    mock_geo.connection_length_target = None
    mock_geo.connection_length_divertor = None
    mock_geo.angle_of_incidence_target = None
    mock_geo.R_target = None
    mock_geo.R_OMP = None
    mock_geo.B_pol_OMP = None
    mock_geo.diverted = True
    # Need attributes for calcs
    mock_geo.R_major = np.array(1.65)
    mock_geo.a_minor = np.array(0.5)
    mock_geo.B_0 = np.array(2.5)
    mock_geo.elongation_face = np.array([1.6] * (n_rho + 1))
    mock_geo.delta_face = np.array([0.3] * (n_rho + 1))
    mock_geo.vpr = np.ones(n_rho)

    # 2. Mock CoreProfiles
    mock_core_profiles = mock.MagicMock(spec=core_profiles_lib.CoreProfiles)
    mock_core_profiles.poloidal_flux = mock.MagicMock()
    mock_core_profiles.ions = mock.MagicMock()
    mock_core_profiles.kinetic = mock.MagicMock()
    mock_psi = mock.MagicMock(spec=cell_variable.CellVariable)
    mock_n_e = mock.MagicMock(spec=cell_variable.CellVariable)
    mock_n_i = mock.MagicMock(spec=cell_variable.CellVariable)
    mock_n_impurity = mock.MagicMock(spec=cell_variable.CellVariable)
    mock_psi.face_value.return_value = np.linspace(0, 1.0, n_rho + 1)
    mock_n_e.face_value.return_value = np.ones(n_rho + 1) * 1e19
    mock_n_i.face_value.return_value = np.ones(n_rho + 1) * 1e19
    mock_n_impurity.face_value.return_value = np.zeros(n_rho + 1)
    mock_n_e.right_face_value = mock_n_e.face_value.return_value[-1:]
    mock_n_i.right_face_value = mock_n_i.face_value.return_value[-1:]
    mock_n_impurity.right_face_value = mock_n_impurity.face_value.return_value[
        -1:
    ]
    mock_core_profiles.poloidal_flux.psi = mock_psi
    _set_psi_norm_face(mock_core_profiles)
    mock_core_profiles.kinetic.n_e = mock_n_e
    mock_core_profiles.kinetic.n_i = mock_n_i
    mock_core_profiles.kinetic.n_impurity_total = mock_n_impurity
    mock_core_profiles.ions.Z_i_face = np.ones(n_rho + 1)
    mock_core_profiles.ions.A_i = np.array(2.0)
    mock_core_profiles.ions.A_impurity_face = np.ones(n_rho + 1) * 4.0
    mock_core_profiles.poloidal_flux.I_p_profile_face = np.ones(n_rho + 1) * 1e6

    # 3. Mock CoreSources
    mock_core_sources = mock.MagicMock(spec=core_sources_lib.CoreSources)
    mock_core_sources.total_sources.return_value = np.zeros(n_rho)

    # 4. Configure Edge params
    edge_config = extended_lengyel_config.ExtendedLengyelConfig.from_dict({
        'model_name': 'extended_lengyel',
        'computation_mode': extended_lengyel_enums.ComputationMode.FORWARD,
        'impurity_sot': extended_lengyel_enums.FixedImpuritySourceOfTruth.CORE,
        'fixed_impurity_concentrations': {
            'He': 0.05
        },  # Stale value, should be ignored
        'enrichment_factor': {'He': enrichment},
        'seed_impurity_weights': {},
        # Other required fields
        'connection_length_target': 10.0,
        'connection_length_divertor': 5.0,
        'angle_of_incidence_target': 1.0,
        'toroidal_flux_expansion': 1.0,
        'ratio_bpol_omp_to_bpol_avg': 1.0,
        'use_enrichment_model': False,
        'diverted': True,
    })
    edge_params = edge_config.build_runtime_params(t=0.0)

    # 5. Construct RuntimeParams with plasma composition
    # We use a real dataclass for impurity params to satisfy isinstance check
    impurity_params = electron_density_ratios.RuntimeParams(
        n_e_ratios={},  # Only face used in the logic
        n_e_ratios_face={'He': jnp.linspace(0, c_core_edge, n_rho + 1)},
        Z_override=None,
    )

    mock_runtime_params = mock.MagicMock(spec=runtime_params_lib.RuntimeParams)
    mock_plasma_composition = mock.MagicMock(
        spec=plasma_composition_lib.RuntimeParams
    )
    mock_plasma_composition.impurity = impurity_params
    mock_runtime_params.plasma_composition = mock_plasma_composition
    mock_runtime_params.edge = edge_params

    # 6. Run
    model = extended_lengyel_model.ExtendedLengyelModel()
    seed_state = model.initial_state(edge_params)
    model(
        edge_params,
        mock_runtime_params,
        mock_geo,
        mock_core_profiles,
        mock_core_sources,
        edge_state=seed_state,
    )

    # 7. Assert
    _, kwargs = mock_run_standalone.call_args
    passed_fixed_impurities = kwargs['fixed_impurity_concentrations']

    self.assertIn('He', passed_fixed_impurities)
    np.testing.assert_allclose(
        passed_fixed_impurities['He'],
        expected_c_edge,
        err_msg='Fixed impurity concentration was not updated from core.',
    )

  @mock.patch.object(
      extended_lengyel_standalone, 'run_extended_lengyel_standalone'
  )
  def test_initial_guess_from_previous_step(self, mock_run_standalone):
    """Tests that initial guess is derived from previous_edge_outputs when enabled."""
    mock_run_standalone.return_value = self._make_dummy_outputs()
    n_rho = 10

    # 1. Mock Geometry
    mock_geo = mock.MagicMock(spec=standard_geometry.StandardGeometry)
    mock_geo.geometry_type = geometry.GeometryType.CHEASE
    mock_geo.rho_face_norm = np.linspace(0, 1.0, (n_rho + 1))
    mock_geo.rho_norm = np.linspace(0, 1, n_rho)
    mock_geo.drho_norm = np.ones(n_rho) / n_rho
    mock_geo.connection_length_target = None
    mock_geo.connection_length_divertor = None
    mock_geo.angle_of_incidence_target = None
    mock_geo.R_target = None
    mock_geo.R_OMP = None
    mock_geo.B_pol_OMP = None
    mock_geo.diverted = None
    mock_geo.R_major = np.array(1.65)
    mock_geo.a_minor = np.array(0.5)
    mock_geo.B_0 = np.array(2.5)
    mock_geo.elongation_face = np.array([1.6] * (n_rho + 1))
    mock_geo.delta_face = np.array([0.3] * (n_rho + 1))
    mock_geo.vpr = np.ones(n_rho)

    # 2. Mock CoreProfiles
    mock_core_profiles = mock.MagicMock(spec=core_profiles_lib.CoreProfiles)
    mock_core_profiles.poloidal_flux = mock.MagicMock()
    mock_core_profiles.ions = mock.MagicMock()
    mock_core_profiles.kinetic = mock.MagicMock()
    for attr in ['n_e', 'n_i', 'n_impurity_total']:
      m = mock.MagicMock(spec=cell_variable.CellVariable)
      m.face_value.return_value = np.ones(n_rho + 1)
      m.right_face_value = m.face_value.return_value[-1:]
      setattr(mock_core_profiles.kinetic, attr, m)
    mock_psi = mock.MagicMock(spec=cell_variable.CellVariable)
    mock_psi.face_value.return_value = np.ones(n_rho + 1)
    mock_core_profiles.poloidal_flux.psi = mock_psi
    _set_psi_norm_face(mock_core_profiles)
    mock_core_profiles.ions.Z_i_face = np.ones(n_rho + 1)
    mock_core_profiles.ions.A_i = np.array(2.0)
    mock_core_profiles.ions.A_impurity_face = np.ones(n_rho + 1)
    mock_core_profiles.poloidal_flux.I_p_profile_face = np.ones(n_rho + 1)

    # 3. Mock CoreSources
    mock_core_sources = mock.MagicMock(spec=core_sources_lib.CoreSources)
    mock_core_sources.total_sources.return_value = np.zeros(n_rho)

    # 4. Create previous_edge_outputs with known values
    previous_alpha_t = 0.42
    previous_kappa_e = 2500.0
    previous_T_e_sep_keV = 0.1  # Will be converted to 100 eV
    previous_T_e_target = 3.5
    previous_edge_outputs = extended_lengyel_standalone.ExtendedLengyelOutputs(
        T_e_right_bc=jnp.array(previous_T_e_sep_keV),
        T_i_right_bc=jnp.array(previous_T_e_sep_keV),
        impurity_right_bc={},
        n_e_right_bc=jnp.array(jnp.nan),
        q_parallel=jnp.array(1e8),
        q_perpendicular_target=jnp.array(1e6),
        T_e_separatrix=jnp.array(previous_T_e_sep_keV),
        T_e_target=jnp.array(previous_T_e_target),
        pressure_neutral_divertor=jnp.array(1.0),
        alpha_t=jnp.array(previous_alpha_t),
        kappa_e=jnp.array(previous_kappa_e),
        c_z_prefactor=jnp.array(0.0),
        Z_eff_separatrix=jnp.array(1.5),
        seed_impurity_concentrations={},
        solver_status=extended_lengyel_solvers.ExtendedLengyelSolverStatus(
            physics_outcome=extended_lengyel_solvers.PhysicsOutcome.SUCCESS,
            numerics_outcome=extended_lengyel_solvers.FixedPointOutcome.SUCCESS,
        ),
        calculated_enrichment={},
    )

    # 5. Configure Edge with use_previous_step_as_guess=True (default)
    edge_config = extended_lengyel_config.ExtendedLengyelConfig.from_dict({
        'model_name': 'extended_lengyel',
        'computation_mode': extended_lengyel_enums.ComputationMode.FORWARD,
        'impurity_sot': extended_lengyel_enums.FixedImpuritySourceOfTruth.CORE,
        'fixed_impurity_concentrations': {'He': 0.05},
        'seed_impurity_weights': {},
        'connection_length_target': 10.0,
        'connection_length_divertor': 5.0,
        'angle_of_incidence_target': 1.0,
        'toroidal_flux_expansion': 1.0,
        'ratio_bpol_omp_to_bpol_avg': 1.0,
        'use_enrichment_model': False,
        'enrichment_factor': {'He': 1.0},
        'diverted': True,
        'initial_guess': {
            'use_previous_step_as_guess': True,
        },
    })
    edge_params = edge_config.build_runtime_params(t=0.0)

    # 6. Construct RuntimeParams
    mock_runtime_params = mock.MagicMock(spec=runtime_params_lib.RuntimeParams)
    mock_runtime_params.edge = edge_params
    impurity_params = electron_density_ratios.RuntimeParams(
        n_e_ratios={},
        n_e_ratios_face={'He': np.ones(n_rho + 1) * 0.01},
        Z_override=None,
    )
    mock_plasma_composition = mock.MagicMock(
        spec=plasma_composition_lib.RuntimeParams
    )
    mock_plasma_composition.impurity = impurity_params
    mock_runtime_params.plasma_composition = mock_plasma_composition

    # 7. Run with previous edge_state
    model = extended_lengyel_model.ExtendedLengyelModel()
    edge_state = extended_lengyel_model.ExtendedLengyelEdgeState(
        pressure_neutral_divertor=jnp.asarray(
            previous_edge_outputs.pressure_neutral_divertor,
            dtype=jax_utils.get_dtype(),
        ),
        warm_start_guess=divertor_sol_1d.ForwardInitialGuess(
            alpha_t=jnp.asarray(previous_alpha_t, dtype=jax_utils.get_dtype()),
            kappa_e=jnp.asarray(previous_kappa_e, dtype=jax_utils.get_dtype()),
            T_e_separatrix=jnp.asarray(
                previous_T_e_sep_keV * 1e3, dtype=jax_utils.get_dtype()
            ),
            T_e_target=jnp.asarray(
                previous_T_e_target, dtype=jax_utils.get_dtype()
            ),
        ),
        has_viable_warm_start=jnp.asarray(True, dtype=jnp.bool_),
    )
    model(
        edge_params,
        mock_runtime_params,
        mock_geo,
        mock_core_profiles,
        mock_core_sources,
        edge_state=edge_state,
    )

    # 8. Assert initial_guess was passed with values from previous_edge_outputs
    _, kwargs = mock_run_standalone.call_args
    passed_initial_guess = kwargs['initial_guess']

    np.testing.assert_allclose(
        passed_initial_guess.alpha_t,
        previous_alpha_t,
        err_msg='alpha_t was not taken from previous_edge_outputs.',
    )
    np.testing.assert_allclose(
        passed_initial_guess.kappa_e,
        previous_kappa_e,
        err_msg='kappa_e was not taken from previous_edge_outputs.',
    )
    np.testing.assert_allclose(
        passed_initial_guess.T_e_separatrix,
        previous_T_e_sep_keV * 1e3,  # keV to eV conversion
        err_msg='T_e_separatrix was not correctly converted from keV to eV.',
    )
    np.testing.assert_allclose(
        passed_initial_guess.T_e_target,
        previous_T_e_target,
        err_msg='T_e_target was not taken from previous_edge_outputs.',
    )

  @parameterized.named_parameters(
      (
          'nr_not_converged',
          1,  # error code: 1 = not converged
          extended_lengyel_solvers.PhysicsOutcome.SUCCESS,
          True,
      ),
      (
          'bad_physics_outcome',
          0,  # error code: 0 = converged
          extended_lengyel_solvers.PhysicsOutcome.Q_CC_SQUARED_NEGATIVE,
          True,
      ),
      (
          'not_valid_for_core_update',
          0,  # error code: 0 = converged
          extended_lengyel_solvers.PhysicsOutcome.SUCCESS,
          False,
      ),
  )
  @mock.patch.object(
      extended_lengyel_standalone, 'run_extended_lengyel_standalone'
  )
  def test_initial_guess_skips_bad_previous_outputs(
      self,
      nr_error_code,
      physics_outcome,
      valid_for_core_update,
      mock_run_standalone,
  ):
    """Tests that initial guess falls back to defaults when previous outputs are not viable, while CORE enrichment uses previous enrichment."""
    mock_run_standalone.return_value = self._make_dummy_outputs()
    # Create RootMetadata inside the test to avoid JAX calls at module load.
    numerics_outcome = jax_root_finding.RootMetadata(
        iterations=jnp.array(30),
        residual=jnp.array(1.0),
        last_tau=jnp.array(0.01),
        error=jnp.array(nr_error_code),
    )
    n_rho = 10

    mock_geo = mock.MagicMock(spec=standard_geometry.StandardGeometry)
    mock_geo.geometry_type = geometry.GeometryType.CHEASE
    mock_geo.rho_face_norm = np.linspace(0, 1.0, (n_rho + 1))
    mock_geo.rho_norm = np.linspace(0, 1, n_rho)
    mock_geo.drho_norm = np.ones(n_rho) / n_rho
    mock_geo.connection_length_target = None
    mock_geo.connection_length_divertor = None
    mock_geo.angle_of_incidence_target = None
    mock_geo.R_target = None
    mock_geo.R_OMP = None
    mock_geo.B_pol_OMP = None
    mock_geo.diverted = None
    mock_geo.R_major = np.array(1.65)
    mock_geo.a_minor = np.array(0.5)
    mock_geo.B_0 = np.array(2.5)
    mock_geo.elongation_face = np.array([1.6] * (n_rho + 1))
    mock_geo.delta_face = np.array([0.3] * (n_rho + 1))
    mock_geo.vpr = np.ones(n_rho)

    mock_core_profiles = mock.MagicMock(spec=core_profiles_lib.CoreProfiles)
    mock_core_profiles.poloidal_flux = mock.MagicMock()
    mock_core_profiles.ions = mock.MagicMock()
    mock_core_profiles.kinetic = mock.MagicMock()
    for attr in ['n_e', 'n_i', 'n_impurity_total']:
      m = mock.MagicMock(spec=cell_variable.CellVariable)
      m.face_value.return_value = np.ones(n_rho + 1)
      m.right_face_value = m.face_value.return_value[-1:]
      setattr(mock_core_profiles.kinetic, attr, m)
    mock_psi = mock.MagicMock(spec=cell_variable.CellVariable)
    mock_psi.face_value.return_value = np.ones(n_rho + 1)
    mock_core_profiles.poloidal_flux.psi = mock_psi
    _set_psi_norm_face(mock_core_profiles)
    mock_core_profiles.ions.Z_i_face = np.ones(n_rho + 1)
    mock_core_profiles.ions.A_i = np.array(2.0)
    mock_core_profiles.ions.A_impurity_face = np.ones(n_rho + 1)
    mock_core_profiles.poloidal_flux.I_p_profile_face = np.ones(n_rho + 1)

    mock_core_sources = mock.MagicMock(spec=core_sources_lib.CoreSources)
    mock_core_sources.total_sources.return_value = np.zeros(n_rho)

    bad_previous_outputs = extended_lengyel_standalone.ExtendedLengyelOutputs(
        T_e_right_bc=jnp.array(0.1),
        T_i_right_bc=jnp.array(0.1),
        impurity_right_bc={},
        n_e_right_bc=jnp.array(jnp.nan),
        q_parallel=jnp.array(1e8),
        q_perpendicular_target=jnp.array(1e6),
        T_e_separatrix=jnp.array(0.1),
        T_e_target=jnp.array(0.001),  # Very low - should be skipped
        pressure_neutral_divertor=jnp.array(1.0),
        alpha_t=jnp.array(0.99),  # Different from defaults
        kappa_e=jnp.array(9999.0),  # Different from defaults
        c_z_prefactor=jnp.array(0.0),
        Z_eff_separatrix=jnp.array(1.5),
        seed_impurity_concentrations={},
        solver_status=extended_lengyel_solvers.ExtendedLengyelSolverStatus(
            physics_outcome=physics_outcome,
            numerics_outcome=numerics_outcome,
        ),
        calculated_enrichment={'He': jnp.array(99.0)},
        valid_for_core_update=jnp.array(valid_for_core_update),
    )

    edge_config = extended_lengyel_config.ExtendedLengyelConfig.from_dict({
        'model_name': 'extended_lengyel',
        'computation_mode': extended_lengyel_enums.ComputationMode.FORWARD,
        'impurity_sot': extended_lengyel_enums.FixedImpuritySourceOfTruth.CORE,
        'fixed_impurity_concentrations': {'He': 0.05},
        'seed_impurity_weights': {},
        'connection_length_target': 10.0,
        'connection_length_divertor': 5.0,
        'angle_of_incidence_target': 1.0,
        'toroidal_flux_expansion': 1.0,
        'ratio_bpol_omp_to_bpol_avg': 1.0,
        'use_enrichment_model': True,
        'diverted': True,
        'initial_guess': {
            'use_previous_step_as_guess': True,
        },
    })
    edge_params = edge_config.build_runtime_params(t=0.0)

    mock_runtime_params = mock.MagicMock(spec=runtime_params_lib.RuntimeParams)
    mock_runtime_params.edge = edge_params
    impurity_params = electron_density_ratios.RuntimeParams(
        n_e_ratios={},
        n_e_ratios_face={'He': np.ones(n_rho + 1) * 0.01},
        Z_override=None,
    )
    mock_plasma_composition = mock.MagicMock(
        spec=plasma_composition_lib.RuntimeParams
    )
    mock_plasma_composition.impurity = impurity_params
    mock_runtime_params.plasma_composition = mock_plasma_composition

    model = extended_lengyel_model.ExtendedLengyelModel()
    bad_edge_state = extended_lengyel_model.ExtendedLengyelEdgeState(
        pressure_neutral_divertor=jnp.asarray(
            bad_previous_outputs.pressure_neutral_divertor,
            dtype=jax_utils.get_dtype(),
        ),
        warm_start_guess=divertor_sol_1d.ForwardInitialGuess(
            alpha_t=jnp.asarray(0.99, dtype=jax_utils.get_dtype()),
            kappa_e=jnp.asarray(9999.0, dtype=jax_utils.get_dtype()),
            T_e_separatrix=jnp.asarray(100.0, dtype=jax_utils.get_dtype()),
            T_e_target=jnp.asarray(0.001, dtype=jax_utils.get_dtype()),
        ),
        has_viable_warm_start=jnp.asarray(
            extended_lengyel_model._outputs_are_viable(bad_previous_outputs),
            dtype=jnp.bool_,
        ),
    )
    model(
        edge_params,
        mock_runtime_params,
        mock_geo,
        mock_core_profiles,
        mock_core_sources,
        edge_state=bad_edge_state,
    )

    _, kwargs = mock_run_standalone.call_args
    passed_initial_guess = kwargs['initial_guess']
    passed_fixed_impurities = kwargs['fixed_impurity_concentrations']

    # CORE enrichment uses previous divertor neutral pressure even when
    # previous outputs are not viable for initial guess.
    expected_enrichment = extended_lengyel_formulas.calc_enrichment_kallenbach(
        bad_previous_outputs.pressure_neutral_divertor,
        'He',
        edge_params.enrichment_model_multiplier,
    )
    np.testing.assert_allclose(
        passed_fixed_impurities['He'],
        0.01 * expected_enrichment,
        rtol=1e-5,
    )

    # These should NOT be the bad previous values (0.99 and 9999.0)
    # but should be the defaults (0.1 and 2390.0)
    np.testing.assert_allclose(
        passed_initial_guess.alpha_t,
        0.1,  # DEFAULT_ALPHA_T_INIT
        err_msg='alpha_t should have fallen back to default, not bad previous.',
    )
    np.testing.assert_allclose(
        passed_initial_guess.kappa_e,
        extended_lengyel_defaults.DEFAULT_KAPPA_E_INIT,
        err_msg='kappa_e should have fallen back to default, not bad previous.',
    )

  @parameterized.named_parameters(
      (
          'core_sot_model_on_with_previous_outputs',
          extended_lengyel_enums.FixedImpuritySourceOfTruth.CORE,
          True,
          True,
      ),
      (
          'core_sot_model_on_without_previous_outputs',
          extended_lengyel_enums.FixedImpuritySourceOfTruth.CORE,
          True,
          False,
      ),
      (
          'core_sot_model_off',
          extended_lengyel_enums.FixedImpuritySourceOfTruth.CORE,
          False,
          True,
      ),
      (
          'edge_sot_model_on',
          extended_lengyel_enums.FixedImpuritySourceOfTruth.EDGE,
          True,
          True,
      ),
      (
          'edge_sot_model_off',
          extended_lengyel_enums.FixedImpuritySourceOfTruth.EDGE,
          False,
          True,
      ),
  )
  @mock.patch.object(
      extended_lengyel_standalone, 'run_extended_lengyel_standalone'
  )
  def test_fixed_impurity_concentrations_conditionals(
      self,
      impurity_sot,
      use_enrichment_model,
      provide_previous_outputs,
      mock_run_standalone,
  ):
    mock_run_standalone.return_value = self._make_dummy_outputs()
    n_rho = 10
    geo = (
        chease.CheaseConfig(geometry_file='iterhybrid.mat2cols', n_rho=n_rho)
        .build_runtime_params(0.0)
        .geometry
    )

    mock_core_profiles = mock.MagicMock(spec=core_profiles_lib.CoreProfiles)
    mock_core_profiles.poloidal_flux = mock.MagicMock()
    mock_core_profiles.ions = mock.MagicMock()
    mock_core_profiles.kinetic = mock.MagicMock()
    for attr in ['n_e', 'n_i', 'n_impurity_total']:
      m = mock.MagicMock(spec=cell_variable.CellVariable)
      m.face_value.return_value = np.ones(n_rho + 1) * 1e19
      m.right_face_value = m.face_value.return_value[-1:]
      setattr(mock_core_profiles.kinetic, attr, m)
    mock_psi = mock.MagicMock(spec=cell_variable.CellVariable)
    mock_psi.face_value.return_value = np.linspace(0.0, 1.0, n_rho + 1)
    mock_core_profiles.poloidal_flux.psi = mock_psi
    _set_psi_norm_face(mock_core_profiles)
    mock_core_profiles.ions.Z_i_face = np.ones(n_rho + 1)
    mock_core_profiles.ions.A_i = np.array(2.0)
    mock_core_profiles.ions.A_impurity_face = np.ones(n_rho + 1) * 20.0
    mock_core_profiles.poloidal_flux.I_p_profile_face = np.ones(n_rho + 1) * 1e6

    mock_core_sources = mock.MagicMock(spec=core_sources_lib.CoreSources)
    mock_core_sources.total_sources.return_value = np.ones(n_rho) * 1e6

    core_lcfs_ratio = 0.02
    impurity_params = mock.MagicMock(spec=electron_density_ratios.RuntimeParams)
    impurity_params.n_e_ratios = {'Ne': np.array(core_lcfs_ratio)}
    impurity_params.n_e_ratios_face = {
        'Ne': np.ones(n_rho + 1) * core_lcfs_ratio
    }

    previous_pressure = 2.5

    edge_config = extended_lengyel_config.ExtendedLengyelConfig.from_dict({
        'model_name': 'extended_lengyel',
        'computation_mode': extended_lengyel_enums.ComputationMode.FORWARD,
        'impurity_sot': impurity_sot,
        'use_enrichment_model': use_enrichment_model,
        'enrichment_factor': {'Ne': 2.0},
        'fixed_impurity_concentrations': {'Ne': 0.05},
        'seed_impurity_weights': {},
        'connection_length_target': 10.0,
        'connection_length_divertor': 2.0,
        'toroidal_flux_expansion': 1.0,
        'angle_of_incidence_target': 1.0,
        'ratio_bpol_omp_to_bpol_avg': 1.0,
        'diverted': True,
    })
    runtime_params = mock.MagicMock(spec=runtime_params_lib.RuntimeParams)
    runtime_params.edge = edge_config.build_runtime_params(t=0.0)
    mock_pc = mock.MagicMock(spec=plasma_composition_lib.RuntimeParams)
    mock_pc.impurity = impurity_params
    runtime_params.plasma_composition = mock_pc

    model = extended_lengyel_model.ExtendedLengyelModel()
    init_state = model.initial_state(runtime_params.edge)
    if provide_previous_outputs:
      edge_state = dataclasses.replace(
          init_state,
          pressure_neutral_divertor=jnp.asarray(
              previous_pressure, dtype=jax_utils.get_dtype()
          ),
      )
    else:
      edge_state = init_state
    model(
        edge_runtime_params=runtime_params.edge,
        runtime_params=runtime_params,
        geo=geo,
        core_profiles=mock_core_profiles,
        core_sources=mock_core_sources,
        edge_state=edge_state,
    )

    _, kwargs = mock_run_standalone.call_args
    if (
        impurity_sot == extended_lengyel_enums.FixedImpuritySourceOfTruth.CORE
        and use_enrichment_model
        and provide_previous_outputs
    ):
      expected_enrichment = (
          extended_lengyel_formulas.calc_enrichment_kallenbach(
              previous_pressure,
              'Ne',
              runtime_params.edge.enrichment_model_multiplier,
          )
      )
      expected_concentration = core_lcfs_ratio * expected_enrichment
      self.assertIsNone(runtime_params.edge.enrichment_factor)
    elif (
        impurity_sot == extended_lengyel_enums.FixedImpuritySourceOfTruth.CORE
        and use_enrichment_model
    ):
      expected_enrichment = (
          extended_lengyel_formulas.calc_enrichment_kallenbach(
              1.0, 'Ne', runtime_params.edge.enrichment_model_multiplier
          )
      )
      expected_concentration = core_lcfs_ratio * expected_enrichment
      self.assertIsNone(runtime_params.edge.enrichment_factor)
    elif impurity_sot == extended_lengyel_enums.FixedImpuritySourceOfTruth.CORE:
      assert runtime_params.edge.enrichment_factor is not None
      expected_concentration = (
          core_lcfs_ratio * runtime_params.edge.enrichment_factor['Ne']
      )
    else:
      expected_concentration = (
          runtime_params.edge.fixed_impurity_concentrations['Ne']
      )

    np.testing.assert_allclose(
        kwargs['fixed_impurity_concentrations']['Ne'],
        expected_concentration,
        rtol=1e-5,
    )

  @mock.patch.object(
      extended_lengyel_standalone, 'run_extended_lengyel_standalone'
  )
  def test_transition_from_limited_to_diverted_evaluates_kallenbach(
      self, mock_run_standalone
  ):
    """Transitioning from limited to diverted evaluates Kallenbach immediately."""
    mock_run_standalone.return_value = self._make_dummy_outputs()
    n_rho = 10
    geo = (
        chease.CheaseConfig(geometry_file='iterhybrid.mat2cols', n_rho=n_rho)
        .build_runtime_params(0.0)
        .geometry
    )

    mock_core_profiles = mock.MagicMock(spec=core_profiles_lib.CoreProfiles)
    mock_core_profiles.poloidal_flux = mock.MagicMock()
    mock_core_profiles.ions = mock.MagicMock()
    mock_core_profiles.kinetic = mock.MagicMock()
    for attr in ['n_e', 'n_i', 'n_impurity_total']:
      m = mock.MagicMock(spec=cell_variable.CellVariable)
      m.face_value.return_value = np.ones(n_rho + 1) * 1e19
      m.right_face_value = m.face_value.return_value[-1:]
      setattr(mock_core_profiles.kinetic, attr, m)
    mock_psi = mock.MagicMock(spec=cell_variable.CellVariable)
    mock_psi.face_value.return_value = np.linspace(0.0, 1.0, n_rho + 1)
    mock_core_profiles.poloidal_flux.psi = mock_psi
    _set_psi_norm_face(mock_core_profiles)
    mock_core_profiles.ions.Z_i_face = np.ones(n_rho + 1)
    mock_core_profiles.ions.A_i = np.array(2.0)
    mock_core_profiles.ions.A_impurity_face = np.ones(n_rho + 1) * 20.0
    mock_core_profiles.poloidal_flux.I_p_profile_face = np.ones(n_rho + 1) * 1e6

    mock_core_sources = mock.MagicMock(spec=core_sources_lib.CoreSources)
    mock_core_sources.total_sources.return_value = np.ones(n_rho) * 1e6

    core_lcfs_ratio = 0.02
    impurity_params = mock.MagicMock(spec=electron_density_ratios.RuntimeParams)
    impurity_params.n_e_ratios = {'Ne': np.array(core_lcfs_ratio)}
    impurity_params.n_e_ratios_face = {
        'Ne': np.ones(n_rho + 1) * core_lcfs_ratio
    }

    edge_config = extended_lengyel_config.ExtendedLengyelConfig.from_dict({
        'model_name': 'extended_lengyel',
        'computation_mode': extended_lengyel_enums.ComputationMode.FORWARD,
        'impurity_sot': extended_lengyel_enums.FixedImpuritySourceOfTruth.CORE,
        'use_enrichment_model': True,
        'diverted': True,
        'fixed_impurity_concentrations': {'Ne': 0.05},
        'seed_impurity_weights': {},
        'connection_length_target': 10.0,
        'connection_length_divertor': 2.0,
        'toroidal_flux_expansion': 1.0,
        'angle_of_incidence_target': 1.0,
        'ratio_bpol_omp_to_bpol_avg': 1.0,
    })
    runtime_params = mock.MagicMock(spec=runtime_params_lib.RuntimeParams)
    runtime_params.edge = edge_config.build_runtime_params(t=0.0)
    mock_pc = mock.MagicMock(spec=plasma_composition_lib.RuntimeParams)
    mock_pc.impurity = impurity_params
    runtime_params.plasma_composition = mock_pc

    model = extended_lengyel_model.ExtendedLengyelModel()
    edge_state = model.initial_state(runtime_params.edge)
    model(
        edge_runtime_params=runtime_params.edge,
        runtime_params=runtime_params,
        geo=geo,
        core_profiles=mock_core_profiles,
        core_sources=mock_core_sources,
        edge_state=edge_state,
    )

    _, kwargs = mock_run_standalone.call_args
    expected_enrichment = extended_lengyel_formulas.calc_enrichment_kallenbach(
        extended_lengyel_defaults.INITIAL_PRESSURE_NEUTRAL_DIVERTOR,
        'Ne',
        runtime_params.edge.enrichment_model_multiplier,
    )
    # Ensure expected enrichment from Kallenbach is strictly distinct from the
    # 1.0 limited enrichment.
    self.assertNotEqual(float(expected_enrichment), 1.0)
    np.testing.assert_allclose(
        kwargs['fixed_impurity_concentrations']['Ne'],
        core_lcfs_ratio * expected_enrichment,
        rtol=1e-5,
    )

  @parameterized.named_parameters(
      (
          'diverted',
          True,  # diverted
          3.0,  # expected broadening
      ),
      (
          'limited',
          False,  # diverted
          1.0,  # expected broadening
      ),
  )
  @mock.patch.object(
      extended_lengyel_standalone, 'run_extended_lengyel_standalone'
  )
  def test_broadening_limited_logic(
      self,
      diverted,
      expected_broadening,
      mock_run_standalone,
  ):
    """Tests correct parameter passing for limited vs diverted plasmas."""
    mock_run_standalone.return_value = self._make_dummy_outputs()
    n_rho = 10
    _CONFIG_BROADENING = 3.0

    # 1. Mock Geometry
    # We simulate a non-MEQ geometry so that 'diverted' is read from
    # the edge configuration rather than the geometry object.
    mock_geo = mock.MagicMock(spec=standard_geometry.StandardGeometry)
    mock_geo.geometry_type = geometry.GeometryType.CHEASE  # Not MEQ

    # Mock minimal attributes required for geometric resolution
    mock_geo.rho_face_norm = np.linspace(0, 1.0, (n_rho + 1))
    mock_geo.rho_norm = np.linspace(0, 1, n_rho)
    mock_geo.drho_norm = np.ones(n_rho) / n_rho
    mock_geo.connection_length_target = None
    mock_geo.connection_length_divertor = None
    mock_geo.angle_of_incidence_target = None
    mock_geo.R_target = None
    mock_geo.R_OMP = None
    mock_geo.B_pol_OMP = None
    # Ensure the geometry doesn't override the config
    mock_geo.diverted = None

    # Mock attributes required for physics calculations before the call
    mock_geo.R_major = np.array(1.65)
    mock_geo.a_minor = np.array(0.5)
    mock_geo.B_0 = np.array(2.5)
    mock_geo.elongation_face = np.array([1.6] * (n_rho + 1))
    mock_geo.delta_face = np.array([0.3] * (n_rho + 1))
    mock_geo.vpr = np.ones(n_rho)

    # 2. Mock CoreProfiles
    mock_core_profiles = mock.MagicMock(spec=core_profiles_lib.CoreProfiles)
    mock_core_profiles.poloidal_flux = mock.MagicMock()
    mock_core_profiles.ions = mock.MagicMock()
    mock_core_profiles.kinetic = mock.MagicMock()
    # Setup minimal profiles to avoid index errors
    for attr in ['n_e', 'n_i', 'n_impurity_total']:
      m = mock.MagicMock(spec=cell_variable.CellVariable)
      m.face_value.return_value = np.ones(n_rho + 1)
      m.right_face_value = m.face_value.return_value[-1:]
      setattr(mock_core_profiles.kinetic, attr, m)
    mock_psi = mock.MagicMock(spec=cell_variable.CellVariable)
    mock_psi.face_value.return_value = np.ones(n_rho + 1)
    mock_core_profiles.poloidal_flux.psi = mock_psi
    _set_psi_norm_face(mock_core_profiles)
    mock_core_profiles.ions.Z_i_face = np.ones(n_rho + 1)
    mock_core_profiles.ions.A_i = np.array(2.0)
    mock_core_profiles.ions.A_impurity_face = np.ones(n_rho + 1)
    mock_core_profiles.poloidal_flux.I_p_profile_face = np.ones(n_rho + 1)

    # 3. Mock CoreSources
    mock_core_sources = mock.MagicMock(spec=core_sources_lib.CoreSources)
    mock_core_sources.total_sources.return_value = np.zeros(n_rho)

    edge_config = extended_lengyel_config.ExtendedLengyelConfig.from_dict({
        'model_name': 'extended_lengyel',
        'computation_mode': extended_lengyel_enums.ComputationMode.FORWARD,
        'impurity_sot': extended_lengyel_enums.FixedImpuritySourceOfTruth.CORE,
        'fixed_impurity_concentrations': {'He': 0.05},
        'seed_impurity_weights': {},
        'connection_length_target': 10.0,
        'connection_length_divertor': 5.0,
        'angle_of_incidence_target': 1.0,
        'toroidal_flux_expansion': 1.0,
        'ratio_bpol_omp_to_bpol_avg': 1.0,
        'use_enrichment_model': True,
        'diverted': diverted,
        'divertor_broadening_factor': _CONFIG_BROADENING,
    })
    edge_params = edge_config.build_runtime_params(t=0.0)

    # 5. Construct RuntimeParams
    mock_runtime_params = mock.MagicMock(spec=runtime_params_lib.RuntimeParams)
    mock_runtime_params.edge = edge_params

    # Mock plasma composition for the impurity check inside the model
    impurity_params = electron_density_ratios.RuntimeParams(
        n_e_ratios={},
        n_e_ratios_face={'He': np.ones(n_rho + 1) * 0.01},
        Z_override=None,
    )
    mock_plasma_composition = mock.MagicMock(
        spec=plasma_composition_lib.RuntimeParams
    )
    mock_plasma_composition.impurity = impurity_params
    mock_runtime_params.plasma_composition = mock_plasma_composition

    # 6. Run
    model = extended_lengyel_model.ExtendedLengyelModel()
    seed_state = model.initial_state(edge_params)
    model(
        edge_params,
        mock_runtime_params,
        mock_geo,
        mock_core_profiles,
        mock_core_sources,
        edge_state=seed_state,
    )

    # 7. Assert inputs passed to the standalone runner
    _, kwargs = mock_run_standalone.call_args

    # Check divertor broadening factor logic.
    # If limited (diverted=False), this should be forced to 1.0.
    np.testing.assert_allclose(
        kwargs['divertor_broadening_factor'],
        expected_broadening,
        err_msg=(
            f'Broadening factor mismatch. diverted={diverted}, '
            f'config={_CONFIG_BROADENING}, expected={expected_broadening}'
        ),
    )


class ExtendedLengyelModelValidationTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.model = extended_lengyel_model.ExtendedLengyelModel()

    self.mock_core_profiles = mock.MagicMock(
        spec=core_profiles_lib.CoreProfiles
    )
    self.mock_core_profiles.poloidal_flux = mock.MagicMock()
    mock_psi = mock.MagicMock(spec=cell_variable.CellVariable)
    mock_psi.face_value.return_value = np.array([0.0, 0.5, 1.0])
    mock_psi.face_grad.return_value = np.array([0.0, 0.5, 1.0])
    self.mock_core_profiles.poloidal_flux.psi = mock_psi
    _set_psi_norm_face(self.mock_core_profiles)

    self.mock_runtime_params = mock.MagicMock(
        spec=runtime_params_lib.RuntimeParams
    )

  def _create_edge_params(self, **kwargs):
    # Defaults for required fields to avoid clutter in tests
    defaults = {
        'computation_mode': extended_lengyel_enums.ComputationMode.FORWARD,
        'solver_mode': extended_lengyel_enums.SolverMode.FIXED_POINT,
        'impurity_sot': extended_lengyel_enums.FixedImpuritySourceOfTruth.CORE,
        'update_T_e': True,
        'update_T_i': True,
        'update_n_e': False,
        'update_n_impurities': True,
        'fixed_point_iterations': 1,
        'fixed_point_relaxation_factor': 0.5,
        'newton_raphson_iterations': 1,
        'newton_raphson_tol': 1e-5,
        'multistart_num_guesses': 10,
        'n_e_tau': 0.0,
        'divertor_broadening_factor': 1.0,
        'ratio_bpol_omp_to_bpol_avg': 1.0,
        'sheath_heat_transmission_factor': 1.0,
        'fraction_of_P_SOL_to_divertor': 1.0,
        'SOL_conduction_fraction': 1.0,
        'ratio_of_molecular_to_ion_mass': 1.0,
        'T_wall': 1.0,
        'mach_separatrix': 1.0,
        'T_i_T_e_ratio_separatrix': 1.0,
        'n_e_n_i_ratio_separatrix': 1.0,
        'T_i_T_e_ratio_target': 1.0,
        'n_e_n_i_ratio_target': 1.0,
        'mach_target': 1.0,
        'seed_impurity_weights': {},
        'fixed_impurity_concentrations': {},
        'enrichment_factor': {},
        'T_e_target': None,
        # Geometric params default to None to test validation
        'connection_length_target': None,
        'connection_length_divertor': None,
        'toroidal_flux_expansion': None,
        'angle_of_incidence_target': None,
        'use_enrichment_model': False,
        'enrichment_model_multiplier': 1.0,
        'diverted': None,
        'initial_guess': extended_lengyel_model.InitialGuessRuntimeParams(
            alpha_t=0.0,
            kappa_e=0.0,
            T_e_separatrix=0.0,
            T_e_target=0.0,
            c_z_prefactor=0.0,
            use_previous_step_as_guess=False,
        ),
    }
    defaults.update(kwargs)
    return extended_lengyel_model.RuntimeParams(**defaults)  # pyrefly: ignore[bad-argument-type]

  def test_resolve_geo_params_precedence_geo_over_config(self):
    mock_geo = mock.MagicMock(spec=standard_geometry.StandardGeometry)
    mock_geo.connection_length_target = jnp.array(100.0)
    mock_geo.connection_length_divertor = jnp.array(10.0)
    mock_geo.angle_of_incidence_target = jnp.array(5.0)
    mock_geo.R_target = jnp.array(4.0)
    mock_geo.R_OMP = jnp.array(2.0)
    mock_geo.B_pol_OMP = jnp.array(1.0)
    mock_geo.diverted = jnp.array(True)
    mock_geo.g2_face = np.array([0.0, 0.5, 1.0])
    mock_geo.vpr_face = np.array([0.0, 0.5, 1.0])

    # Config also provides values (conflicting)
    edge_params = self._create_edge_params(
        connection_length_target=30.0,
        connection_length_divertor=20.0,
        angle_of_incidence_target=1.0,
        toroidal_flux_expansion=3.0,
    )

    resolved = extended_lengyel_model._resolve_geometric_parameters(
        mock_geo, self.mock_core_profiles, edge_params, diverted=True
    )

    # Verify values from Geometry are used
    self.assertEqual(resolved.connection_length_target, 100.0)
    self.assertEqual(resolved.connection_length_divertor, 10.0)
    self.assertEqual(resolved.angle_of_incidence_target, 5.0)
    self.assertEqual(resolved.toroidal_flux_expansion, 2.0)
    self.assertAlmostEqual(  # pyrefly: ignore[no-matching-overload]
        resolved.ratio_bpol_omp_to_bpol_avg, 2 * np.pi, places=5
    )

  def test_resolve_geo_params_fallback_to_config(self):
    """Test fallback to Config values when Geometry values are missing, with warning."""
    mock_geo = mock.MagicMock(spec=standard_geometry.StandardGeometry)
    mock_geo.connection_length_target = None
    mock_geo.connection_length_divertor = None
    mock_geo.angle_of_incidence_target = None
    mock_geo.R_target = None
    mock_geo.R_OMP = None
    mock_geo.B_pol_OMP = None
    mock_geo.diverted = None

    edge_params = self._create_edge_params(
        connection_length_target=50.0,
        connection_length_divertor=5.0,
        angle_of_incidence_target=2.0,
        toroidal_flux_expansion=1.5,
    )

    with self.assertLogs(level='WARNING') as logs:
      resolved = extended_lengyel_model._resolve_geometric_parameters(
          mock_geo, self.mock_core_profiles, edge_params, diverted=True
      )

    # Verify values from Config are used
    self.assertEqual(resolved.connection_length_target, 50.0)
    self.assertEqual(resolved.angle_of_incidence_target, 2.0)

    # Verify warnings were logged for fallbacks
    self.assertTrue(
        any('not found in Geometry' in r.message for r in logs.records)
    )

  def test_resolve_geo_params_missing_raises_error(self):
    """Test ValueError is raised when a required parameter is missing from both."""
    mock_geo = mock.MagicMock(spec=standard_geometry.StandardGeometry)
    mock_geo.connection_length_target = None
    mock_geo.connection_length_divertor = None
    mock_geo.angle_of_incidence_target = None
    mock_geo.R_target = None
    mock_geo.R_OMP = None
    mock_geo.B_pol_OMP = None
    mock_geo.diverted = None

    # Config also missing values (set to None in _create_edge_params default)
    edge_params = self._create_edge_params()

    with self.assertRaisesRegex(
        ValueError, "Parameter 'connection_length_target' must be provided"
    ):
      extended_lengyel_model._resolve_geometric_parameters(
          mock_geo, self.mock_core_profiles, edge_params, diverted=True
      )

  @parameterized.named_parameters(
      ('zero_value', 0.0),
      ('nan_value', np.nan),
  )
  def test_resolve_geo_params_fallback_on_invalid_geo(self, invalid_value):
    """Test fallback to Config when Geometry value is invalid (0 or NaN)."""
    mock_geo = mock.MagicMock(spec=standard_geometry.StandardGeometry)
    mock_geo.connection_length_target = jnp.array(invalid_value)
    mock_geo.connection_length_divertor = jnp.array(10.0)  # Valid
    # Other geo params None to trigger other paths (or minimal path)
    mock_geo.angle_of_incidence_target = jnp.array(5.0)
    mock_geo.R_target = None
    mock_geo.R_OMP = None
    mock_geo.B_pol_OMP = None
    mock_geo.diverted = jnp.array(True)

    edge_params = self._create_edge_params(
        connection_length_target=50.0,
        toroidal_flux_expansion=1.5,
    )

    resolved = extended_lengyel_model._resolve_geometric_parameters(
        mock_geo, self.mock_core_profiles, edge_params, diverted=True
    )

    # Verify fallback to config value for invalid geo param
    self.assertEqual(resolved.connection_length_target, 50.0)
    # Verify valid geo param is still used
    self.assertEqual(resolved.connection_length_divertor, 10.0)

  @parameterized.named_parameters(
      ('zero_value', 0.0),
      ('nan_value', np.nan),
  )
  def test_resolve_geo_params_raises_on_invalid_geo_no_fallback(
      self, invalid_value
  ):
    """Test Error is raised when Geometry value is invalid and no Config fallback."""
    mock_geo = mock.MagicMock(spec=standard_geometry.StandardGeometry)
    mock_geo.connection_length_target = jnp.array(invalid_value)
    # Other params to satisfy requirements or just fail on the first one
    mock_geo.connection_length_divertor = jnp.array(10.0)
    mock_geo.angle_of_incidence_target = jnp.array(5.0)
    mock_geo.R_target = None
    mock_geo.R_OMP = None
    mock_geo.B_pol_OMP = None
    mock_geo.diverted = jnp.array(True)

    edge_params = self._create_edge_params(
        # connection_length_target is None by default in _create_edge_params
        toroidal_flux_expansion=1.5,
    )

    with self.assertRaisesRegex(
        RuntimeError, "Geometry parameter 'connection_length_target' is invalid"
    ):
      extended_lengyel_model._resolve_geometric_parameters(
          mock_geo, self.mock_core_profiles, edge_params, diverted=True
      )


class ExtendedLengyelModelCouplingTest(parameterized.TestCase):

  def test_edge_model_coupling_smoke(self):
    """Smoke test to ensure edge model is called and outputs are stored."""
    torax_config = torax_pydantic_config.ToraxConfig.from_dict(
        default_configs.get_fast_sim_config_dict(geometry='chease')
    )
    torax_config.update_fields({
        'plasma_composition.impurity': {
            'impurity_mode': 'n_e_ratios',
            'species': {'Ne': 0.01},
        },
        'edge': {
            'model_name': 'extended_lengyel',
            'computation_mode': extended_lengyel_enums.ComputationMode.FORWARD,
            'fixed_impurity_concentrations': {'Ne': 5e-2},
            'enrichment_factor': {'Ne': 1.0},
            'connection_length_target': 50.0,
            'connection_length_divertor': 10.0,
            'toroidal_flux_expansion': 4.0,
            'angle_of_incidence_target': 3.0,
            'ratio_bpol_omp_to_bpol_avg': 4.0 / 3.0,
            'use_enrichment_model': False,
            'diverted': True,
        },
    })

    state_history = run_simulation.run_simulation(torax_config, max_steps=100)

    self.assertEqual(state_history.sim_error, sim_error.SimError.NO_ERROR)

    # Basic sanity checks on output values
    for edge_output in state_history._edge_outputs:
      self.assertIsNotNone(edge_output)
      self.assertIsInstance(
          edge_output,
          extended_lengyel_standalone.ExtendedLengyelOutputs,
      )
      # Basic sanity check that the target temperature did not converge
      # to near-zero values, which is a common failure mode.
      self.assertGreater(edge_output.T_e_separatrix, 1e-2)

  def test_temperature_boundary_condition_updates(self):
    """Tests that boundary conditions are correctly updated based on edge model."""
    # Run all dynamic BC-update combinations in one test method so they execute
    # on the same shard and reuse a single XLA compilation.
    cases = (
        ('updates_enabled', True, True, 2.0),
        ('updates_disabled', False, False, 2.0),
        ('only_electron_temperature', True, False, 2.0),
        ('only_ion_temperature', False, True, 2.0),
        ('non_unity_ratio', True, True, 3.0),
    )
    initial_Te_bc = 0.5
    initial_Ti_bc = 0.5

    for case_name, update_T_e, update_T_i, ion_to_electron_ratio in cases:
      with self.subTest(case_name):
        torax_config = torax_pydantic_config.ToraxConfig.from_dict(
            default_configs.get_fast_sim_config_dict(geometry='chease')
        )
        torax_config.update_fields({
            'plasma_composition.impurity': {
                'impurity_mode': 'n_e_ratios',
                'species': {'Ne': 0.01},
            },
            'profile_conditions.T_e_right_bc': initial_Te_bc,
            'profile_conditions.T_i_right_bc': initial_Ti_bc,
            'edge': {
                'model_name': 'extended_lengyel',
                'computation_mode': (
                    extended_lengyel_enums.ComputationMode.FORWARD
                ),
                'solver_mode': extended_lengyel_enums.SolverMode.FIXED_POINT,
                'fixed_impurity_concentrations': {'Ne': 5e-2},
                'enrichment_factor': {'Ne': 1.0},
                'connection_length_target': 50.0,
                'connection_length_divertor': 10.0,
                'toroidal_flux_expansion': 4.0,
                'angle_of_incidence_target': 3.0,
                'ratio_bpol_omp_to_bpol_avg': 4.0 / 3.0,
                # Test parameters
                'update_T_e': update_T_e,
                'update_T_i': update_T_i,
                'T_i_T_e_ratio_separatrix': ion_to_electron_ratio,
                'T_i_T_e_ratio_target': 1.5,
                'use_enrichment_model': False,
                'diverted': True,
            },
        })

        state_history = run_simulation.run_simulation(
            torax_config, max_steps=100
        )
        self.assertEqual(state_history.sim_error, sim_error.SimError.NO_ERROR)

        # Check the last time step
        final_state = state_history.core_profiles[-1]
        final_edge_output = state_history._edge_outputs[-1]
        assert isinstance(
            final_edge_output,
            extended_lengyel_standalone.ExtendedLengyelOutputs,
        )
        assert final_edge_output.T_e_right_bc is not None
        assert final_edge_output.T_i_right_bc is not None
        np.testing.assert_allclose(
            final_edge_output.T_i_right_bc,
            final_edge_output.T_e_right_bc * ion_to_electron_ratio,
            rtol=1e-5,
        )

        if update_T_e:
          expected_Te_bc = final_edge_output.T_e_right_bc
          np.testing.assert_allclose(  # pyrefly: ignore[no-matching-overload]
              final_state.kinetic.T_e.right_face_constraint,
              expected_Te_bc,
              rtol=1e-5,
          )
          # Sanity check that it actually changed from initial
          with self.assertRaises(AssertionError):
            np.testing.assert_allclose(  # pyrefly: ignore[no-matching-overload]
                final_state.kinetic.T_e.right_face_constraint,
                initial_Te_bc,
                rtol=1e-5,
            )
        else:
          np.testing.assert_allclose(  # pyrefly: ignore[no-matching-overload]
              final_state.kinetic.T_e.right_face_constraint,
              initial_Te_bc,
              rtol=1e-5,
          )

        if update_T_i:
          expected_Ti_bc = final_edge_output.T_i_right_bc
          np.testing.assert_allclose(  # pyrefly: ignore[no-matching-overload]
              final_state.kinetic.T_i.right_face_constraint,
              expected_Ti_bc,
              rtol=1e-5,
          )
        else:
          np.testing.assert_allclose(  # pyrefly: ignore[no-matching-overload]
              final_state.kinetic.T_i.right_face_constraint,
              initial_Ti_bc,
              rtol=1e-5,
          )

  def test_inverse_mode_updates_impurities(self):
    """Tests that INVERSE mode updates core impurity ratios with shape scaling."""
    # Initial profile has shape: 0.01 at center, 0.02 at edge.
    initial_N_ratio_axis = 0.001
    initial_N_ratio_lcfs = 0.002
    initial_He3_ratio_axis = 0.01
    initial_He3_ratio_lcfs = 0.03
    # Dictionary defining linear profile in rho_norm
    initial_N_ratio_dict = {
        0: initial_N_ratio_axis,
        1: initial_N_ratio_lcfs,
    }

    He3_ratio_dict = {
        0: initial_He3_ratio_axis,
        1: initial_He3_ratio_lcfs,
    }

    enrichment = 5.0

    torax_config = torax_pydantic_config.ToraxConfig.from_dict(
        default_configs.get_fast_sim_config_dict(geometry='chease')
    )

    # Use n_e_ratios mode for impurities
    torax_config.update_fields({
        'plasma_composition': {
            'main_ion': 'D',
            'impurity': {
                'impurity_mode': 'n_e_ratios',
                'species': {
                    'N': initial_N_ratio_dict,
                    'He3': He3_ratio_dict,
                },
            },
        },
        'sources.impurity_radiation': {
            'model_name': 'mavrin_fit',
        },
        'edge': {
            'model_name': 'extended_lengyel',
            'computation_mode': extended_lengyel_enums.ComputationMode.INVERSE,
            'solver_mode': extended_lengyel_enums.SolverMode.FIXED_POINT,
            'T_e_target': 2.5,
            'seed_impurity_weights': {'N': 1.0},
            'fixed_impurity_concentrations': {'He3': 0.06},
            'enrichment_factor': {'N': enrichment, 'He3': 1.0},
            'connection_length_target': 60.0,
            'connection_length_divertor': 15.0,
            'toroidal_flux_expansion': 4.0,
            'angle_of_incidence_target': 3.0,
            'ratio_bpol_omp_to_bpol_avg': 4.0 / 3.0,
            'use_enrichment_model': False,
            'diverted': True,
        },
    })

    state_history = run_simulation.run_simulation(torax_config, max_steps=100)
    xr_outputs = state_history.simulation_output_to_xr()

    final_edge_output = state_history._edge_outputs[-1]
    N_edge_conc = final_edge_output.seed_impurity_concentrations['N']  # pyrefly: ignore[missing-attribute]

    # Check that core impurity ratios were updated correctly. Only N is updated,
    # He3 is fixed. Impurity ratios are on the cell grid.
    n_e_final = xr_outputs.profiles.n_e.values[-1, :]
    calculated_N_ratio_final = (
        xr_outputs.profiles.n_impurity_species.sel(impurity_symbol='N').values[
            -1, :
        ]
        / n_e_final[1:-1]
    )
    calculated_He3_ratio_final = (
        xr_outputs.profiles.n_impurity_species.sel(
            impurity_symbol='He3'
        ).values[-1, :]
        / n_e_final[1:-1]
    )

    n_faces = state_history.geometries[-1].rho_face_norm.shape[0]
    N_ratio_face = np.linspace(
        initial_N_ratio_axis, initial_N_ratio_lcfs, n_faces
    )
    N_ratio_cell = 0.5 * (N_ratio_face[:-1] + N_ratio_face[1:])
    He3_ratio_face = np.linspace(
        initial_He3_ratio_axis, initial_He3_ratio_lcfs, n_faces
    )
    He3_ratio_cell = 0.5 * (He3_ratio_face[:-1] + He3_ratio_face[1:])

    # On cell grid, scaled from shape in runtime_params
    expected_N_ratio_final = (
        N_edge_conc / enrichment * N_ratio_cell / initial_N_ratio_lcfs
    )
    # Not expected to change
    expected_He3_ratio_final = He3_ratio_cell

    np.testing.assert_allclose(
        calculated_N_ratio_final, expected_N_ratio_final, rtol=1e-4
    )
    np.testing.assert_allclose(
        calculated_He3_ratio_final, expected_He3_ratio_final, rtol=1e-4
    )


class ExtendedLengyelEnrichmentFactorTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self._CONFIG_ENRICHMENT = 2.0
    self._N_E_VALUE = 3e18
    self._EDGE_NE_VALUE = 1.5e17

    self.torax_config = torax_pydantic_config.ToraxConfig.from_dict(
        default_configs.get_fast_sim_config_dict(geometry='chease')
    )
    self.torax_config.update_fields({
        'plasma_composition.impurity': {
            'impurity_mode': 'n_e_ratios',
            'species': {'Ne': 0.01},
        },
        'profile_conditions.n_e_right_bc': self._N_E_VALUE,
        'profile_conditions.n_e': self._N_E_VALUE,
        'profile_conditions.n_e_bar_is_f_GW': False,
        'profile_conditions.n_e_right_bc_is_f_GW': False,
        'profile_conditions.normalize_n_e': False,
        'numerics.evolve_density': False,
        'edge': {
            'model_name': 'extended_lengyel',
            'impurity_sot': (
                extended_lengyel_enums.FixedImpuritySourceOfTruth.EDGE
            ),
            'computation_mode': extended_lengyel_enums.ComputationMode.FORWARD,
            'solver_mode': extended_lengyel_enums.SolverMode.FIXED_POINT,
            'fixed_impurity_concentrations': {
                'Ne': self._EDGE_NE_VALUE / self._N_E_VALUE
            },
            'enrichment_factor': {'Ne': self._CONFIG_ENRICHMENT},
            'connection_length_target': 50.0,
            'connection_length_divertor': 10.0,
            'toroidal_flux_expansion': 4.0,
            'angle_of_incidence_target': 3.0,
            'ratio_bpol_omp_to_bpol_avg': 4.0 / 3.0,
            'diverted': True,
            # 'use_enrichment_model' and 'diverted' are overridden in tests.
        },
    })

  def test_use_model_diverted_and_limited(self):
    """Enrichment from Kallenbach model for diverted and limited geometry."""
    # Run diverted and limited in one test method so both dynamic `diverted`
    # values execute on the same shard and reuse one XLA compilation.
    with self.subTest('diverted'):
      self.torax_config.update_fields({
          'edge.use_enrichment_model': True,
          'edge.diverted': True,
      })
      outputs = run_simulation.run_simulation(
          self.torax_config, max_steps=100
      ).simulation_output_to_xr()
      calculated_enrichment = outputs.edge.calculated_enrichment.values[0]
      core_impurity_value = outputs.profiles.n_impurity_total.values[:, -1]

      for i in range(len(calculated_enrichment)):
        if i == 0:
          continue  # Skip the first time step due to initialization effects.
        # Should be Kallenbach. We don't know exact value but it is > 1.0.
        self.assertGreater(calculated_enrichment[i], 1.0)
        # And not the config value as this output is physics-derived.
        self.assertNotAlmostEqual(
            calculated_enrichment[i], self._CONFIG_ENRICHMENT
        )
        np.testing.assert_allclose(
            core_impurity_value[i],
            self._EDGE_NE_VALUE / calculated_enrichment[i],
            rtol=1e-5,
        )

    with self.subTest('limited'):
      self.torax_config.update_fields({
          'edge.use_enrichment_model': True,
          'edge.diverted': False,
      })
      outputs = run_simulation.run_simulation(
          self.torax_config, max_steps=100
      ).simulation_output_to_xr()
      calculated_enrichment = outputs.edge.calculated_enrichment.values[0]
      edge_impurity_bc = outputs.edge.impurity_right_bc.sel(
          impurity='Ne'
      ).values
      core_impurity_value = outputs.profiles.n_impurity_total.values[:, -1]
      for i in range(len(calculated_enrichment)):
        if i == 0:
          continue
        # Physics model sets 1.0 for limited
        self.assertEqual(calculated_enrichment[i], 1.0)
        np.testing.assert_allclose(
            edge_impurity_bc[i],
            self._EDGE_NE_VALUE / self._N_E_VALUE,
            rtol=1e-4,
        )
        # Core impurity boundary condition is retained when diverted=False
        np.testing.assert_allclose(
            core_impurity_value[i],
            0.01 * self._N_E_VALUE,
            rtol=1e-3,
        )

  def test_no_model_diverted_and_limited(self):
    """Enrichment from config for diverted and limited geometry."""
    # Run diverted and limited in one test method so both dynamic `diverted`
    # values execute on the same shard and reuse one XLA compilation.
    with self.subTest('diverted'):
      self.torax_config.update_fields({
          'edge.use_enrichment_model': False,
          'edge.diverted': True,
      })
      outputs = run_simulation.run_simulation(
          self.torax_config, max_steps=100
      ).simulation_output_to_xr()
      core_impurity_value = outputs.profiles.n_impurity_total.values[:, -1]
      for i in range(len(core_impurity_value)):
        if i == 0:
          continue
        # Takes enrichment factor from config.
        np.testing.assert_allclose(
            core_impurity_value[i],
            self._EDGE_NE_VALUE / self._CONFIG_ENRICHMENT,
            rtol=1e-5,
        )

    with self.subTest('limited'):
      self.torax_config.update_fields({
          'edge.use_enrichment_model': False,
          'edge.diverted': False,
      })
      outputs = run_simulation.run_simulation(
          self.torax_config, max_steps=100
      ).simulation_output_to_xr()
      edge_impurity_bc = outputs.edge.impurity_right_bc.sel(
          impurity='Ne'
      ).values
      core_impurity_value = outputs.profiles.n_impurity_total.values[:, -1]
      for i in range(len(core_impurity_value)):
        if i == 0:
          continue
        np.testing.assert_allclose(
            edge_impurity_bc[i],
            (self._EDGE_NE_VALUE / self._N_E_VALUE) / self._CONFIG_ENRICHMENT,
            rtol=1e-4,
        )
        # Core impurity boundary condition is retained when diverted=False
        np.testing.assert_allclose(
            core_impurity_value[i],
            0.01 * self._N_E_VALUE,
            rtol=1e-3,
        )

  def _make_mock_core_profiles_and_sources(self, n_rho: int):
    mock_core_profiles = mock.MagicMock(spec=core_profiles_lib.CoreProfiles)
    mock_core_profiles.poloidal_flux = mock.MagicMock()
    mock_core_profiles.ions = mock.MagicMock()
    mock_core_profiles.kinetic = mock.MagicMock()
    for attr in ['n_e', 'n_i', 'n_impurity_total']:
      m = mock.MagicMock(spec=cell_variable.CellVariable)
      m.face_value.return_value = np.ones(n_rho + 1) * 1e19
      m.right_face_value = m.face_value.return_value[-1:]
      setattr(mock_core_profiles.kinetic, attr, m)
    mock_psi = mock.MagicMock(spec=cell_variable.CellVariable)
    mock_psi.face_value.return_value = np.ones(n_rho + 1) * 1e19
    mock_core_profiles.poloidal_flux.psi = mock_psi
    _set_psi_norm_face(mock_core_profiles)
    mock_core_profiles.ions.Z_i_face = np.ones(n_rho + 1)
    mock_core_profiles.ions.A_i = np.array(2.0)
    mock_core_profiles.ions.A_impurity_face = np.ones(n_rho + 1) * 20.0
    mock_core_profiles.poloidal_flux.I_p_profile_face = np.ones(n_rho + 1) * 1e6

    mock_core_sources = mock.MagicMock(spec=core_sources_lib.CoreSources)
    mock_core_sources.total_sources.return_value = np.ones(n_rho) * 1e6
    return mock_core_profiles, mock_core_sources

  @parameterized.named_parameters(
      ('edge_sot_with_model', 'edge', True),
      ('edge_sot_without_model', 'edge', False),
      ('core_sot_with_model', 'core', True),
      ('core_sot_without_model', 'core', False),
  )
  def test_impurity_right_bc_forward_mode(
      self, impurity_sot, use_enrichment_model
  ):
    """Verifies impurity_right_bc on outputs in forward mode for EDGE vs CORE SoT."""
    self.torax_config.update_fields({
        'edge.impurity_sot': impurity_sot,
        'edge.use_enrichment_model': use_enrichment_model,
        'edge.computation_mode': extended_lengyel_enums.ComputationMode.FORWARD,
    })

    geo = self.torax_config.geometry.build_runtime_params(t=0.0).geometry
    mock_core_profiles, mock_core_sources = (
        self._make_mock_core_profiles_and_sources(geo.rho_norm.shape[0])
    )
    runtime_params = build_runtime_params.RuntimeParamsProvider.from_config(
        self.torax_config
    )(t=0.0)

    assert self.torax_config.edge is not None
    assert runtime_params.edge is not None
    edge_model = self.torax_config.edge.build_edge_model()
    seed_edge_state = edge_model.initial_state(runtime_params.edge)
    edge_outputs, _ = edge_model(
        runtime_params.edge,
        runtime_params,
        geo,
        mock_core_profiles,
        mock_core_sources,
        edge_state=seed_edge_state,
    )
    assert isinstance(
        edge_outputs, extended_lengyel_standalone.ExtendedLengyelOutputs
    )
    if impurity_sot == 'edge':
      self.assertIn('Ne', edge_outputs.impurity_right_bc)
      expected_enrichment = (
          edge_outputs.calculated_enrichment['Ne']
          if use_enrichment_model
          else self._CONFIG_ENRICHMENT
      )
      np.testing.assert_allclose(
          edge_outputs.impurity_right_bc['Ne'],
          (self._EDGE_NE_VALUE / self._N_E_VALUE) / expected_enrichment,
          rtol=1e-5,
      )
    else:
      self.assertNotIn('Ne', edge_outputs.impurity_right_bc)

  @parameterized.named_parameters(
      ('edge_sot_with_model', 'edge', True),
      ('edge_sot_without_model', 'edge', False),
      ('core_sot_with_model', 'core', True),
      ('core_sot_without_model', 'core', False),
  )
  def test_impurity_right_bc_inverse_mode(
      self, impurity_sot, use_enrichment_model
  ):
    """Verifies impurity_right_bc on outputs in inverse mode for seeded and fixed impurities."""
    self.torax_config.update_fields({
        'edge.impurity_sot': impurity_sot,
        'edge.use_enrichment_model': use_enrichment_model,
        'edge.computation_mode': extended_lengyel_enums.ComputationMode.INVERSE,
        'plasma_composition.impurity': {
            'impurity_mode': 'n_e_ratios',
            'species': {'Ne': 0.01, 'N': 0.01},
        },
        'edge.seed_impurity_weights': {'N': 1.0},
        'edge.T_e_target': 5.0,
        'edge.enrichment_factor': {'Ne': self._CONFIG_ENRICHMENT, 'N': 1.0},
    })

    geo = self.torax_config.geometry.build_runtime_params(t=0.0).geometry
    mock_core_profiles, mock_core_sources = (
        self._make_mock_core_profiles_and_sources(geo.rho_norm.shape[0])
    )
    runtime_params = build_runtime_params.RuntimeParamsProvider.from_config(
        self.torax_config
    )(t=0.0)

    assert self.torax_config.edge is not None
    assert runtime_params.edge is not None
    edge_model = self.torax_config.edge.build_edge_model()
    seed_edge_state = edge_model.initial_state(runtime_params.edge)
    edge_outputs, _ = edge_model(
        runtime_params.edge,
        runtime_params,
        geo,
        mock_core_profiles,
        mock_core_sources,
        edge_state=seed_edge_state,
    )
    assert isinstance(
        edge_outputs, extended_lengyel_standalone.ExtendedLengyelOutputs
    )

    # Seeded impurity 'N' is always updated from the edge in inverse mode.
    self.assertIn('N', edge_outputs.impurity_right_bc)
    expected_N_enrichment = (
        edge_outputs.calculated_enrichment['N'] if use_enrichment_model else 1.0
    )
    np.testing.assert_allclose(
        edge_outputs.impurity_right_bc['N'],
        (edge_outputs.c_z_prefactor * 1.0) / expected_N_enrichment,
        rtol=1e-5,
    )

    # Fixed impurity 'Ne' is updated only when EDGE is the source of truth.
    if impurity_sot == 'edge':
      self.assertIn('Ne', edge_outputs.impurity_right_bc)
      expected_Ne_enrichment = (
          edge_outputs.calculated_enrichment['Ne']
          if use_enrichment_model
          else self._CONFIG_ENRICHMENT
      )
      np.testing.assert_allclose(
          edge_outputs.impurity_right_bc['Ne'],
          (self._EDGE_NE_VALUE / self._N_E_VALUE) / expected_Ne_enrichment,
          rtol=1e-5,
      )
    else:
      self.assertNotIn('Ne', edge_outputs.impurity_right_bc)


class ExtendedLengyelModelStateThreadingTest(parameterized.TestCase):

  def _build_test_inputs(
      self,
      use_previous_step_as_guess: bool = True,
  ):
    n_rho = 10
    mock_geo = mock.MagicMock(spec=standard_geometry.StandardGeometry)
    mock_geo.geometry_type = geometry.GeometryType.MEQ
    mock_geo.R_major = np.array(1.65)
    mock_geo.a_minor = np.array(0.5)
    mock_geo.B_0 = np.array(2.5)
    mock_geo.elongation_face = np.array([1.6] * (n_rho + 1))
    mock_geo.delta_face = np.array([0.3] * (n_rho + 1))
    mock_geo.rho_face_norm = np.linspace(0, 1.0, (n_rho + 1))
    mock_geo.rho_norm = np.linspace(
        1.0 / (2 * n_rho), 1.0 - 1.0 / (2 * n_rho), n_rho
    )
    mock_geo.rho = mock_geo.rho_norm * mock_geo.a_minor
    mock_geo.drho_norm = np.ones(n_rho) / n_rho
    mock_geo.vpr = np.linspace(0, 100, n_rho)
    mock_geo.connection_length_target = None
    mock_geo.connection_length_divertor = None
    mock_geo.angle_of_incidence_target = None
    mock_geo.R_target = None
    mock_geo.R_OMP = None
    mock_geo.B_pol_OMP = None
    mock_geo.diverted = np.bool_(True)

    mock_core_profiles = mock.MagicMock(spec=core_profiles_lib.CoreProfiles)
    mock_core_profiles.poloidal_flux = mock.MagicMock()
    mock_core_profiles.ions = mock.MagicMock()
    mock_core_profiles.kinetic = mock.MagicMock()
    mock_core_profiles.poloidal_flux.I_p_profile_face = np.linspace(
        0.0, 1.0e6, (n_rho + 1)
    )
    mock_core_profiles.ions.A_i = np.array(2.0)
    mock_core_profiles.ions.A_impurity_face = np.array([10.0] * (n_rho + 1))
    mock_core_profiles.ions.Z_i_face = np.array([1.0] * (n_rho + 1))

    mock_psi = mock.MagicMock(spec=cell_variable.CellVariable)
    mock_psi.face_value.return_value = np.linspace(0, 1.0, (n_rho + 1))
    mock_core_profiles.poloidal_flux.psi = mock_psi
    _set_psi_norm_face(mock_core_profiles)

    mock_n_e = mock.MagicMock(spec=cell_variable.CellVariable)
    mock_n_e.face_value.return_value = np.array([3.3e19] * (n_rho + 1))
    mock_n_e.right_face_value = mock_n_e.face_value.return_value[-1:]
    mock_core_profiles.kinetic.n_e = mock_n_e

    mock_n_i = mock.MagicMock(spec=cell_variable.CellVariable)
    mock_n_i.face_value.return_value = np.array([3.3e19] * (n_rho + 1))
    mock_n_i.right_face_value = mock_n_i.face_value.return_value[-1:]
    mock_core_profiles.kinetic.n_i = mock_n_i

    mock_n_impurity = mock.MagicMock(spec=cell_variable.CellVariable)
    mock_n_impurity.face_value.return_value = np.zeros((n_rho + 1))
    mock_n_impurity.right_face_value = mock_n_impurity.face_value.return_value[
        -1:
    ]
    mock_core_profiles.kinetic.n_impurity_total = mock_n_impurity

    target_P_SOL = 5.5e6
    profile = formulas.gaussian_profile(
        mock_geo, center=0.5, width=0.2, total=target_P_SOL
    )
    ion_heat = profile * 0.3
    el_heat = profile * 0.7

    mock_core_sources = core_sources_lib.CoreSources(
        bootstrap_current=bootstrap_current_base.BootstrapCurrent.zeros(
            mock_geo
        ),
        qei=core_sources_lib.QeiInfo.zeros(mock_geo),
        sources={
            'generic_heat': core_sources_lib.SourceOutput(
                power_density_e=el_heat,
                power_density_i=ion_heat,
            ),
        },
    )

    edge_config = extended_lengyel_config.ExtendedLengyelConfig.from_dict({
        'model_name': 'extended_lengyel',
        'computation_mode': extended_lengyel_enums.ComputationMode.INVERSE,
        'solver_mode': extended_lengyel_enums.SolverMode.FIXED_POINT,
        'impurity_sot': extended_lengyel_enums.FixedImpuritySourceOfTruth.CORE,
        'T_e_target': 2.34,
        'connection_length_target': 20.0,
        'connection_length_divertor': 5.0,
        'angle_of_incidence_target': 3.0,
        'ratio_bpol_omp_to_bpol_avg': 4.0 / 3.0,
        'toroidal_flux_expansion': 1.0,
        'seed_impurity_weights': {'N': 1.0, 'Ar': 0.05},
        'fixed_impurity_concentrations': {'He': 0.01},
        'enrichment_factor': {'N': 1.0, 'Ar': 1.0, 'He': 1.0},
        'use_enrichment_model': False,
        'initial_guess': {
            'use_previous_step_as_guess': use_previous_step_as_guess,
        },
    })
    edge_params = edge_config.build_runtime_params(t=0.0)

    mock_runtime_params = mock.MagicMock(spec=runtime_params_lib.RuntimeParams)
    mock_runtime_params.edge = edge_params
    impurity_params = electron_density_ratios.RuntimeParams(
        n_e_ratios={},
        n_e_ratios_face={'He': np.ones(n_rho + 1) * 0.01},
        Z_override=None,
    )
    mock_plasma_composition = mock.MagicMock(
        spec=plasma_composition_lib.RuntimeParams
    )
    mock_plasma_composition.impurity = impurity_params
    mock_runtime_params.plasma_composition = mock_plasma_composition

    model = edge_config.build_edge_model()
    return (
        model,
        edge_params,
        mock_runtime_params,
        mock_geo,
        mock_core_profiles,
        mock_core_sources,
    )

  def test_initial_state_enrichment_and_guess_leaves(self):
    edge_config = extended_lengyel_config.ExtendedLengyelConfig.from_dict({
        'model_name': 'extended_lengyel',
        'impurity_sot': extended_lengyel_enums.FixedImpuritySourceOfTruth.CORE,
        'use_enrichment_model': True,
        'initial_guess': {
            'use_previous_step_as_guess': True,
        },
    })
    edge_params = edge_config.build_runtime_params(t=0.0)
    model = edge_config.build_edge_model()
    init_state = model.initial_state(edge_params)
    self.assertIsNotNone(init_state.pressure_neutral_divertor)
    self.assertIsNotNone(init_state.warm_start_guess)
    self.assertIsNotNone(init_state.has_viable_warm_start)
    self.assertFalse(bool(init_state.has_viable_warm_start))

    leaves, _ = jax.tree_util.tree_flatten(init_state)
    for leaf in leaves:
      if hasattr(leaf, 'dtype'):
        self.assertFalse(getattr(leaf, 'weak_type', False))

  def test_multi_step_inverse_state_threading(self):
    (
        model,
        edge_params,
        runtime_params,
        geo,
        core_profiles,
        core_sources,
    ) = self._build_test_inputs()
    init_state = model.initial_state(edge_params)
    out0, state0 = model(
        edge_params,
        runtime_params,
        geo,
        core_profiles,
        core_sources,
        edge_state=init_state,
    )
    self.assertTrue(bool(state0.has_viable_warm_start))
    self.assertIsInstance(
        state0.warm_start_guess, divertor_sol_1d.InverseInitialGuess
    )
    np.testing.assert_allclose(
        state0.warm_start_guess.T_e_separatrix,
        out0.T_e_separatrix * 1e3,
        rtol=1e-5,
    )

    out1, state1 = model(
        edge_params,
        runtime_params,
        geo,
        core_profiles,
        core_sources,
        edge_state=state0,
    )
    self.assertTrue(bool(state1.has_viable_warm_start))
    np.testing.assert_allclose(
        out0.T_e_separatrix, out1.T_e_separatrix, rtol=1e-3
    )

  def test_forward_warm_start_threading_and_fallback(self):
    _, edge_params, _, _, _, _ = self._build_test_inputs()
    edge_params_fwd = dataclasses.replace(
        edge_params,
        computation_mode=extended_lengyel_enums.ComputationMode.FORWARD,
    )

    forward_guess = divertor_sol_1d.ForwardInitialGuess(
        alpha_t=jnp.asarray(0.42, dtype=jax_utils.get_dtype()),
        kappa_e=jnp.asarray(2500.0, dtype=jax_utils.get_dtype()),
        T_e_separatrix=jnp.asarray(100.0, dtype=jax_utils.get_dtype()),
        T_e_target=jnp.asarray(3.5, dtype=jax_utils.get_dtype()),
    )
    viable_state = extended_lengyel_model.ExtendedLengyelEdgeState(
        pressure_neutral_divertor=jnp.asarray(2.0, dtype=jax_utils.get_dtype()),
        warm_start_guess=forward_guess,
        has_viable_warm_start=jnp.asarray(True, dtype=jnp.bool_),
    )
    resolved_viable = extended_lengyel_model._get_initial_guess(
        edge_params_fwd, viable_state
    )
    self.assertIsInstance(resolved_viable, divertor_sol_1d.ForwardInitialGuess)
    np.testing.assert_allclose(resolved_viable.alpha_t, 0.42)

    non_viable_state = extended_lengyel_model.ExtendedLengyelEdgeState(
        pressure_neutral_divertor=jnp.asarray(2.0, dtype=jax_utils.get_dtype()),
        warm_start_guess=divertor_sol_1d.InverseInitialGuess(
            alpha_t=jnp.asarray(0.99, dtype=jax_utils.get_dtype()),
            kappa_e=jnp.asarray(9999.0, dtype=jax_utils.get_dtype()),
            T_e_separatrix=jnp.asarray(500.0, dtype=jax_utils.get_dtype()),
            c_z_prefactor=jnp.asarray(0.99, dtype=jax_utils.get_dtype()),
        ),
        has_viable_warm_start=jnp.asarray(False, dtype=jnp.bool_),
    )
    resolved_fallback = extended_lengyel_model._get_initial_guess(
        edge_params, non_viable_state
    )
    self.assertIsInstance(
        resolved_fallback, divertor_sol_1d.InverseInitialGuess
    )
    np.testing.assert_allclose(
        resolved_fallback.alpha_t,
        edge_params.initial_guess.alpha_t,
    )

  def test_initial_state_from_datatree_forward_roundtrip(self):
    model, edge_params, _, geo, _, _ = self._build_test_inputs(
        use_previous_step_as_guess=True
    )
    edge_params = dataclasses.replace(
        edge_params,
        computation_mode=extended_lengyel_enums.ComputationMode.FORWARD,
        use_enrichment_model=True,
    )
    guess = divertor_sol_1d.ForwardInitialGuess(
        alpha_t=jnp.asarray([1.1, 1.25], dtype=jax_utils.get_dtype()),
        kappa_e=jnp.asarray([2100.0, 2250.0], dtype=jax_utils.get_dtype()),
        T_e_separatrix=jnp.asarray([110.0, 115.0], dtype=jax_utils.get_dtype()),
        T_e_target=jnp.asarray([12.0, 14.0], dtype=jax_utils.get_dtype()),
    )
    edge_state = extended_lengyel_model.ExtendedLengyelEdgeState(
        pressure_neutral_divertor=jnp.asarray(
            [2.5, 3.2], dtype=jax_utils.get_dtype()
        ),
        warm_start_guess=guess,
        has_viable_warm_start=jnp.asarray([True, True], dtype=jnp.bool_),
    )
    times = np.array([0.0, 1.0])
    context = output_grid_context.OutputGridContext(
        times=times,
        rho_face_norm=geo.rho_face_norm,
        rho_cell_norm=geo.rho_norm,
        rho_cell_plus_boundaries_norm=geo.rho_norm,
    )
    tree = edge_state.to_xr_datatree(context)
    self.assertIsNotNone(tree)

    filepath = os.path.join(self.create_tempdir().full_path, 'edge_state.nc')
    tree.to_netcdf(filepath)
    loaded_tree = output.load_state_file(filepath)

    slice_tree = loaded_tree.sel(time=1.0, method='nearest')
    restored = model.initial_state_from_datatree(slice_tree, edge_params)

    self.assertIsNotNone(restored.pressure_neutral_divertor)
    np.testing.assert_allclose(restored.pressure_neutral_divertor, 3.2)
    assert isinstance(restored.pressure_neutral_divertor, jax.Array)
    self.assertEqual(
        restored.pressure_neutral_divertor.dtype, jax_utils.get_dtype()
    )
    self.assertFalse(restored.pressure_neutral_divertor.aval.weak_type)

    self.assertIsInstance(
        restored.warm_start_guess, divertor_sol_1d.ForwardInitialGuess
    )
    assert isinstance(
        restored.warm_start_guess, divertor_sol_1d.ForwardInitialGuess
    )
    np.testing.assert_allclose(restored.warm_start_guess.alpha_t, 1.25)
    np.testing.assert_allclose(restored.warm_start_guess.kappa_e, 2250.0)
    np.testing.assert_allclose(restored.warm_start_guess.T_e_separatrix, 115.0)
    np.testing.assert_allclose(restored.warm_start_guess.T_e_target, 14.0)
    assert isinstance(restored.warm_start_guess.alpha_t, jax.Array)
    self.assertEqual(
        restored.warm_start_guess.alpha_t.dtype, jax_utils.get_dtype()
    )
    self.assertFalse(restored.warm_start_guess.alpha_t.aval.weak_type)

    self.assertIsNotNone(restored.has_viable_warm_start)
    self.assertTrue(bool(restored.has_viable_warm_start))
    assert isinstance(restored.has_viable_warm_start, jax.Array)
    self.assertEqual(restored.has_viable_warm_start.dtype, jnp.bool_)
    self.assertFalse(restored.has_viable_warm_start.aval.weak_type)

  def test_initial_state_from_datatree_inverse_roundtrip(self):
    model, edge_params, _, geo, _, _ = self._build_test_inputs(
        use_previous_step_as_guess=True
    )
    edge_params = dataclasses.replace(
        edge_params,
        computation_mode=extended_lengyel_enums.ComputationMode.INVERSE,
        use_enrichment_model=True,
    )
    guess = divertor_sol_1d.InverseInitialGuess(
        alpha_t=jnp.asarray([0.85, 0.95], dtype=jax_utils.get_dtype()),
        kappa_e=jnp.asarray([1950.0, 2050.0], dtype=jax_utils.get_dtype()),
        T_e_separatrix=jnp.asarray([88.0, 92.0], dtype=jax_utils.get_dtype()),
        c_z_prefactor=jnp.asarray([0.012, 0.016], dtype=jax_utils.get_dtype()),
    )
    edge_state = extended_lengyel_model.ExtendedLengyelEdgeState(
        pressure_neutral_divertor=jnp.asarray(
            [1.8, 2.2], dtype=jax_utils.get_dtype()
        ),
        warm_start_guess=guess,
        has_viable_warm_start=jnp.asarray([False, False], dtype=jnp.bool_),
    )
    times = np.array([0.0, 1.0])
    context = output_grid_context.OutputGridContext(
        times=times,
        rho_face_norm=geo.rho_face_norm,
        rho_cell_norm=geo.rho_norm,
        rho_cell_plus_boundaries_norm=geo.rho_norm,
    )
    tree = edge_state.to_xr_datatree(context)
    self.assertIsNotNone(tree)
    slice_tree = tree.sel(time=1.0)
    restored = model.initial_state_from_datatree(slice_tree, edge_params)
    self.assertIsInstance(
        restored.warm_start_guess, divertor_sol_1d.InverseInitialGuess
    )
    assert isinstance(
        restored.warm_start_guess, divertor_sol_1d.InverseInitialGuess
    )
    np.testing.assert_allclose(restored.warm_start_guess.c_z_prefactor, 0.016)
    self.assertFalse(bool(restored.has_viable_warm_start))

  def test_initial_state_from_datatree_none_raises(self):
    model, edge_params, _, _, _, _ = self._build_test_inputs(
        use_previous_step_as_guess=False
    )
    with self.assertRaises(ValueError):
      model.initial_state_from_datatree(None, edge_params)

  def test_initial_state_from_datatree_missing_vars_raises(self):
    model, edge_params, _, _, _, _ = self._build_test_inputs(
        use_previous_step_as_guess=False
    )
    empty_tree = xr.DataTree()
    with self.assertRaises(ValueError):
      model.initial_state_from_datatree(empty_tree, edge_params)

  def test_initial_state_from_datatree_mode_mismatch_raises(self):
    model, edge_params, _, geo, _, _ = self._build_test_inputs(
        use_previous_step_as_guess=False
    )
    forward_guess = divertor_sol_1d.ForwardInitialGuess(
        alpha_t=jnp.asarray([1.0], dtype=jax_utils.get_dtype()),
        kappa_e=jnp.asarray([2000.0], dtype=jax_utils.get_dtype()),
        T_e_separatrix=jnp.asarray([100.0], dtype=jax_utils.get_dtype()),
        T_e_target=jnp.asarray([10.0], dtype=jax_utils.get_dtype()),
    )
    state_fwd = extended_lengyel_model.ExtendedLengyelEdgeState(
        pressure_neutral_divertor=jnp.asarray(
            [2.5], dtype=jax_utils.get_dtype()
        ),
        warm_start_guess=forward_guess,
        has_viable_warm_start=jnp.asarray([True], dtype=jnp.bool_),
    )
    context = output_grid_context.OutputGridContext(
        times=np.array([0.0]),
        rho_face_norm=geo.rho_face_norm,
        rho_cell_norm=geo.rho_norm,
        rho_cell_plus_boundaries_norm=geo.rho_norm,
    )
    fwd_tree = state_fwd.to_xr_datatree(context)
    edge_params_inv = dataclasses.replace(
        edge_params,
        computation_mode=extended_lengyel_enums.ComputationMode.INVERSE,
    )
    with self.assertRaises(ValueError):
      model.initial_state_from_datatree(fwd_tree, edge_params_inv)

  def test_combined_edge_model_initial_state_from_datatree(self):
    model, edge_params, _, geo, _, _ = self._build_test_inputs(
        use_previous_step_as_guess=True
    )
    combined_model = edge_base.CombinedEdgeModel(sub_models={'lengyel': model})
    combined_params = edge_runtime_params_lib.CombinedRuntimeParams(
        update_T_e=True,
        update_T_i=True,
        update_n_e=True,
        update_n_impurities=True,
        sub_models={'lengyel': edge_params},
    )
    sub_state = model.initial_state(edge_params)
    combined_state = edge_state_lib.CombinedEdgeState(
        sub_models={'lengyel': sub_state}
    )
    context = output_grid_context.OutputGridContext(
        times=np.array([0.0]),
        rho_face_norm=geo.rho_face_norm,
        rho_cell_norm=geo.rho_norm,
        rho_cell_plus_boundaries_norm=geo.rho_norm,
    )
    tree = combined_state.to_xr_datatree(context)
    self.assertIsNotNone(tree)
    self.assertIn('lengyel', tree.children)

    restored = combined_model.initial_state_from_datatree(tree, combined_params)
    self.assertIn('lengyel', restored.sub_models)
    self.assertIsInstance(
        restored.sub_models['lengyel'],
        extended_lengyel_model.ExtendedLengyelEdgeState,
    )

  def test_edge_state_concat_datatrees(self):
    guess = divertor_sol_1d.ForwardInitialGuess(
        alpha_t=jnp.asarray([1.0], dtype=jax_utils.get_dtype()),
        kappa_e=jnp.asarray([2000.0], dtype=jax_utils.get_dtype()),
        T_e_separatrix=jnp.asarray([100.0], dtype=jax_utils.get_dtype()),
        T_e_target=jnp.asarray([10.0], dtype=jax_utils.get_dtype()),
    )
    edge_state = extended_lengyel_model.ExtendedLengyelEdgeState(
        pressure_neutral_divertor=jnp.asarray(
            [2.0], dtype=jax_utils.get_dtype()
        ),
        warm_start_guess=guess,
        has_viable_warm_start=jnp.asarray([True], dtype=jnp.bool_),
    )
    context = output_grid_context.OutputGridContext(
        times=np.array([0.0]),
        rho_face_norm=np.linspace(0, 1, 5),
        rho_cell_norm=np.linspace(0.1, 0.9, 4),
        rho_cell_plus_boundaries_norm=np.linspace(0, 1, 6),
    )
    tree1 = edge_state.to_xr_datatree(context)
    self.assertIsNotNone(tree1)
    concatenated = output.concat_datatrees(tree1, tree1)
    self.assertIn(
        output_keys.PRESSURE_NEUTRAL_DIVERTOR,
        concatenated.dataset.data_vars,
    )


if __name__ == '__main__':
  absltest.main()
