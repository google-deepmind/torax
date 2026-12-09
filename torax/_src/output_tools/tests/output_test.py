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

import dataclasses
import json
import os
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import chex
import jax
from jax import numpy as jnp
from jax import tree_util
import numpy as np
from torax._src import model_state as model_state_lib
from torax._src.config import build_runtime_params
from torax._src.config import config_loader
from torax._src.edge import base as edge_base
from torax._src.edge.extended_lengyel import extended_lengyel_standalone
from torax._src.fvm import cell_variable
from torax._src.geometry import geometry_state
from torax._src.neoclassical.bootstrap_current import (
    base as bootstrap_current_base,
)
from torax._src.orchestration import run_simulation
from torax._src.orchestration import sim_error as sim_error_lib
from torax._src.orchestration import sim_state
from torax._src.output_tools import impurity_radiation
from torax._src.output_tools import output
from torax._src.output_tools import output_keys
from torax._src.output_tools import post_processing
from torax._src.solver import solver_numeric_outputs
from torax._src.sources import core_sources as core_sources_lib
from torax._src.test_utils import core_profile_helpers
from torax._src.test_utils import default_sources
from torax._src.test_utils import paths
from torax._src.torax_pydantic import config
from torax._src.torax_pydantic import file_restart as file_restart_config
from torax._src.transport_model import transport_coeffs
import xarray as xr

# pylint: disable=invalid-name

SequenceKey = tree_util.SequenceKey
GetAttrKey = tree_util.GetAttrKey
DictKey = tree_util.DictKey


def _stack_pytrees(*trees):
  return jax.tree.map(lambda *xs: jnp.stack(xs), *trees)


class StateHistoryTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.torax_config = config.ToraxConfig.from_dict({
        'profile_conditions': {
            'I_p': 15e6,
            'I_p_source': 'profile_conditions',
            'psi_source': 'j',
            'T_i_right_bc': 27.7,
            'T_e_right_bc': {0.0: 42.0, 1.0: 0.0001},
            'n_e_right_bc': ({0.0: 0.1e20, 1.0: 2.0e20}, 'step'),
        },
        'numerics': {},
        'plasma_composition': {
            'impurity': {
                'impurity_mode': 'n_e_ratios',
                'species': {'Ne': 0.01},
            }
        },
        'geometry': {'model_name': 'circular', 'n_rho': 4},
        'sources': default_sources.get_default_source_config(),
        'solver': {},
        'transport': {
            'core_transport_models': {
                'prescribed': {
                    'model_name': 'prescribed',
                    'chi_i': 2.0,
                },
            },
        },
        'pedestal': {},
    })
    models = self.torax_config.build_models()
    # Make some dummy source profiles that could have come from these sources.
    self.geo = self.torax_config.geometry.build_runtime_params(t=0.0).geometry
    ones = jnp.ones_like(self.geo.rho)
    runtime_params = build_runtime_params.RuntimeParamsProvider.from_config(
        self.torax_config
    )(t=0.0)
    self.source_profiles = core_sources_lib.CoreSources(
        bootstrap_current=bootstrap_current_base.BootstrapCurrent.zeros(
            self.geo
        ),
        qei=core_sources_lib.QeiInfo.zeros(self.geo),
        sources={
            'fusion': core_sources_lib.SourceOutput(
                power_density_i=ones,
                power_density_e=ones,
            ),
            'generic_heat': core_sources_lib.SourceOutput(
                power_density_i=2 * ones,
                power_density_e=3 * ones,
            ),
            'bremsstrahlung': core_sources_lib.SourceOutput(
                power_density_e=-ones,
            ),
            'ohmic': core_sources_lib.SourceOutput(
                power_density_e=ones * 5,
            ),
            'ecrh': core_sources_lib.SourceOutput(
                power_density_e=7 * ones,
            ),
        },
    )
    source_states = models.source_models.initial_state(runtime_params)
    self.core_profiles, _, _ = core_profile_helpers.make_initial_inputs(
        self.torax_config
    )
    self.core_transport = transport_coeffs.CoreTransport(
        total=transport_coeffs.TransportCoeffs.zeros(self.geo),
        turbulent=transport_coeffs.TurbulentTransport(
            core=transport_coeffs.TransportCoeffs.zeros(self.geo),
            pedestal=transport_coeffs.TransportCoeffs.zeros(self.geo),
            core_components={
                'prescribed': transport_coeffs.TransportCoeffs.zeros(self.geo)
            },
            pedestal_components={
                'prescribed': transport_coeffs.TransportCoeffs.zeros(self.geo)
            },
        ),
        neoclassical=transport_coeffs.NeoclassicalTransport.zeros(self.geo),
    )
    self.source_models = models.source_models
    pedestal_output, pedestal_state = models.pedestal_model.initialize(
        runtime_params=runtime_params,
        geo=self.geo,
        core_profiles=self.core_profiles,
        source_profiles=self.source_profiles,
    )
    # Setup a state history object.
    t = jnp.array(0.0)
    dt = jnp.array(0.1)
    self.sim_state = sim_state.SimState(
        core_profiles=self.core_profiles,
        core_transport=self.core_transport,
        core_sources=self.source_profiles,
        t=t,
        dt=dt,
        solver_numeric_outputs=solver_numeric_outputs.SolverNumericOutputs(
            outer_solver_iterations=1,
            solver_error_state=1,
            inner_solver_iterations=1,
            sawtooth_crash=False,
        ),
        geometry=self.geo,
        edge_outputs=None,
        time_step_calculator_state=(
            models.time_step_calculator.initial_state(runtime_params)
        ),
        pedestal_output=pedestal_output,
        model_state=model_state_lib.ModelState(
            geometry=geometry_state.GeometryState.from_geometry(self.geo),
            pedestal=pedestal_state,
            transport=models.transport_model.initial_state(runtime_params),
            sources=source_states,
        ),
    )
    sim_error = sim_error_lib.SimError.NO_ERROR
    previous_post_processed_outputs = (
        post_processing.PostProcessedOutputs.zeros(self.geo)
    )
    self._output_state = post_processing.make_post_processed_outputs(
        self.sim_state, runtime_params, previous_post_processed_outputs
    )

    self.history = output.StateHistory(
        sim_error=sim_error,
        state_history=_stack_pytrees(self.sim_state),
        post_processed_outputs_history=_stack_pytrees(self._output_state),
        torax_config=self.torax_config,
    )

  def test_core_transport_is_saved(self):
    """Tests that the core transport is saved correctly."""
    output_xr = self.history.simulation_output_to_xr()
    core_transport_dataset = output_xr.children[output_keys.PROFILES].dataset
    self.assertIn(output_keys.CHI_TURB_I, core_transport_dataset.data_vars)
    # Spot check one of the expected variables.
    self.assertEqual(
        core_transport_dataset[output_keys.CHI_TURB_I].values.shape,
        (1, len(self.geo.rho_face_norm)),
    )

  def test_turbulent_transport_is_saved(self):
    """Tests that the turbulent transport per-model child node is saved under auxiliary."""
    output_xr = self.history.simulation_output_to_xr()
    self.assertIn(output_keys.AUXILIARY, output_xr.children)
    auxiliary_tree = output_xr.children[output_keys.AUXILIARY]
    self.assertIn(output_keys.TURBULENT_TRANSPORT, auxiliary_tree.children)
    turbulent_tree = auxiliary_tree.children[output_keys.TURBULENT_TRANSPORT]
    self.assertIn(output_keys.CORE, turbulent_tree.children)
    self.assertIn(output_keys.PEDESTAL, turbulent_tree.children)
    for region in (output_keys.CORE, output_keys.PEDESTAL):
      region_tree = turbulent_tree.children[region]
      self.assertIn('prescribed', region_tree.children)
      prescribed_ds = region_tree.children['prescribed'].dataset
      self.assertIn(output_keys.CHI_TURB_I, prescribed_ds.data_vars)
      self.assertIn(output_keys.CHI_TURB_E, prescribed_ds.data_vars)
      self.assertIn(output_keys.D_TURB_E, prescribed_ds.data_vars)
      self.assertIn(output_keys.V_TURB_E, prescribed_ds.data_vars)

  def test_pedestal_model_state_is_saved(self):
    output_xr = self.history.simulation_output_to_xr()
    self.assertIn(output_keys.MODEL_STATE, output_xr.children)
    model_state_tree = output_xr.children[output_keys.MODEL_STATE]
    self.assertIn(output_keys.PEDESTAL, model_state_tree.children)
    self.assertLen(self.history.model_states, 1)

  def test_geometry_is_saved(self):
    """Tests that the geometry is saved correctly."""
    # Construct a second state with a slightly different geometry.
    self.sim_state_t2 = dataclasses.replace(
        self.sim_state,
        geometry=dataclasses.replace(
            self.sim_state.geometry, R_major=self.sim_state.geometry.R_major * 2
        ),
    )
    state_history = output.StateHistory(
        sim_error=sim_error_lib.SimError.NO_ERROR,
        state_history=_stack_pytrees(self.sim_state, self.sim_state_t2),
        post_processed_outputs_history=_stack_pytrees(
            self._output_state,
            self._output_state,
        ),
        torax_config=self.torax_config,
    )
    output_xr = state_history.simulation_output_to_xr()
    saved_rmaj = output_xr.children[output_keys.SCALARS].dataset.data_vars[
        'R_major'
    ]
    np.testing.assert_allclose(
        saved_rmaj.values[0, ...], self.sim_state.geometry.R_major
    )
    np.testing.assert_allclose(
        saved_rmaj.values[1, ...], self.sim_state_t2.geometry.R_major
    )

  def test_geometry_is_saved_with_cell_and_face_vars_merged(self):
    """Tests that the geometry is saved correctly."""
    output_xr = self.history.simulation_output_to_xr()
    # Check that the face and cell var for "volume" was merged.
    self.assertIn(
        'volume', output_xr.children[output_keys.PROFILES].dataset.data_vars
    )
    self.assertNotIn(
        'volume_face',
        output_xr.children[output_keys.PROFILES].dataset.data_vars,
    )
    volume_values = (
        output_xr.children[output_keys.PROFILES]
        .dataset.data_vars['volume']
        .values
    )
    chex.assert_shape(
        volume_values,
        (1, len(self.geo.rho_norm) + 2),
    )
    np.testing.assert_array_equal(volume_values[0, 0], self.geo.volume_face[0])
    np.testing.assert_array_equal(
        volume_values[0, -1], self.geo.volume_face[-1]
    )
    np.testing.assert_array_equal(volume_values[0, 1:-1], self.geo.volume)

  def test_state_history_saves_ion_el_source(self):
    """Tests that an ion electron source is saved correctly."""
    output_xr = self.history.simulation_output_to_xr()
    profiles_dataset = output_xr.children[output_keys.PROFILES].dataset
    self.assertIn('p_alpha_i', profiles_dataset.data_vars)
    self.assertIn('p_alpha_e', profiles_dataset.data_vars)
    fusion_output = self.source_profiles.sources['fusion']
    self.assertIsNotNone(fusion_output.power_density_i)
    self.assertIsNotNone(fusion_output.power_density_e)
    np.testing.assert_allclose(
        profiles_dataset.data_vars['p_alpha_i'].values[0, ...],
        fusion_output.power_density_i,
    )
    np.testing.assert_allclose(
        profiles_dataset.data_vars['p_alpha_e'].values[0, ...],
        fusion_output.power_density_e,
    )

  def test_state_history_to_xr(self):
    """Smoke test the `StateHistory.simulation_output_to_xr` method."""
    self.history.simulation_output_to_xr()

  def test_load_core_profiles_from_xr(self):
    """Test serialising and deserialising core profiles consistency."""
    # Output to an xr.DataTree and save to disk.
    data_tree_to_save = self.history.simulation_output_to_xr()
    path = os.path.join(self.create_tempdir().full_path, 'state.nc')
    data_tree_to_save.to_netcdf(path)

    loaded_data_tree = output.load_state_file(path)
    xr.testing.assert_equal(loaded_data_tree, data_tree_to_save)

  def test_expected_keys_in_child_nodes(self):
    data_tree = self.history.simulation_output_to_xr()
    expected_child_keys = [
        output_keys.PROFILES,
        output_keys.SCALARS,
        output_keys.NUMERICS,
    ]
    for key in expected_child_keys:
      self.assertIn(key, data_tree.children)

  def test_concat_datatrees(self):
    """Test helper for concatenating two xr.DataTrees.

    The two datasets have the same structure, one top level dataset and
    two child nodes. Expect the concat to have the same structure and be concat
    of all three datasets.
    Where the two datasets have the same time index, the concat should drop the
    duplicate time step from the second dataset.
    """
    ds_tree1 = xr.Dataset(
        {
            'key': xr.DataArray(
                np.array([1, 2, 3]),
                coords={output_keys.TIME: [1, 2, 3]},
            ),
        },
    )
    ds_tree2 = xr.Dataset(
        {
            'key': xr.DataArray(
                np.array([4, 5, 6, 7]),
                coords={output_keys.TIME: [3, 4, 5, 6]},
            ),
        },
    )
    ds_expected = xr.Dataset(
        {
            'key': xr.DataArray(
                np.array([1, 2, 3, 5, 6, 7]),
                coords={output_keys.TIME: [1, 2, 3, 4, 5, 6]},
            ),
        },
    )
    tree_expected = xr.DataTree(
        dataset=ds_expected.copy(),
        children={
            'a': xr.DataTree(dataset=ds_expected.copy()),
            'b': xr.DataTree(dataset=ds_expected.copy()),
        },
    )
    tree1 = xr.DataTree(
        dataset=ds_tree1.copy(),
        children={
            'a': xr.DataTree(dataset=ds_tree1.copy()),
            'b': xr.DataTree(dataset=ds_tree1.copy()),
        },
    )
    tree2 = xr.DataTree(
        dataset=ds_tree2.copy(),
        children={
            'a': xr.DataTree(dataset=ds_tree2.copy()),
            'b': xr.DataTree(dataset=ds_tree2.copy()),
        },
    )
    xr.testing.assert_equal(
        output.concat_datatrees(tree1, tree2),
        tree_expected,
    )

  @parameterized.named_parameters(
      (
          'prev_ok_restart_failed',
          sim_error_lib.SimError.NO_ERROR,
          sim_error_lib.SimError.REACHED_MIN_DT,
      ),
      (
          'prev_failed_restart_ok',
          sim_error_lib.SimError.NAN_DETECTED,
          sim_error_lib.SimError.NO_ERROR,
      ),
  )
  def test_stitch_state_files_keeps_restarted_sim_error(
      self,
      prev_error: sim_error_lib.SimError,
      restarted_error: sim_error_lib.SimError,
  ):
    rho_cell = np.array([0.25, 0.75])
    prev_tree = xr.DataTree(
        dataset=xr.Dataset(
            coords={
                output_keys.TIME: [0.0, 0.1],
                output_keys.RHO_CELL_NORM: rho_cell,
            }
        ),
        children={
            output_keys.NUMERICS: xr.DataTree(
                dataset=xr.Dataset(
                    {
                        output_keys.SIM_ERROR: (
                            (),
                            np.asarray(prev_error.value),
                        ),
                        output_keys.SAWTOOTH_CRASH: (
                            output_keys.TIME,
                            [False, False],
                        ),
                    },
                    coords={output_keys.TIME: [0.0, 0.1]},
                )
            ),
        },
    )
    restarted_tree = xr.DataTree(
        dataset=xr.Dataset(
            coords={
                output_keys.TIME: [0.1, 0.2],
                output_keys.RHO_CELL_NORM: rho_cell,
            }
        ),
        children={
            output_keys.NUMERICS: xr.DataTree(
                dataset=xr.Dataset(
                    {
                        output_keys.SIM_ERROR: (
                            (),
                            np.asarray(restarted_error.value),
                        ),
                        output_keys.SAWTOOTH_CRASH: (
                            output_keys.TIME,
                            [False, True],
                        ),
                    },
                    coords={output_keys.TIME: [0.1, 0.2]},
                )
            ),
        },
    )
    temp_dir = self.create_tempdir().full_path
    nc_path = os.path.join(temp_dir, 'prev.nc')
    prev_tree.to_netcdf(nc_path)
    restart_cfg = file_restart_config.FileRestartConfig(
        filename=nc_path,
        time=0.1,
        do_restart=True,
        stitch=True,
    )
    stitched = output.stitch_state_files(restart_cfg, restarted_tree)
    numerics_ds = stitched.children[output_keys.NUMERICS].dataset
    self.assertEqual(
        int(numerics_ds[output_keys.SIM_ERROR].values),
        restarted_error.value,
    )
    self.assertEqual(numerics_ds[output_keys.SIM_ERROR].dims, ())
    np.testing.assert_array_equal(
        numerics_ds[output_keys.SAWTOOTH_CRASH].values,
        [False, False, True],
    )

  def test_config_is_saved(self):
    """Tests that the config is saved correctly."""
    output_xr = self.history.simulation_output_to_xr()
    config_dict = json.loads(output_xr.attrs[output_keys.CONFIG])
    prescribed_config = config_dict['transport']['core_transport_models'][
        'prescribed'
    ]
    self.assertEqual(prescribed_config['model_name'], 'prescribed')
    # Indexing: ['0.0'][1][1][0] = at time 0, at second rho coordinate,
    # get the value list, and the first value
    self.assertEqual(
        prescribed_config['chi_i']['value']['0.0'][1][1][0],
        2.0,
    )
    # Default values are expected to be set in the saved config
    self.assertEqual(
        prescribed_config['chi_e']['value']['0.0'][1][1][0],
        1.0,
    )

  def test_config_round_trip(self):
    """Tests that the serialization/deserialization of the config is correct."""
    output_xr = self.history.simulation_output_to_xr()
    config_dict = json.loads(output_xr.dataset.attrs[output_keys.CONFIG])
    rebuilt_torax_config = config.ToraxConfig.from_dict(config_dict)
    self.assertEqual(rebuilt_torax_config, self.torax_config)

  def test_cell_plus_boundaries_output(self):
    torax_state = self.sim_state
    T_e = cell_variable.CellVariable(  # pylint: disable=invalid-name
        value=jnp.ones_like(self.geo.rho),
        face_centers=self.geo.rho_face_norm,
        right_face_constraint=2.0,
        left_face_constraint=18.0,
        left_face_grad_constraint=None,
        right_face_grad_constraint=None,
    )
    # pylint: disable=invalid-name
    Z_impurity_average = jnp.ones_like(self.geo.rho) * 2
    Z_impurity_average_face = jnp.ones_like(self.geo.rho_face) * 3
    # pylint: enable=invalid-name
    core_profiles = core_profile_helpers.make_zero_core_profiles(
        self.geo,
        T_e=T_e,
        Z_impurity_average=Z_impurity_average,
        Z_impurity_average_face=Z_impurity_average_face,
    )
    torax_state = dataclasses.replace(torax_state, core_profiles=core_profiles)
    post_processed_outputs = post_processing.PostProcessedOutputs.zeros(
        self.geo
    )
    state_history = output.StateHistory(
        sim_error=sim_error_lib.SimError.NO_ERROR,
        state_history=_stack_pytrees(torax_state, torax_state),
        post_processed_outputs_history=_stack_pytrees(
            post_processed_outputs,
            post_processed_outputs,
        ),
        torax_config=self.torax_config,
    )
    output_xr = state_history.simulation_output_to_xr()
    np.testing.assert_equal(
        output_xr.children[output_keys.PROFILES]
        .dataset.data_vars[output_keys.Z_IMPURITY_AVERAGE]
        .values,
        np.array([[3, 2, 2, 2, 2, 3], [3, 2, 2, 2, 2, 3]]),
    )
    np.testing.assert_equal(
        output_xr.children[output_keys.PROFILES]
        .dataset.data_vars[output_keys.T_E]
        .values,
        np.array([[18, 1, 1, 1, 1, 2], [18, 1, 1, 1, 1, 2]]),
    )

  def test_output_profiles_are_correct_shape(self):
    output_xr = self.history.simulation_output_to_xr()
    profile_output_dataset = output_xr.children[output_keys.PROFILES].dataset
    self.assertCountEqual(
        profile_output_dataset.coords,
        {
            output_keys.TIME,
            output_keys.RHO_NORM,
            output_keys.RHO_FACE_NORM,
            output_keys.RHO_CELL_NORM,
            impurity_radiation.IMPURITY_DIM,
        },
    )
    for data_var, data_array in profile_output_dataset.data_vars.items():
      # Check the shape of the underlying data.
      data_array_shape = data_array.values.shape
      data_array_dims = data_array.dims
      if impurity_radiation.IMPURITY_DIM in data_array_dims:
        self.assertLen(
            data_array_shape,
            3,
            msg=f'Data var {data_var} has incorrect shape {data_array_shape}.',
        )
        self.assertEqual(data_array_dims[0], impurity_radiation.IMPURITY_DIM)
        self.assertEqual(data_array_dims[1], output_keys.TIME)
        self.assertIn(
            data_array_dims[2],
            [
                output_keys.RHO_NORM,
                output_keys.RHO_FACE_NORM,
                output_keys.RHO_CELL_NORM,
            ],
        )
      else:
        self.assertLen(
            data_array_shape,
            2,
            msg=f'Data var {data_var} has incorrect shape {data_array_shape}.',
        )
        self.assertEqual(data_array_dims[0], output_keys.TIME)
        self.assertIn(
            data_array_dims[1],
            [
                output_keys.RHO_NORM,
                output_keys.RHO_FACE_NORM,
                output_keys.RHO_CELL_NORM,
            ],
        )

  def test_output_scalars_are_correct_shape(self):
    output_xr = self.history.simulation_output_to_xr()
    scalar_output_dataset = output_xr.children[output_keys.SCALARS].dataset
    # Check coordinates are inherited from top level dataset.
    expected_coords = {
        output_keys.TIME,
        output_keys.RHO_NORM,
        output_keys.RHO_FACE_NORM,
        output_keys.RHO_CELL_NORM,
        output_keys.MAIN_ION,
    }

    self.assertCountEqual(
        scalar_output_dataset.coords,
        expected_coords,
    )
    for data_var, data_array in scalar_output_dataset.data_vars.items():
      # Check that none of the dims are spatial.
      for dim in data_array.dims:
        self.assertNotIn(
            dim,
            [
                output_keys.RHO_NORM,
                output_keys.RHO_FACE_NORM,
                output_keys.RHO_CELL_NORM,
            ],
            msg=f'Data var {data_var} in scalars has spatial dim {dim}.',
        )
      data_array_dims = data_array.dims
      if data_array_dims:
        self.assertIn(output_keys.TIME, data_array_dims)

  def test_impurity_radiation_output(self):
    test_data_dir = paths.test_data_dir()
    torax_config = config_loader.build_torax_config_from_file(
        os.path.join(
            test_data_dir,
            'test_iterhybrid_predictor_corrector_mavrin_impurity_radiation.py',
        )
    )

    output_xr = run_simulation.run_simulation(
        torax_config,
        max_steps=100,
    ).simulation_output_to_xr()

    self.assertIn(
        output_keys.RADIATION_IMPURITY_SPECIES, output_xr.profiles.data_vars
    )
    self.assertIn(output_keys.N_IMPURITY_SPECIES, output_xr.profiles.data_vars)
    self.assertIn(output_keys.Z_IMPURITY_SPECIES, output_xr.profiles.data_vars)
    total_impurity_from_species = (
        output_xr.profiles.radiation_impurity_species.sel(
            impurity_symbol='Ne'
        ).values
        + output_xr.profiles.radiation_impurity_species.sel(
            impurity_symbol='W'
        ).values
    )
    total_impurity_radiation = np.abs(
        output_xr.profiles.p_impurity_radiation_e.values
    )
    np.testing.assert_allclose(
        total_impurity_from_species,
        total_impurity_radiation,
    )

  def test_base_edge_model_outputs(self):
    """Verifies base EdgeModelOutputs serialization and StateHistory integration."""
    outputs = edge_base.EdgeModelOutputs(
        T_e_right_bc=jnp.array([2.5]),
        T_i_right_bc=jnp.array([3.5]),
        n_e_right_bc=jnp.array([4.5e19]),
        impurity_right_bc={'Ar': jnp.array([0.01]), 'Ne': jnp.array([0.02])},
    )
    out_dict = outputs.to_output_dict(self.history._output_grid_context)
    self.assertIn(str(output_keys.T_E_RIGHT_BC), out_dict)
    self.assertIn(str(output_keys.T_I_RIGHT_BC), out_dict)
    self.assertIn(str(output_keys.N_E_RIGHT_BC), out_dict)
    self.assertIn(str(output_keys.IMPURITY_RIGHT_BC), out_dict)
    self.assertIn(str(output_keys.VALID_FOR_CORE_UPDATE), out_dict)

    # Test to_xr_datatree directly on base.EdgeModelOutputs
    dt = outputs.to_xr_datatree(self.history._output_grid_context)
    self.assertIn(output_keys.TIME, dt.dataset.coords)
    self.assertIn(output_keys.IMPURITY, dt.dataset.coords)
    self.assertCountEqual(
        dt.dataset.coords[output_keys.IMPURITY].values, ['Ar', 'Ne']
    )
    np.testing.assert_allclose(
        dt.dataset[output_keys.T_E_RIGHT_BC].values, [2.5]
    )
    np.testing.assert_allclose(
        dt.dataset[output_keys.T_I_RIGHT_BC].values, [3.5]
    )
    np.testing.assert_allclose(
        dt.dataset[output_keys.N_E_RIGHT_BC].values, [4.5e19]
    )
    np.testing.assert_allclose(
        dt.dataset[output_keys.IMPURITY_RIGHT_BC].sel(impurity='Ar').values,
        [0.01],
    )
    # Verify StateHistory integration with base EdgeModelOutputs
    single_step_outputs = edge_base.EdgeModelOutputs(
        T_e_right_bc=jnp.array(2.5),
        T_i_right_bc=jnp.array(3.5),
        n_e_right_bc=jnp.array(4.5e19),
        impurity_right_bc={'Ar': jnp.array(0.01)},
    )
    sim_state_with_edge = dataclasses.replace(
        self.sim_state,
        edge_outputs=single_step_outputs,
    )
    history = output.StateHistory(
        sim_error=sim_error_lib.SimError.NO_ERROR,
        state_history=_stack_pytrees(sim_state_with_edge),
        post_processed_outputs_history=_stack_pytrees(self._output_state),
        torax_config=self.torax_config,
    )
    output_xr = history.simulation_output_to_xr()
    self.assertIn(output_keys.EDGE, output_xr.children)
    edge_dataset = output_xr.children[output_keys.EDGE].dataset
    self.assertIn(output_keys.T_E_RIGHT_BC, edge_dataset.data_vars)
    self.assertIn(output_keys.T_I_RIGHT_BC, edge_dataset.data_vars)
    self.assertIn(output_keys.N_E_RIGHT_BC, edge_dataset.data_vars)
    self.assertIn(output_keys.IMPURITY_RIGHT_BC, edge_dataset.data_vars)
    self.assertIn(output_keys.VALID_FOR_CORE_UPDATE, edge_dataset.data_vars)

  def test_pack_impurity_mapping(self):
    context = self.history._output_grid_context
    self.assertEqual(
        edge_base.pack_impurity_mapping(
            output_keys.IMPURITY_RIGHT_BC,
            {},
            context=context,
            dim_name=output_keys.IMPURITY,
        ),
        {},
    )
    self.assertEqual(
        edge_base.pack_impurity_mapping(
            output_keys.IMPURITY_RIGHT_BC,
            None,
            context=context,
            dim_name=output_keys.IMPURITY,
        ),
        {},
    )
    res = edge_base.pack_impurity_mapping(
        output_keys.IMPURITY_RIGHT_BC,
        {'Ar': jnp.array([0.01])},
        context=context,
        dim_name=output_keys.IMPURITY,
    )
    self.assertIn(str(output_keys.IMPURITY_RIGHT_BC), res)
    self.assertEqual(
        list(context.coords[output_keys.IMPURITY]),
        ['Ar'],
    )

  def test_sim_error_no_error_in_output(self):
    output_xr = self.history.simulation_output_to_xr()
    self.assertIn('sim_error', output_xr.numerics)
    self.assertEqual(
        output_xr.numerics.sim_error, sim_error_lib.SimError.NO_ERROR.value
    )
    self.assertIn(output_keys.SOLVER_ERROR_STATE, output_xr.numerics)

  def test_sim_error_attribute_in_output(self):
    history_with_error = output.StateHistory(
        state_history=_stack_pytrees(self.sim_state),
        post_processed_outputs_history=_stack_pytrees(self._output_state),
        sim_error=sim_error_lib.SimError.NAN_DETECTED,
        torax_config=self.torax_config,
    )
    output_xr = history_with_error.simulation_output_to_xr()
    self.assertIn('sim_error', output_xr.numerics)
    self.assertEqual(
        output_xr.numerics.sim_error, sim_error_lib.SimError.NAN_DETECTED.value
    )

  def test_main_ion_fractions_output_matches_config(self):
    """Tests that main_ion_fractions in core_profiles matches config expectations.

    This is a non-trivial case with time-varying scalar inputs for 2 main ions
    (D and T) at different time points.
    """
    # Create a config with 2 main ions with time-varying fractions
    torax_config = config.ToraxConfig.from_dict({
        'profile_conditions': {
            'I_p': 15e6,
            'I_p_source': 'profile_conditions',
            'psi_source': 'j',
            'T_i_right_bc': 27.7,
            'T_e_right_bc': {0.0: 42.0, 1.0: 0.0001},
        },
        'numerics': {},
        'plasma_composition': {
            'main_ion': {
                'D': {0.0: 0.5, 1.0: 0.3},
                'T': {0.0: 0.5, 1.0: 0.7},
            },
        },
        'geometry': {'model_name': 'circular', 'n_rho': 4},
        'sources': default_sources.get_default_source_config(),
        'solver': {},
        'transport': {
            'core_transport_models': {
                'prescribed': {'model_name': 'prescribed'}
            },
        },
        'pedestal': {},
    })

    # Create core profiles at two different times
    core_profiles_t0, _, _ = core_profile_helpers.make_initial_inputs(
        torax_config, t_override=0.0
    )
    core_profiles_t1, _, _ = core_profile_helpers.make_initial_inputs(
        torax_config, t_override=1.0
    )

    # Verify the fractions in core_profiles match the config at t=0
    np.testing.assert_allclose(
        core_profiles_t0.ions.main_ion_fractions['D'],
        0.5,
        err_msg='D fraction at t=0 should be 0.5',
    )
    np.testing.assert_allclose(
        core_profiles_t0.ions.main_ion_fractions['T'],
        0.5,
        err_msg='T fraction at t=0 should be 0.5',
    )

    # Verify the fractions in core_profiles match the config at t=1
    np.testing.assert_allclose(
        core_profiles_t1.ions.main_ion_fractions['D'],
        0.3,
        err_msg='D fraction at t=1 should be 0.3',
    )
    np.testing.assert_allclose(
        core_profiles_t1.ions.main_ion_fractions['T'],
        0.7,
        err_msg='T fraction at t=1 should be 0.7',
    )

    # Verify fractions sum to 1 at both times
    sum_t0 = (
        core_profiles_t0.ions.main_ion_fractions['D']
        + core_profiles_t0.ions.main_ion_fractions['T']
    )
    sum_t1 = (
        core_profiles_t1.ions.main_ion_fractions['D']
        + core_profiles_t1.ions.main_ion_fractions['T']
    )
    np.testing.assert_allclose(
        sum_t0, 1.0, err_msg='Fractions at t=0 should sum to 1'
    )
    np.testing.assert_allclose(
        sum_t1, 1.0, err_msg='Fractions at t=1 should sum to 1'
    )

    # Verify that both D and T species are present in the dict
    self.assertIn('D', core_profiles_t0.ions.main_ion_fractions)
    self.assertIn('T', core_profiles_t0.ions.main_ion_fractions)
    self.assertIn('D', core_profiles_t1.ions.main_ion_fractions)
    self.assertIn('T', core_profiles_t1.ions.main_ion_fractions)

  def test_main_ion_fractions_xr_output_matches_config(self):
    """Tests that main_ion_fractions in core_profiles matches config expectations.

    This is a non-trivial case with time-varying scalar inputs for 2 main ions
    (D and T) at different time points.
    """
    # Create a config with 2 main ions with time-varying fractions
    torax_config = config.ToraxConfig.from_dict({
        'profile_conditions': {
            'I_p': 15e6,
            'I_p_source': 'profile_conditions',
            'psi_source': 'j',
            'T_i_right_bc': 27.7,
            'T_e_right_bc': {0.0: 42.0, 1.0: 0.0001},
        },
        'numerics': {},
        'plasma_composition': {
            'main_ion': {
                'D': {0.0: 0.5, 1.0: 0.3},
                'T': {0.0: 0.5, 1.0: 0.7},
            },
        },
        'geometry': {'model_name': 'circular', 'n_rho': 4},
        'sources': default_sources.get_default_source_config(),
        'solver': {},
        'transport': {
            'core_transport_models': {
                'prescribed': {'model_name': 'prescribed'}
            },
        },
        'pedestal': {},
    })

    # Create core profiles at two different times
    core_profiles_t0, _, geo = core_profile_helpers.make_initial_inputs(
        torax_config, t_override=0.0
    )
    core_profiles_t1, _, _ = core_profile_helpers.make_initial_inputs(
        torax_config, t_override=1.0
    )

    sim_state_t0 = dataclasses.replace(
        self.sim_state,
        core_profiles=core_profiles_t0,
        geometry=geo,
        t=jnp.array(0.0),
    )

    sim_state_t1 = dataclasses.replace(
        self.sim_state,
        core_profiles=core_profiles_t1,
        geometry=geo,
        t=jnp.array(1.0),
    )

    history = output.StateHistory(
        sim_error=sim_error_lib.SimError.NO_ERROR,
        state_history=_stack_pytrees(sim_state_t0, sim_state_t1),
        post_processed_outputs_history=_stack_pytrees(
            self._output_state, self._output_state
        ),
        torax_config=torax_config,
    )

    output_xr = history.simulation_output_to_xr()

    # Check that main_ion_fractions is present in scalars
    scalars_dataset = output_xr.children[output_keys.SCALARS].dataset
    self.assertIn(output_keys.MAIN_ION_FRACTIONS, scalars_dataset.data_vars)

    fractions_xr = scalars_dataset[output_keys.MAIN_ION_FRACTIONS]

    # Verify values at t=0
    np.testing.assert_allclose(
        fractions_xr.sel(main_ion='D', time=0.0).values, 0.5
    )
    np.testing.assert_allclose(
        fractions_xr.sel(main_ion='T', time=0.0).values, 0.5
    )

    # Verify values at t=1
    np.testing.assert_allclose(
        fractions_xr.sel(main_ion='D', time=1.0).values, 0.3
    )
    np.testing.assert_allclose(
        fractions_xr.sel(main_ion='T', time=1.0).values, 0.7
    )

  def test_unit_attrs_attached_to_output_variables(self):
    """Verify that known output variables have unit attrs attached."""
    history = self.history
    output_xr = history.simulation_output_to_xr()
    profiles_ds = output_xr.children[output_keys.PROFILES].dataset

    # Core profiles should have units.
    self.assertEqual(profiles_ds[output_keys.T_E].attrs['units'], 'keV')
    self.assertEqual(profiles_ds[output_keys.T_I].attrs['units'], 'keV')
    self.assertEqual(profiles_ds[output_keys.N_E].attrs['units'], 'm^-3')
    self.assertEqual(profiles_ds[output_keys.PSI].attrs['units'], 'Wb')

    # Transport coefficients should have units.
    self.assertEqual(
        profiles_ds[output_keys.CHI_TURB_E].attrs['units'], 'm^2/s'
    )

    # Coordinate variables should have units.
    self.assertEqual(output_xr.dataset[output_keys.TIME].attrs['units'], 's')
    self.assertEqual(
        output_xr.dataset[output_keys.RHO_FACE_NORM].attrs['units'],
        'dimensionless',
    )

  def test_get_units_returns_empty_for_unknown(self):
    """get_units returns empty dict for unknown variable names."""
    self.assertEqual(output_keys.get_units('unknown_variable'), {})

  def test_get_units_returns_units_for_known(self):
    """get_units returns units dict for known variable names."""
    self.assertEqual(output_keys.get_units(output_keys.T_E), {'units': 'keV'})
    self.assertEqual(
        output_keys.get_units(output_keys.CHI_TURB_I), {'units': 'm^2/s'}
    )

  def test_all_output_variables_have_units(self):
    """Verifies that all output DataArrays carry unit metadata.

    Every physics variable in the output DataTree should have a ``units``
    attribute via ``output_keys.get_units``.  Variables that are intentionally
    unitless (status codes, labels, config, etc.) are listed in the exclusion
    set below. If a new output is added without a corresponding OutputKey
    entry this test will catch it.
    """
    # Variables that intentionally have no units.
    _UNITLESS_VARIABLES = frozenset({
        # Numerics / solver status codes.
        output_keys.SIM_ERROR,
        output_keys.OUTER_SOLVER_ITERATIONS,
        output_keys.INNER_SOLVER_ITERATIONS,
        output_keys.SOLVER_ERROR_STATE,
        output_keys.SAWTOOTH_CRASH,
        output_keys.DIVERTED,
        extended_lengyel_standalone.SOLVER_PHYSICS_OUTCOME,
        extended_lengyel_standalone.SOLVER_ITERATIONS,
        extended_lengyel_standalone.SOLVER_RESIDUAL,
        extended_lengyel_standalone.SOLVER_ERROR,
        extended_lengyel_standalone.FIXED_POINT_OUTCOME,
        extended_lengyel_standalone.ROOTS,
        extended_lengyel_standalone.N_ROOTS,
        # Edge model status.
        extended_lengyel_standalone.MULTIPLE_ROOTS_FOUND,
        # Pedestal model status.
        output_keys.CONFINEMENT_MODE,
    })

    output_xr = self.history.simulation_output_to_xr()
    missing_units = []
    for node in output_xr.subtree:
      for var_name in node.dataset.data_vars:
        da = node.dataset[var_name]
        if var_name in _UNITLESS_VARIABLES:
          continue
        if 'units' not in da.attrs:
          missing_units.append(f'{node.path}/{var_name}')

    self.assertEmpty(
        missing_units,
        msg=(
            'The following output variables are missing unit metadata. '
            'Add an OutputKey definition with units in output_keys.py, or '
            'add the variable to _UNITLESS_VARIABLES if it is intentionally '
            'unitless:\n  '
            + '\n  '.join(sorted(missing_units))
        ),
    )

  def test_key_builder_functions(self):
    """Tests that key builder functions produce expected output strings."""
    self.assertEqual(output_keys.p_source_i_key('alpha'), 'p_alpha_i')
    self.assertEqual(output_keys.p_source_e_key('ecrh'), 'p_ecrh_e')
    self.assertEqual(
        output_keys.j_parallel_source_key('ecrh'), 'j_parallel_ecrh'
    )
    self.assertEqual(output_keys.s_source_key('pellet'), 's_pellet')
    self.assertEqual(output_keys.n_fast_ion_key('nbi_D'), 'n_fast_ion_nbi_D')
    self.assertEqual(output_keys.T_fast_ion_key('nbi_D'), 'T_fast_ion_nbi_D')

  def test_source_name_renames_with_key_builders(self):
    """Tests SOURCE_NAME_RENAMES integrates with key builders correctly."""
    internal_name = 'fusion'
    renamed = output_keys.SOURCE_NAME_RENAMES.get(internal_name, internal_name)
    self.assertEqual(output_keys.p_source_i_key(renamed), 'p_alpha_i')
    self.assertEqual(output_keys.p_source_e_key(renamed), 'p_alpha_e')

    # Passthrough case (no rename).
    internal_name = 'ecrh'
    passthrough = output_keys.SOURCE_NAME_RENAMES.get(
        internal_name, internal_name
    )
    self.assertEqual(output_keys.p_source_i_key(passthrough), 'p_ecrh_i')

  def test_units_enum(self):
    """Tests Units enum semantics: StrEnum, truthiness, required kwarg."""
    # StrEnum members compare equal to their string values.
    self.assertEqual(output_keys.Units.KEV, 'keV')
    self.assertEqual(output_keys.Units.DIMENSIONLESS, 'dimensionless')
    self.assertEqual(output_keys.Units.NOT_APPLICABLE, '')

    # NOT_APPLICABLE is falsy, DIMENSIONLESS is truthy.
    self.assertFalse(output_keys.Units.NOT_APPLICABLE)
    self.assertTrue(output_keys.Units.DIMENSIONLESS)

    # OutputKey with units=NOT_APPLICABLE should not produce units in attrs.
    self.assertEqual(output_keys.get_units(output_keys.SIM_ERROR), {})

    # OutputKey with units=DIMENSIONLESS should produce units in attrs.
    self.assertEqual(
        output_keys.get_units(output_keys.Q), {'units': 'dimensionless'}
    )

    # units kwarg is required (keyword-only).
    with self.assertRaises(TypeError):
      output_keys.OutputKey('test_no_units')  # type: ignore[call-arg]

  def test_lazy_unstacking_and_jax_arrays(self):
    """Tests that StateHistory keeps stacked JAX arrays and unstacks lazily."""
    sim_state_t1 = dataclasses.replace(
        self.sim_state,
        t=jnp.array(0.1),
    )
    history = output.StateHistory(
        sim_error=sim_error_lib.SimError.NO_ERROR,
        state_history=_stack_pytrees(self.sim_state, sim_state_t1),
        post_processed_outputs_history=_stack_pytrees(
            self._output_state, self._output_state
        ),
        torax_config=self.torax_config,
    )

    # In __init__, stacked JAX arrays are kept as-is and unstacked properties
    # are not yet evaluated.
    self.assertIsInstance(history.times, jax.Array)
    self.assertIsInstance(history._core_profiles.kinetic.T_i.value, jax.Array)
    for prop in (
        'geometries',
        'core_profiles',
        'core_sources',
        'core_transport',
        'solver_numeric_outputs',
        'post_processed_outputs',
        'model_states',
    ):
      self.assertNotIn(prop, history.__dict__)

    # Building xarray converts stacked arrays to NumPy without unstacking.
    output_xr = history.simulation_output_to_xr()
    self.assertIsInstance(output_xr.dataset[output_keys.TIME].data, np.ndarray)
    for prop in (
        'geometries',
        'core_profiles',
        'core_sources',
        'core_transport',
        'solver_numeric_outputs',
        'post_processed_outputs',
        'model_states',
    ):
      self.assertNotIn(prop, history.__dict__)

    # Accessing sequence properties lazily unstacks into per-step JAX PyTrees
    # and caches the result on subsequent accesses.
    with mock.patch.object(
        output, '_unstack_pytree', wraps=output._unstack_pytree
    ) as mock_unstack:
      core_profiles = history.core_profiles
      self.assertIs(history.core_profiles, core_profiles)
      mock_unstack.assert_called_once()
    self.assertLen(core_profiles, 2)
    self.assertIn('core_profiles', history.__dict__)
    self.assertIsInstance(core_profiles[0].kinetic.T_i.value, jax.Array)

    self.assertIn(output_keys.MODEL_STATE, output_xr.children)
    self.assertIn(
        output_keys.PEDESTAL,
        output_xr.children[output_keys.MODEL_STATE].children,
    )
    self.assertLen(history.model_states, 2)
    self.assertIsInstance(history.model_states[0], model_state_lib.ModelState)

  def test_is_pytree(self):
    # JAX transformations use placeholder, float0, ShapeDtypeStruct, and batched
    # leaves.
    placeholder_history = jax.tree.map(lambda _: object(), self.history)
    self.assertIsInstance(placeholder_history, output.StateHistory)
    self.assertIsNotNone(placeholder_history.times)
    self.assertIsNotNone(placeholder_history.sim_error)

    float0_history = jax.tree.map(
        lambda x: np.zeros(np.shape(x), dtype=jax.dtypes.float0), self.history
    )
    self.assertEqual(float0_history.times.dtype, jax.dtypes.float0)
    self.assertEqual(float0_history.sim_error.dtype, jax.dtypes.float0)  # pyrefly: ignore[missing-attribute]

    time_varying_geo_config = config.ToraxConfig.from_dict(
        self.torax_config.to_dict()
    )
    time_varying_geo_config.update_fields(
        {'geometry.R_major': {0.0: 6.2, 0.2: 6.4}}
    )
    time_varying_geo_config.geometry.precompute()
    time_varying_geo_history = output.StateHistory(
        sim_error=sim_error_lib.SimError.NO_ERROR,
        state_history=_stack_pytrees(self.sim_state),
        post_processed_outputs_history=_stack_pytrees(self._output_state),
        torax_config=time_varying_geo_config,
    )
    float0_tv_history = jax.tree.map(
        lambda x: np.zeros(np.shape(x), dtype=jax.dtypes.float0),
        time_varying_geo_history,
    )
    self.assertEqual(float0_tv_history.times.dtype, jax.dtypes.float0)

    nan_leaf_history = jax.tree.map(
        lambda x: jnp.full(np.shape(x), jnp.nan), self.history
    )
    self.assertTrue(bool(jnp.isnan(nan_leaf_history.sim_error)))  # pyrefly: ignore[bad-argument-type]

    shape_history = jax.eval_shape(lambda: self.history)
    self.assertEqual(shape_history.times.shape, (1,))
    self.assertEqual(shape_history.sim_error.shape, ())

    sim_state_t1 = dataclasses.replace(self.sim_state, t=jnp.asarray(0.1))

    def _to_nan_or_zero(x):
      arr = jnp.asarray(x)
      if jnp.issubdtype(arr.dtype, jnp.floating):
        return jnp.full_like(arr, jnp.nan)
      return jnp.zeros_like(arr)

    nan_state = jax.tree.map(_to_nan_or_zero, self.sim_state)
    nan_outputs = jax.tree.map(_to_nan_or_zero, self._output_state)
    outputs_t1 = dataclasses.replace(
        self._output_state, Q_fusion=jnp.asarray(5.0)
    )

    def _make_padded_history(
        valid_second_step: jax.Array,
    ) -> output.StateHistory:
      second_state = jax.tree.map(
          lambda valid, pad: jnp.where(valid_second_step, valid, pad),
          sim_state_t1,
          nan_state,
      )
      second_outputs = jax.tree.map(
          lambda valid, pad: jnp.where(valid_second_step, valid, pad),
          outputs_t1,
          nan_outputs,
      )
      return output.StateHistory(
          sim_error=sim_error_lib.SimError.NO_ERROR,
          state_history=_stack_pytrees(self.sim_state, second_state, nan_state),
          post_processed_outputs_history=_stack_pytrees(
              self._output_state, second_outputs, nan_outputs
          ),
          torax_config=self.torax_config,
      )

    padded_history = _make_padded_history(jnp.asarray(True))
    np.testing.assert_allclose(padded_history.final_state.t, 0.1)
    np.testing.assert_allclose(
        padded_history.final_post_processed_outputs.Q_fusion, 5.0
    )
    unpadded_xr = output.StateHistory(
        sim_error=sim_error_lib.SimError.NO_ERROR,
        state_history=_stack_pytrees(self.sim_state, sim_state_t1),
        post_processed_outputs_history=_stack_pytrees(
            self._output_state, outputs_t1
        ),
        torax_config=self.torax_config,
    ).simulation_output_to_xr()
    xr.testing.assert_allclose(
        padded_history.simulation_output_to_xr(), unpadded_xr
    )

    batched_history = jax.vmap(_make_padded_history)(
        jnp.asarray([False, True])
    )
    self.assertEqual(batched_history.times.shape, (2, 3))
    np.testing.assert_array_equal(batched_history.sim_error, [0, 0])
    n_rho = self.history.rho_cell_norm.shape[0]
    self.assertEqual(batched_history.rho_cell_norm.shape, (2, n_rho))
    self.assertEqual(batched_history.rho_face_norm.shape, (2, n_rho + 1))
    self.assertEqual(batched_history.rho_norm.shape, (2, n_rho + 2))
    for seq in (
        batched_history.geometries,
        batched_history.core_profiles,
        batched_history.core_sources,
        batched_history.core_transport,
        batched_history.solver_numeric_outputs,
        batched_history.post_processed_outputs,
        batched_history._edge_outputs,
        batched_history.model_states,
    ):
      self.assertLen(seq, 3)
    self.assertEqual(
        batched_history.core_profiles[0].kinetic.T_i.value.shape, (2, n_rho)
    )
    np.testing.assert_allclose(
        batched_history.final_state.t,
        [float(self.sim_state.t), 0.1],
    )
    np.testing.assert_allclose(
        batched_history.final_post_processed_outputs.Q_fusion,
        [float(self._output_state.Q_fusion), 5.0],
    )

    nested_history = jax.vmap(jax.vmap(_make_padded_history))(
        jnp.asarray([[False, True], [True, False]])
    )
    self.assertEqual(nested_history.times.shape, (2, 2, 3))
    self.assertEqual(nested_history.rho_cell_norm.shape, (2, 2, n_rho))
    self.assertEqual(nested_history.rho_face_norm.shape, (2, 2, n_rho + 1))
    self.assertEqual(nested_history.rho_norm.shape, (2, 2, n_rho + 2))
    self.assertLen(nested_history.core_profiles, 3)
    self.assertEqual(
        nested_history.core_profiles[0].kinetic.T_i.value.shape, (2, 2, n_rho)
    )
    np.testing.assert_allclose(
        nested_history.final_state.t,
        [[float(self.sim_state.t), 0.1], [0.1, float(self.sim_state.t)]],
    )
    np.testing.assert_allclose(
        nested_history.final_post_processed_outputs.Q_fusion,
        [
            [float(self._output_state.Q_fusion), 5.0],
            [5.0, float(self._output_state.Q_fusion)],
        ],
    )

    def _scaled_batched_loss(scales: jax.Array) -> jax.Array:
      def _make_one(scale: jax.Array, valid_second: jax.Array):
        scaled_t1 = dataclasses.replace(sim_state_t1, t=0.1 * scale)
        second = jax.tree.map(
            lambda v, p: jnp.where(valid_second, v, p), scaled_t1, nan_state
        )
        return output.StateHistory(
            sim_error=sim_error_lib.SimError.NO_ERROR,
            state_history=_stack_pytrees(self.sim_state, second, nan_state),
            post_processed_outputs_history=_stack_pytrees(
                self._output_state, outputs_t1, nan_outputs
            ),
            torax_config=self.torax_config,
        )

      batched = jax.vmap(_make_one)(scales, jnp.asarray([False, True]))
      return jnp.sum(batched.final_state.t)

    np.testing.assert_allclose(
        jax.grad(_scaled_batched_loss)(jnp.asarray([2.0, 3.0])), [0.0, 0.1]
    )

  def test_config_to_json_rejects_non_jax_unserializable_objects(self):
    class _NotSerializable:

      def tolist(self):
        return [1, 2, 3]

    bad_config = self.torax_config.model_copy(
        update={
            'time_step_calculator': (
                self.torax_config.time_step_calculator.model_copy(
                    update={'t_final': _NotSerializable()}
                )
            )
        }
    )
    with self.assertRaisesRegex(
        (TypeError, ValueError), 'not JSON serializable'
    ):
      output._config_to_json(bad_config)


if __name__ == '__main__':
  absltest.main()
