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
import math
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import pydantic
from torax._src import jax_utils
from torax._src.pedestal_model import config
from torax._src.pedestal_model import pedestal_model as pedestal_model_lib
from torax._src.pedestal_model import pedestal_state
from torax._src.pedestal_model import runtime_params
from torax._src.pedestal_model.formation import power_scaling_formation_model
from torax._src.pedestal_model.formation import prescribed_formation_model


class PedestalConfigTest(parameterized.TestCase):

  @parameterized.parameters(
      "set_p_top_n_top",
      "set_T_top_n_top",
  )
  def test_build_and_call_model(
      self, model_name: str
  ):
    pedestal_model = config.PedestalConfig.from_dict(
        {"structure_model": {"model_name": model_name}}
    )

    @jax.jit
    def f(x: config.PedestalConfig):
      return x.build_runtime_params(t=0.0)

    with self.subTest("first_jit_compiles_and_returns_expected_value"):
      output = f(pedestal_model)
      self.assertIsInstance(
          output, config.runtime_params.RuntimeParams
      )
      self.assertIsInstance(
          output.structure,
          config.runtime_params.StructureRuntimeParams,
      )
      self.assertIsInstance(
          output.formation,
          prescribed_formation_model.PrescribedFormationRuntimeParams,
      )
      self.assertTrue(output.formation.pedestal_active)
      self.assertEqual(jax_utils.get_number_of_compiles(f), 1)

    with self.subTest("second_jit_updates_value_without_recompile"):
      pedestal_model._update_fields({"formation_model.pedestal_active": False})
      output = f(pedestal_model)
      self.assertIsInstance(
          output.formation,
          prescribed_formation_model.PrescribedFormationRuntimeParams,
      )
      self.assertFalse(output.formation.pedestal_active)
      self.assertEqual(jax_utils.get_number_of_compiles(f), 1)

  def test_no_pedestal_always_inactive(self):
    pedestal_model = config.PedestalConfig.from_dict({})
    output = jax.jit(lambda x: x.build_runtime_params(t=0.0))(pedestal_model)
    self.assertIsInstance(
        output.formation,
        prescribed_formation_model.PrescribedFormationRuntimeParams,
    )
    self.assertFalse(output.formation.pedestal_active)
    with self.assertRaises(pydantic.ValidationError):
      config.PedestalConfig.from_dict({
          "structure_model": {"model_name": "no_pedestal"},
          "formation_model": {
              "model_name": "martin_scaling",
          },
      })
    with self.assertRaises(pydantic.ValidationError):
      config.PedestalConfig.from_dict({
          "structure_model": {"model_name": "no_pedestal"},
          "formation_model": {"initial_confinement_mode": "h_mode"},
      })

  def test_update_structure_model_from_no_pedestal_activates_pedestal(self):
    pedestal_model = config.PedestalConfig.from_dict({})
    formation_before = pedestal_model.build_runtime_params(t=0.0).formation
    self.assertIsInstance(
        formation_before,
        prescribed_formation_model.PrescribedFormationRuntimeParams,
    )
    self.assertFalse(bool(formation_before.pedestal_active))
    pedestal_model._update_fields({
        "structure_model": config.SetTtopNtopConfig(
            T_i_top=4.5, T_e_top=4.5, n_e_top=0.7e20
        )
    })
    formation_after = pedestal_model.build_runtime_params(t=0.0).formation
    self.assertIsInstance(
        formation_after,
        prescribed_formation_model.PrescribedFormationRuntimeParams,
    )
    self.assertTrue(bool(formation_after.pedestal_active))

  def test_power_scaling_with_internal_boundary_condition(self):
    pedestal = config.PedestalConfig.from_dict({
        "structure_model": {"model_name": "set_T_top_n_top"},
        "formation_model": {
            "model_name": "martin_scaling",
            "P_LH_hysteresis_factor": 0.7,
            "include_dW_dt_in_P_SOL": True,
        },
        "transition_time_width": 0.5,
    })
    self.assertIsInstance(
        pedestal.formation_model, config.MartinScalingFormationConfig
    )
    self.assertEqual(
        pedestal.mode, runtime_params.Mode.INTERNAL_BOUNDARY_CONDITION
    )
    formation_params = pedestal.build_runtime_params(t=0.0).formation
    self.assertIsInstance(
        formation_params,
        power_scaling_formation_model.PowerScalingFormationRuntimeParams,
    )
    self.assertEqual(formation_params.P_LH_hysteresis_factor, 0.7)
    self.assertTrue(formation_params.include_dW_dt_in_P_SOL)

  def test_prescribed_formation_with_adaptive_transport(self):
    pedestal_model = config.PedestalConfig.from_dict({
        "structure_model": {"model_name": "set_T_top_n_top"},
        "mode": runtime_params.Mode.ADAPTIVE_TRANSPORT,
        "formation_model": {
            "model_name": "prescribed",
            "pedestal_active": {0.0: False, 2.0: True},
            "base_multiplier": 1e-4,
        },
    })
    formation_model = pedestal_model.formation_model.build_formation_model()
    params_t0 = pedestal_model.build_runtime_params(t=1.0)
    params_t2 = pedestal_model.build_runtime_params(t=2.5)
    self.assertIsInstance(
        params_t0.formation,
        prescribed_formation_model.PrescribedFormationRuntimeParams,
    )
    self.assertIsInstance(
        params_t2.formation,
        prescribed_formation_model.PrescribedFormationRuntimeParams,
    )
    self.assertFalse(bool(params_t0.formation.pedestal_active))
    self.assertTrue(bool(params_t2.formation.pedestal_active))
    self.assertEqual(params_t0.formation.base_multiplier, 1e-4)

    # Verify PrescribedFormationModel.__call__ and transition conditions.
    dummy_rp_t0 = mock.Mock(pedestal=params_t0)
    dummy_rp_t2 = mock.Mock(pedestal=params_t2)
    mult_t0 = formation_model(
        dummy_rp_t0,
        mock.Mock(),
        mock.Mock(),
        mock.Mock(),
        runtime_params.ConfinementMode.L_MODE,
        pedestal_state.FormationState(),
    )
    mult_t2 = formation_model(
        dummy_rp_t2,
        mock.Mock(),
        mock.Mock(),
        mock.Mock(),
        runtime_params.ConfinementMode.L_MODE,
        pedestal_state.FormationState(),
    )
    self.assertEqual(float(mult_t0.chi_e_multiplier), 1.0)
    self.assertAlmostEqual(float(mult_t2.chi_e_multiplier), 1e-4)

    trigger_l_to_h_0, trigger_h_to_l_0 = (
        formation_model.evaluate_transition_conditions(
            dummy_rp_t0,
            mock.Mock(),
            mock.Mock(),
            mock.Mock(),
            pedestal_state.FormationState(),
        )
    )
    trigger_l_to_h_2, trigger_h_to_l_2 = (
        formation_model.evaluate_transition_conditions(
            dummy_rp_t2,
            mock.Mock(),
            mock.Mock(),
            mock.Mock(),
            pedestal_state.FormationState(),
        )
    )
    self.assertEqual(
        (bool(trigger_l_to_h_0), bool(trigger_h_to_l_0)), (False, True)
    )
    self.assertEqual(
        (bool(trigger_l_to_h_2), bool(trigger_h_to_l_2)), (True, False)
    )

  def test_transition_time_width_validation(self):
    with self.subTest("allow_positive_values"):
      config.PedestalConfig.from_dict({
          "structure_model": {"model_name": "set_T_top_n_top"},
          "transition_time_width": 0.5,
      })

    with self.subTest("allow_zero_values"):
      config.PedestalConfig.from_dict({
          "structure_model": {"model_name": "set_T_top_n_top"},
          "transition_time_width": 0.0,
      })

    with self.subTest("disallow_negative_values"):
      with self.assertRaises(ValueError):
        config.PedestalConfig.from_dict({
            "structure_model": {"model_name": "set_T_top_n_top"},
            "transition_time_width": -1.0,
        })

    with self.subTest("required_for_scaling_in_ibc_mode"):
      with self.assertRaisesRegex(
          ValueError,
          "transition_time_width must be specified when using a"
          " power-scaling formation model in INTERNAL_BOUNDARY_CONDITION"
          " mode",
      ):
        config.PedestalConfig.from_dict({
            "structure_model": {"model_name": "set_T_top_n_top"},
            "mode": "internal_boundary_condition",
            "formation_model": {"model_name": "martin_scaling"},
        })
      ped = config.PedestalConfig.from_dict({
          "structure_model": {"model_name": "set_T_top_n_top"},
          "mode": "internal_boundary_condition",
          "formation_model": {"model_name": "martin_scaling"},
          "transition_time_width": 0.5,
      })
      self.assertEqual(
          ped.build_runtime_params(t=0.0).transition_time_width, 0.5
      )

    with self.subTest("optional_for_scaling_in_adaptive_transport_mode"):
      ped = config.PedestalConfig.from_dict({
          "structure_model": {"model_name": "set_T_top_n_top"},
          "mode": "adaptive_transport",
          "formation_model": {"model_name": "martin_scaling"},
      })
      self.assertEqual(
          ped.build_runtime_params(t=0.0).transition_time_width, 0.0
      )

  def test_formation_model_required_when_needed(self):
    with self.subTest("required_in_adaptive_transport_mode"):
      with self.assertRaisesRegex(
          ValueError,
          "formation_model must be explicitly specified",
      ):
        config.PedestalConfig.from_dict({
            "structure_model": {"model_name": "set_T_top_n_top"},
            "mode": "adaptive_transport",
        })

    with self.subTest("formation_dict_without_model_name_in_ibc_mode"):
      pedestal = config.PedestalConfig.from_dict({
          "structure_model": {"model_name": "set_T_top_n_top"},
          "formation_model": {"pedestal_active": False},
      })
      self.assertIsInstance(
          pedestal.formation_model, config.PrescribedFormationConfig
      )

  def test_invalid_model_name_error_message(self):
    with self.assertRaisesRegex(
        pydantic.ValidationError,
        r"Input tag 'invalid_model' found using 'model_name' does not match any"
        r" of the expected tags",
    ):
      pydantic.TypeAdapter(config.PedestalConfig).validate_python(
          {"structure_model": {"model_name": "invalid_model"}}
      )

  def test_missing_model_name_error_message(self):
    with self.assertRaisesRegex(
        pydantic.ValidationError,
        r"Unable to extract tag using discriminator 'model_name'",
    ):
      pydantic.TypeAdapter(config.PedestalConfig).validate_python(
          {"structure_model": {"n_e_top": 0.7e20}}
      )

  def test_invalid_formation_model_error_message(self):
    with self.assertRaisesRegex(
        pydantic.ValidationError,
        r"Input tag 'invalid_formation' found using 'model_name' does not match"
        r" any of the expected tags",
    ):
      config.PedestalConfig.from_dict({
          "structure_model": {"model_name": "set_T_top_n_top"},
          "formation_model": {"model_name": "invalid_formation"},
      })

  def test_initial_confinement_mode_and_bc_multiplier_validation(self):
    default_ped = config.PedestalConfig.from_dict(
        {"structure_model": {"model_name": "set_T_top_n_top"}}
    )
    self.assertIsNone(default_ped.formation_model.initial_confinement_mode)
    self.assertEqual(default_ped.initial_L_mode_bc_multiplier, 2.0)

    custom_ped = config.PedestalConfig.from_dict({
        "structure_model": {"model_name": "set_T_top_n_top"},
        "formation_model": {"initial_confinement_mode": "l_mode"},
        "initial_L_mode_bc_multiplier": 3.5,
    })
    params = custom_ped.build_runtime_params(t=0.0)
    self.assertEqual(
        params.formation.initial_confinement_mode,
        runtime_params.ConfinementMode.L_MODE,
    )
    self.assertEqual(params.initial_L_mode_bc_multiplier, 3.5)

    with self.assertRaises(pydantic.ValidationError):
      config.PedestalConfig.from_dict({
          "structure_model": {"model_name": "set_T_top_n_top"},
          "formation_model": {"initial_confinement_mode": "invalid_mode"},
      })
    with self.assertRaises(pydantic.ValidationError):
      config.PedestalConfig.from_dict({
          "structure_model": {"model_name": "set_T_top_n_top"},
          "initial_L_mode_bc_multiplier": 0.0,
      })

  def test_build_pedestal_model_returns_correct_subclass(self):
    ped_ibc = config.PedestalConfig.from_dict({
        "structure_model": {"model_name": "set_T_top_n_top"},
        "mode": "internal_boundary_condition",
    })
    self.assertIsInstance(
        ped_ibc.build_pedestal_model(),
        pedestal_model_lib.InternalBoundaryConditionPedestalModel,
    )

    ped_adaptive = config.PedestalConfig.from_dict({
        "structure_model": {"model_name": "set_T_top_n_top"},
        "mode": "adaptive_transport",
        "formation_model": {"model_name": "martin_scaling"},
    })
    self.assertIsInstance(
        ped_adaptive.build_pedestal_model(),
        pedestal_model_lib.AdaptiveTransportPedestalModel,
    )

  def test_chi_max_and_d_e_max_default_to_inf(self):
    pedestal = config.PedestalConfig.from_dict({
        "structure_model": {"model_name": "set_T_top_n_top"},
        "mode": "adaptive_transport",
        "formation_model": {"model_name": "martin_scaling"},
    })
    params = pedestal.build_runtime_params(t=0.0)
    self.assertTrue(math.isinf(float(params.chi_max)))
    self.assertGreater(float(params.chi_max), 0.0)
    self.assertTrue(math.isinf(float(params.D_e_max)))
    self.assertGreater(float(params.D_e_max), 0.0)

  @parameterized.named_parameters(
      ("equal_bounds", 2.0, 2.0, "V_heat_max must be greater than V_heat_min"),
      ("inverted_bounds", 5.0, -5.0, "V_heat_max must be greater than"),
      (
          "time_varying_crossing",
          {0.0: -5.0, 1.0: 5.0},
          {0.0: 5.0, 1.0: 2.0},
          "V_heat_max must be greater than V_heat_min",
      ),
      (
          "mismatched_interpolation_mode",
          ({0.0: -5.0, 1.0: -2.0}, "step"),
          ({0.0: 5.0, 1.0: 2.0}, "piecewise_linear"),
          "same interpolation mode",
      ),
  )
  def test_v_heat_bounds_invalid_raises(
      self, v_heat_min, v_heat_max, expected_error
  ):
    with self.assertRaisesRegex(pydantic.ValidationError, expected_error):
      config.PedestalConfig.from_dict({
          "V_heat_min": v_heat_min,
          "V_heat_max": v_heat_max,
      })

  def test_v_heat_bounds_valid_time_varying(self):
    pedestal = config.PedestalConfig.from_dict({
        "V_heat_min": {0.0: -5.0, 1.0: -2.0},
        "V_heat_max": {0.0: 5.0, 1.0: 3.0},
    })
    params = pedestal.build_runtime_params(t=1.0)
    self.assertEqual(float(params.V_heat_min), -2.0)
    self.assertEqual(float(params.V_heat_max), 3.0)


if __name__ == "__main__":
  absltest.main()
