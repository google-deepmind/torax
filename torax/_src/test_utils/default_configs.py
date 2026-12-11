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
"""Default configs for testing."""
from typing import Any, Literal


def get_default_config_dict() -> dict[str, Any]:
  return {
      'profile_conditions': {
          'I_p': 15e6,
          'I_p_source': 'profile_conditions',
          'psi_source': 'j',
      },
      'plasma_composition': {},
      'numerics': {},
      'geometry': {'model_name': 'circular', 'n_rho': 4},
      'sources': {},
      'solver': {},
      'transport': {},
      'pedestal': {},
  }


def get_fast_sim_config_dict(
    *,
    geometry: Literal['circular', 'chease'] = 'circular',
    n_rho: int = 6,
    dt: float = 0.1,
    t_final: float = 0.2,
) -> dict[str, Any]:
  """Returns a minimal, fast-compiling config dict for simulation tests.

  Uses prescribed transport, a linear solver, generic heating, and fixed
  timesteps with ``allow_backtracking=False`` so JAX does not trace
  ``_adaptive_step`` alongside ``_fixed_step``. Callers should override only
  the subsystem fields under test before calling ``ToraxConfig.from_dict``.

  Args:
    geometry: Equilibrium geometry model (``'circular'`` or ``'chease'``).
    n_rho: Number of radial grid cells.
    dt: Fixed timestep size [s].
    t_final: Simulation end time [s].

  Returns:
    Mutable TORAX configuration dictionary ready for ``ToraxConfig.from_dict``.
  """
  if geometry == 'chease':
    geometry_cfg: dict[str, Any] = {
        'model_name': 'chease',
        'geometry_file': 'iterhybrid.mat2cols',
        'n_rho': n_rho,
    }
  elif geometry == 'circular':
    geometry_cfg = {
        'model_name': 'circular',
        'n_rho': n_rho,
    }
  else:
    raise ValueError(
        f"Unsupported geometry {geometry!r}; expected 'circular' or 'chease'."
    )

  config_dict = get_default_config_dict()
  config_dict['geometry'] = geometry_cfg
  config_dict['profile_conditions'].update({
      'T_i': {0.0: {0.0: 15.0, 1.0: 0.2}},
      'T_e': {0.0: {0.0: 15.0, 1.0: 0.2}},
      'n_e': {0.0: {0.0: 1.0e20, 1.0: 0.3e20}},
      'n_e_right_bc': 0.3e20,
      'n_e_bar_is_f_GW': False,
      'n_e_right_bc_is_f_GW': False,
      'normalize_n_e': False,
  })
  config_dict['sources'] = {
      'generic_heat': {
          'P_total': 50.0e6,
          'gaussian_width': 0.25,
          'gaussian_location': 0.0,
      },
  }
  config_dict['transport'] = {
      'core_transport_models': {
          'prescribed': {'model_name': 'prescribed'},
      },
  }
  config_dict['solver'] = {
      'solver_type': 'linear',
  }
  config_dict['time_step_calculator'] = {
      'calculator_type': 'fixed',
      't_initial': 0.0,
      't_final': t_final,
      'dt': dt,
      'allow_backtracking': False,
  }
  return config_dict
