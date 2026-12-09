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

"""Dataclasses representing runtime parameter inputs to the transport models."""

import dataclasses
from typing import Mapping

import jax
from torax._src import array_typing
from torax._src.transport_model import enums


# pylint: disable=invalid-name
@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class ComponentRuntimeParams:
  """Input params for a component transport model."""

  rho_min: array_typing.FloatScalar
  rho_max: array_typing.FloatScalar
  # TODO(b/590388748): In V3, rename disable_chi_i/disable_chi_e since they
  # disable both diffusive (chi) and convective (v_heat) heat transport.
  disable_chi_i: array_typing.BoolScalar
  disable_chi_e: array_typing.BoolScalar
  disable_D_e: array_typing.BoolScalar
  disable_V_e: array_typing.BoolScalar
  fast_ion_stabilization: array_typing.BoolScalar
  fast_ion_stabilization_model: tuple[tuple[str, str], ...] = jax.tree.static()
  fast_ion_stabilization_multiplier: float
  merge_mode: enums.MergeMode = jax.tree.static()


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class SmoothingZoneParams:
  """Runtime parameters for a radial smoothing zone."""

  rho_min: array_typing.FloatScalar
  rho_max: array_typing.FloatScalar
  smoothing_width: float


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class RuntimeParams:
  """Runtime parameters for the TransportModel."""

  chi_min: float
  chi_max: float
  D_e_min: float
  D_e_max: float
  V_e_min: float
  V_e_max: float
  V_heat_min: float
  V_heat_max: float
  smoothing_width: float
  pedestal_smoothing_width: float
  core_transport_model_params: Mapping[str, ComponentRuntimeParams]
  pedestal_transport_model_params: Mapping[str, ComponentRuntimeParams]
  smoothing_zones: tuple[SmoothingZoneParams, ...]
