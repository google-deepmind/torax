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

"""Fusion heat source for both ion and electron heat equations."""
import dataclasses
from typing import Annotated, ClassVar, Literal
from jax import numpy as jnp
from torax._src import constants
from torax._src.config import runtime_params as runtime_params_lib
from torax._src.core_profiles import solver_profiles as solver_profiles_lib
from torax._src.geometry import geometry
from torax._src.physics import collisions
from torax._src.physics import fusion
from torax._src.sources import base
from torax._src.sources import core_sources
from torax._src.sources import source
from torax._src.sources import source_state as source_state_lib
from torax._src.torax_pydantic import torax_pydantic

# pylint: disable=invalid-name


@dataclasses.dataclass(kw_only=True, frozen=True, eq=False)
class FusionHeatSource(source.Source):
  """Fusion heat source for both ion and electron heat."""

  SOURCE_ID: ClassVar[str] = 'fusion'
  POPULATED_SOURCE_OUTPUTS: ClassVar[
      tuple[core_sources.PopulatedSourceOutput, ...]
  ] = (
      core_sources.PopulatedSourceOutput.POWER_DENSITY_I,
      core_sources.PopulatedSourceOutput.POWER_DENSITY_E,
  )
  PRODUCES_FAST_IONS: ClassVar[bool] = True

  def _get_model_value(
      self,
      runtime_params: runtime_params_lib.RuntimeParams,
      geo: geometry.Geometry,
      solver_profiles: solver_profiles_lib.SolverProfiles,
      source_state: source_state_lib.SourceState,
  ) -> tuple[core_sources.SourceOutput, source_state_lib.SourceState]:
    """Calculates DT fusion heating power with Bosch-Hale (NF 1992).

    Does not modify source_state; returns it unchanged.

    Args:
      runtime_params: Runtime parameters.
      geo: Geometry of the torus.
      solver_profiles: Core plasma profiles.
      source_state: Source state carried over from the previous timestep. Unused
        by this model and returned unchanged.

    Returns:
      A tuple containing:
        - SourceOutput, with the power_density_i and power_density_e profiles
          populated.
        - SourceState for this source.
    """
    del runtime_params, geo
    # Skip the Mikkelsen heating split when D or T is absent.
    main_ion_fractions = solver_profiles.ions.main_ion_fractions
    if not {'D', 'T'}.issubset(main_ion_fractions):
      zeros = jnp.zeros_like(solver_profiles.kinetic.T_i.value)
      return (
          core_sources.SourceOutput(
              power_density_i=zeros, power_density_e=zeros
          ),
          source_state,
      )

    Efus = 17.6 * 1e3 * constants.CONSTANTS.keV_to_J
    DT_rate_density = fusion.calculate_DT_fusion_rate_density(
        T_i=solver_profiles.kinetic.T_i,
        n_i=solver_profiles.kinetic.n_i,
        main_ion_fractions=main_ion_fractions,
    )
    Pfus_cell = Efus * DT_rate_density

    alpha_fraction = 3.5 / 17.6  # fusion power fraction to alpha particles

    # Fractional fusion power ions/electrons.
    birth_energy = 3520  # Birth energy of alpha particles is 3.52MeV.
    alpha_mass = 4.002602
    frac_i = collisions.mikkelsen_fast_ion_heating_fraction(
        birth_energy,
        solver_profiles.kinetic.T_e.value,
        alpha_mass,
    )
    frac_e = 1.0 - frac_i
    Pfus_i = Pfus_cell * frac_i * alpha_fraction
    Pfus_e = Pfus_cell * frac_e * alpha_fraction
    return (
        core_sources.SourceOutput(
            power_density_i=Pfus_i, power_density_e=Pfus_e
        ),
        source_state,
    )


class FusionHeatSourceConfig(base.SourceConfigBase):
  """Configuration for the DT fusion heat source.

  Attributes:
    model_name: Name of the fusion reactivity parameterization (`'bosch_hale'`).
  """

  model_name: Annotated[Literal['bosch_hale'], torax_pydantic.JAX_STATIC] = (
      'bosch_hale'
  )

  def build_source(self) -> FusionHeatSource:
    return FusionHeatSource()
