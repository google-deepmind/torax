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

"""Ohmic heat source."""

# pylint: disable=invalid-name

import dataclasses
from typing import Annotated, ClassVar, Literal
import jax.numpy as jnp
from torax._src import array_typing
from torax._src.config import runtime_params as runtime_params_lib
from torax._src.core_profiles import core_profiles as core_profiles_lib
from torax._src.geometry import geometry
from torax._src.sources import base
from torax._src.sources import core_sources
from torax._src.sources import source as source_lib
from torax._src.sources import source_state as source_state_lib
from torax._src.torax_pydantic import torax_pydantic


@dataclasses.dataclass(kw_only=True, frozen=True, eq=False)
class OhmicHeatSource(source_lib.SourceUsingCoreProfiles):
  """Ohmic heat source for electron heat equation.

  P_ohm = sigma * <E . B>^2 / <B^2>, the flux-surface-averaged collisional
  Joule dissipation of the Ohmic (inductive) current. sigma and <E . B> are
  those of the flux-surface-averaged parallel Ohm's law
  <j . B> = sigma * <E . B> + <j_ni . B> solved in the psi equation; see e.g.
  Hinton & Hazeltine, Rev. Mod. Phys. 48, 239 (1976) and Pereverzev &
  Yushmanov, ASTRA Report IPP 5/98 (2002), Eq. (44).
  """

  SOURCE_ID: ClassVar[str] = 'ohmic'
  POPULATED_SOURCE_OUTPUTS: ClassVar[
      tuple[core_sources.PopulatedSourceOutput, ...]
  ] = (core_sources.PopulatedSourceOutput.POWER_DENSITY_E,)

  def _get_model_value(
      self,
      runtime_params: runtime_params_lib.RuntimeParams,
      geo: geometry.Geometry,
      core_profiles: core_profiles_lib.CoreProfiles,
      source_state: source_state_lib.SourceState,
      *,
      phi_b_dot: array_typing.FloatScalar,
  ) -> tuple[core_sources.SourceOutput, source_state_lib.SourceState]:
    """Returns the Ohmic source for electron heat equation.

    Does not modify source_state; returns it unchanged.

    Args:
      runtime_params: Runtime parameters (unused).
      geo: Geometry of the torus.
      core_profiles: Core plasma profiles.
      source_state: Source state carried over from the previous timestep. Unused
        by this model and returned unchanged.
      phi_b_dot: Time derivative of the toroidal magnetic flux at the plasma
        boundary (LCFS) [Wb/s].

    Returns:
      A tuple containing:
        - SourceOutput, with the power_density_e profile populated.
        - SourceState for this source.
    """
    del runtime_params
    # Joule dissipation of the collisional current, P_ohm = sigma <E.B>^2 /
    # <B^2>, with <E.B> from the collisional loop voltage at fixed toroidal flux
    # (`effective_psidot_collisional` equals `psidot` unless
    # `anomalous_psi_diffusion` continuous sawteeth separate the inductive and
    # collisional fields). See the "Ohmic power" section of
    # docs/physics_models.rst.
    psidot_fixed_phi = (
        core_profiles.effective_psidot_collisional.value
        - geo.rho_norm
        * phi_b_dot
        / (2.0 * geo.Phi_b)
        * core_profiles.poloidal_flux.psi.grad()
    )
    E_dot_B = geo.F * geo.g3 / (2.0 * jnp.pi) * psidot_fixed_phi
    P_ohm = core_profiles.conductivity.sigma * E_dot_B**2 / geo.gm5
    return core_sources.SourceOutput(power_density_e=P_ohm), source_state


class OhmicHeatSourceConfig(base.SourceConfigBase):
  """Configuration for the OhmicHeatSource.

  Attributes:
    model_name: Name of the Ohmic heating model (`'standard'`).
  """

  model_name: Annotated[Literal['standard'], torax_pydantic.JAX_STATIC] = (
      'standard'
  )

  def build_source(self) -> OhmicHeatSource:
    return OhmicHeatSource()
