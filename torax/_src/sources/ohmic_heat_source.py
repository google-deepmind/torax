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
import jax
import jax.numpy as jnp
from torax._src import array_typing
from torax._src.config import runtime_params as runtime_params_lib
from torax._src.core_profiles import core_profiles as core_profiles_lib
from torax._src.geometry import geometry
from torax._src.output_tools import output_grid_context
from torax._src.output_tools import output_keys
from torax._src.sources import base
from torax._src.sources import core_sources
from torax._src.sources import source as source_lib
from torax._src.sources import source_state as source_state_lib
from torax._src.torax_pydantic import torax_pydantic
import xarray as xr


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class OhmicOutputs:
  """Auxiliary breakdown of Ohmic electron heating power density [W/m^3].

  Attributes:
    p_ohmic_dissipative_e: Collisional Joule dissipation `sigma * <E.B>^2 /
      <B^2>` on the cell grid [W/m^3] (>= 0).
    p_ohmic_non_inductive_e: Signed non-inductive cross term `<E.B> * <j_ni.B> /
      <B^2>` on the cell grid [W/m^3].
    p_ohmic_anomalous_psi_diffusion_e: Continuous sawtooth
      `anomalous_psi_diffusion` and transient-floor adjustment `P_ohm -
      p_ohmic_dissipative_e - p_ohmic_non_inductive_e` on the cell grid [W/m^3].
      Equal to zero unless `anomalous_psi_diffusion` continuous sawteeth are
      active with `evolve_current=True`.
  """

  p_ohmic_dissipative_e: array_typing.FloatVectorCell
  p_ohmic_non_inductive_e: array_typing.FloatVectorCell
  p_ohmic_anomalous_psi_diffusion_e: array_typing.FloatVectorCell

  def to_xr_datatree(
      self,
      context: output_grid_context.OutputGridContext,
  ) -> xr.DataTree:
    """Builds an xr.DataTree of time-stacked Ohmic heating diagnostics."""
    return xr.DataTree(
        dataset=context.build_dataset({
            output_keys.P_OHMIC_DISSIPATIVE_E: context.pack(
                output_keys.P_OHMIC_DISSIPATIVE_E, self.p_ohmic_dissipative_e
            ),
            output_keys.P_OHMIC_NON_INDUCTIVE_E: context.pack(
                output_keys.P_OHMIC_NON_INDUCTIVE_E,
                self.p_ohmic_non_inductive_e,
            ),
            output_keys.P_OHMIC_ANOMALOUS_PSI_DIFFUSION_E: context.pack(
                output_keys.P_OHMIC_ANOMALOUS_PSI_DIFFUSION_E,
                self.p_ohmic_anomalous_psi_diffusion_e,
            ),
        })
    )


def calculate_ohmic_power_components(
    geo: geometry.Geometry,
    core_profiles: core_profiles_lib.CoreProfiles,
    *,
    phi_b_dot: array_typing.FloatScalar,
) -> tuple[array_typing.FloatVectorCell, OhmicOutputs]:
  """Computes total Ohmic electron heating power density and its breakdown."""
  # Inductive parallel electric field from (dpsi/dt)|_Phi (subtracting the
  # Phi_b_dot grid-motion term). See the "Ohmic power" section of
  # docs/physics_models/sources.rst.
  grid_motion_term = (
      geo.rho_norm
      * phi_b_dot
      / (2.0 * geo.Phi_b)
      * core_profiles.poloidal_flux.psi.grad()
  )
  psidot_fixed_phi = core_profiles.psidot.value - grid_motion_term
  E_dot_B = geo.F * geo.g3 / (2.0 * jnp.pi) * psidot_fixed_phi
  sigma = core_profiles.conductivity.sigma
  j_ni_dot_B = (
      jnp.zeros_like(E_dot_B)
      if core_profiles.j_parallel_non_inductive is None
      else core_profiles.j_parallel_non_inductive * geo.B_0
  )
  p_dissipative = sigma * E_dot_B**2 / geo.gm5
  p_non_inductive = E_dot_B * j_ni_dot_B / geo.gm5
  if core_profiles.psidot_from_ampere_law is not None:
    # When d_face_psi is scaled (M != 1, e.g. `anomalous_psi_diffusion`),
    # `psidot` gives the inductive electric field of the generalized Ohm's law
    # while `psidot_from_ampere_law` (M = 1) reconstructs Ampère's law
    # `<j_tot.B>` in the same F * g3 / (2 * pi) metric (reducing identically to
    # the standard branch wherever M = 1, including circular geometry). Enforce
    # the exact M = 1 lower bound -(j_ni.B)^2 / (4*sigma*gm5) so transient
    # negative inductive E_ind from anomalous core psi diffusion cannot drive
    # unphysical cooling collapse in cold q < 1 layers.
    psidot_ampere_fixed_phi = (
        core_profiles.psidot_from_ampere_law.value - grid_motion_term
    )
    E_ampere_dot_B = geo.F * geo.g3 / (2.0 * jnp.pi) * psidot_ampere_fixed_phi
    j_tot_dot_B = sigma * E_ampere_dot_B + j_ni_dot_B
    p_floor = -(j_ni_dot_B**2) / (4.0 * sigma * geo.gm5)
    P_ohm = jnp.maximum(E_dot_B * j_tot_dot_B / geo.gm5, p_floor)
    p_anomalous_psi_diffusion = P_ohm - p_dissipative - p_non_inductive
  else:
    j_tot_dot_B = sigma * E_dot_B + j_ni_dot_B
    P_ohm = E_dot_B * j_tot_dot_B / geo.gm5
    p_anomalous_psi_diffusion = jnp.zeros_like(P_ohm)
  return P_ohm, OhmicOutputs(
      p_ohmic_dissipative_e=p_dissipative,
      p_ohmic_non_inductive_e=p_non_inductive,
      p_ohmic_anomalous_psi_diffusion_e=p_anomalous_psi_diffusion,
  )


@dataclasses.dataclass(kw_only=True, frozen=True, eq=False)
class OhmicHeatSource(source_lib.SourceUsingCoreProfiles):
  """Ohmic heat source for electron heat equation.

  P_ohm = <E . B> * <j_tot . B> / <B^2>, the total electromagnetic work done on
  the parallel plasma current by the inductive electric field. Using the
  flux-surface-averaged parallel Ohm's law
  <j_tot . B> = sigma * <E . B> + <j_ni . B>, this decomposes into the
  non-negative collisional dissipation sigma * <E . B>^2 / <B^2> plus the
  non-inductive cross term <E . B> * <j_ni . B> / <B^2> (which can be negative
  during non-inductive current overdrive, converting wave/beam power into
  poloidal magnetic energy; see Fisch & Karney, Phys. Rev. Lett. 54, 897 (1985),
  Hinton & Hazeltine, Rev. Mod. Phys. 48, 239 (1976), and Pereverzev &
  Yushmanov, ASTRA Report IPP 5/98 (2002), Eq. (44)).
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
    P_ohm, _ = calculate_ohmic_power_components(
        geo=geo,
        core_profiles=core_profiles,
        phi_b_dot=phi_b_dot,
    )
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
