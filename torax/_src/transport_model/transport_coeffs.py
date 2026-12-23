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

"""Transport coefficient data structures."""

from collections.abc import Mapping, Sequence
import dataclasses
from typing import Self

import jax
from jax import numpy as jnp
from torax._src import array_typing
from torax._src.geometry import geometry
from torax._src.output_tools import output_grid_context
from torax._src.output_tools import output_keys
import xarray as xr


def _sum_optional_channels(
    channels: Sequence[array_typing.FloatVectorFace | None],
) -> array_typing.FloatVectorFace | None:
  """Sums optional transport channels, returning None if all are None."""
  present = [c for c in channels if c is not None]
  if not present:
    return None
  return sum(present[1:], present[0])


# pylint: disable=invalid-name
@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class TransportCoeffs:
  """Base transport coefficients on the face grid.

  Individual component transport models may leave `v_heat_face_ion` and
  `v_heat_face_el` as `None` when they do not split heat flux into a convective
  channel. `TransportCoeffs.zeros()`, `TransportModel._combine()`,
  `NeoclassicalTransportModel`, and `QualikizTransportModel` (whose
  `jax.pure_callback` wrapper requires a matching result PyTree shape) always
  materialize zero arrays for absent `v_heat` channels so combined
  `CoreTransport` maintains a uniform PyTree structure across time steps.

  Attributes:
    chi_face_ion: Ion heat conductivity, on the face grid [m^2/s].
    chi_face_el: Electron heat conductivity, on the face grid [m^2/s].
    d_face_el: Diffusivity of electron density, on the face grid [m^2/s].
    v_face_el: Convection strength of electron density, on the face grid [m/s].
    v_heat_face_ion: Optional convective heat transport velocity for ions, on
      the face grid [m/s], defined such that convective heat flux = n_i *
      v_heat_face_ion * T_i.
    v_heat_face_el: Optional convective heat transport velocity for electrons,
      on the face grid [m/s], defined such that convective heat flux = n_e *
      v_heat_face_el * T_e.
  """

  chi_face_ion: array_typing.FloatVectorFace
  chi_face_el: array_typing.FloatVectorFace
  d_face_el: array_typing.FloatVectorFace
  v_face_el: array_typing.FloatVectorFace
  # TODO(b/590388748): In V3, make v_heat_face_ion and v_heat_face_el required
  # non-None arrays and remove _sum_optional_channels and optional-None checks.
  v_heat_face_ion: array_typing.FloatVectorFace | None = None
  v_heat_face_el: array_typing.FloatVectorFace | None = None

  @classmethod
  def zeros(cls, geo: geometry.Geometry) -> Self:
    """Returns a `TransportCoeffs` instance initialized with zeros."""
    zeros = jnp.zeros_like(geo.rho_face_norm)
    return cls(
        chi_face_ion=zeros,
        chi_face_el=zeros,
        d_face_el=zeros,
        v_face_el=zeros,
        v_heat_face_ion=zeros,
        v_heat_face_el=zeros,
    )

  def __add__(self, other: Self) -> Self:
    """Adds two TransportCoeffs channel-by-channel."""
    return self.__class__(
        chi_face_ion=self.chi_face_ion + other.chi_face_ion,
        chi_face_el=self.chi_face_el + other.chi_face_el,
        d_face_el=self.d_face_el + other.d_face_el,
        v_face_el=self.v_face_el + other.v_face_el,
        v_heat_face_ion=_sum_optional_channels(
            (self.v_heat_face_ion, other.v_heat_face_ion)
        ),
        v_heat_face_el=_sum_optional_channels(
            (self.v_heat_face_el, other.v_heat_face_el)
        ),
    )

  def chi_max(self, geo: geometry.Geometry) -> jax.Array:
    """Calculates max effective heat diffusivity across ions and electrons.

    From the normalized heat transport PDE,
    `(3/2) dT/dt ~ (chi * g1 / V'^2) d^2T/drho_norm^2 - (v_heat * g0 / V')
    dT/drho_norm`, where `g1 / V'^2 = <|grad rho_norm|^2>` [m^-2] and
    `g0 / V' = <|grad rho_norm|>` [m^-1] convert physical `chi` [m^2/s] and
    `v_heat` [m/s] into normalized-grid rates [1/s].

    For an explicit 1D central-diffusion + upwind-convection step, the combined
    Courant-Friedrichs-Lewy (CFL) stability condition is
    `(2 * D / drho^2 + |u| / drho) * dt <= 3/2`, i.e.,
    `dt <= (3/4) * drho^2 / D_eff` with `D_eff = D + 0.5 * |u| * drho`. Adding
    `0.5 * |v_heat * g0 / V'| * min(drho_norm)` therefore lets
    `ChiTimeStepCalculator` smoothly recover both the diffusive limit
    (`v_heat = 0`) and the exact convective CFL limit
    `basic_dt = (3/2) * min(drho_norm) / |v_heat * g0 / V'|` (`chi -> 0`).

    Args:
      geo: Geometry of the torus.

    Returns:
      Maximum effective normalized-grid diffusivity [1/s].
    """
    conv_scale = 0.5 * jnp.min(geo.drho_norm) * jnp.abs(geo.g0_over_vpr_face)
    chi_eff_ion = self.chi_face_ion * geo.g1_over_vpr2_face
    chi_eff_el = self.chi_face_el * geo.g1_over_vpr2_face
    if self.v_heat_face_ion is not None:
      chi_eff_ion += jnp.abs(self.v_heat_face_ion) * conv_scale
    if self.v_heat_face_el is not None:
      chi_eff_el += jnp.abs(self.v_heat_face_el) * conv_scale
    return jnp.maximum(jnp.max(chi_eff_ion), jnp.max(chi_eff_el))

  def to_output_dict(
      self,
      context: output_grid_context.OutputGridContext,
  ) -> dict[str, output_grid_context.OutputVar]:
    """Packs time-stacked transport coefficients into xarray-ready variables.

    Args:
      context: Grid context providing time and radial coordinates for shape
        validation and `(dims, data, attrs)` packing.

    Returns:
      Mapping from turbulent transport channel names (`chi_turb_i`,
      `chi_turb_e`, `D_turb_e`, `V_turb_e`, and optional `V_heat_turb_i`,
      `V_heat_turb_e`) to `(dims, data, attrs)` `OutputVar` tuples on
      `('time', 'rho_face_norm')` with shape `(n_time, n_rho_face)`.
    """
    out: dict[str, output_grid_context.OutputVar] = {
        output_keys.CHI_TURB_I: context.pack(
            output_keys.CHI_TURB_I, self.chi_face_ion
        ),
        output_keys.CHI_TURB_E: context.pack(
            output_keys.CHI_TURB_E, self.chi_face_el
        ),
        output_keys.D_TURB_E: context.pack(
            output_keys.D_TURB_E, self.d_face_el
        ),
        output_keys.V_TURB_E: context.pack(
            output_keys.V_TURB_E, self.v_face_el
        ),
    }
    if self.v_heat_face_ion is not None:
      out[output_keys.V_HEAT_TURB_I] = context.pack(
          output_keys.V_HEAT_TURB_I, self.v_heat_face_ion
      )
    if self.v_heat_face_el is not None:
      out[output_keys.V_HEAT_TURB_E] = context.pack(
          output_keys.V_HEAT_TURB_E, self.v_heat_face_el
      )
    return out


def sum_transport_coeffs(*coeffs: TransportCoeffs) -> TransportCoeffs:
  """Sums the standard channels across multiple transport objects."""
  if not coeffs:
    raise ValueError('At least one TransportCoeffs must be provided.')
  # Use the first TransportCoeffs channel array as the initial `start` value
  # for builtin `sum(iterable, start)` to preserve array typing and avoid
  # adding an integer 0 to JAX/NumPy arrays.
  return TransportCoeffs(
      chi_face_ion=sum(
          (c.chi_face_ion for c in coeffs[1:]), coeffs[0].chi_face_ion
      ),
      chi_face_el=sum(
          (c.chi_face_el for c in coeffs[1:]), coeffs[0].chi_face_el
      ),
      d_face_el=sum((c.d_face_el for c in coeffs[1:]), coeffs[0].d_face_el),
      v_face_el=sum((c.v_face_el for c in coeffs[1:]), coeffs[0].v_face_el),
      v_heat_face_ion=_sum_optional_channels(
          [c.v_heat_face_ion for c in coeffs]
      ),
      v_heat_face_el=_sum_optional_channels([c.v_heat_face_el for c in coeffs]),
  )


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class TurbulentTransport:
  """Combined turbulent transport output across all models.

  Combined `core` and `pedestal` coefficients always carry materialized arrays
  for `v_heat_face_ion` and `v_heat_face_el` (zeros when no constituent model
  emits heat convection), whereas individual component outputs in
  `core_components` and `pedestal_components` may leave them as `None`.

  Attributes:
    core: Combined core turbulent transport coefficients (after merge, clipping,
      and smoothing).
    pedestal: Combined pedestal turbulent transport coefficients.
    core_components: Mapping from model name to the TransportCoeffs produced by
      each active core transport model.
    pedestal_components: Mapping from model name to the TransportCoeffs produced
      by each active pedestal transport model.
  """

  core: TransportCoeffs
  pedestal: TransportCoeffs
  core_components: Mapping[str, TransportCoeffs] = dataclasses.field(
      default_factory=dict
  )
  pedestal_components: Mapping[str, TransportCoeffs] = dataclasses.field(
      default_factory=dict
  )

  @property
  def total(self) -> TransportCoeffs:
    """Combined turbulent transport coefficients (core + pedestal)."""
    return self.core + self.pedestal

  @classmethod
  def zeros(cls, geo: geometry.Geometry) -> Self:
    """Returns a `TurbulentTransport` instance initialized with zeros."""
    return cls(
        core=TransportCoeffs.zeros(geo),
        pedestal=TransportCoeffs.zeros(geo),
        core_components={},
        pedestal_components={},
    )

  def to_output_dict(
      self,
      context: output_grid_context.OutputGridContext,
  ) -> dict[str, output_grid_context.OutputVar]:
    """Packs time-stacked turbulent transport into xarray-ready variables.

    Args:
      context: Grid context providing time and radial coordinates for shape
        validation and `(dims, data, attrs)` packing.

    Returns:
      Mapping from combined (`core + pedestal`) turbulent transport channel
      names (`chi_turb_i`, `chi_turb_e`, `d_turb_e`, `v_turb_e`) to
      `(dims, data, attrs)` `OutputVar` tuples on `('time', 'rho_face_norm')`
      with shape `(n_time, n_rho_face)`.
    """
    return self.total.to_output_dict(context)

  def to_xr_datatree(
      self,
      context: output_grid_context.OutputGridContext,
  ) -> xr.DataTree | None:
    """Builds an xr.DataTree of the per-model turbulent transport outputs.

    Args:
      context: Output grid context for building datasets.

    Returns:
      An xr.DataTree of per-model turbulent transport outputs, or None when no
      components are present.
    """
    children = {}
    if self.core_components:
      core_children = {
          model_name: xr.DataTree(
              dataset=context.build_dataset(
                  model_output.to_output_dict(context)
              )
          )
          for model_name, model_output in self.core_components.items()
      }
      children[output_keys.CORE] = xr.DataTree(children=core_children)
    if self.pedestal_components:
      pedestal_children = {
          model_name: xr.DataTree(
              dataset=context.build_dataset(
                  model_output.to_output_dict(context)
              )
          )
          for model_name, model_output in self.pedestal_components.items()
      }
      children[output_keys.PEDESTAL] = xr.DataTree(children=pedestal_children)
    if not children:
      return None
    return xr.DataTree(children=children)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(kw_only=True, frozen=True)
class NeoclassicalTransport(TransportCoeffs):
  """Outputs of a neoclassical transport model on the face grid.

  Attributes:
    v_face_el_ware: Ware pinch velocity [m/s]. Provided for debugging and
      diagnostics; note that this contribution is already included in v_face_el.
  """

  v_face_el_ware: array_typing.FloatVectorFace

  @classmethod
  def zeros(cls, geo: geometry.Geometry) -> Self:
    """Returns a `NeoclassicalTransport` instance initialized with zeros."""
    zeros = jnp.zeros_like(geo.rho_face_norm)
    return cls(
        chi_face_ion=zeros,
        chi_face_el=zeros,
        d_face_el=zeros,
        v_face_el=zeros,
        v_face_el_ware=zeros,
        v_heat_face_ion=zeros,
        v_heat_face_el=zeros,
    )

  def to_output_dict(
      self,
      context: output_grid_context.OutputGridContext,
  ) -> dict[str, output_grid_context.OutputVar]:
    """Packs time-stacked neoclassical transport into xarray-ready variables.

    Args:
      context: Grid context providing time and radial coordinates for shape
        validation and `(dims, data, attrs)` packing.

    Returns:
      Mapping from neoclassical transport channel names (`chi_neo_i`,
      `chi_neo_e`, `D_neo_e`, `V_neo_e`, `V_neo_ware_e`, and optional
      `V_heat_neo_i`, `V_heat_neo_e`) to `(dims, data, attrs)` `OutputVar`
      tuples on `('time', 'rho_face_norm')` with shape `(n_time, n_rho_face)`.
    """
    out: dict[str, output_grid_context.OutputVar] = {
        output_keys.CHI_NEO_I: context.pack(
            output_keys.CHI_NEO_I, self.chi_face_ion
        ),
        output_keys.CHI_NEO_E: context.pack(
            output_keys.CHI_NEO_E, self.chi_face_el
        ),
        output_keys.D_NEO_E: context.pack(output_keys.D_NEO_E, self.d_face_el),
        output_keys.V_NEO_E: context.pack(
            output_keys.V_NEO_E, self.v_face_el - self.v_face_el_ware
        ),
        output_keys.V_NEO_WARE_E: context.pack(
            output_keys.V_NEO_WARE_E, self.v_face_el_ware
        ),
    }
    if self.v_heat_face_ion is not None:
      out[output_keys.V_HEAT_NEO_I] = context.pack(
          output_keys.V_HEAT_NEO_I, self.v_heat_face_ion
      )
    if self.v_heat_face_el is not None:
      out[output_keys.V_HEAT_NEO_E] = context.pack(
          output_keys.V_HEAT_NEO_E, self.v_heat_face_el
      )
    return out


@jax.tree_util.register_dataclass
@dataclasses.dataclass(kw_only=True, frozen=True)
class PereverzevTransport(TransportCoeffs):
  """Outputs of the Pereverzev transport model on the face grid.

  Attributes:
    full_v_heat_face_ion: Full FVM ion heat convection coefficient (`n_i *
      g0_face * v_heat_face_ion`) on the face grid.
    full_v_heat_face_el: Full FVM electron heat convection coefficient (`n_e *
      g0_face * v_heat_face_el`) on the face grid.
  """

  full_v_heat_face_ion: array_typing.FloatVectorFace
  full_v_heat_face_el: array_typing.FloatVectorFace
  @classmethod
  def zeros(cls, geo: geometry.Geometry) -> Self:
    """Raises an error; PereverzevTransport should not be zero-initialized."""
    raise NotImplementedError(
        'PereverzevTransport does not support zeros(); use None when'
        ' Pereverzev transport is disabled.'
    )


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class CoreTransport:
  """Composite coefficients for plasma transport.

  Attributes:
    total: Combined net transport coefficients (turbulent + neoclassical +
      mhd + pereverzev).
    turbulent: Turbulent transport output containing total and per-model
      outputs.
    neoclassical: Neoclassical transport output.
    pereverzev: Pereverzev-Corrigan transport output.
    mhd: Optional additive MHD transport output (e.g. continuous sawteeth).
  """

  total: TransportCoeffs
  turbulent: TurbulentTransport
  neoclassical: NeoclassicalTransport
  pereverzev: PereverzevTransport | None = None
  mhd: TransportCoeffs | None = None

  @classmethod
  def zeros(cls, geo: geometry.Geometry) -> Self:
    """Returns a CoreTransport with all zeros, used for initializing."""
    return cls(
        total=TransportCoeffs.zeros(geo),
        turbulent=TurbulentTransport.zeros(geo),
        neoclassical=NeoclassicalTransport.zeros(geo),
        pereverzev=None,
        mhd=None,
    )

  def to_output_dict(
      self,
      context: output_grid_context.OutputGridContext,
  ) -> dict[str, output_grid_context.OutputVar]:
    """Packs time-stacked core transport outputs into xarray-ready variables.

    Args:
      context: Grid context providing time and radial coordinates for shape
        validation and `(dims, data, attrs)` packing.

    Returns:
      Mapping from turbulent and neoclassical transport channel names
      (`chi_turb_*`, `d_turb_e`, `v_turb_e`, `chi_neo_*`, `d_neo_e`,
      `v_neo_e`, `v_neo_ware_e`) to `(dims, data, attrs)` `OutputVar` tuples
      on `('time', 'rho_face_norm')` with shape `(n_time, n_rho_face)`.
    """
    return {
        **self.turbulent.to_output_dict(context),
        **self.neoclassical.to_output_dict(context),
    }
