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

"""Output of the pedestal model."""

import abc
import dataclasses
from typing import Final, Self

import jax
from jax import numpy as jnp
from torax._src import array_typing
from torax._src import constants
from torax._src import jax_utils
from torax._src import math_utils
from torax._src.core_profiles import core_profiles as core_profiles_lib
from torax._src.geometry import geometry
from torax._src.internal_boundary_conditions import (
    internal_boundary_conditions as internal_boundary_conditions_lib,
)
from torax._src.pedestal_model import (
    runtime_params as pedestal_runtime_params_lib,
)
from torax._src.pedestal_model.structure import pedestal_structure
from torax._src.transport_model import transport_coeffs
from typing_extensions import override

# pylint: disable=invalid-name

# In the Snyder mtanh parameterization, the pedestal top lies at
# ψ_top = 1 - 1.5 * Δ, where Δ is the mtanh pedestal width.
_PEDESTAL_TOP_WIDTH_FACTOR: Final[float] = 1.5


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, eq=False)
class TransportMultipliers:
  """Transport multipliers for the pedestal."""

  chi_e_multiplier: array_typing.FloatScalar
  chi_i_multiplier: array_typing.FloatScalar
  D_e_multiplier: array_typing.FloatScalar
  v_e_multiplier: array_typing.FloatScalar

  @classmethod
  def default(cls):
    return cls(
        chi_e_multiplier=jnp.array(1.0, dtype=jax_utils.get_dtype()),
        chi_i_multiplier=jnp.array(1.0, dtype=jax_utils.get_dtype()),
        D_e_multiplier=jnp.array(1.0, dtype=jax_utils.get_dtype()),
        v_e_multiplier=jnp.array(1.0, dtype=jax_utils.get_dtype()),
    )


def pedestal_face_mask(
    rho_face_norm: array_typing.FloatVectorFace,
    rho_norm_top: array_typing.FloatScalar,
) -> array_typing.BoolVectorFace:
  """Returns the faces at or beyond the pedestal top."""
  return rho_face_norm >= rho_norm_top


def _pedestal_cell_mask(
    rho_face_norm: array_typing.FloatVectorFace,
    rho_norm_top: array_typing.FloatScalar,
) -> array_typing.BoolVectorCell:
  """Returns the cells whose right face is at or beyond the pedestal top."""
  return pedestal_face_mask(rho_face_norm, rho_norm_top)[1:]


def pedestal_ibc_cell_mask(
    geo: geometry.Geometry,
    rho_norm_top: array_typing.FloatScalar,
    pedestal_profile_form: pedestal_runtime_params_lib.PedestalProfileForm,
) -> array_typing.BoolVectorCell:
  """Returns cells constrained by an active IBC pedestal."""
  match pedestal_profile_form:
    case pedestal_runtime_params_lib.PedestalProfileForm.MTANH:
      # A pedestal top at or beyond the LCFS means no pedestal: Δ collapses to
      # eps and would otherwise pin the last cell to a zero-width step.
      return _pedestal_cell_mask(geo.rho_face_norm, rho_norm_top) & (
          rho_norm_top < 1.0
      )
    case pedestal_runtime_params_lib.PedestalProfileForm.SET_AT_TOP:
      # Single-point mask: pin values at the nearest cell to the pedestal top.
      # Non-finite rho_norm_top (such as no_pedestal() = inf) pins no cells.
      rho_norm_top_idx = jnp.argmin(jnp.abs(geo.rho_norm - rho_norm_top))
      return (
          jnp.zeros_like(geo.rho, dtype=bool)
          .at[rho_norm_top_idx]
          .set(jnp.isfinite(rho_norm_top))
      )


def _tanh_internal_boundary_conditions(
    structure: pedestal_structure.PedestalStructure,
    geo: geometry.Geometry,
    core_profiles: core_profiles_lib.CoreProfiles,
) -> internal_boundary_conditions_lib.InternalBoundaryConditions:
  """Compute mtanh-shaped internal boundary conditions.

  The mtanh width Δ is derived from rho_norm_top using the ψ_N(ρ)
  mapping. In the mtanh geometry, the pedestal top is at ψ_top = 1 - 1.5Δ,
  so Δ = (1 - ψ_top) / 1.5.

  The profile is then:
    q(ψ) = q_sep + a₀·[tanh(1) - tanh(2(ψ - ψ_mid)/Δ)]
  where:
    ψ_mid = 1 - Δ/2 (center of the tanh)
    a₀ = (q_top - q_sep) / (tanh(1) + tanh(2))

  Values are applied to the cells given by `_pedestal_cell_mask`, whose right
  face lies at or beyond `rho_norm_top`. Core cells get 0.0, and no cells are
  pinned when `rho_norm_top >= 1`.

  Args:
    structure: Pedestal structure containing values at the pedestal top.
    geo: Geometry object for the grid.
    core_profiles: Core profiles for ψ_N mapping and separatrix values.

  Returns:
    Internal boundary conditions with mtanh-shaped profiles for T_i, T_e, n_e.
  """
  # Get ψ_N at each cell center.
  psi_norm_cell = core_profiles.psi_norm

  # Interpolate ψ_top continuously at rho_norm_top so Δ = (1 - ψ_top)/1.5
  # avoids O(Δρ) cell-snapping steps. Clamp rho_norm_top to the [0, 1]
  # face grid and floor Δ at eps so reverse-mode AD stays finite when
  # rho_norm_top >= 1.0 (e.g. no_pedestal() = inf, where jnp.interp's
  # discarded extrapolation branch would otherwise give inf * 0 gradients).
  rho_top_clamped = jnp.clip(structure.rho_norm_top, 0.0, 1.0)
  psi_top = jnp.interp(
      rho_top_clamped, geo.rho_face_norm, core_profiles.psi_norm_face
  )
  delta = jnp.maximum(
      (1.0 - psi_top) / _PEDESTAL_TOP_WIDTH_FACTOR, constants.CONSTANTS.eps
  )
  psi_mid = 1.0 - delta / 2.0

  # Separatrix values from the rightmost face of core_profiles.
  T_i_sep = core_profiles.kinetic.T_i.right_face_value
  T_e_sep = core_profiles.kinetic.T_e.right_face_value
  n_e_sep = core_profiles.kinetic.n_e.right_face_value

  ped_mask = pedestal_ibc_cell_mask(
      geo=geo,
      rho_norm_top=structure.rho_norm_top,
      pedestal_profile_form=(
          pedestal_runtime_params_lib.PedestalProfileForm.MTANH
      ),
  )

  def _mtanh_profile(val_top, val_sep):
    """Evaluate mtanh for one quantity."""
    tanh1 = jnp.tanh(1.0)
    tanh2 = jnp.tanh(2.0)
    a0 = (val_top - val_sep) / (tanh1 + tanh2)
    profile = val_sep + a0 * (
        tanh1 - jnp.tanh(2.0 * (psi_norm_cell - psi_mid) / delta)
    )
    return jnp.where(ped_mask, profile, 0.0)

  return internal_boundary_conditions_lib.InternalBoundaryConditions(
      T_i=_mtanh_profile(structure.T_i_top, T_i_sep),
      T_e=_mtanh_profile(structure.T_e_top, T_e_sep),
      n_e=_mtanh_profile(structure.n_e_top, n_e_sep),
  )


@dataclasses.dataclass(frozen=True)
class PedestalModelOutput(abc.ABC):
  """Base class for pedestal model output.

  Attributes:
    structure: Geometric structure of the pedestal (temperatures, densities,
      and pedestal-top location).
    confinement_mode: Confinement mode (L_MODE, H_MODE, or transitioning).
  """

  structure: pedestal_structure.PedestalStructure
  # Cast to a JAX array so pytree leaves have weak_type=False and avoid
  # step-1 JIT recompilation of step_fn.
  confinement_mode: (
      pedestal_runtime_params_lib.ConfinementMode | array_typing.IntScalar
  ) = dataclasses.field(
      default_factory=lambda: jnp.asarray(
          pedestal_runtime_params_lib.ConfinementMode.L_MODE,
          dtype=jax_utils.get_int_dtype(),
      )
  )

  @property
  def rho_norm_top(self) -> array_typing.FloatScalar:
    """Normalized radial coordinate of the pedestal top."""
    return self.structure.rho_norm_top

  @property
  def is_active(self) -> array_typing.BoolScalar:
    """Whether the pedestal is active (i.e. not in L-mode)."""
    return (
        self.confinement_mode
        != pedestal_runtime_params_lib.ConfinementMode.L_MODE
    )

  @classmethod
  @abc.abstractmethod
  def empty(
      cls,
      confinement_mode: (
          pedestal_runtime_params_lib.ConfinementMode | array_typing.IntScalar
      ) = pedestal_runtime_params_lib.ConfinementMode.L_MODE,
  ) -> Self:
    """Returns an empty pedestal model output representing no pedestal.

    Args:
      confinement_mode: Confinement mode (default L-mode).

    Returns:
      An empty pedestal model output representing no pedestal.
    """


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class IBCPedestalModelOutput(PedestalModelOutput):
  """Output of a pedestal model using internal boundary conditions."""

  @classmethod
  @override
  def empty(
      cls,
      confinement_mode: (
          pedestal_runtime_params_lib.ConfinementMode | array_typing.IntScalar
      ) = pedestal_runtime_params_lib.ConfinementMode.L_MODE,
  ) -> Self:
    """Returns an empty IBCPedestalModelOutput representing no pedestal.

    Args:
      confinement_mode: Confinement mode (default L-mode).

    Returns:
      A default IBCPedestalModelOutput instance representing no pedestal.
    """
    return cls(
        structure=pedestal_structure.PedestalStructure.no_pedestal(),
        confinement_mode=jnp.asarray(
            confinement_mode, dtype=jax_utils.get_int_dtype()
        ),
    )

  def to_internal_boundary_conditions(
      self,
      geo: geometry.Geometry,
      core_profiles: core_profiles_lib.CoreProfiles | None = None,
      pedestal_profile_form: pedestal_runtime_params_lib.PedestalProfileForm = (
          pedestal_runtime_params_lib.PedestalProfileForm.SET_AT_TOP
      ),
  ) -> internal_boundary_conditions_lib.InternalBoundaryConditions:
    """Converts the pedestal model output to internal boundary conditions.

    Generates a smooth mtanh-shaped profile across the pedestal region when
    `pedestal_profile_form` is `MTANH`, or pins pedestal values at the single
    grid cell nearest to `rho_norm_top` when `SET_AT_TOP`.

    Args:
      geo: Geometry object for the grid.
      core_profiles: Core profiles, needed for ψ_N mapping and separatrix values
        when using mtanh profiles.
      pedestal_profile_form: Controls the shape of the pedestal profile.

    Returns:
      Internal boundary conditions for T_i, T_e, n_e.
    """
    match pedestal_profile_form:
      case pedestal_runtime_params_lib.PedestalProfileForm.MTANH:
        if core_profiles is None:
          raise ValueError(
              'core_profiles must be provided when pedestal_profile_form is'
              ' MTANH.'
          )
        return _tanh_internal_boundary_conditions(
            self.structure, geo, core_profiles
        )
      case pedestal_runtime_params_lib.PedestalProfileForm.SET_AT_TOP:
        pedestal_mask = pedestal_ibc_cell_mask(
            geo=geo,
            rho_norm_top=self.structure.rho_norm_top,
            pedestal_profile_form=pedestal_profile_form,
        )
        return internal_boundary_conditions_lib.InternalBoundaryConditions(
            T_i=jnp.where(pedestal_mask, self.structure.T_i_top, 0.0),
            T_e=jnp.where(pedestal_mask, self.structure.T_e_top, 0.0),
            n_e=jnp.where(pedestal_mask, self.structure.n_e_top, 0.0),
        )


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class AdaptiveTransportPedestalModelOutput(PedestalModelOutput):
  """Output of a pedestal model using adaptive transport multipliers.

  Attributes:
    structure: Geometric structure of the pedestal.
    confinement_mode: Confinement mode (L_MODE, H_MODE, or transitioning).
    transport_multipliers: Multipliers for turbulent transport in the pedestal.
  """

  transport_multipliers: TransportMultipliers = dataclasses.field(
      default_factory=TransportMultipliers.default
  )

  @classmethod
  @override
  def empty(
      cls,
      confinement_mode: (
          pedestal_runtime_params_lib.ConfinementMode | array_typing.IntScalar
      ) = pedestal_runtime_params_lib.ConfinementMode.L_MODE,
  ) -> Self:
    """Returns an empty AdaptiveTransportPedestalModelOutput.

    Args:
      confinement_mode: Confinement mode (default L-mode).

    Returns:
      A default AdaptiveTransportPedestalModelOutput representing no pedestal.
    """
    return cls(
        structure=pedestal_structure.PedestalStructure.no_pedestal(),
        confinement_mode=jnp.asarray(
            confinement_mode, dtype=jax_utils.get_int_dtype()
        ),
        transport_multipliers=TransportMultipliers.default(),
    )

  def modify_core_transport(
      self,
      core_transport: transport_coeffs.CoreTransport,
      geo: geometry.Geometry,
      pedestal_runtime_params: pedestal_runtime_params_lib.RuntimeParams,
  ) -> transport_coeffs.CoreTransport:
    """Modifies core transport coefficients in the pedestal region.

    Scales the turbulent core transport coefficients in the pedestal region by
    the multipliers in the pedestal model output, and applies smoothing across
    the combined (scaled core + pedestal) turbulent transport at the pedestal
    top. Transport coefficients from neoclassical, Pereverzev, and pedestal
    transport models, as well as individual per-model diagnostic outputs, are
    not transformed.

    Args:
      core_transport: The core transport coefficients to modify.
      geo: The geometry of the torus.
      pedestal_runtime_params: The runtime parameters of the pedestal model.

    Returns:
      The modified core transport coefficients.
    """
    # We are using the face grid here, since transport coefficients are
    # applied on the face grid.
    pedestal_active_mask_face = geo.rho_face_norm > self.rho_norm_top

    # TODO(b/573686723): The +/-2 width band spreads the smoothing well into the
    # pedestal at the default width and is strongly resolution dependent.
    smoothing_width = pedestal_runtime_params.pedestal_top_smoothing_width
    smoothing_matrix = math_utils.gaussian_smoothing_matrix(
        geo.rho_face_norm,
        smoothing_width,
        active=(
            jnp.abs(geo.rho_face_norm - self.rho_norm_top)
            < 2.0 * smoothing_width
        ),
    )

    def _scale_channel(
        coeff: array_typing.FloatVectorFace,
        multiplier: array_typing.FloatScalar,
        clip_min: array_typing.FloatScalar | None = None,
        clip_max: array_typing.FloatScalar | None = None,
    ) -> array_typing.FloatVectorFace:
      """Scales and clips a single transport coefficient channel."""
      # If transport suppression is not in effect, perform no scaling (L-mode).
      # If transport suppression is in effect (i.e. H-mode, multiplier != 1.0),
      # then clip before scaling to avoid unrealistic values.
      modified = jnp.where(
          jnp.isclose(multiplier, 1.0),
          coeff,
          jnp.clip(coeff, min=clip_min, max=clip_max) * multiplier,
      )
      # Only modify the coefficients in the pedestal region.
      return jnp.where(pedestal_active_mask_face, modified, coeff)

    core_coeffs = core_transport.turbulent.core
    pedestal_coeffs = core_transport.turbulent.pedestal

    def _scale_V_heat(
        coeff: array_typing.FloatVectorFace | None,
        chi_coeff: array_typing.FloatVectorFace,
        multiplier: array_typing.FloatScalar,
        chi_clip_max: array_typing.FloatScalar,
        V_heat_min: array_typing.FloatScalar,
        V_heat_max: array_typing.FloatScalar,
    ) -> array_typing.FloatVectorFace:
      """Transforms core `V_heat` in the pedestal region."""
      # When transport suppression is active (multiplier != 1.0):
      #   1. Apply chi_max attenuation ratio (chi_clip_max / chi_coeff where
      #      chi_coeff > chi_clip_max) so total heat flux scales consistently
      #      with chi in the diffusive-dominated regime.
      #   2. Clip to [V_heat_min, V_heat_max].
      #   3. Apply the pedestal heat multiplier.
      # (Step 4, pedestal-top smoothing, is applied across all channels below.)
      assert coeff is not None

      # 1. Apply chi_max attenuation ratio (double-where avoids 0 * inf = NaN
      # in JAX reverse-mode AD when chi_coeff == 0 or chi_clip_max == inf).
      exceeds_chi_max = chi_coeff > chi_clip_max
      safe_chi = jnp.where(exceeds_chi_max, chi_coeff, 1.0)
      safe_chi_clip_max = jnp.where(exceeds_chi_max, chi_clip_max, 1.0)
      chi_attenuation_ratio = jnp.where(
          exceeds_chi_max, safe_chi_clip_max / safe_chi, 1.0
      )
      attenuated_V_heat = coeff * chi_attenuation_ratio

      # 2. Clip to [V_heat_min, V_heat_max].
      bounded_V_heat = jnp.clip(
          attenuated_V_heat, min=V_heat_min, max=V_heat_max
      )

      # 3. Apply the pedestal heat multiplier when suppression is active, and
      # restrict modifications to the pedestal region.
      modified = jnp.where(
          jnp.isclose(multiplier, 1.0),
          coeff,
          bounded_V_heat * multiplier,
      )
      return jnp.where(pedestal_active_mask_face, modified, coeff)

    # Scale only core transport.
    scaled_core = dataclasses.replace(
        core_coeffs,
        chi_face_ion=_scale_channel(
            core_coeffs.chi_face_ion,
            self.transport_multipliers.chi_i_multiplier,
            clip_max=pedestal_runtime_params.chi_max,
        ),
        chi_face_el=_scale_channel(
            core_coeffs.chi_face_el,
            self.transport_multipliers.chi_e_multiplier,
            clip_max=pedestal_runtime_params.chi_max,
        ),
        d_face_el=_scale_channel(
            core_coeffs.d_face_el,
            self.transport_multipliers.D_e_multiplier,
            clip_max=pedestal_runtime_params.D_e_max,
        ),
        v_face_el=_scale_channel(
            core_coeffs.v_face_el,
            self.transport_multipliers.v_e_multiplier,
            clip_min=pedestal_runtime_params.V_e_min,
            clip_max=pedestal_runtime_params.V_e_max,
        ),
        v_heat_face_ion=_scale_V_heat(
            core_coeffs.v_heat_face_ion,
            core_coeffs.chi_face_ion,
            self.transport_multipliers.chi_i_multiplier,
            chi_clip_max=pedestal_runtime_params.chi_max,
            V_heat_min=pedestal_runtime_params.V_heat_min,
            V_heat_max=pedestal_runtime_params.V_heat_max,
        ),
        v_heat_face_el=_scale_V_heat(
            core_coeffs.v_heat_face_el,
            core_coeffs.chi_face_el,
            self.transport_multipliers.chi_e_multiplier,
            chi_clip_max=pedestal_runtime_params.chi_max,
            V_heat_min=pedestal_runtime_params.V_heat_min,
            V_heat_max=pedestal_runtime_params.V_heat_max,
        ),
    )

    # Smooth across the combined core and pedestal transport, then subtract the
    # pedestal contribution so that `modified_turbulent.total` (`core +
    # pedestal`) equals the smoothed total while only updating `core` for
    # simplicity.
    def _smooth_combined(
        scaled_core_channel: array_typing.FloatVectorFace,
        ped_channel: array_typing.FloatVectorFace,
    ) -> array_typing.FloatVectorFace:
      combined = scaled_core_channel + ped_channel
      smoothed_total = jnp.dot(smoothing_matrix, combined)
      return smoothed_total - ped_channel

    smoothed_core = jax.tree_util.tree_map(
        _smooth_combined,
        scaled_core,
        pedestal_coeffs,
    )
    modified_turbulent = dataclasses.replace(
        core_transport.turbulent,
        core=smoothed_core,
    )

    # Neoclassical and Pereverzev-Corrigan stabilization transport are not
    # affected by scaling from an ADAPTIVE_TRANSPORT pedestal model.
    # Pereverzev diffusivity (chi_face, d_face) and counter-convection
    # (full_v_heat_face, v_face) must remain exactly balanced so their net flux
    # vanishes at convergence.
    coeffs_to_sum = [modified_turbulent.total, core_transport.neoclassical]
    if core_transport.mhd is not None:
      coeffs_to_sum.append(core_transport.mhd)
    if core_transport.pereverzev is not None:
      coeffs_to_sum.append(core_transport.pereverzev)
    total = transport_coeffs.sum_transport_coeffs(*coeffs_to_sum)
    return transport_coeffs.CoreTransport(
        total=total,
        turbulent=modified_turbulent,
        neoclassical=core_transport.neoclassical,
        pereverzev=core_transport.pereverzev,
        mhd=core_transport.mhd,
    )
