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

"""Continuous (differentiable) sawtooth models for TORAX.

Replaces impulsive sawtooth crashes with smooth, state-dependent terms inside
the standard 1D poloidal flux and kinetic transport PDEs, enabling end-to-end
differentiability (`jax.grad`), stationary-state solves, and coarse-timestep
pulse optimization.

Physics references:
- Anomalous resistivity:
  - Pereverzev & Yushmanov, "ASTRA: Automated System for Transport Analysis in
    a Tokamak", IPP Report 5/98 (2002).
  - Geelen et al., Plasma Phys. Control. Fusion 57, 125008 (2015), Eq. 16.
- Flux-pumping magnetic diffusivity:
  - Jardin, Ferraro & Krebs, Phys. Rev. Lett. 115, 215001 (2015).
  - Krebs et al., Phys. Plasmas 24, 102511 (2017).
  - Piovesan et al., Nucl. Fusion 57, 076014 (2017).
  - Jardin, Krebs & Ferraro, Phys. Plasmas 27, 032509 (2020).
- Kinetic sawtooth mixing radius:
  - Kadomtsev, Sov. J. Plasma Phys. 1, 389 (1975).
  - Porcelli et al., Plasma Phys. Control. Fusion 38, 2163 (1996).
"""

# pylint: disable=invalid-name

import abc
import dataclasses
from typing import Annotated, Final, Literal

import chex
import jax
from jax import numpy as jnp
import pydantic
from torax._src import array_typing
from torax._src import static_dataclass
from torax._src.core_profiles import core_profiles as core_profiles_lib
from torax._src.geometry import geometry
from torax._src.mhd.sawtooth import runtime_params as sawtooth_runtime_params
from torax._src.output_tools import output_grid_context
from torax._src.output_tools import output_keys
from torax._src.torax_pydantic import torax_pydantic
from torax._src.transport_model import transport_coeffs

# Number of radial quadrature points for integrating the smoothed Heaviside
# q_driven < q_target step function on a linearly interpolated grid, preventing
# coarse-grid jax.grad staircasing across face boundaries.
_Q_SURFACE_QUADRATURE_POINTS: Final[int] = 200

# Sharpening factor narrowing the smoothed Heaviside sigmoid width to
# q_width / _Q_STEP_SHARPENING so low-shear cores with q_driven slightly above
# q_target (e.g. q_driven = 1.05 at q_width = 0.02) remain gated off (< 1e-4
# leakage) instead of leaking ~30% at the unsharpened clamping width.
_Q_STEP_SHARPENING: Final[float] = 4.0


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class ContinuousSawtoothOutputs:
  """Outputs evaluated by a `ContinuousSawtoothModel` on each PDE evaluation.

  Subclasses add model-specific poloidal-flux modifiers and override
  `to_output_dict` to export them under `/auxiliary/sawtooth`.

  Attributes:
    transport: Additive 4-channel MHD transport coefficients on the face grid
      (`v_face_el` is zero).
    psi_diffusivity_multiplier_face: Optional face-grid multiplier applied to
      poloidal flux diffusion (`d_face_psi`) [dimensionless]. `None` unless a
      sub-model scales poloidal flux diffusivity.
  """

  transport: transport_coeffs.TransportCoeffs
  psi_diffusivity_multiplier_face: array_typing.FloatVectorFace | None = None

  def apply_to_conductivity(
      self, conductivity: core_profiles_lib.Conductivity
  ) -> core_profiles_lib.Conductivity:
    """Returns conductivity modified by this closure (identity by default)."""
    return conductivity

  def to_output_dict(
      self,
      context: output_grid_context.OutputGridContext,
  ) -> dict[str, output_grid_context.OutputVar]:
    """Packs time-stacked continuous sawtooth diagnostics."""
    return {
        output_keys.CHI_SAWTOOTH_I: context.pack(
            output_keys.CHI_SAWTOOTH_I, self.transport.chi_face_ion
        ),
        output_keys.CHI_SAWTOOTH_E: context.pack(
            output_keys.CHI_SAWTOOTH_E, self.transport.chi_face_el
        ),
        output_keys.D_SAWTOOTH_E: context.pack(
            output_keys.D_SAWTOOTH_E, self.transport.d_face_el
        ),
    }


def softplus_q_multiplier(
    q: array_typing.FloatVector,
    q_target: array_typing.FloatScalar,
    q_width: array_typing.FloatScalar,
    q_clamping_gain: array_typing.FloatScalar,
) -> jax.Array:
  """Returns smooth unbounded multiplier 1 + g * max_smooth(0, q_target - q).

  Approximates the piecewise-linear ramp `1 + g * max(0, q_target - q)` with a
  C-infinity softplus. Unlike a bounded sigmoid/tanh cap, this grows without
  saturation in hot high-conductivity or strongly driven cores while relaxing
  exponentially to 1 for `q > q_target`.

  Args:
    q: Safety factor profile [dimensionless].
    q_target: Target safety factor below which clamping activates.
    q_width: Smooth transition width in safety factor.
    q_clamping_gain: Slope multiplying the softplus activation.

  Returns:
    Smooth dimensionless multiplier >= 1 with the same shape as `q`.
  """
  # softplus(x) = log(1 + exp(x)), so q_width * softplus((q_target - q)/q_width)
  # approaches max(0, q_target - q) with corner value q_width * ln(2).
  return jnp.asarray(
      1.0
      + q_clamping_gain * q_width * jax.nn.softplus((q_target - q) / q_width)
  )


def compute_smooth_kinetic_transport(
    runtime_params: sawtooth_runtime_params.ContinuousSawtoothRuntimeParams,
    geo: geometry.Geometry,
    q_face: array_typing.FloatVectorFace,
    q_clamping_multiplier_face: jax.Array,
) -> transport_coeffs.TransportCoeffs:
  """Computes smooth kinetic mixing transport anchored to q = q_target.

  Constructs a smooth radial mixing envelope `E(rho_norm) in [0, 1]` and scales
  `chi_i_sawtooth`, `chi_e_sawtooth`, and `D_e_sawtooth` by `E` (with zero
  particle pinch) in three steps:

  1. Infer the unregulated safety factor `q_driven = q / M(q)`, where
     `M(q) = q_clamping_multiplier_face >= 1` is the smooth current-clamping
     multiplier from `softplus_q_multiplier`:
     Because current clamping pins the evolved `q` close to `q_target`,
     measuring the mixing radius directly from the clamped `q` would cause
     `rho_norm_q1` to shrink toward zero as `q_clamping_gain` increases,
     coupling kinetic confinement to a numerical clamping gain instead of the
     underlying current drive. Dividing by `M(q)` recovers the safety factor
     that would exist without clamping (exact locally in steady state for
     `anomalous_psi_diffusion`, approximate for `anomalous_resistivity`), so
     `rho_norm_q1` stays nearly invariant to `q_clamping_gain`.
  2. Estimate the `q_driven < q_target` core radius `rho_norm_q1` via a
     smoothed Heaviside integral:
     For a monotonic profile crossing `q_target`,
     `rho_norm_q1 = integral_0^1 H(q_target - q_driven(rho_norm)) d(rho_norm)`,
     where `H` is the Heaviside step function. Replacing `H` with
     `sigmoid(_Q_STEP_SHARPENING * (q_target - q_driven) / q_width)` and
     integrating on `_Q_SURFACE_QUADRATURE_POINTS` linearly interpolated radial
     points makes `rho_norm_q1` C-infinity smooth, avoids coarse-grid `jax.grad`
     staircasing, and eliminates discontinuous jumps when
     `q_face[0] == q_face[1]` crosses `q_target` on axis or when an off-axis
     minimum dips below `q_target`. The sharpening factor narrows the sigmoid
     width to `q_width / 4` so low-shear cores with `q_driven` slightly above
     `q_target` remain gated off.
  3. Build the radial mixing plateau `E(rho_norm)` out to
     `rho_norm_mix = mixing_radius_multiplier * rho_norm_q1`:
     `E(rho_norm) = tanh(rho_norm_mix / w) * sigmoid((rho_norm_mix -
     rho_norm) / w)`, where `w = mixing_width`. A bare radial sigmoid equals
     0.5 on axis even when `rho_norm_mix -> 0` (no `q = q_target` surface);
     multiplying by the scalar factor `tanh(rho_norm_mix / w)` smoothly gates
     `E -> 0` as `rho_norm_mix -> 0` while saturating near 1 for
     `rho_norm_mix >= 2 * w`.

  See `docs/physics_models/mhd.rst` for derivations and further physics context.

  Args:
    runtime_params: Continuous sawtooth runtime parameters.
    geo: Magnetic geometry.
    q_face: Safety factor profile on the face grid [dimensionless].
    q_clamping_multiplier_face: Smooth current-clamping multiplier `M(q)` on the
      face grid [dimensionless].

  Returns:
    Additive MHD `TransportCoeffs` on the face grid with zero particle pinch.
  """
  # 1. Infer the unregulated safety factor `q_driven = q / M(q)` so the mixing
  # zone tracks the underlying current drive rather than `q_clamping_gain`.
  q_driven_face = q_face / q_clamping_multiplier_face

  # 2. Integrate the smoothed Heaviside step function
  # H(q_target - q_driven(rho_norm)) on a fine interpolated radial grid so
  # `rho_norm_q1` is C-infinity across axis and off-axis crossings without
  # coarse-grid `jax.grad` staircasing.
  rho_fine = jnp.linspace(
      0.0, 1.0, _Q_SURFACE_QUADRATURE_POINTS, dtype=q_face.dtype
  )
  q_driven_fine = jnp.interp(rho_fine, geo.rho_face_norm, q_driven_face)
  u_fine = (
      _Q_STEP_SHARPENING
      * (runtime_params.q_target - q_driven_fine)
      / runtime_params.q_width
  )
  rho_norm_q1 = jnp.trapezoid(jax.nn.sigmoid(u_fine), rho_fine)

  # 3. Build the smooth radial plateau `E(rho_norm)` out to `rho_norm_mix`,
  # gated to 0 by `tanh(rho_norm_mix / w)` as `rho_norm_mix -> 0`.
  rho_norm_mix = runtime_params.mixing_radius_multiplier * rho_norm_q1
  envelope = jnp.tanh(
      rho_norm_mix / runtime_params.mixing_width
  ) * jax.nn.sigmoid(
      (rho_norm_mix - geo.rho_face_norm) / runtime_params.mixing_width
  )
  return transport_coeffs.TransportCoeffs(
      chi_face_ion=runtime_params.chi_i_sawtooth * envelope,
      chi_face_el=runtime_params.chi_e_sawtooth * envelope,
      d_face_el=runtime_params.D_e_sawtooth * envelope,
      v_face_el=jnp.zeros_like(q_face),
  )


@dataclasses.dataclass(frozen=True, eq=False)
class ContinuousSawtoothModel(static_dataclass.StaticDataclass, abc.ABC):
  """Abstract base class for smooth continuous sawtooth models."""

  @abc.abstractmethod
  def __call__(
      self,
      runtime_params: sawtooth_runtime_params.ContinuousSawtoothRuntimeParams,
      geo: geometry.Geometry,
      q_face: array_typing.FloatVectorFace,
      *,
      evolve_current: bool = True,
  ) -> ContinuousSawtoothOutputs:
    """Evaluates smooth continuous sawtooth PDE modifiers.

    Args:
      runtime_params: Continuous sawtooth runtime parameters.
      geo: Magnetic geometry.
      q_face: Safety factor profile on the face grid [dimensionless].
      evolve_current: Whether the poloidal-flux PDE is evolved. When `False`
        (interpretive runs with prescribed `psi`), current-diffusion modifiers
        reduce to identity while kinetic mixing transport remains active.

    Returns:
      `ContinuousSawtoothOutputs` containing MHD transport coefficients and
      active poloidal-flux PDE modifiers.
    """


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class AnomalousResistivityOutputs(ContinuousSawtoothOutputs):
  """Outputs evaluated by `AnomalousResistivityModel`.

  Attributes:
    sigma_multiplier_cell: Cell-grid multiplier applied to neoclassical parallel
      conductivity (`sigma_eff / sigma_neo`) [dimensionless].
    sigma_multiplier_face: Face-grid multiplier applied to neoclassical parallel
      conductivity [dimensionless].
  """

  sigma_multiplier_cell: array_typing.FloatVectorCell
  sigma_multiplier_face: array_typing.FloatVectorFace

  def apply_to_conductivity(
      self, conductivity: core_profiles_lib.Conductivity
  ) -> core_profiles_lib.Conductivity:
    return dataclasses.replace(
        conductivity,
        sigma=conductivity.sigma * self.sigma_multiplier_cell,
        sigma_face=conductivity.sigma_face * self.sigma_multiplier_face,
    )

  def to_output_dict(
      self,
      context: output_grid_context.OutputGridContext,
  ) -> dict[str, output_grid_context.OutputVar]:
    return super().to_output_dict(context) | {
        output_keys.SIGMA_MULTIPLIER: context.pack(
            output_keys.SIGMA_MULTIPLIER,
            output_grid_context.extend_cell_grid_to_boundaries(
                self.sigma_multiplier_cell, self.sigma_multiplier_face
            ),
        ),
    }


@dataclasses.dataclass(frozen=True, eq=False)
class AnomalousResistivityModel(ContinuousSawtoothModel):
  """Continuous sawtooth model scaling conductivity in the q < q_target core."""

  def __call__(
      self,
      runtime_params: sawtooth_runtime_params.ContinuousSawtoothRuntimeParams,
      geo: geometry.Geometry,
      q_face: array_typing.FloatVectorFace,
      *,
      evolve_current: bool = True,
  ) -> AnomalousResistivityOutputs:
    q_cell = 0.5 * (q_face[:-1] + q_face[1:])
    if not evolve_current:
      q_clamping_multiplier_face = jnp.ones_like(q_face)
      sigma_multiplier_cell = jnp.ones_like(q_cell)
      sigma_multiplier_face = jnp.ones_like(q_face)
    else:
      # Divide neoclassical conductivity by M(q) >= 1 inside the q < q_target
      # core (Geelen et al. 2015, Eq. 16; Pereverzev & Yushmanov 2002).
      q_clamping_multiplier_face = softplus_q_multiplier(
          q_face,
          runtime_params.q_target,
          runtime_params.q_width,
          runtime_params.q_clamping_gain,
      )
      q_clamping_multiplier_cell = softplus_q_multiplier(
          q_cell,
          runtime_params.q_target,
          runtime_params.q_width,
          runtime_params.q_clamping_gain,
      )
      sigma_multiplier_cell = 1.0 / q_clamping_multiplier_cell
      sigma_multiplier_face = 1.0 / q_clamping_multiplier_face

    transport = compute_smooth_kinetic_transport(
        runtime_params, geo, q_face, q_clamping_multiplier_face
    )
    return AnomalousResistivityOutputs(
        transport=transport,
        sigma_multiplier_cell=sigma_multiplier_cell,
        sigma_multiplier_face=sigma_multiplier_face,
    )


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class AnomalousPsiDiffusionOutputs(ContinuousSawtoothOutputs):
  """Outputs evaluated by `AnomalousPsiDiffusionModel`.

  Attributes:
    psi_diffusivity_multiplier_face: Face-grid multiplier applied to poloidal
      flux diffusion (`d_face_psi`) [dimensionless].
  """

  psi_diffusivity_multiplier_face: array_typing.FloatVectorFace

  def to_output_dict(
      self,
      context: output_grid_context.OutputGridContext,
  ) -> dict[str, output_grid_context.OutputVar]:
    return super().to_output_dict(context) | {
        output_keys.PSI_DIFFUSIVITY_MULTIPLIER: context.pack(
            output_keys.PSI_DIFFUSIVITY_MULTIPLIER,
            self.psi_diffusivity_multiplier_face,
        ),
    }


@dataclasses.dataclass(frozen=True, eq=False)
class AnomalousPsiDiffusionModel(ContinuousSawtoothModel):
  """Continuous sawtooth model scaling poloidal-flux diffusivity in the core."""

  def __call__(
      self,
      runtime_params: sawtooth_runtime_params.ContinuousSawtoothRuntimeParams,
      geo: geometry.Geometry,
      q_face: array_typing.FloatVectorFace,
      *,
      evolve_current: bool = True,
  ) -> AnomalousPsiDiffusionOutputs:
    if not evolve_current:
      q_clamping_multiplier_face = jnp.ones_like(q_face)
      psi_diffusivity_multiplier_face = jnp.ones_like(q_face)
    else:
      # Enhanced poloidal-flux diffusivity on `d_face_psi` (phenomenological
      # core current redistribution inspired by Jardin et al. 2015, 2020;
      # Krebs et al. 2017; Piovesan et al. 2017). OhmicHeatSource uses the
      # inductive loop voltage `psidot` with `<j_tot.B>` reconstructed from
      # `psidot_collisional` (`sigma_neo * E_coll = j_tot - j_ni`) and the
      # Ware pinch uses the inductive `psidot`; activation is q-gated only
      # (no beta_p onset threshold). Pin the LCFS face multiplier to 1.0 so
      # softplus tails at very low q_edge cannot perturb the LCFS I_p
      # boundary flux.
      q_clamping_multiplier_face = softplus_q_multiplier(
          q_face,
          runtime_params.q_target,
          runtime_params.q_width,
          runtime_params.q_clamping_gain,
      )
      psi_diffusivity_multiplier_face = q_clamping_multiplier_face.at[-1].set(
          1.0
      )

    transport = compute_smooth_kinetic_transport(
        runtime_params, geo, q_face, q_clamping_multiplier_face
    )
    return AnomalousPsiDiffusionOutputs(
        transport=transport,
        psi_diffusivity_multiplier_face=psi_diffusivity_multiplier_face,
    )


class ContinuousSawtoothModelConfigBase(torax_pydantic.ConfigBase, abc.ABC):
  """Abstract base Pydantic config for continuous sawtooth sub-models.

  Using `newton_raphson` is recommended for stiff clamping (`q_clamping_gain`
  high or coarse timesteps), as undamped Picard iterations in the linear solver
  can oscillate around $q$ = `q_target`. At $q$ = `q_target`, the softplus
  multiplier is `M(q_target) = 1 + q_clamping_gain * q_width * ln(2)`, so
  corner leakage pushes $q$ above `q_target` whenever the unregulated safety
  factor satisfies `q_driven > q_target / M(q_target)` (keep
  `q_clamping_gain * q_width * ln(2)` small to minimize overshoot).

  Attributes:
    q_target: Target safety factor threshold below which continuous MHD
      regulation activates [dimensionless].
    q_width: Smooth transition width in safety factor for the softplus
      activation [dimensionless].
    q_clamping_gain: Stiffness gain multiplying the normalized softplus
      activation in the $psi$ equation [dimensionless].
    chi_e_sawtooth: Additive core electron heat diffusivity $chi$ inside the
      mixing zone [m^2/s]. Required (no default, as suitable values are strongly
      regime-dependent; pass `0.0` to disable electron heat mixing).
    chi_i_sawtooth: Additive core ion heat diffusivity $chi$ inside the mixing
      zone [m^2/s]. Required (no default; pass `0.0` to disable ion heat
      mixing).
    D_e_sawtooth: Additive core electron particle diffusivity $D_e$ inside the
      mixing zone [m^2/s]. Required (no default; pass `0.0` to disable particle
      mixing).
    mixing_radius_multiplier: Ratio of $rho_norm_mix$ to $rho_norm_q1$ defining
      the smooth kinetic mixing zone [dimensionless]. Required (no default).
    mixing_width: Radial transition width of the smooth kinetic mixing envelope
      [$rho_norm$].
  """

  q_target: torax_pydantic.PositiveTimeVaryingScalar = (
      torax_pydantic.ValidatedDefault(1.0)
  )
  q_width: torax_pydantic.PositiveTimeVaryingScalar = (
      torax_pydantic.ValidatedDefault(0.02)
  )
  q_clamping_gain: torax_pydantic.NonNegativeTimeVaryingScalar = (
      torax_pydantic.ValidatedDefault(15.0)
  )
  chi_e_sawtooth: torax_pydantic.NonNegativeTimeVaryingScalar
  chi_i_sawtooth: torax_pydantic.NonNegativeTimeVaryingScalar
  D_e_sawtooth: torax_pydantic.NonNegativeTimeVaryingScalar
  mixing_radius_multiplier: torax_pydantic.PositiveTimeVaryingScalar
  mixing_width: torax_pydantic.PositiveTimeVaryingScalar = (
      torax_pydantic.ValidatedDefault(0.05)
  )

  @abc.abstractmethod
  def build_model(self) -> ContinuousSawtoothModel:
    """Builds and returns the continuous sawtooth model."""

  def build_runtime_params(
      self, t: chex.Numeric
  ) -> sawtooth_runtime_params.ContinuousSawtoothRuntimeParams:
    """Builds and returns runtime params evaluated at time `t` [s]."""
    return sawtooth_runtime_params.ContinuousSawtoothRuntimeParams(
        q_target=self.q_target.get_value(t),
        q_width=self.q_width.get_value(t),
        q_clamping_gain=self.q_clamping_gain.get_value(t),
        chi_e_sawtooth=self.chi_e_sawtooth.get_value(t),
        chi_i_sawtooth=self.chi_i_sawtooth.get_value(t),
        D_e_sawtooth=self.D_e_sawtooth.get_value(t),
        mixing_radius_multiplier=self.mixing_radius_multiplier.get_value(t),
        mixing_width=self.mixing_width.get_value(t),
    )


class AnomalousPsiDiffusionConfig(ContinuousSawtoothModelConfigBase):
  """Pydantic config for the anomalous psi-diffusion continuous sawtooth model.

  Multiplies `d_face_psi` by `M(q)` (pinned to 1 at the LCFS) to redistribute
  current locally around `q = q_target`, handle on-axis non-inductive current
  drive, and preserve neoclassical conductivity. Setting kinetic diffusivities
  to `0.0` provides a phenomenological proxy for sawtooth-free hybrid flux
  pumping. Activation is `q`-gated only (no poloidal beta onset threshold).

  Attributes:
    model_name: Continuous sawtooth model name, set to
      `'anomalous_psi_diffusion'`.
  """

  model_name: Annotated[
      Literal['anomalous_psi_diffusion'], torax_pydantic.JAX_STATIC
  ] = 'anomalous_psi_diffusion'

  def build_model(self) -> AnomalousPsiDiffusionModel:
    return AnomalousPsiDiffusionModel()


class AnomalousResistivityConfig(ContinuousSawtoothModelConfigBase):
  """Pydantic config for the anomalous-resistivity continuous sawtooth model.

  Scales neoclassical conductivity as `sigma_eff = sigma_neo / M(q)` inside
  the `q < q_target` core (Pereverzev & Yushmanov 2002; Geelen et al. 2015,
  Eq. 16), increasing core resistive volt-second consumption. Because it scales
  only Ohmic current, it cannot clamp `q` when non-inductive current alone
  drives `q < q_target` (use `anomalous_psi_diffusion` in that regime).

  Attributes:
    model_name: Continuous sawtooth model name, set to
      `'anomalous_resistivity'`.
  """

  model_name: Annotated[
      Literal['anomalous_resistivity'], torax_pydantic.JAX_STATIC
  ] = 'anomalous_resistivity'

  def build_model(self) -> AnomalousResistivityModel:
    return AnomalousResistivityModel()


class ContinuousSawtoothConfig(torax_pydantic.ConfigBase):
  """Pydantic config for the continuous (differentiable) sawtooth formulation.

  Injects smooth, state-dependent terms directly into the standard poloidal flux
  and kinetic transport PDEs so simulations remain differentiable (`jax.grad`)
  and support stationary-state solves without discrete crashes.

  Attributes:
    sawtooth_type: Sawtooth formulation type, set to `'continuous'`.
    model: Configuration for the continuous sawtooth model
      (`'anomalous_psi_diffusion'` or `'anomalous_resistivity'`, discriminated
      on `model_name`).
  """

  sawtooth_type: Annotated[Literal['continuous'], torax_pydantic.JAX_STATIC] = (
      'continuous'
  )
  model: AnomalousPsiDiffusionConfig | AnomalousResistivityConfig = (
      pydantic.Field(discriminator='model_name')
  )

  def build_models(self) -> ContinuousSawtoothModel:
    """Builds and returns the continuous sawtooth model."""
    return self.model.build_model()

  def build_runtime_params(
      self, t: chex.Numeric
  ) -> sawtooth_runtime_params.ContinuousSawtoothRuntimeParams:
    """Builds and returns runtime params evaluated at time `t` [s]."""
    return self.model.build_runtime_params(t)
