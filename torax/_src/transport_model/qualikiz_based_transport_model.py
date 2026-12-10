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
"""Base class and utils for Qualikiz-based models."""

import dataclasses
import enum
from typing import Annotated

import chex
import jax
from jax import numpy as jnp
import pydantic
from torax._src import array_typing
from torax._src import constants as constants_module
from torax._src import jax_utils
from torax._src.core_profiles import core_profiles as core_profiles_lib
from torax._src.fvm import cell_variable
from torax._src.geometry import geometry
from torax._src.output_tools import output_grid_context
from torax._src.output_tools import output_keys
from torax._src.physics import collisions
from torax._src.physics import formulas
from torax._src.physics import psi_calculations
from torax._src.physics import rotation
from torax._src.torax_pydantic import torax_pydantic
from torax._src.transport_model import component
from torax._src.transport_model import config_base
from torax._src.transport_model import quasilinear_utils
from torax._src.transport_model import runtime_params as transport_runtime_params
from torax._src.transport_model import transport_coeffs


@jax.tree_util.register_dataclass
@dataclasses.dataclass(kw_only=True, frozen=True)
class QualikizTransportModelOutput(transport_coeffs.TransportCoeffs):
  """QuaLiKiz transport coefficients with required sub-mode decompositions.

  Attributes:
    chi_face_ion_itg: ITG contribution for ion heat conductivity [m^2/s].
    chi_face_ion_tem: TEM contribution for ion heat conductivity [m^2/s].
    chi_face_el_itg: ITG contribution for electron heat conductivity [m^2/s].
    chi_face_el_tem: TEM contribution for electron heat conductivity [m^2/s].
    chi_face_el_etg: ETG contribution for electron heat conductivity [m^2/s].
    d_face_el_itg: ITG contribution for electron diffusivity [m^2/s].
    d_face_el_tem: TEM contribution for electron diffusivity [m^2/s].
    v_face_el_itg: ITG contribution for electron convection [m/s].
    v_face_el_tem: TEM contribution for electron convection [m/s].
  """

  chi_face_ion_itg: array_typing.FloatVectorFace
  chi_face_ion_tem: array_typing.FloatVectorFace
  chi_face_el_itg: array_typing.FloatVectorFace
  chi_face_el_tem: array_typing.FloatVectorFace
  chi_face_el_etg: array_typing.FloatVectorFace
  d_face_el_itg: array_typing.FloatVectorFace
  d_face_el_tem: array_typing.FloatVectorFace
  v_face_el_itg: array_typing.FloatVectorFace
  v_face_el_tem: array_typing.FloatVectorFace

  def to_output_dict(
      self,
      context: output_grid_context.OutputGridContext,
  ) -> dict[str, output_grid_context.OutputVar]:
    """Converts QuaLiKiz decomposition channels to an OutputVar mapping."""
    out_dict = super().to_output_dict(context)
    out_dict[output_keys.CHI_ITG_I] = context.pack(
        output_keys.CHI_ITG_I, self.chi_face_ion_itg
    )
    out_dict[output_keys.CHI_TEM_I] = context.pack(
        output_keys.CHI_TEM_I, self.chi_face_ion_tem
    )
    out_dict[output_keys.CHI_ITG_E] = context.pack(
        output_keys.CHI_ITG_E, self.chi_face_el_itg
    )
    out_dict[output_keys.CHI_TEM_E] = context.pack(
        output_keys.CHI_TEM_E, self.chi_face_el_tem
    )
    out_dict[output_keys.CHI_ETG_E] = context.pack(
        output_keys.CHI_ETG_E, self.chi_face_el_etg
    )
    out_dict[output_keys.D_ITG_E] = context.pack(
        output_keys.D_ITG_E, self.d_face_el_itg
    )
    out_dict[output_keys.D_TEM_E] = context.pack(
        output_keys.D_TEM_E, self.d_face_el_tem
    )
    out_dict[output_keys.V_ITG_E] = context.pack(
        output_keys.V_ITG_E, self.v_face_el_itg
    )
    out_dict[output_keys.V_TEM_E] = context.pack(
        output_keys.V_TEM_E, self.v_face_el_tem
    )
    return out_dict


class RotationMode(enum.StrEnum):
  """Defines how the rotation correction is applied.

  - `OFF`: No rotation correction is applied.
  - `HALF_RADIUS`: The rotation correction is only applied to the outer
    half of the radius (rhon > 0.5).
  - `FULL_RADIUS`: The rotation correction is applied everywhere.
  """

  OFF = 'off'
  HALF_RADIUS = 'half_radius'
  FULL_RADIUS = 'full_radius'


# pylint: disable=invalid-name
@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class RuntimeParams(transport_runtime_params.ComponentRuntimeParams):
  """Shared parameters for Qualikiz-based models.

  Attributes:
    DV_effective: Effective D / effective V approach for particle transport.
    An_min: Minimum `|R/Lne|` below which effective V is used instead of
      effective D.
    At_min: Minimum `|R/LT|` below which turbulent heat flux transitions from
      diffusive (`chi`) to convective (`V_heat`).
    DV_effective_smooth_width: Particle flux width over which down-gradient
      transport transitions from convection to diffusion.
    heat_flux_smooth_width: Heat flux width over which down-gradient heat
      transport transitions from convection to diffusion.
    collisionality_multiplier: Multiplier applied to collisionality.
    max_normalized_collisionality: Upper bound clamping normalized
      collisionality nu_star.
    avoid_big_negative_s: Ensure that smag - alpha >= -0.2 always, to compensate
      for no slab modes.
    smag_alpha_correction: Reduce magnetic shear by 0.5*alpha to capture main
      impact of alpha.
    q_sawtooth_proxy: If q < 1, modify input q and smag as if q~1 as if there
      are sawteeth.
    rotation_multiplier: Multiplier applied to rotation.
    rotation_mode: Defines how the rotation correction is applied.
  """

  DV_effective: bool = jax.tree.static()
  An_min: float
  At_min: float
  DV_effective_smooth_width: float
  heat_flux_smooth_width: float
  collisionality_multiplier: float
  max_normalized_collisionality: float
  avoid_big_negative_s: bool
  smag_alpha_correction: bool
  q_sawtooth_proxy: bool
  rotation_multiplier: float
  rotation_mode: RotationMode = jax.tree.static()


class QualikizBasedTransportModelConfig(
    config_base.ComponentTransportConfigBase
):
  """Base config for Qualikiz-family transport models.

  Attributes:
    collisionality_multiplier: Collisionality multiplier for sensitivity
      analysis.
    max_normalized_collisionality: Maximum normalized collisionality ($nu_star$,
      ion-electron collision frequency normalized to the bounce frequency)
      passed to the model. Acts as a ceiling (applied after
      `collisionality_multiplier`) to mitigate unreliable transport predictions
      at high collisionality. Set to a finite value (e.g., `1.0`) to cap
      collisionality in the collisional regime.
    avoid_big_negative_s: If `True`, modifies input magnetic shear so that
      $s_hat - alpha_MHD >= -0.2$ always, compensating for the lack of slab ITG
      modes in QuaLiKiz.
    smag_alpha_correction: If `True`, reduces input magnetic shear by $0.5 *
      alpha_MHD$ to capture the main impact of $alpha_MHD$.
    q_sawtooth_proxy: If `True`, clips QuaLiKiz inputs to $q = 1$ and $s_hat =
      0.1$ in zones where $q < 1$, acting as a proxy for sawteeth to avoid
      unphysical transport barriers.
    DV_effective: If `True`, uses either $D_eff$ or $V_eff$ for particle
      transport. See :ref:`physics_models` for details.
    An_min: Minimum $abs(R_over_L_ne)$ [dimensionless] (normalized logarithmic
      density gradient with respect to midplane minor radius `r_mid`) below
      which $V_eff$ is used instead of $D_eff$ when `DV_effective=True`.
      Recommended range is `[0.2, 0.5]`.
    At_min: Minimum $abs(R_over_L_T)$ [dimensionless] (normalized logarithmic
      temperature gradient with respect to midplane minor radius `r_mid`) below
      which turbulent heat flux transitions smoothly from diffusivity ($chi$) to
      heat convection ($V_heat$).
    DV_effective_smooth_width: Width [$Gamma_e / Gamma_GB$] (dimensionless
      GyroBohm-normalized particle flux) over which down-gradient transport
      transitions smoothly from $V_eff$ to $D_eff$. If `0.0`, uses a sharp step
      transition. Because QuaLiKiz normalizes using $B_0$ and main-ion mass
      rather than $B_unit$ and deuterium mass, its GyroBohm particle flux is
      typically ~2-3x larger than TGLF's in shaped plasmas, so the default is
      2.5x smaller than TGLF's for rough equivalence in SI units.
    heat_flux_smooth_width: Width [$Q / Q_GB$] (dimensionless
      GyroBohm-normalized heat flux) over which down-gradient turbulent heat
      flux transitions smoothly from heat convection ($V_heat$) to diffusivity
      ($chi$).
    rotation_multiplier: Multiplier for $v_ExB$ in the rotation correction
      factor.
    rotation_mode: Defines how the rotation correction is applied: `'off'` (no
      correction), `'half_radius'` (applied only for $rho_norm > 0.5$), or
      `'full_radius'` (applied everywhere).
  """

  collisionality_multiplier: float = 1.0
  max_normalized_collisionality: pydantic.PositiveFloat = float('inf')
  avoid_big_negative_s: bool = True
  smag_alpha_correction: bool = True
  q_sawtooth_proxy: bool = True
  DV_effective: Annotated[bool, torax_pydantic.JAX_STATIC] = False
  An_min: pydantic.PositiveFloat = 0.2
  # Higher than An_min because temperature profiles are typically more peaked
  # than density profiles; avoids stiff chi jumps across hollow or flat
  # temperature-profile seams while leaving standard peaked profiles unchanged.
  At_min: pydantic.PositiveFloat = 0.5
  # TODO(b/590388748): In V3, rename DV_effective_smooth_width to
  # particle_flux_smooth_width for symmetry with heat_flux_smooth_width.
  DV_effective_smooth_width: pydantic.NonNegativeFloat = (
      quasilinear_utils.DEFAULT_QUALIKIZ_DV_EFFECTIVE_SMOOTH_WIDTH
  )
  heat_flux_smooth_width: pydantic.PositiveFloat = 1e-5
  rotation_multiplier: pydantic.NonNegativeFloat = 1.0
  rotation_mode: Annotated[RotationMode, torax_pydantic.JAX_STATIC] = (
      RotationMode.OFF
  )

  def build_runtime_params(self, t: chex.Numeric) -> RuntimeParams:
    base_params = super().build_runtime_params(t)
    return RuntimeParams(
        collisionality_multiplier=self.collisionality_multiplier,
        max_normalized_collisionality=self.max_normalized_collisionality,
        avoid_big_negative_s=self.avoid_big_negative_s,
        smag_alpha_correction=self.smag_alpha_correction,
        q_sawtooth_proxy=self.q_sawtooth_proxy,
        DV_effective=self.DV_effective,
        An_min=self.An_min,
        At_min=self.At_min,
        DV_effective_smooth_width=self.DV_effective_smooth_width,
        heat_flux_smooth_width=self.heat_flux_smooth_width,
        rotation_multiplier=self.rotation_multiplier,
        rotation_mode=self.rotation_mode,
        **vars(base_params),
    )


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class QualikizInputs:
  """Inputs to Qualikiz-based models.

  Attributes:
    chiGB: GyroBohm diffusivity used for normalizations [m^2/s].
    lref_over_lti: Normalized ion temperature logarithmic gradient (Rmaj / LTi).
    lref_over_lte: Normalized electron temperature logarithmic gradient (Rmaj /
      LTe).
    lref_over_lne: Normalized electron density logarithmic gradient (Rmaj /
      Lne).
    lref_over_lni0: Normalized main ion density logarithmic gradient (Rmaj /
      Lni0).
    lref_over_lni1: Normalized impurity density logarithmic gradient (Rmaj /
      Lni1).
    Z_eff_face: Effective charge on the face grid.
    q: Safety factor on the face grid.
    smag: Magnetic shear on the face grid.
    x: Normalized radial coordinate (r_mid / r_mid[-1]) on the face grid.
    Ti_Te: Ion-to-electron temperature ratio (T_i / T_e) on the face grid.
    log_nu_star_face: Base-10 logarithm of normalized collisionality nu_star on
      the face grid.
    normni: Ratio of main ion to electron density (n_i / n_e) on the face grid.
    alpha: MHD alpha parameter on the face grid.
    epsilon: Inverse aspect ratio (r_mid / R_major) on the face grid.
    gamma_E_GB_poloidal_and_pressure: GyroBohm-normalized ExB shear rate from
      poloidal velocity and diamagnetic pressure.
    gamma_E_GB_toroidal: GyroBohm-normalized ExB shear rate from toroidal
      rotation.
    gamma_E_QLK: QuaLiKiz-normalized ExB shear rate (in units of c_ref /
      R_major).
    mach_toroidal: Toroidal Mach number.
    Ati: Logarithmic ion temperature gradient (Rmaj / LTi).
    Ate: Logarithmic electron temperature gradient (Rmaj / LTe).
    Ane: Logarithmic electron density gradient (Rmaj / Lne).
    Ani0: Logarithmic main ion density gradient (Rmaj / Lni0).
    Ani1: Logarithmic impurity density gradient (Rmaj / Lni1).
  """

  chiGB: array_typing.FloatVectorFace
  lref_over_lti: array_typing.FloatVectorFace
  lref_over_lte: array_typing.FloatVectorFace
  lref_over_lne: array_typing.FloatVectorFace
  lref_over_lni0: array_typing.FloatVectorFace
  lref_over_lni1: array_typing.FloatVectorFace
  Z_eff_face: array_typing.FloatVectorFace
  q: array_typing.FloatVectorFace
  smag: array_typing.FloatVectorFace
  x: array_typing.FloatVectorFace
  Ti_Te: array_typing.FloatVectorFace
  log_nu_star_face: array_typing.FloatVectorFace
  normni: array_typing.FloatVectorFace
  alpha: array_typing.FloatVectorFace
  epsilon: array_typing.FloatVectorFace
  gamma_E_GB_poloidal_and_pressure: array_typing.FloatVectorFace
  gamma_E_GB_toroidal: array_typing.FloatVectorFace
  gamma_E_QLK: array_typing.FloatVectorFace
  mach_toroidal: array_typing.FloatVectorFace

  # Also define the logarithmic gradients using standard QuaLiKiz notation.
  @property
  def Ati(self) -> array_typing.FloatVectorFace:
    return self.lref_over_lti

  @property
  def Ate(self) -> array_typing.FloatVectorFace:
    return self.lref_over_lte

  @property
  def Ane(self) -> array_typing.FloatVectorFace:
    return self.lref_over_lne

  @property
  def Ani0(self) -> array_typing.FloatVectorFace:
    return self.lref_over_lni0

  @property
  def Ani1(self) -> array_typing.FloatVectorFace:
    return self.lref_over_lni1


class QualikizBasedTransportModel(component.ComponentTransportModel):
  """Base class for Qualikiz-based transport models."""

  def _make_transport_coeffs(
      self,
      qi: jax.Array,
      qe: jax.Array,
      pfe: jax.Array,
      qualikiz_inputs: QualikizInputs,
      transport: RuntimeParams,
      geo: geometry.Geometry,
      core_profiles: core_profiles_lib.CoreProfiles,
      two_point_mask: array_typing.BoolVectorFace,
      D_e_min: array_typing.FloatScalar = 0.0,
  ) -> transport_coeffs.TransportCoeffs:
    """Converts QuaLiKiz GyroBohm fluxes to TORAX `TransportCoeffs`.

    QuaLiKiz normalizes GyroBohm fluxes (`qi`, `qe`, `pfe`) with `a_minor` and
    logarithmic gradients with `R_major`, so pure midplane heat diffusivity is
    `chi_pure = (R_major / a_minor) * Q_GB * chiGB / (R_major / L_T)`.

    Heat fluxes are converted into SI flux densities (`[W/m^2]`) and split
    between `chi` and `V_heat` via `calculate_heat_diffusive_convective_split`
    using the physical (unstabilized) `T_i` and `T_e` profiles so fast-ion
    stabilization in `qualikiz_inputs.lref_over_lti` does not amplify the
    effective ion heat flux. Particle transport uses either `DV_effective`
    splitting or `calculate_d_scaled`.

    Args:
      qi: Dimensionless QuaLiKiz ion heat flux on the face grid.
      qe: Dimensionless QuaLiKiz electron heat flux on the face grid.
      pfe: Dimensionless QuaLiKiz electron particle flux on the face grid.
      qualikiz_inputs: Prepared QuaLiKiz inputs including `chiGB`.
      transport: QuaLiKiz runtime parameters.
      geo: Torus geometry.
      core_profiles: Core plasma profiles.
      two_point_mask: Boolean mask for 2-point face gradients.
      D_e_min: Flux-conserving lower floor on `d_face_el` [m^2/s].

    Returns:
      `TransportCoeffs` on the face grid.
    """
    pfe_SI = (
        pfe
        * core_profiles.kinetic.n_e.face_value()
        * qualikiz_inputs.chiGB
        / geo.a_minor
    )

    # Compute dr_mid/drho_norm with the same face_grad stencil used for T.
    r_mid_cv = cell_variable.CellVariable(
        value=geo.r_mid,
        face_centers=geo.rho_face_norm,
        left_face_constraint=geo.r_mid_face[0],
        left_face_grad_constraint=None,
        right_face_constraint=geo.r_mid_face[-1],
        right_face_grad_constraint=None,
    )
    dr_mid_drhon = r_mid_cv.face_grad(two_point_mask=two_point_mask)
    # Scale factor mapping QuaLiKiz GyroBohm heat flux to FVM SI flux [W/m^2].
    heat_flux_scale = (
        (qualikiz_inputs.chiGB / geo.a_minor)
        * dr_mid_drhon
        * geo.g1_over_vpr2_face
        * geo.rho_b
    )
    keV_to_J = constants_module.CONSTANTS.keV_to_J
    n_i_keV_to_J = core_profiles.kinetic.n_i.face_value() * keV_to_J
    n_e_keV_to_J = core_profiles.kinetic.n_e.face_value() * keV_to_J
    Q_i_SI = (
        qi
        * n_i_keV_to_J
        * core_profiles.kinetic.T_i.face_value()
        * heat_flux_scale
    )
    Q_e_SI = (
        qe
        * n_e_keV_to_J
        * core_profiles.kinetic.T_e.face_value()
        * heat_flux_scale
    )
    chi_face_ion, v_heat_face_ion = (
        quasilinear_utils.calculate_heat_diffusive_convective_split(
            heat_flux_SI=Q_i_SI,
            normalized_heat_flux=qi,
            temperature=core_profiles.kinetic.T_i,
            density=core_profiles.kinetic.n_i,
            geo=geo,
            gradient_reference_length=geo.R_major,
            At_min=transport.At_min,
            heat_flux_smooth_width=transport.heat_flux_smooth_width,
            two_point_mask=two_point_mask,
        )
    )
    chi_face_el, v_heat_face_el = (
        quasilinear_utils.calculate_heat_diffusive_convective_split(
            heat_flux_SI=Q_e_SI,
            normalized_heat_flux=qe,
            temperature=core_profiles.kinetic.T_e,
            density=core_profiles.kinetic.n_e,
            geo=geo,
            gradient_reference_length=geo.R_major,
            At_min=transport.At_min,
            heat_flux_smooth_width=transport.heat_flux_smooth_width,
            two_point_mask=two_point_mask,
        )
    )

    if transport.DV_effective:
      d_face_el, v_face_el = (
          quasilinear_utils.calculate_particle_diffusive_convective_split(
              particle_flux_SI=pfe_SI,
              normalized_particle_flux=pfe,
              n_e=core_profiles.kinetic.n_e,
              geo=geo,
              gradient_reference_length=geo.R_major,
              An_min=transport.An_min,
              DV_effective_smooth_width=transport.DV_effective_smooth_width,
              two_point_mask=two_point_mask,
              D_e_min=D_e_min,
          )
      )
    else:
      # Scaled D approach. Scale electron diffusivity to electron heat
      # conductivity (this has some physical motivations),
      # and set convection to then match total particle transport.
      chex.assert_rank(pfe, 1)
      d_face_el, v_face_el = quasilinear_utils.calculate_d_scaled(
          particle_flux_SI=pfe_SI,
          chi_face_el=chi_face_el,
          n_e=core_profiles.kinetic.n_e,
          geo=geo,
          two_point_mask=two_point_mask,
      )

    return transport_coeffs.TransportCoeffs(
        chi_face_ion=chi_face_ion,
        chi_face_el=chi_face_el,
        d_face_el=d_face_el,
        v_face_el=v_face_el,
        v_heat_face_ion=v_heat_face_ion,
        v_heat_face_el=v_heat_face_el,
    )

  def _prepare_qualikiz_inputs(
      self,
      transport: RuntimeParams,
      geo: geometry.Geometry,
      core_profiles: core_profiles_lib.CoreProfiles,
      two_point_mask: array_typing.BoolVectorFace,
  ) -> QualikizInputs:
    """Constructs a `QualikizInputs` object from the TORAX state.

    Uses the midplane-averaged minor radius `r_mid` as the radial coordinate,
    with `L_ref = a_minor` for `chiGB` and `L_ref = R_major` for logarithmic
    gradients. Applies optional heuristic adjustments to avoid unreliable
    transport predictions and approximate missing physics: capping `nu_star`,
    clamping `q >= 1` and `smag = 0.1` where `q < 1` as a sawtooth proxy
    (`q_sawtooth_proxy`), and adjusting `smag` for the Shafranov shift
    (`smag - alpha / 2`) and strongly negative effective shear
    (`smag - alpha >= -0.2`) following S. van Mulders et al., Nucl. Fusion 61,
    086019 (2021).

    Args:
      transport: Runtime parameters for the QuaLiKiz-based transport model.
      geo: Torus geometry.
      core_profiles: Core plasma profiles.
      two_point_mask: Boolean face mask indicating where face gradients are
        calculated with 2-point central differences instead of 3-point.

    Returns:
      A `QualikizInputs` dataclass on the face grid.
    """
    constants = constants_module.CONSTANTS

    rmid = geo.r_mid
    rmid_face = geo.r_mid_face

    # QuaLiKiz normalizes all GyroBohm fluxes using electron temperature T_e
    # see J. Citrin et al., Plasma Phys. Control. Fusion 59, 115007 (2017),
    # and K. L. van de Plassche et al., Phys. Plasmas 27, 022310 (2020).
    chiGB = quasilinear_utils.calculate_chiGB(
        reference_temperature=core_profiles.kinetic.T_e.face_value(),
        reference_magnetic_field=geo.B_0,
        reference_mass=core_profiles.ions.A_i,
        reference_length=geo.a_minor,
    )

    normalized_logarithmic_gradients = (
        quasilinear_utils.NormalizedLogarithmicGradients.from_profiles(
            core_profiles=core_profiles,
            radial_coordinate=rmid,
            radial_face_coordinate=rmid_face,
            reference_length=geo.R_major,
            two_point_mask=two_point_mask,
        )
    )

    q = core_profiles.poloidal_flux.q_face
    smag = psi_calculations.calc_s_rmid(
        geo,
        core_profiles.poloidal_flux.psi,
    )

    epsilon = geo.epsilon_face
    x = rmid_face / rmid_face[-1]
    x = jnp.where(jnp.abs(x) < constants.eps, constants.eps, x)

    Ti_Te = (
        core_profiles.kinetic.T_i.face_value()
        / core_profiles.kinetic.T_e.face_value()
    )

    nu_star = collisions.calc_nu_star(
        geo=geo,
        core_profiles=core_profiles,
        collisionality_multiplier=transport.collisionality_multiplier,
    )
    nu_star = jnp.minimum(nu_star, transport.max_normalized_collisionality)
    log_nu_star_face = jnp.log10(nu_star)

    alpha = formulas.calculate_alpha_mhd(
        core_profiles=core_profiles,
        geo=geo,
        two_point_mask=two_point_mask,
    )

    smag = jnp.where(
        transport.smag_alpha_correction,
        smag - alpha / 2,
        smag,
    )

    smag = jnp.where(
        jnp.logical_and(
            transport.q_sawtooth_proxy,
            q < 1,
        ),
        0.1,
        smag,
    )

    q = jnp.where(
        jnp.logical_and(
            transport.q_sawtooth_proxy,
            q < 1,
        ),
        1,
        q,
    )

    smag = jnp.where(
        jnp.logical_and(
            transport.avoid_big_negative_s,
            smag - alpha < -0.2,
        ),
        alpha - 0.2,
        smag,
    )
    normni = (
        core_profiles.kinetic.n_i.face_value()
        / core_profiles.kinetic.n_e.face_value()
    )

    lref_over_lti = quasilinear_utils.apply_fast_ion_stabilization(
        core_profiles=core_profiles,
        smag=smag,
        q=q,
        normalized_logarithmic_gradients=normalized_logarithmic_gradients,
        transport=transport,
    )

    if transport.rotation_mode == RotationMode.OFF:
      v_ExB = jnp.zeros_like(core_profiles.poloidal_flux.q_face)
      v_ExB_poloidal_and_pressure = jnp.zeros_like(
          core_profiles.poloidal_flux.q_face
      )
      v_ExB_toroidal = jnp.zeros_like(core_profiles.poloidal_flux.q_face)
    else:
      rotation_output = rotation.calculate_rotation(
          psi=core_profiles.poloidal_flux.psi,
          n_i=core_profiles.kinetic.n_i,
          Z_i_face=core_profiles.ions.Z_i_face,
          toroidal_angular_velocity=core_profiles.kinetic.toroidal_angular_velocity,
          poloidal_velocity=core_profiles.poloidal_velocity,
          pressure_total_i=core_profiles.pressure_total_i,
          geo=geo,
      )
      v_ExB = rotation_output.v_ExB
      v_ExB_poloidal_and_pressure = rotation_output.v_ExB_poloidal_and_pressure
      v_ExB_toroidal = rotation_output.v_ExB_toroidal

    def _calc_gamma_E_SI(
        v_ExB_component,
        two_point_mask: array_typing.BoolVectorFace,
    ):
      # v_ExB ~ r near the magnetic axis, so v_ExB * q / r tends to a finite
      # limit there. Evaluating it on axis (r = 0) is ill-defined, so use the
      # first off-axis face value. The division is restricted to off-axis faces
      # to keep the derivatives finite.
      value_face_off_axis = v_ExB_component[1:] * q[1:] / rmid_face[1:]
      value_face = jnp.concatenate(
          [value_face_off_axis[:1], value_face_off_axis]
      )
      cv = cell_variable.CellVariable(
          value=geometry.face_to_cell(value_face),
          face_centers=geo.rho_face_norm,
          right_face_constraint=value_face[-1],
          right_face_grad_constraint=None,
          left_face_constraint=None,
          left_face_grad_constraint=jnp.array(0.0, dtype=jax_utils.get_dtype()),
      )
      gamma_E_SI = (
          rmid_face
          / q
          * cv.face_grad(
              x=rmid,
              x_left=rmid_face[0],
              x_right=rmid_face[-1],
              two_point_mask=two_point_mask,
          )
      )
      axis_ramp = jnp.minimum(
          (geo.rho_face_norm / 0.1) ** 2,
          1.0,
      )
      gamma_E_SI = gamma_E_SI * axis_ramp
      return gamma_E_SI * transport.rotation_multiplier

    gamma_E_SI = _calc_gamma_E_SI(v_ExB, two_point_mask=two_point_mask)
    gamma_E_SI_poloidal_and_pressure = _calc_gamma_E_SI(
        v_ExB_poloidal_and_pressure,
        two_point_mask=two_point_mask,
    )
    gamma_E_SI_toroidal = _calc_gamma_E_SI(
        v_ExB_toroidal,
        two_point_mask=two_point_mask,
    )

    c_ref = jnp.sqrt(constants.keV_to_J / constants.m_amu)
    gamma_E_QLK = gamma_E_SI * (geo.R_major / c_ref)
    mach_toroidal = (
        core_profiles.kinetic.toroidal_angular_velocity.face_value()
        * geo.R_major_profile_face
        / c_ref
    )
    mach_toroidal = mach_toroidal * transport.rotation_multiplier

    c_sou = jnp.sqrt(
        core_profiles.kinetic.T_e.face_value()
        * constants.keV_to_J
        / (core_profiles.ions.A_i * constants.m_amu)
    )
    gamma_E_GB_poloidal_and_pressure = gamma_E_SI_poloidal_and_pressure * (
        geo.a_minor / c_sou
    )
    gamma_E_GB_toroidal = gamma_E_SI_toroidal * (geo.a_minor / c_sou)

    return QualikizInputs(
        Z_eff_face=core_profiles.ions.Z_eff_face,
        lref_over_lti=lref_over_lti,
        lref_over_lte=normalized_logarithmic_gradients.lref_over_lte,
        lref_over_lne=normalized_logarithmic_gradients.lref_over_lne,
        lref_over_lni0=normalized_logarithmic_gradients.lref_over_lni0,
        lref_over_lni1=normalized_logarithmic_gradients.lref_over_lni1,
        q=q,
        smag=smag,
        x=x,
        Ti_Te=Ti_Te,
        log_nu_star_face=log_nu_star_face,
        normni=normni,
        chiGB=chiGB,
        alpha=alpha,
        epsilon=epsilon,
        gamma_E_GB_poloidal_and_pressure=gamma_E_GB_poloidal_and_pressure,
        gamma_E_GB_toroidal=gamma_E_GB_toroidal,
        gamma_E_QLK=gamma_E_QLK,
        mach_toroidal=mach_toroidal,
    )
