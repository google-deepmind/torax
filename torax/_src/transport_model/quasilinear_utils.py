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
"""Utilities for quasilinear transport models."""

from collections.abc import Mapping
import dataclasses
import functools
from typing import Self
import chex
from fusion_surrogates.fast_ion_stabilization import fast_ion_model
from fusion_surrogates.fast_ion_stabilization.models import registry as fi_registry
import jax
from jax import numpy as jnp
from torax._src import array_typing
from torax._src import constants as constants_module
from torax._src import math_utils
from torax._src.core_profiles import core_profiles as core_profiles_lib
from torax._src.fvm import cell_variable
from torax._src.geometry import geometry
from torax._src.transport_model import runtime_params as transport_runtime_params


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class NormalizedLogarithmicGradients:
  """Normalized logarithmic gradients of plasma profiles.

  Defined as Lref/Lprofile. Lref is an arbitrary reference length [m].
  lprofile is each profile gradient length [m] defined as -1/grad(log(profile)),
  e.g. lti = -1/grad(log(ti)), i.e. lti = - ti / (dti/dr).
  The specific radial coordinate r used for the gradient is a user input.
  """

  lref_over_lti: array_typing.FloatVectorFace
  lref_over_lte: array_typing.FloatVectorFace
  lref_over_lne: array_typing.FloatVectorFace
  lref_over_lni0: array_typing.FloatVectorFace
  lref_over_lni1: array_typing.FloatVectorFace
  fast_ion_gradients: Mapping[str, Mapping[str, array_typing.FloatVectorFace]]

  @classmethod
  def from_profiles(
      cls,
      core_profiles: core_profiles_lib.CoreProfiles,
      radial_coordinate: array_typing.FloatVectorCell,
      radial_face_coordinate: array_typing.FloatVectorFace,
      reference_length: array_typing.FloatScalar,
      two_point_mask: array_typing.BoolVectorFace | None = None,
  ) -> Self:
    """Calculates the normalized logarithmic gradients."""
    gradients = {}
    for name, profile in {
        "lref_over_lti": core_profiles.kinetic.T_i,
        "lref_over_lte": core_profiles.kinetic.T_e,
        "lref_over_lne": core_profiles.kinetic.n_e,
        "lref_over_lni0": core_profiles.kinetic.n_i,
        "lref_over_lni1": core_profiles.n_impurity_bundled_thermal,
    }.items():
      gradients[name] = calculate_normalized_logarithmic_gradient(
          var=profile,
          radial_coordinate=radial_coordinate,
          radial_face_coordinate=radial_face_coordinate,
          reference_length=reference_length,
          two_point_mask=two_point_mask,
      )
    fi_grads = {}
    for fi in core_profiles.fast_ions:
      key = f"{fi.source}_{fi.species}"
      lref_over_ln = calculate_normalized_logarithmic_gradient(
          var=fi.n,
          radial_coordinate=radial_coordinate,
          radial_face_coordinate=radial_face_coordinate,
          reference_length=reference_length,
          two_point_mask=two_point_mask,
      )
      lref_over_lt = calculate_normalized_logarithmic_gradient(
          var=fi.T,
          radial_coordinate=radial_coordinate,
          radial_face_coordinate=radial_face_coordinate,
          reference_length=reference_length,
          two_point_mask=two_point_mask,
      )
      fi_grads[key] = {
          "lref_over_ln": lref_over_ln,
          "lref_over_lt": lref_over_lt,
      }
    gradients["fast_ion_gradients"] = fi_grads
    return cls(**gradients)


# pylint: disable=invalid-name
@jax.jit
def calculate_chiGB(
    reference_temperature: array_typing.Array,
    reference_magnetic_field: chex.Numeric,
    reference_mass: chex.Numeric,
    reference_length: chex.Numeric,
) -> array_typing.Array:
  """Calculates the gyrobohm diffusivity.

  Different transport models make different choices for the reference
  temperature, magnetic field, and mass used for gyrobohm normalization.

  Args:
    reference_temperature: Reference temperature on the face grid [keV].
    reference_magnetic_field: Magnetic field strength [T].
    reference_mass: Reference ion mass [amu].
    reference_length: Reference length for normalization [m].

  Returns:
    Gyrobohm diffusivity as a array_typing.Array [dimensionless].
  """
  constants = constants_module.CONSTANTS
  return (
      (reference_mass * constants.m_amu) ** 0.5
      / (reference_magnetic_field * constants.q_e) ** 2
      * (reference_temperature * constants.keV_to_J) ** 1.5
      / reference_length
  )


@jax.jit
def calculate_normalized_logarithmic_gradient(
    var: cell_variable.CellVariable,
    radial_coordinate: array_typing.FloatVectorCell,
    radial_face_coordinate: array_typing.FloatVectorFace,
    reference_length: array_typing.FloatScalar,
    two_point_mask: array_typing.BoolVectorFace | None = None,
) -> array_typing.FloatVectorFace:
  """Face-grid normalized logarithmic gradient of a CellVariable."""

  # var ~ 0 is only possible for ions (e.g. zero impurity density), and we
  # guard against possible division by zero.
  result = jnp.where(
      jnp.abs(var.face_value()) < constants_module.CONSTANTS.eps,
      constants_module.CONSTANTS.eps,
      -reference_length
      * var.face_grad(
          x=radial_coordinate,
          x_left=radial_face_coordinate[0],
          x_right=radial_face_coordinate[-1],
          two_point_mask=two_point_mask,
      )
      / var.face_value(),
  )

  # to avoid divisions by zero elsewhere in TORAX, if the gradient is zero
  result = jnp.where(
      jnp.abs(result) < constants_module.CONSTANTS.eps,
      jnp.where(result >= 0, 1.0, -1.0) * constants_module.CONSTANTS.eps,
      result,
  )
  return result


def calculate_d_scaled(
    particle_flux_SI: array_typing.FloatVectorFace,
    chi_face_el: array_typing.FloatVectorFace,
    n_e: cell_variable.CellVariable,
    geo: geometry.Geometry,
    two_point_mask: array_typing.BoolVectorFace | None = None,
) -> tuple[array_typing.FloatVectorFace, array_typing.FloatVectorFace]:
  """Calculates electron diffusivity and convectivity in scaled-D mode.

  Sets `d_face_el = chi_face_el` and chooses `v_face_el` using `dn_e/drho_norm`
  so `-d_face_el * dn_e/drho_norm * g1/vpr^2 * rho_b + v_face_el * n_e *
  g0/vpr * rho_b` matches `particle_flux_SI` in shaped geometries where
  `dr_mid/drho_norm != rho_b`.

  Args:
    particle_flux_SI: Electron particle flux in SI units [m^-2 s^-1].
    chi_face_el: Electron heat diffusivity on faces [m^2/s].
    n_e: Electron density CellVariable [m^-3].
    geo: Torus geometry.
    two_point_mask: Optional boolean mask for 2-point face gradients.

  Returns:
    Tuple of (d_face_el [m^2/s], v_face_el [m/s]).
  """
  d_face_el = chi_face_el
  dn_e_drhon = n_e.face_grad(two_point_mask=two_point_mask)
  v_face_el = (
      particle_flux_SI
      + d_face_el * dn_e_drhon * geo.g1_over_vpr2_face * geo.rho_b
  ) / (n_e.face_value() * geo.g0_over_vpr_face * geo.rho_b)
  return d_face_el, v_face_el


def calculate_diffusive_convective_split(
    flux_SI: array_typing.FloatVectorFace,
    normalized_flux: array_typing.FloatVectorFace,
    var: cell_variable.CellVariable,
    geo: geometry.Geometry,
    gradient_reference_length: array_typing.FloatScalar,
    normalized_log_grad_min: array_typing.FloatScalar,
    flux_smooth_width: array_typing.FloatScalar,
    flux_prefactor: array_typing.FloatVectorFace | array_typing.FloatScalar,
    two_point_mask: array_typing.BoolVectorFace | None = None,
) -> tuple[array_typing.FloatVectorFace, array_typing.FloatVectorFace]:
  """Splits a turbulent flux into effective diffusivity and convectivity.

  Channel-agnostic helper for both particle (`var=n_e`, `flux_prefactor=1.0`,
  producing `D, V`) and heat (`var=T_i` or `T_e`, `flux_prefactor=n * keV_to_J`,
  producing `chi, V_heat`) transport closing TORAX's FVM equation:
    flux_SI = flux_prefactor * (
        -D * (dvar / drho_norm) * (g1 / vpr^2) * rho_b
        + V * var * (g0 / vpr) * rho_b
    )
  where `D_eff` and `V_eff` each individually reproduce `flux_SI`, and:
    diffusivity = diffusion_weight * D_eff
    convectivity = (1 - diffusion_weight) * V_eff
  with `diffusion_weight` in `[0, 1]` assigning transport to convection for
  small gradients (`|L_ref / L_var| < normalized_log_grad_min`) or up-gradient
  flux (`downgrad_flux <= 0`), and to diffusion otherwise.

  When `flux_smooth_width == 0.0`, uses a sharp step mask. When
  `flux_smooth_width > 0.0`, uses polynomial splines so `diffusivity` and
  `convectivity` have continuous first derivatives (C1) across both transitions:
    1. `grad_weight`: Quartic spline `x^3 * (4 - 3*x)` on
       `x = clip(|L_ref / L_var| / normalized_log_grad_min, 0, 1)`. Because
       `D_eff` scales as `1 / (L_ref / L_var)`, the `x^3` factor makes
       `grad_weight * D_eff` scale as `x^2`, giving zero value and zero
       derivative at zero gradient along with zero derivative at
       `normalized_log_grad_min`.
    2. `flux_weight`: Quadratic spline `y * (2 - y)` on
       `y = clip(downgrad_flux / flux_smooth_width, 0, 1)` where
       `downgrad_flux = normalized_flux * sign(L_ref / L_var)`. Because `D_eff`
       and `V_eff` are linear in flux, a linear factor `y` near zero flux makes
       `flux_weight * D_eff` quadratic in flux, giving zero derivative across
       flux reversal along with zero derivative at `flux_smooth_width`.

  Args:
    flux_SI: Channel flux density in SI units (`[m^-2 s^-1]` for particles,
      `[W/m^2]` for heat).
    normalized_flux: Dimensionless GyroBohm-normalized flux on the face grid
      (positive outward, so `normalized_flux * sign(L_ref / L_var) > 0` for
      down-gradient transport).
    var: Transported profile CellVariable (`n_e` [m^-3], or `T_i`/`T_e` [keV]).
    geo: Torus geometry.
    gradient_reference_length: Reference length `L_ref` for
      `normalized_log_grad_min` [m].
    normalized_log_grad_min: Positive threshold (`An_min` or `At_min`) on
      `|L_ref / L_var|` below which transport shifts from diffusion to
      convection.
    flux_smooth_width: GyroBohm-normalized flux width over which down-gradient
      transport transitions from convection to diffusion. If `0.0`, uses a sharp
      step transition.
    flux_prefactor: Multiplicative factor relating `[var] * m/s` to `flux_SI`
      (`1.0` for particles; `density_face * keV_to_J` [J m^-3 keV^-1] for heat).
    two_point_mask: Optional boolean mask for 2-point face gradients.

  Returns:
    Tuple `(diffusivity [m^2/s], convectivity [m/s])`.
  """
  var_face = var.face_value()
  dvar_drhon = var.face_grad(two_point_mask=two_point_mask)
  dvar_drhon_safe = jnp.where(dvar_drhon == 0.0, 1.0, dvar_drhon)

  # Effective diffusivity (pure D / chi) and convectivity (pure V / V_heat)
  # that each individually reproduce the full flux.
  D_eff = jnp.where(
      dvar_drhon == 0.0,
      0.0,
      -flux_SI
      / (flux_prefactor * dvar_drhon_safe * geo.g1_over_vpr2_face * geo.rho_b),
  )
  V_eff = flux_SI / (
      flux_prefactor * var_face * geo.g0_over_vpr_face * geo.rho_b
  )

  dvar_drmid = var.face_grad(
      x=geo.r_mid,
      x_left=geo.r_mid_face[0],
      x_right=geo.r_mid_face[-1],
      two_point_mask=two_point_mask,
  )
  lref_over_lvar = -dvar_drmid * gradient_reference_length / var_face

  # 1. Smooth gradient weight: 0 at zero gradient, 1 for
  # |lref_over_lvar| >= normalized_log_grad_min.
  norm_grad = jnp.clip(
      jnp.abs(lref_over_lvar) / normalized_log_grad_min, 0.0, 1.0
  )
  grad_weight = norm_grad**3 * (4.0 - 3.0 * norm_grad)

  # 2. Smooth down-gradient flux weight: 0 for up-gradient flux, 1 for
  # down-gradient flux >= flux_smooth_width.
  sign_grad = jnp.where(lref_over_lvar >= 0.0, 1.0, -1.0)
  downgrad_flux = normalized_flux * sign_grad
  # Avoid division by zero if flux_smooth_width == 0.0, where
  # sharp_diffusion_mask is used instead.
  smooth_width_safe = jnp.where(flux_smooth_width > 0.0, flux_smooth_width, 1.0)
  norm_flux = jnp.clip(downgrad_flux / smooth_width_safe, 0.0, 1.0)
  flux_weight = norm_flux * (2.0 - norm_flux)

  sharp_diffusion_mask = (
      jnp.abs(lref_over_lvar) >= normalized_log_grad_min
  ) & (downgrad_flux >= 0.0)
  diffusion_weight = jnp.where(
      flux_smooth_width == 0.0,
      sharp_diffusion_mask,
      grad_weight * flux_weight,
  )
  diffusivity = diffusion_weight * D_eff
  convectivity = (1.0 - diffusion_weight) * V_eff
  return diffusivity, convectivity


@functools.lru_cache(maxsize=2)
def _get_default_fi_stabilization_model(species: str):
  """Loads the default fast ion stabilization model for a species.

  Maps hydrogenic ions (H, D, T) to 'H' and helium isotopes (He3, He4)
  to 'He3' before looking up the default model.

  maxsize is the total number of fast ion models supported. maxsize will need
  to be increased if more distinct models are added.

  Args:
    species: Ion species name (e.g. 'He3', 'H', 'D').

  Returns:
    A loaded ``FastIonStabilizationModel`` instance.

  Raises:
    ValueError: If no default model exists for the mapped species.
  """
  if species in constants_module.HYDROGENIC_IONS:
    model_species = "H"
  elif species in ("He3", "He4"):
    model_species = "He3"
  else:
    model_species = species
  return (
      fast_ion_model.FastIonStabilizationModel.load_default_model_for_species(
          model_species
      )
  )


@functools.lru_cache(maxsize=2)
def _load_fi_stabilization_model(model: str):
  """Loads a fast ion stabilization model by name or path.

  Checks the model registry first; if not found, treats ``model``
  as a file path.

  maxsize is the total number of fast ion models supported. maxsize will need
  to be increased if more distinct models are added.

  Args:
    model: Registered model name or file path.

  Returns:
    A loaded ``FastIonStabilizationModel`` instance.
  """
  if model in fi_registry.MODELS:
    return fast_ion_model.FastIonStabilizationModel.load_model_from_name(model)
  return fast_ion_model.FastIonStabilizationModel.load_model_from_path(model)


def _compute_fast_ion_stabilization_factor(
    core_profiles: core_profiles_lib.CoreProfiles,
    smag: jax.Array,
    q: jax.Array,
    normalized_logarithmic_gradients: NormalizedLogarithmicGradients,
    model_map: dict[str, str] | None = None,
) -> jax.Array:
  """Computes the combined fast ion stabilization factor for R/LTi.

  For each fast ion species, constructs model inputs (smag, q, n_fi/n_e,
  T_fi/T_e, R/L_{T_fi}) and predicts the ITG threshold modification factor.
  Returns the product over all species.

  Args:
    core_profiles: Core plasma profiles containing fast ion data.
    smag: Magnetic shear on the face grid.
    q: Safety factor on the face grid.
    normalized_logarithmic_gradients: Normalized logarithmic gradients
      containing fast ion gradient data.
    model_map: Mapping from species name to model name/path. If a species is not
      in the map, the default model for that species is loaded.

  Returns:
    Stabilization factor on the face grid.
  """
  if model_map is None:
    model_map = {}
  factor = jnp.ones_like(smag)
  for fast_ion in core_profiles.fast_ions:
    key = f"{fast_ion.source}_{fast_ion.species}"
    n_fi_over_ne = (
        fast_ion.n.face_value() / core_profiles.kinetic.n_e.face_value()
    )
    t_fi_over_te = (
        fast_ion.T.face_value() / core_profiles.kinetic.T_e.face_value()
    )
    lref_over_lt_fi = normalized_logarithmic_gradients.fast_ion_gradients[key][
        "lref_over_lt"
    ]
    # Feature ordering must match INPUT_FEATURES in fast_ion_model.py:
    # https://github.com/google-deepmind/fusion_surrogates/blob/main/fusion_surrogates/fast_ion_stabilization/fast_ion_model.py  # pylint: disable=line-too-long
    inputs = jnp.stack(
        [smag, q, n_fi_over_ne, t_fi_over_te, lref_over_lt_fi], axis=-1
    )
    species_model = model_map.get(fast_ion.species, "")
    if species_model:
      fi_model = _load_fi_stabilization_model(species_model)
    else:
      fi_model = _get_default_fi_stabilization_model(fast_ion.species)
    # TODO(b/512128432): Extend the parameter space based on values ranges
    # observed following analysis of integrated modelling results.
    # TODO(b/512476967): Propagate and handle OOD warnings.
    species_factor, _ = fi_model.predict(inputs, clip_inputs=True)
    species_factor = species_factor.squeeze(axis=-1)
    factor = factor * species_factor
  return factor


def apply_fast_ion_stabilization(
    core_profiles: core_profiles_lib.CoreProfiles,
    smag: jax.Array,
    q: jax.Array,
    normalized_logarithmic_gradients: NormalizedLogarithmicGradients,
    transport: transport_runtime_params.ComponentRuntimeParams,
) -> jax.Array:
  """Applies fast ion stabilization to the ion temperature gradient.

  The stabilization model returns a factor = 1 + n_fi/n_e * correction.
  The multiplier scales only the correction part:
    adjusted_factor = (factor - 1) * multiplier + 1

  Args:
    core_profiles: Core plasma profiles containing fast ion data.
    smag: Magnetic shear on the face grid.
    q: Safety factor on the face grid.
    normalized_logarithmic_gradients: Normalized logarithmic gradients.
    transport: Transport runtime parameters.

  Returns:
    Modified lref_over_lti with stabilization applied.
  """
  lref_over_lti = normalized_logarithmic_gradients.lref_over_lti
  model_map = dict(transport.fast_ion_stabilization_model)
  fi_stab_factor = _compute_fast_ion_stabilization_factor(
      core_profiles=core_profiles,
      smag=smag,
      q=q,
      normalized_logarithmic_gradients=normalized_logarithmic_gradients,
      model_map=model_map,
  )
  fi_stab_factor = (
      fi_stab_factor - 1
  ) * transport.fast_ion_stabilization_multiplier + 1
  return jnp.where(
      transport.fast_ion_stabilization,
      math_utils.safe_divide(num=lref_over_lti, denom=fi_stab_factor, eps=1e-7),
      lref_over_lti,
  )
