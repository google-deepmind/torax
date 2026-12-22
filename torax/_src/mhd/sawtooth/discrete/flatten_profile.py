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

"""Routines for flattening profiles in redistribution models."""

import dataclasses

import jax
from jax import numpy as jnp
from torax._src import array_typing
from torax._src import constants
from torax._src import math_utils
from torax._src.fvm import cell_variable
from torax._src.geometry import geometry


@jax.jit
def flatten_density_profile(
    rho_norm_q1: array_typing.FloatScalar,
    rho_norm_mixing: array_typing.FloatScalar,
    redistribution_mask: array_typing.BoolVector,
    flattening_factor: array_typing.FloatScalar,
    original_density_profile: cell_variable.CellVariable,
    geo: geometry.Geometry,
) -> cell_variable.CellVariable:
  """Redistributes a density profile while preserving total particle number.

  This function redistributes a profile due to a sawtooth crash by modifying
  the profile from the magnetic axis up to the mixing radius. The profile is
  (roughly) flattened between the magnetic axis and the q=1 surface using a
  smoothstep shape. Between the q=1 surface and the mixing radius, the profile
  transitions via a cubic Hermite spline matching the original profile value
  and gradient at the mixing radius.

  The unknown quantity is the value of the redistributed profile at the q=1
  surface. This is calculated by ensuring that the volume integral is conserved
  (conservation of particle number).

  Args:
    rho_norm_q1: The normalized radius of the q=1 surface.
    rho_norm_mixing: The normalized radius of the mixing surface.
    redistribution_mask: boolean mask for the redistribution zone inside the
      mixing radius.
    flattening_factor: The factor by which the profile is flattened.
    original_density_profile: The original density profile to be redistributed.
    geo: The geometry of the simulation at this time slice.

  Returns:
    The redistributed density profile.
  """

  original_density = jnp.asarray(original_density_profile.value)

  new_profile = _redistribute_profile(
      rho_norm_q1=rho_norm_q1,
      rho_norm_mixing=rho_norm_mixing,
      redistribution_mask=redistribution_mask,
      flattening_factor=flattening_factor,
      original_profile=original_density,
      geo=geo,
      pre_crash_weight=geo.vpr,
      post_crash_weight=geo.vpr,
  )

  return dataclasses.replace(
      original_density_profile,
      value=new_profile,
  )


@jax.jit
def flatten_temperature_profile(
    rho_norm_q1: array_typing.FloatScalar,
    rho_norm_mixing: array_typing.FloatScalar,
    redistribution_mask: array_typing.BoolVector,
    flattening_factor: array_typing.FloatScalar,
    original_temperature_profile: cell_variable.CellVariable,
    original_density_profile: cell_variable.CellVariable,
    flattened_density_profile: cell_variable.CellVariable,
    geo: geometry.Geometry,
) -> cell_variable.CellVariable:
  """Redistributes a temperature profile while preserving total energy.

  The integral of density*temperature is proportional to total energy.

  This function redistributes a profile due to a sawtooth crash by modifying
  the profile from the magnetic axis up to the mixing radius. The profile is
  (roughly) flattened between the magnetic axis and the q=1 surface using a
  smoothstep shape. Between the q=1 surface and the mixing radius, the profile
  transitions via a cubic Hermite spline matching the original profile value
  and gradient at the mixing radius.

  The unknown quantity is the value of the redistributed profile at the q=1
  surface. This is calculated by ensuring that the density-weighted volume
  integral is conserved (conservation of thermal energy).

  Args:
    rho_norm_q1: The normalized radius of the q=1 surface.
    rho_norm_mixing: The normalized radius of the mixing surface.
    redistribution_mask: boolean mask for the redistribution zone inside the
      mixing radius.
    flattening_factor: The factor by which the profile is flattened.
    original_temperature_profile: The original temperature profile to be
      redistributed.
    original_density_profile: The original density profile.
    flattened_density_profile: The already redistributed density profile.
    geo: The geometry of the simulation at this time slice.

  Returns:
    The redistributed temperature profile.
  """

  original_temperature = jnp.asarray(original_temperature_profile.value)
  original_density = jnp.asarray(original_density_profile.value)
  flattened_density = jnp.asarray(flattened_density_profile.value)

  # Weight by density * vpr to enforce volume-integrated energy conservation.
  new_temperature = _redistribute_profile(
      rho_norm_q1=rho_norm_q1,
      rho_norm_mixing=rho_norm_mixing,
      redistribution_mask=redistribution_mask,
      flattening_factor=flattening_factor,
      original_profile=original_temperature,
      geo=geo,
      pre_crash_weight=original_density * geo.vpr,
      post_crash_weight=flattened_density * geo.vpr,
  )

  return dataclasses.replace(
      original_temperature_profile,
      value=new_temperature,
  )


# pylint: disable=invalid-name
@jax.jit
def flatten_current_profile(
    rho_norm_q1: array_typing.FloatScalar,
    rho_norm_mixing: array_typing.FloatScalar,
    redistribution_mask: array_typing.BoolVector,
    flattening_factor: array_typing.FloatScalar,
    original_psi_profile: cell_variable.CellVariable,
    original_j_toroidal_total_profile: array_typing.FloatVector,
    geo: geometry.Geometry,
) -> cell_variable.CellVariable:
  """Redistributes a poloidal flux profile while preserving total current.

  This function redistributes a current profile due to a sawtooth crash by
  modifying the profile from the magnetic axis up to the mixing radius. The
  profile is (roughly) flattened between the magnetic axis and the q=1 surface
  using a smoothstep shape. Between the q=1 surface and the mixing radius, the
  profile transitions via a cubic Hermite spline matching the original profile
  value and gradient at the mixing radius.

  The redistributed toroidal current density preserves the enclosed toroidal
  current (poloidal cross-section area integral) within the mixing radius. The
  poloidal flux perturbation is then integrated inward from the outer boundary
  directly on the FVM grid, leaving psi, j_toroidal_total, and boundary
  conditions strictly unchanged outside the redistribution zone.

  Args:
    rho_norm_q1: The normalized radius of the q=1 surface.
    rho_norm_mixing: The normalized radius of the mixing surface.
    redistribution_mask: Boolean mask for the redistribution zone inside the
      mixing radius.
    flattening_factor: The factor by which the profile is flattened.
    original_psi_profile: The original poloidal flux profile [Wb].
    original_j_toroidal_total_profile: The original j_toroidal_total profile
      [A/m^2] already precalculated and consistent with the psi profile.
    geo: The geometry of the simulation at this time slice.

  Returns:
    The redistributed poloidal flux profile [Wb].
  """

  new_j_toroidal_total = _redistribute_profile(
      rho_norm_q1=rho_norm_q1,
      rho_norm_mixing=rho_norm_mixing,
      redistribution_mask=redistribution_mask,
      flattening_factor=flattening_factor,
      original_profile=original_j_toroidal_total_profile,
      geo=geo,
      pre_crash_weight=geo.spr,
      post_crash_weight=geo.spr,
  )

  delta_j = new_j_toroidal_total - original_j_toroidal_total_profile

  # Cumulative change in enclosed toroidal current at interior faces
  # (1 .. n_rho - 1). Because area_integration(delta_j) == 0 inside
  # redistribution_mask, delta_I is analytically zero at and beyond the mixing
  # radius; masking removes any floating-point cancellation residual so psi is
  # strictly unchanged outside the redistribution zone.
  delta_I_face_inner = jnp.where(
      redistribution_mask[1:],
      math_utils.cumulative_area_integration(delta_j, geo)[:-1],
      0.0,
  )
  delta_dpsi_drho_inner = (
      delta_I_face_inner
      * (16.0 * jnp.pi**3 * constants.CONSTANTS.mu_0 * geo.Phi_b)
      / (geo.g2g3_over_rhon_face[1:-1] * geo.F_face[1:-1])
  )

  # Integrate inward from the outer boundary using the 2-point cell spacings
  # matching the FVM diffusion operator, preserving psi outside the mixing
  # radius as well as both right-boundary value and gradient. On non-uniform
  # grids, j_toroidal_total recomputed from psi uses the 3-point face_grad
  # stencil, so inside the mixing radius it does not exactly equal
  # new_j_toroidal_total; the enclosed current at and beyond the mixing radius
  # is unaffected.
  delta_psi_steps = delta_dpsi_drho_inner * original_psi_profile.cell_spacings
  delta_psi_inner = -jnp.cumsum(delta_psi_steps[::-1])[::-1]
  delta_psi = jnp.concatenate(
      [delta_psi_inner, jnp.zeros((1,), dtype=delta_psi_inner.dtype)]
  )
  new_psi = original_psi_profile.value + delta_psi

  return dataclasses.replace(
      original_psi_profile,
      value=new_psi,
  )


def _redistribute_profile(
    rho_norm_q1: array_typing.FloatScalar,
    rho_norm_mixing: array_typing.FloatScalar,
    redistribution_mask: array_typing.BoolVector,
    flattening_factor: array_typing.FloatScalar,
    original_profile: array_typing.FloatVector,
    geo: geometry.Geometry,
    pre_crash_weight: array_typing.FloatVector,
    post_crash_weight: array_typing.FloatVector,
) -> array_typing.FloatVector:
  """Redistributes a profile inside the mixing radius due to a sawtooth crash.

  Example redistributed profiles are plasma current, density, or temperature.

  The resulting redistributed profile looks as follows:
  1. Between the magnetic axis and the q=1 radius (`rho_norm_q1`), the
     profile is flattened with zero gradient on-axis and at the q=1 surface
     using a smoothstep shape (when `flattening_factor > 1.0`), or flat (when
     `flattening_factor == 1.0`).
  2. Between the q=1 radius and the mixing radius (`rho_norm_mixing`), the
     profile transitions via a cubic Hermite spline with zero gradient at the
     q=1 surface, matching both the original profile value and gradient at the
     mixing radius (C1 continuity).
  3. Outside the mixing radius, the profile is unchanged.

  The overall value of the profile at the q=1 surface is scaled so that the
  weighted integral over `rho_norm` (e.g. total particle number, thermal energy,
  or enclosed current) is conserved. `pre_crash_weight` and `post_crash_weight`
  include both the geometric integration Jacobian (`geo.vpr` for volume
  integrals, `geo.spr` for poloidal cross-section area integrals) and any
  physical weighting (e.g. density when flattening temperature).

  Derivation:
    Let y_orig(rho) be the original profile before the crash,
    y_mix = y_orig(rho_mix), and y'_mix = dy_orig/drho(rho_mix).
    Let w_pre(rho) and w_post(rho) be pre- and post-crash weighting profiles
    (including the radial integration Jacobian vpr or spr).

    The conserved original integrated quantity inside the mixing radius is:
      I_orig = int_{rho <= rho_mix} y_orig(rho) * w_pre(rho) drho

    Let C be the redistributed profile value at the q=1 surface (rho_norm_q1).
    Inside q=1 (rho<=rho_q1), with normalized coordinate r(rho) = rho / rho_q1:
      core_shape(rho) = 1 + (flattening_factor - 1) * (1 - 3*r^2 + 2*r^3)
      y_new(rho) = C * core_shape(rho)

    In the mixing zone (rho_q1 < rho <= rho_mix), with normalized coordinate
    xi(rho) = (rho - rho_q1)/(rho_mix - rho_q1) and drho_mix = rho_mix - rho_q1:
      h00(xi) = 1 - 3*xi^2 + 2*xi^3
      h01(xi) = 3*xi^2 - 2*xi^3
      h11(xi) = xi^3 - xi^2
      y_new(rho) = C * h00(xi) + y_mix * h01(xi) + (drho_mix * y'_mix) * h11(xi)

    Since y_new(rho) is affine in C, the redistributed integral decomposes as:
      I_new = int_{rho <= rho_mix} y_new(rho) * w_post(rho) drho
            = C * I_core + I_edge

    where:
      I_core = int_{rho <= rho_q1} core_shape * w_post drho
             + int_{rho_q1 < rho <= rho_mix} h00 * w_post drho
      I_edge = int_{rho_q1 < rho <= rho_mix}
                 (y_mix * h01 + drho_mix * y'_mix * h11) * w_post drho

    Setting I_new = I_orig gives the analytical solution for C:
      C = (I_orig - I_edge) / I_core

  Args:
    rho_norm_q1: The normalized radius of the q=1 surface.
    rho_norm_mixing: The normalized radius of the mixing surface.
    redistribution_mask: boolean mask for cells inside rho_norm_mixing.
    flattening_factor: Factor controlling core gradient (1.0 for flat core).
    original_profile: The original 1D profile array to be redistributed.
    geo: The geometry of the simulation at this time slice.
    pre_crash_weight: Weighting profile (including `geo.vpr` or `geo.spr`) for
      the original profile integral (e.g. `original_density * geo.vpr` when
      flattening temperature).
    post_crash_weight: Weighting profile (including `geo.vpr` or `geo.spr`) for
      redistributed shape integrals (e.g. `flattened_density * geo.vpr` when
      flattening temperature).

  Returns:
    The redistributed 1D profile array.
  """

  rho_norm = geo.rho_norm
  value_at_mixing_radius = jnp.interp(
      rho_norm_mixing, rho_norm, original_profile
  )
  grad_at_mixing_radius = jnp.interp(
      rho_norm_mixing,
      rho_norm,
      jnp.asarray(jnp.gradient(original_profile, rho_norm)),
  )

  # Normalized coordinates:
  # r_core in [0, 1] from magnetic axis to q=1 surface.
  # xi_mix in [0, 1] from q=1 surface to mixing radius.
  # Guard zero denominators on empty zones so reverse-mode AD through jnp.where
  # stays finite when rho_norm_q1 is 0 or equals rho_norm_mixing.
  drho_mix = rho_norm_mixing - rho_norm_q1
  safe_rho_norm_q1 = jnp.where(rho_norm_q1 != 0.0, rho_norm_q1, 1.0)
  safe_drho_mix = jnp.where(drho_mix != 0.0, drho_mix, 1.0)
  r_core = rho_norm / safe_rho_norm_q1
  xi_mix = (rho_norm - rho_norm_q1) / safe_drho_mix

  # Zone masks. Restrict the flat zone to the redistribution mask so that a
  # q = 1 surface beyond the last mixed cell cannot add unmixed cells to the
  # shape integrals.
  flat_zone_mask = (rho_norm <= rho_norm_q1) & redistribution_mask
  mixing_zone_mask = redistribution_mask & ~flat_zone_mask

  # 1. Core shape (rho <= rho_q1): smoothstep with zero gradient on-axis
  # and at q=1.
  core_shape = 1.0 + (flattening_factor - 1.0) * (
      1.0 - 3.0 * r_core**2 + 2.0 * r_core**3
  )

  # 2. Mixing shape (rho_q1 < rho <= rho_mix): cubic Hermite spline matching
  # (C, 0) at q=1 and (value, gradient) of original profile at mixing radius.
  # y(xi) = C * h00(xi) + y_mix * h01(xi) + (drho * y'_mix) * h11(xi)
  h00 = 1.0 - 3.0 * xi_mix**2 + 2.0 * xi_mix**3
  h01 = 3.0 * xi_mix**2 - 2.0 * xi_mix**3
  h11 = xi_mix**3 - xi_mix**2

  # Decompose redistributed profile inside mixing zone into:
  # y_new = C * core_scale_weight + edge_scale_weight
  core_scale_weight = jnp.where(flat_zone_mask, core_shape, 0.0) + jnp.where(
      mixing_zone_mask, h00, 0.0
  )
  edge_scale_weight = jnp.where(
      mixing_zone_mask,
      value_at_mixing_radius * h01
      + drho_mix * grad_at_mixing_radius * h11,
      0.0,
  )

  # Integrals for analytical solution of C (profile value at q=1).
  core_shape_integral = math_utils.cell_integration(
      core_scale_weight * post_crash_weight, geo
  )
  edge_shape_integral = math_utils.cell_integration(
      edge_scale_weight * post_crash_weight, geo
  )
  original_integrated_quantity = math_utils.cell_integration(
      jnp.where(redistribution_mask, original_profile * pre_crash_weight, 0.0),
      geo,
  )

  # Analytical solution for C (profile value at q=1).
  safe_core_shape_integral = jnp.where(
      jnp.any(redistribution_mask), core_shape_integral, 1.0
  )
  redistributed_value_q1 = (
      original_integrated_quantity - edge_shape_integral
  ) / safe_core_shape_integral

  # Reconstruct profile using the same shape functions.
  new_profile = (
      redistributed_value_q1 * core_scale_weight + edge_scale_weight
  )
  return jnp.where(redistribution_mask, new_profile, original_profile)
