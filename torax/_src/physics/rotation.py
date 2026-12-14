# Copyright 2025 DeepMind Technologies Limited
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
"""Calculations related to the rotation of the plasma."""
import dataclasses

import jax
from jax import numpy as jnp
from torax._src import array_typing
from torax._src import constants
from torax._src import math_utils
from torax._src.fvm import cell_variable
from torax._src.geometry import geometry
from torax._src.physics import psi_calculations


# pylint: disable=invalid-name
@dataclasses.dataclass(frozen=True)
class ExBRotationOutput:
  """Structured output from ExB rotation calculations.

  Attributes:
    v_ExB: Total ExB velocity profile on the face grid [m/s].
    v_ExB_poloidal_and_pressure: v_ExB from poloidal rotation and pressure
      gradient contributions [m/s].
    v_ExB_toroidal: v_ExB from toroidal velocity contribution [m/s].
    Er: Total radial electric field on the face grid [V/m].
  """

  v_ExB: array_typing.FloatVectorFace
  v_ExB_poloidal_and_pressure: array_typing.FloatVectorFace
  v_ExB_toroidal: array_typing.FloatVectorFace
  Er: array_typing.FloatVectorFace


@jax.jit
def _calculate_radial_electric_field(
    pressure_total_i: cell_variable.CellVariable,
    toroidal_angular_velocity: cell_variable.CellVariable,
    poloidal_velocity: cell_variable.CellVariable,
    n_i: cell_variable.CellVariable,
    Z_i_face: array_typing.FloatVector,
    B_pol_face: array_typing.FloatVector,
    B_tor_face: array_typing.FloatVector,
    geo: geometry.Geometry,
    two_point_mask: array_typing.BoolVectorFace | None = None,
) -> tuple[
    array_typing.FloatVectorFace,
    array_typing.FloatVectorFace,
    array_typing.FloatVectorFace,
]:
  """Calculates the radial electric field Er with separate components.

  Er = (1 / (Zi * e * ni)) * dpi/dr + v_phi * B_theta - v_theta * B_phi

  This is the main-ion radial force balance in right-handed (r, theta, phi)
  coordinates, see e.g. K. H. Burrell, "Effects of E x B velocity shear and
  magnetic shear on turbulence and transport in magnetic confinement devices",
  Phys. Plasmas 4, 1499 (1997), https://doi.org/10.1063/1.872367.

  We split Er into:
  - Er_poloidal_and_pressure: (1 / (Zi * e * ni)) * dpi/dr - v_theta * B_phi
    This contribution is from the pressure gradient and poloidal rotation.
  - Er_toroidal: v_phi * B_theta
    This contribution is from toroidal velocity.

  Args:
    pressure_total_i: Ion pressure profile (thermal + fast) as a cell variable.
    toroidal_angular_velocity: Toroidal velocity profile as a cell variable.
    poloidal_velocity: Poloidal velocity profile as a cell variable.
    n_i: Main ion density profile as a cell variable.
    Z_i_face: Main ion charge on the face grid.
    B_pol_face: Flux-surface-averaged poloidal magnetic field on the face grid.
    B_tor_face: Flux-surface-averaged toroidal magnetic field on the face grid.
    geo: Geometry object.
    two_point_mask: Optional boolean face mask indicating where to use a 2-point
      stencil for `dpi/dr` so steep IBC/pedestal gradients do not leak across
      the boundary on non-uniform grids.

  Returns:
    Er: Radial electric field [V/m] on the face grid.
    Er_poloidal_and_pressure: Er contribution from pressure gradient and
      poloidal rotation [V/m] on the face grid.
    Er_toroidal: Er contribution from toroidal velocity [V/m] on the face grid.
  """
  # Calculate dpi/dr with respect to a midplane-averaged radial coordinate.
  dpi_dr = pressure_total_i.face_grad(
      x=geo.r_mid,
      x_left=geo.r_mid_face[0],
      x_right=geo.r_mid_face[-1],
      two_point_mask=two_point_mask,
  )

  # Calculate Er
  denominator = Z_i_face * constants.CONSTANTS.q_e * n_i.face_value()

  Er_poloidal_and_pressure = (
      math_utils.safe_divide(num=jnp.array(1.0), denom=denominator, eps=1e-7)
      * dpi_dr
      - poloidal_velocity.face_value() * B_tor_face
  )

  Er_toroidal = (
      toroidal_angular_velocity.face_value()
      * geo.R_major_profile_face
      * B_pol_face
  )

  Er = Er_poloidal_and_pressure + Er_toroidal

  return Er, Er_poloidal_and_pressure, Er_toroidal


@jax.jit
def _calculate_v_ExB(
    Er: array_typing.FloatVectorFace,
    B_total_face: array_typing.FloatVectorFace,
) -> array_typing.FloatVectorFace:
  """Calculates the ExB velocity, on the face grid."""
  B_total_face = jnp.maximum(B_total_face, constants.CONSTANTS.eps)
  return jnp.where(B_total_face > 0, Er / B_total_face, 0.0)


def calculate_rotation(
    psi: cell_variable.CellVariable,
    n_i: cell_variable.CellVariable,
    Z_i_face: array_typing.FloatVector,
    toroidal_angular_velocity: cell_variable.CellVariable,
    poloidal_velocity: cell_variable.CellVariable,
    pressure_total_i: cell_variable.CellVariable,
    geo: geometry.Geometry,
    two_point_mask: array_typing.BoolVectorFace | None = None,
) -> ExBRotationOutput:
  """Calculates quantities related to the rotation of the plasma.

  Args:
    psi: Poloidal flux profile as a cell variable.
    n_i: Main ion density profile as a cell variable.
    Z_i_face: Main ion charge on the face grid.
    toroidal_angular_velocity: Toroidal velocity profile as a cell variable.
    poloidal_velocity: Poloidal velocity profile as a cell variable.
    pressure_total_i: Total ion pressure (thermal + fast) as a cell variable.
    geo: Geometry object.
    two_point_mask: Optional boolean face mask indicating where to use a 2-point
      stencil for `dpi/dr` so steep IBC/pedestal gradients do not leak across
      the boundary on non-uniform grids.

  Returns:
    ExBRotationOutput with v_ExB, separated v_ExB components, and the radial
    electric field Er.
  """

  # Flux surface average of `B_phi = F/R`.
  B_tor_face = geo.F_face / geo.R_major_profile_face  # Tesla

  # flux-surface-averaged B_theta (zero on axis or where grad(psi)=0; safe JVP).
  B_pol_squared_face = psi_calculations.calc_bpol_squared(
      geo, psi
  )  # On the face grid.
  B_pol_face = math_utils.sqrt_with_zero_gradient_at_zero(
      B_pol_squared_face
  )  # Tesla
  B_total_squared_face = B_pol_squared_face + B_tor_face**2
  B_total_face = jnp.sqrt(B_total_squared_face)

  Er, Er_poloidal_and_pressure, Er_toroidal = _calculate_radial_electric_field(
      pressure_total_i=pressure_total_i,
      toroidal_angular_velocity=toroidal_angular_velocity,
      poloidal_velocity=poloidal_velocity,
      n_i=n_i,
      Z_i_face=Z_i_face,
      B_pol_face=B_pol_face,
      B_tor_face=B_tor_face,
      geo=geo,
      two_point_mask=two_point_mask,
  )

  v_ExB = _calculate_v_ExB(Er, B_total_face)
  v_ExB_poloidal_and_pressure = _calculate_v_ExB(
      Er_poloidal_and_pressure, B_total_face
  )
  v_ExB_toroidal = _calculate_v_ExB(Er_toroidal, B_total_face)

  return ExBRotationOutput(
      v_ExB=v_ExB,
      v_ExB_poloidal_and_pressure=v_ExB_poloidal_and_pressure,
      v_ExB_toroidal=v_ExB_toroidal,
      Er=Er,
  )


@jax.jit
def calculate_face_gradient(
    value_face: array_typing.FloatVectorFace,
    r_mid_face: array_typing.FloatVectorFace,
    *,
    two_point_mask: array_typing.BoolVectorFace | None = None,
) -> array_typing.FloatVectorFace:
  """Differentiates a face-grid quantity with respect to `r_mid_face`.

  Provides radial derivatives of face-grid ExB profiles so steep IBC or
  pedestal gradients do not leak into the core. Uses centered differences at
  interior faces, one-sided backward differences where `two_point_mask` is True
  and at the outer boundary, and zero on axis.

  Args:
    value_face: Face-grid profile to differentiate.
    r_mid_face: Midplane-averaged minor radius on the face grid [m].
    two_point_mask: Optional boolean face mask (True on faces immediately left
      of IBC-constrained cells).

  Returns:
    Radial derivative `d(value_face) / d(r_mid_face)` on the face grid.
  """
  d_center = (value_face[2:] - value_face[:-2]) / (
      r_mid_face[2:] - r_mid_face[:-2]
  )
  d_back = (value_face[1:] - value_face[:-1]) / (
      r_mid_face[1:] - r_mid_face[:-1]
  )
  if two_point_mask is not None:
    d_interior = jnp.where(two_point_mask[1:-1], d_back[:-1], d_center)
  else:
    d_interior = d_center
  return jnp.concatenate([
      jnp.zeros(1, dtype=value_face.dtype),
      d_interior,
      d_back[-1:],
  ])
