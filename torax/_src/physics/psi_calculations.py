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

"""Calculations related to derived quantities from poloidal flux (psi).

Functions:
    - calc_q: Calculates the q-profile (q).
    - calc_j_toroidal_total: Calculate flux-surface-averaged toroidal current
      density.
    - calc_s: Calculates magnetic shear (s).
    - calc_s_rmid: Calculates magnetic shear (s), using midplane r as radial
      coordinate.
    - calc_Wpol: Calculates total magnetic energy (Wpol).
    - calc_li3: Calculates normalized internal inductance li3 (ITER convention).
    - calc_q95: Calculates the q-profile at 95% of the normalized poloidal flux.
    - calculate_psi_grad_constraint_from_I_p: Calculates the gradient
      constraint on the poloidal flux (psi) from I_p.
    - calculate_psidot: Calculates the loop voltage (psidot) CellVariable.
    - calc_bpol_squared: Calculates square of poloidal field (Bp).
    - j_toroidal_to_j_parallel: Calculates <j.B>/B0 from j_toroidal = dI/dS.
    - j_parallel_to_j_toroidal: Calculates j_toroidal = dI/dS from <j.B>/B0.
"""

import jax
from jax import numpy as jnp
from torax._src import array_typing
from torax._src import constants
from torax._src import jax_utils
from torax._src import math_utils
from torax._src.fvm import cell_variable
from torax._src.fvm import convection_terms
from torax._src.fvm import diffusion_terms
from torax._src.geometry import geometry

_trapz = jax.scipy.integrate.trapezoid

# pylint: disable=invalid-name


def _extrapolate_cell_profile_to_axis(
    cell_profile: array_typing.FloatVectorCell,
    geo: geometry.Geometry,
    min_rho_norm: array_typing.FloatScalar,
) -> array_typing.FloatVectorCell:
  """Extrapolates the value of a cell profile towards the axis.

  Args:
      cell_profile: The profile to extrapolate.
      geo: Tokamak geometry.
      min_rho_norm: The minimum rho_norm value below which the values are
        extrapolated.

  Returns:
      The cell profile with modified near-axis values.
  """
  # TODO(b/464285811): Replace with a more sophisticated extrapolation method
  # (eg splines)
  # Current method: Extend the value of the first cell where rho_norm >=
  # min_rho_norm to the axis.
  mask = geo.rho_norm >= min_rho_norm
  # In a boolean array, argmax returns the index of the first True and returns 0
  # if all False
  i = jnp.argmax(mask)
  clamp_profile_value = cell_profile[i]
  return jnp.where(
      mask,
      cell_profile,
      jnp.ones_like(cell_profile) * clamp_profile_value,
  )


def _extrapolate_face_profile_to_axis(
    face_profile: array_typing.FloatVectorFace,
    cell_profile: array_typing.FloatVectorCell,
    geo: geometry.Geometry,
    min_rho_norm: array_typing.FloatScalar,
) -> array_typing.FloatVectorFace:
  """Extrapolates the value of a face profile towards the axis."""
  # TODO(b/464285811): Replace with a more sophisticated extrapolation method
  # (eg splines)
  # Current method: Extend the value of the first cell where rho_norm >=
  # min_rho_norm to the axis. Note that if there is a face i s.t.
  # min_rho_norm <= rho_face_norm[i] <= first_cell_greater_than_min_rho_norm,
  # the value at this face will also be modified.
  mask = geo.rho_norm >= min_rho_norm
  i = jnp.argmax(mask)
  clamp_profile_value = cell_profile[i]
  # We need to dynamically index here to get a specific value as, because the
  # mask is on the cell grid, we can't simply do a jnp.where(mask, ...) to get
  # the face values in the following line.
  clamp_rho_norm_value = jax.lax.dynamic_index_in_dim(geo.rho_norm, i, axis=-1)
  return jnp.where(
      geo.rho_face_norm < clamp_rho_norm_value,
      clamp_profile_value,
      face_profile,
  )


def calc_q_face(
    geo: geometry.Geometry,
    psi: cell_variable.CellVariable,
) -> array_typing.FloatVectorFace:
  """Calculates the q-profile on the face grid given poloidal flux (psi)."""
  # iota is standard terminology for 1/q
  inv_iota = jnp.abs(
      (2 * geo.Phi_b * geo.rho_face_norm[1:]) / psi.face_grad()[1:]
  )

  # Use L'Hôpital's rule to calculate iota on-axis, with psi_face_grad()[0]=0.
  inv_iota0 = jnp.expand_dims(
      jnp.abs((2 * geo.Phi_b * geo.drho_norm[0]) / psi.face_grad()[1]), 0
  )

  q_face = jnp.concatenate([inv_iota0, inv_iota])
  return q_face * geo.q_correction_factor


def calc_j_toroidal_total(
    geo: geometry.Geometry,
    psi: cell_variable.CellVariable,
    min_rho_norm: array_typing.FloatScalar,
) -> tuple[
    array_typing.FloatVectorCell,
    array_typing.FloatVectorFace,
    array_typing.FloatVectorFace,
]:
  """Calculate flux-surface-averaged toroidal current density from poloidal flux.

  `j_toroidal_total` (also referred to `j_tor` in TORAX) is defined as the
  flux-surface-averaged toroidal current density, i.e:

  j_toroidal_total = dI/dS = dI/drhon / (dS/drhon) = dI/drhon / spr

  Note that this relates to the (non-flux-function) toroidal current j_phi as:

  j_toroidal_total = <j_phi/R> / <1/R>

  See Felici 2011 eq. 6.20 (10.5075/epfl-thesis-5203)

  Args:
    geo: Torus geometry.
    psi: Poloidal flux.
    min_rho_norm: Minimum rho_norm value below which current profile values are
      extrapolated to the axis to avoid numerical artifacts.

  Returns:
    j_toroidal_total: total toroidal current density [A/m2] on cell grid
    j_toroidal_total_face: total toroidal current density [A/m2] on face grid
    I_p_profile_face: cumulative total plasma current profile [A] on face grid
  """

  # pylint: disable=invalid-name
  I_p_profile_face = (
      psi.face_grad()
      * geo.g2g3_over_rhon_face
      * geo.F_face
      / geo.Phi_b
      / (16 * jnp.pi**3 * constants.CONSTANTS.mu_0)
  )

  # Calculate dI/drhon on the cell grid using finite difference of the face
  # values. This ensures that the current density is consistent with the
  # enclosed current at the boundaries of the cells.
  dI_drhon = jnp.diff(I_p_profile_face) / geo.drho_norm

  j_toroidal_total = dI_drhon / geo.spr

  # Extrapolate the axis values to avoid numerical artifacts.
  j_toroidal_total = _extrapolate_cell_profile_to_axis(
      j_toroidal_total, geo, min_rho_norm
  )

  # Convert to face grid using linear interpolation in the bulk, and set right
  # edge while preserving total current. This provides a smoother profile than
  # calculating gradients directly on faces.
  j_toroidal_total_face = math_utils.cell_to_face(
      j_toroidal_total,
      geo,
      preserved_quantity=math_utils.IntegralPreservationQuantity.SURFACE,
  )

  return j_toroidal_total, j_toroidal_total_face, I_p_profile_face


def calc_s_face(
    geo: geometry.Geometry, psi: cell_variable.CellVariable
) -> jax.Array:
  """Calculates magnetic shear on the face grid from poloidal flux (psi)."""

  # iota (1/q) should have a /2*Phib but we drop it since will cancel out in
  # the s calculation.
  iota_scaled = jnp.abs((psi.face_grad()[1:] / geo.rho_face_norm[1:]))

  # on-axis iota_scaled from L'Hôpital's rule = dpsi_face_grad / drho_norm
  # Using expand_dims to make it compatible with jnp.concatenate
  iota_scaled0 = jnp.expand_dims(
      jnp.abs(psi.face_grad()[1] / geo.drho_norm[0]), axis=0
  )

  iota_scaled = jnp.concatenate([iota_scaled0, iota_scaled])

  s_face = (
      -geo.rho_face_norm  # pyrefly: ignore[unsupported-operation]
      * jnp.gradient(iota_scaled, geo.rho_face_norm)
      / iota_scaled
  )

  return s_face  # pyrefly: ignore[bad-return]


def calc_s_rmid(
    geo: geometry.Geometry, psi: cell_variable.CellVariable
) -> jax.Array:
  """Calculates magnetic shear (s) from poloidal flux (psi).

  Version taking the derivative of iota with respect to the midplane r,
  in line with expectations from circular-derived models like QuaLiKiz.

  Args:
    geo: Torus geometry.
    psi: Poloidal flux.

  Returns:
    s_face: Magnetic shear, on the face grid.
  """

  # iota (1/q) should have a /2*Phib but we drop it since will cancel out in
  # the s calculation.
  iota_scaled = jnp.abs((psi.face_grad()[1:] / geo.rho_face_norm[1:]))

  # on-axis iota_scaled from L'Hôpital's rule = dpsi_face_grad / drho_norm
  # Using expand_dims to make it compatible with jnp.concatenate
  iota_scaled0 = jnp.expand_dims(
      jnp.abs(psi.face_grad()[1] / geo.drho_norm[0]), axis=0
  )

  iota_scaled = jnp.concatenate([iota_scaled0, iota_scaled])

  rmid_face = (geo.R_out_face - geo.R_in_face) * 0.5

  s_face = -rmid_face * jnp.gradient(iota_scaled, rmid_face) / iota_scaled  # pyrefly: ignore[unsupported-operation]

  return s_face  # pyrefly: ignore[bad-return]


def calc_bpol_squared(
    geo: geometry.Geometry, psi: cell_variable.CellVariable
) -> jax.Array:
  r"""Calculates square of poloidal field (Bp) from poloidal flux (psi).

  An identity for the poloidal magnetic field is:
  :math:`B_p = 1/R \partial \psi / \partial \rho (\nabla \rho \times e_\phi)`

  Where :math:`e_\phi` is the unit vector pointing in the toroidal direction.

  Args:
    geo: Torus geometry.
    psi: Poloidal flux.

  Returns:
    bpol2_face: Square of poloidal magnetic field, on the face grid.
  """
  bpol2_bulk = (
      (psi.face_grad()[1:] / (2 * jnp.pi)) ** 2
      * geo.g2_face[1:]
      / geo.vpr_face[1:] ** 2
  )
  bpol2_axis = jnp.array([0.0], dtype=jax_utils.get_dtype())
  bpol2_face = jnp.concatenate([bpol2_axis, bpol2_bulk])
  return bpol2_face


def calc_Wpol(
    geo: geometry.Geometry, psi: cell_variable.CellVariable
) -> jax.Array:
  """Calculates total magnetic energy (Wpol) from poloidal flux (psi)."""
  bpol2 = calc_bpol_squared(geo, psi)
  Wpol = _trapz(bpol2 * geo.vpr_face, geo.rho_face_norm) / (
      2 * constants.CONSTANTS.mu_0
  )
  return Wpol


def calc_li3(
    R_major: array_typing.FloatScalar,
    Wpol: array_typing.FloatScalar,
    I_p_total: array_typing.FloatScalar,
) -> array_typing.FloatScalar:
  """Calculates li3 based on a formulation using Wpol.

  Normalized internal inductance is defined as:
  li = <Bpol^2>_V / <Bpol^2>_LCFS where <>_V is a volume average and <>_LCFS is
  the average at the last closed flux surface.

  We use the ITER convention for normalized internal inductance defined as:
  li3 = 2*V*<Bpol^2>_V / (mu0^2 I_p^2*R_major) = 4 * Wpol / (mu0 I_p^2*R_major)

  I_p (total plasma current) enters through the integral form of Ampere's law.
  Since Wpol also corresponds to a volume integral of the poloidal field, we
  can define li3 with respect to Wpol.

  Args:
    R_major: Major radius.
    Wpol: Total magnetic energy.
    I_p_total: Total plasma current.

  Returns:
    li3: Normalized internal inductance, ITER convention.
  """
  return 4 * Wpol / (constants.CONSTANTS.mu_0 * I_p_total**2 * R_major)


def calc_q95(
    psi_norm_face: array_typing.FloatVector,
    q_face: array_typing.FloatVector,
) -> array_typing.FloatScalar:
  """Calculates q95 from the q profile and the normalized poloidal flux.

  Args:
    psi_norm_face: normalized poloidal flux
    q_face: safety factor on the face grid

  Returns:
    q95: q at 95% of the normalized poloidal flux
  """
  q95 = jnp.interp(0.95, psi_norm_face, q_face)

  return q95


def calculate_psi_grad_constraint_from_I_p(
    I_p: array_typing.FloatScalar,
    geo: geometry.Geometry,
) -> jax.Array:
  """Calculates the gradient constraint on the poloidal flux (psi) from I_p."""
  return (
      I_p  # pyrefly: ignore[bad-return]
      * (16 * jnp.pi**3 * constants.CONSTANTS.mu_0 * geo.Phi_b)
      / (geo.g2g3_over_rhon_face[-1] * geo.F_face[-1])
  )


def calculate_psi_value_constraint_from_v_loop(
    dt: array_typing.FloatScalar,
    theta: array_typing.FloatScalar,
    v_loop_lcfs_t: array_typing.FloatScalar,
    v_loop_lcfs_t_plus_dt: array_typing.FloatScalar,
    psi_lcfs_t: array_typing.FloatScalar,
    current_diffusion_time_reduction_factor: array_typing.FloatScalar = 1.0,
) -> jax.Array:
  """Calculates the value constraint on the poloidal flux for the next time step from loop voltage."""
  theta_weighted_v_loop_lcfs = (
      1 - theta
  ) * v_loop_lcfs_t + theta * v_loop_lcfs_t_plus_dt
  effective_dt = dt * current_diffusion_time_reduction_factor
  return jnp.asarray(psi_lcfs_t + theta_weighted_v_loop_lcfs * effective_dt)


def calculate_psidot_from_psi_sources(
    *,
    psi_sources: array_typing.FloatVector,
    sigma: array_typing.FloatVector,
    psi: cell_variable.CellVariable,
    geo: geometry.Geometry,
    phi_b_dot: array_typing.FloatScalar,
    psi_diffusivity_multiplier_face: array_typing.FloatVectorFace | None = None,
) -> jax.Array:
  """Calculates psidot (loop voltage) from the sum of the psi sources."""

  # Calculate transient term
  consts = constants.CONSTANTS
  toc_psi = (
      geo.rho_norm
      * sigma
      * consts.mu_0
      * 16
      * jnp.pi**2
      * geo.Phi_b**2
      / geo.F**2
  )
  # Calculate diffusion term coefficient
  d_face_psi = geo.g2g3_over_rhon_face
  if psi_diffusivity_multiplier_face is not None:
    d_face_psi = d_face_psi * psi_diffusivity_multiplier_face
  v_face_psi = jnp.zeros_like(d_face_psi)

  # Add effective phi_b_dot poloidal flux source term
  psi_sources += (
      8.0
      * jnp.pi**2
      * consts.mu_0
      * phi_b_dot
      * geo.Phi_b
      * geo.rho_norm**2
      * sigma
      / geo.F**2
      * psi.grad()
  )

  diffusion_mat, diffusion_vec = diffusion_terms.make_diffusion_terms(
      d_face_psi, psi
  )
  conv_mat, conv_vec = convection_terms.make_convection_terms(
      v_face_psi, d_face_psi, psi  # pyrefly: ignore[bad-argument-type]
  )

  c_mat = diffusion_mat + conv_mat
  c = diffusion_vec + conv_vec + psi_sources

  return (c_mat.matvec(psi.value) + c) / toc_psi  # pyrefly: ignore[bad-return]


def calculate_psidot(
    *,
    psi: cell_variable.CellVariable,
    sigma: array_typing.FloatVectorCell,
    psi_sources: array_typing.FloatVectorCell,
    geo: geometry.Geometry,
    evolve_current: bool,
    phi_b_dot: array_typing.FloatScalar,
    prescribed_psidot: array_typing.FloatVectorCell | None = None,
    right_face_constraint: array_typing.FloatScalar | None = None,
    right_face_grad_constraint: array_typing.FloatScalar | None = None,
    psi_diffusivity_multiplier_face: array_typing.FloatVectorFace | None = None,
) -> cell_variable.CellVariable:
  """Calculates the loop voltage (psidot) CellVariable.

  When `evolve_current` is False and `prescribed_psidot` is provided, uses the
  prescribed profile; otherwise computes `psidot` on the cell grid from spatial
  Ohm's law via `calculate_psidot_from_psi_sources`.

  Sets the right-face boundary condition consistently with `psi`:
  - Under v_loop_lcfs boundary conditions, `right_face_constraint` is applied
    as a Dirichlet constraint (`v_loop_lcfs`).
  - Under I_p boundary conditions, `right_face_grad_constraint` (the rate of
    change of the prescribed psi right-face gradient) is applied as a Neumann
    constraint, so that the LCFS value
    `psidot_value[-1] + right_face_grad_constraint * drho_norm[-1] / 2` matches
    the time derivative of the psi right-face value.

  Args:
    psi: Poloidal flux CellVariable.
    sigma: Neoclassical parallel conductivity on the cell grid.
    psi_sources: Sum of non-inductive parallel current sources (<j_ni.B>/B_0) on
      the cell grid.
    geo: Tokamak geometry.
    evolve_current: Whether the poloidal flux equation is being evolved.
    phi_b_dot: Time derivative of the toroidal magnetic flux at the plasma
      boundary (LCFS) [Wb/s].
    prescribed_psidot: Optional prescribed psidot profile on the cell grid, used
      only when `evolve_current` is False.
    right_face_constraint: Optional right-face Dirichlet value constraint on
      psidot [V] (`v_loop_lcfs` under v_loop_lcfs boundary conditions). Mutually
      exclusive with `right_face_grad_constraint`.
    right_face_grad_constraint: Optional right-face radial gradient constraint
      on psidot [Wb/s] under I_p boundary conditions. Mutually exclusive with
      `right_face_constraint`; exactly one must be provided.
    psi_diffusivity_multiplier_face: Optional face-grid multiplier for poloidal
      flux diffusion (`d_face_psi`) [dimensionless], e.g. from continuous
      sawtooth `anomalous_psi_diffusion`.

  Returns:
    A `CellVariable` representing `psidot` on `geo.rho_face_norm`.

  Raises:
    ValueError: If neither or both of `right_face_constraint` and
      `right_face_grad_constraint` are provided.
  """
  if not evolve_current and prescribed_psidot is not None:
    psidot_value = prescribed_psidot
  else:
    psidot_value = calculate_psidot_from_psi_sources(
        psi_sources=psi_sources,
        sigma=sigma,
        psi=psi,
        geo=geo,
        phi_b_dot=phi_b_dot,
        psi_diffusivity_multiplier_face=psi_diffusivity_multiplier_face,
    )
  return cell_variable.CellVariable(
      value=psidot_value,
      face_centers=geo.rho_face_norm,
      right_face_constraint=right_face_constraint,
      right_face_grad_constraint=right_face_grad_constraint,
  )


def calculate_j_parallel_anomalous_psi_diffusion(
    psi: cell_variable.CellVariable,
    geo: geometry.Geometry,
    psi_diffusivity_multiplier_face: array_typing.FloatVectorFace,
) -> array_typing.FloatVectorCell:
  """Calculates effective parallel current density from anomalous psi diffusion.

  Computes the cell-grid effective parallel current density
  `<j_anomalous_psi_diff.B>/B_0` [A/m^2] whose poloidal-flux PDE source term
  matches the extra diffusion operator
  `d/drho_norm((multiplier - 1) * d_face_psi * dpsi/drho_norm)`. Because the
  LCFS multiplier is pinned to 1, this current integrates to zero over the
  plasma cross-section (removing current inside q < 1 and depositing it around
  q ~ 1) and closes `j_tot = j_ohmic + j_non_inductive + j_anomalous_psi_diff`.
  Returns zeros when `psi_diffusivity_multiplier_face` is identically 1.

  Args:
    psi: Poloidal flux CellVariable.
    geo: Tokamak geometry.
    psi_diffusivity_multiplier_face: Face-grid multiplier applied to poloidal
      flux diffusion (`d_face_psi`) [dimensionless].

  Returns:
    Effective parallel current density `<j_anomalous_psi_diff.B>/B_0` on the
    cell grid [A/m^2].
  """
  delta_d_face_psi = (
      psi_diffusivity_multiplier_face - 1.0
  ) * geo.g2g3_over_rhon_face
  diffusion_mat, diffusion_vec = diffusion_terms.make_diffusion_terms(
      delta_d_face_psi, psi
  )
  delta_rhs_psi = diffusion_mat.matvec(psi.value) + diffusion_vec
  prefactor = (
      8.0
      * geo.vpr
      * jnp.pi**2
      * constants.CONSTANTS.mu_0
      * geo.Phi_b
      * geo.B_0
      / geo.F**2
  )
  return jnp.asarray(-delta_rhs_psi / prefactor)


def j_toroidal_to_j_parallel(
    j_toroidal: array_typing.FloatVectorCell,
    geo: geometry.Geometry,
    min_rho_norm: array_typing.FloatScalar,
) -> array_typing.FloatVectorCell:
  r"""Calculates <j.B>/B0 from j_tor = dI/dS.

  Operates only on the cell grid.

  The relationship is

  .. math::

    \frac{\langle j.B \rangle}{B_0} =
      \frac{F \langle 1/R^2 \rangle}{2 \pi \rho B_0^2}
      \left(
        F \frac{\partial I}{\partial \rho}
        - \frac{\partial F}{\partial \rho} I
      \right)

  where :math:`\frac{\partial I}{\partial \rho} =
    j_{\mathrm{tor}} \frac{\partial S}{\partial \rho}`.

  See Eq 45 in
  https://users.euro-fusion.org/pages/data-cmg/wiki/files/JETTO_current.pdf

  Args:
    j_toroidal: Toroidal current density [A/m2] on the cell grid.
    geo: Tokamak geometry.
    min_rho_norm: Minimum rho_norm value below which current profile values are
      extrapolated to the axis to avoid numerical artifacts.

  Returns:
    j_parallel: Parallel current density [A/m2] on the cell grid.
  """
  # Plasma current on the face grid
  I_face = jnp.concatenate([
      jnp.array([0.0]),
      math_utils.cumulative_area_integration(j_toroidal, geo),
  ])

  # d/drho (I/F) on the cell grid
  # First-order finite difference on the face grid gives values at cell centers
  d_drho_I_over_F = jnp.diff(I_face / geo.F_face) / jnp.diff(geo.rho_face)

  # <j.B>/B0 on the cell grid
  j_dot_B_over_B0 = (
      geo.F**3 * geo.g3 / (2 * jnp.pi * geo.rho * geo.B_0**2) * d_drho_I_over_F
  )

  # Extrapolate to axis to avoid numerical artifacts due to rho -> 0
  return _extrapolate_cell_profile_to_axis(j_dot_B_over_B0, geo, min_rho_norm)


def j_parallel_to_j_toroidal(
    j_parallel: array_typing.FloatVectorCell,
    geo: geometry.Geometry,
    min_rho_norm: array_typing.FloatScalar,
) -> array_typing.FloatVectorCell:
  r"""Calculates j_toroidal = dI/dS from <j.B>/B0.

  Operates only on the cell grid.

  The relationship is

  .. math::
    j_\mathrm{tor} = \frac{\partial}{\partial S} \left(2 \pi B_0^2 F
    \int_{0}^{\rho}
    \frac{\langle j.B \rangle}{B_0 F^3 \langle 1/R^2 \rangle} \rho'
    d\rho'\right)

  See Eq 57
  https://users.euro-fusion.org/pages/data-cmg/wiki/files/JETTO_current.pdf

  Args:
    j_parallel: Parallel current density [A/m2] on the cell grid.
    geo: Tokamak geometry.
    min_rho_norm: Minimum rho_norm value below which current profile values are
      extrapolated to the axis to avoid numerical artifacts.

  Returns:
    j_toroidal: Toroidal current density [A/m2] on the cell grid.
  """
  # Calculate integral term
  integrand_cell = j_parallel / (geo.F**3 * geo.g3) * geo.rho
  integral_face = jnp.concatenate([
      jnp.array([0.0]),
      # cumulative_cell_integration integrates wrt rho_norm, so we multiply by
      # rho_b to convert to integration wrt rho
      math_utils.cumulative_cell_integration(integrand_cell * geo.rho_b, geo),
  ])

  # Plasma current on the face grid
  I_face = 2 * jnp.pi * geo.B_0**2 * geo.F_face * integral_face

  # Area on the face grid
  S_face = jnp.concatenate([
      jnp.array([0.0]),
      math_utils.cumulative_area_integration(jnp.ones_like(geo.rho_norm), geo),
  ])

  # j_toroidal = dI/dS on the cell grid
  # First-order finite difference on the face grid gives values at cell centers
  j_tor = jnp.diff(I_face) / jnp.diff(S_face)

  # Extrapolate to axis to avoid numerical artifacts
  return _extrapolate_cell_profile_to_axis(j_tor, geo, min_rho_norm)
