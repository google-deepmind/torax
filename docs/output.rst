.. _output:

Simulation output structure
###########################

TORAX file output can be written to a NetCDF file. If running with the
``run_simulation_main.py`` or ``run_torax`` CLI script, output is saved to
``state_history_<timestamp>.nc`` in the directory set via the ``--output_dir``
flag (defaulting to ``/tmp/torax_results/``).

When running TORAX programmatically via ``torax.run_simulation()``, outputs
are returned as a ``torax.StateHistory`` object. An ``xarray.DataTree`` can be
obtained using ``state_history.simulation_output_to_xr()``. To save it to
disk at a specific path, use the ``to_netcdf()`` method:

.. code-block:: python

  data_tree.to_netcdf('path/to/my_output/state_history.nc')


We currently support the below output structure for Torax V2.

The output is an |xarray_datatree|.

The DataTree is a hierarchical structure containing ``xarray.DataSet``
objects, including:

* :ref:`numerics <output_numerics>` containing simulation numeric quantities.
* :ref:`scalars <output_scalars>` containing scalar quantities.
* :ref:`profiles <output_profiles>` containing 1D profile quantities.
* :ref:`edge <output_edge>` containing edge model quantities (when an edge model
  is configured).
* ``auxiliary`` containing auxiliary datasets, such as
  ``auxiliary/turbulent_transport/core/<model_name>`` and
  ``auxiliary/turbulent_transport/pedestal/<model_name>`` for per-model
  turbulent transport coefficients and mode contributions.
* ``model_state`` containing internal model state datasets used for file
  restarts (present when any configured model exports state).

Where sensible we have aimed to match names used by the IMAS standard.

Also, note that, TORAX does not have a specific COCOS it
adheres to, yet. Our team is working on aligning to a specific standard COCOS
on both the input and output. (CHEASE, which is COCOS 2 is still the supported
way to provide geometric inputs to TORAX, and we will continue to support CHEASE
as an input method, regardless of which COCOS we choose.)

Dimensions
==========

The DataTree/Dataset variables can have the following dimensions:

* (time)
* (time, space)

There are three named variants of spatial dimension:

* **rho_cell_norm**: corresponding to the ``torax.fvm`` cell grid.
* **rho_face_norm**: corresponding to the ``torax.fvm`` face grid.
* **rho_norm**: corresponding to the ``torax.fvm`` cell grid plus boundary
  values.

See :ref:`fvm` for more details on the grids.

In all subsequent lists, the dimensions associated with each variable or
coordinate will be surrounded by parentheses, e.g. (time, rho_norm).

Coordinates
===========

All the ``Dataset`` objects in the output contains the following Coordinates.
In order for users of TORAX outputs to not have to worry about TORAX internals
such as interpolation routines or the grid on which a value is computed we
provide outputs on three different grids depending on the available data for an
output. Some TORAX outputs are only computed on the face grid (such as transport
coefficients), some only on the cell (such as source profiles) and some are
computed on both (like the core profiles evolved by the PDE).
In cases where both are computed we merge the computed quantities into a single
output on the cell grid as well as the left and right face values. These
different grids exist due to the finite-volume method.

* ``time`` (time)
    Times corresponding to each simulation timestep, in units of [:math:`s`].

* ``rho_norm`` (rho_cell + boundary values)
   Normalized toroidal flux coordinate (see :ref:`glossary`) on the fvm cell
   grid. The array size is set in the input config by ``geometry['nrho']+2``.

* ``rho_cell_norm`` (rho_cell)
    Normalized toroidal flux coordinate (see :ref:`glossary`) on the fvm cell
    grid. The array size is set in the input config by ``geometry['nrho']``.

* ``rho_face_norm`` (rho_face)
    Normalized toroidal flux coordinate (see :ref:`glossary`) on the fvm face
    grid. The array size is ``geometry['nrho']+1``.

The coordinate for a given data variable is then attached to the given variable.

Top level dataset
=================
The top level dataset contains the config used to run the simulation. This can
be used to rerun a simulation with the same input. Otherwise the top level
only has references to the child datasets.

``attrs`` ()
  The ``attrs`` field of a Dataset is used to store metadata about the Dataset
  as a dictionary. We use this field to store the input config as a json string
  under the ``config`` key.

To retrieve the input config, see :ref:`output_examples` below.

Child datatrees
===============
The following datatrees are child nodes, the title of each section is the name
of the child ``DataTree``.

.. _output_numerics:

numerics
--------
The ``numerics`` dataset contains the following data variables.

``inner_solver_iterations`` (time)
  Number of inner solver iterations.

``outer_solver_iterations`` (time)
  Number of outer solver iterations. This will either be 1 or in the case of
  any adaptive steps being taken, 1 + ``num_adaptive_steps``

``sawtooth_crash`` (time)
  Boolean array with a length equal to the number of simulation timesteps,
  indicating whether the state at that timestep corresponds to a
  post-sawtooth-crash state.

``sim_error`` ()
  Integer providing further information on the simulation error state:

  * 0 if no error.

  * 1 if a NaN is detected in the state or post-processed outputs.

  * 2 if quasineutrality is violated.

  * 3 if negative temperatures or densities are detected.

  * 4 if the minimum timestep, as set by ``time_step_calculator.min_dt`` is reached.

  * 5 if low temperature collapse is detected (T < T_min_eV).

  * 6 if the simulation did not reach the final timestep ``t_final``.

.. _output_profiles:

profiles
--------

This dataset contains radial profiles of various plasma parameters at different
times. The radial coordinate is the normalized toroidal flux coordinate. Note
that the output structure is dependent on the input config for the
:ref:`geometry <geometry_doc>` and :ref:`sources <sources_config>` fields.

Note that certain profiles are only output for specific input configurations.
These are called out in the list of profiles below, and generally relate to:

* :ref:`sources <sources_config>` profiles which are only output if the source
  is active.

* :ref:`geometry <geometry_doc>` profiles which are only output for non
  ``circular`` geometries.

For current density profiles, TORAX outputs both parallel (``j_parallel_*``) and
toroidal (``j_toroidal_*``) current densities:

* ``j_parallel_*`` is the flux-surface-averaged parallel current density
  normalized by the magnetic field at the magnetic axis,
  :math:`j_\parallel \equiv \frac{\langle \mathbf{j} \cdot \mathbf{B} \rangle}{B_0}`.

* ``j_toroidal_*`` is the flux-surface-averaged toroidal current density (the
  radial derivative of enclosed toroidal plasma current :math:`I` with respect
  to poloidal cross-sectional area :math:`S`),
  :math:`j_{\mathrm{toroidal}} \equiv \frac{\partial I}{\partial S} = \frac{\langle j_\phi / R \rangle}{\langle 1 / R \rangle}`,
  where :math:`j_\phi` is the local toroidal current density and :math:`R` is
  the major radius.

``area`` (time, rho_norm)
  Poloidal cross-sectional area of each flux surface [:math:`m^2`].

``chi_neo_e`` (time, rho_face_norm)
  Neoclassical electron heat conductivity [:math:`m^2/s`]. Set to zero if
  neoclassical transport is disabled or unconfigured.

``chi_neo_i`` (time, rho_face_norm)
  Neoclassical ion heat conductivity [:math:`m^2/s`]. Set to zero if
  neoclassical transport is disabled or unconfigured.

``chi_turb_e`` (time, rho_face_norm)
  Total turbulent electron heat conductivity [:math:`m^2/s`].

``chi_turb_i`` (time, rho_face_norm)
  Total turbulent ion heat conductivity [:math:`m^2/s`].

``D_neo_e`` (time, rho_face_norm)
  Neoclassical electron particle diffusivity [:math:`m^2/s`]. Set to zero if
  neoclassical transport is disabled or unconfigured.

``D_turb_e`` (time, rho_face_norm)
  Total turbulent electron particle diffusivity [:math:`m^2/s`].

``delta`` (time, rho_face_norm)
  Average of upper and lower triangularity of each flux surface [dimensionless].

``delta_lower`` (time, rho_face_norm)
  Lower triangularity of each flux surface [dimensionless].

``delta_upper`` (time, rho_face_norm)
  Upper triangularity of each flux surface [dimensionless].

``elongation`` (time, rho_norm)
  Elongation of each flux surface [dimensionless].

``epsilon`` (time, rho_norm)
  Local inverse aspect ratio at each flux surface [dimensionless].

``F`` (time, rho_norm)
  Flux function :math:`F=B_{tor}R` , constant on any given flux surface
  [:math:`T m`].

``FFprime`` (time, rho_face_norm)
  :math:`FF'`, where :math:`F'` is the derivative of the flux function with
  respect to poloidal flux [:math:`m^2 T^2 / Wb`].

``g0`` (time, rho_norm)
  Flux surface averaged :math:`\nabla V`, the radial derivative of the plasma
  volume [:math:`m^2`].

``g0_over_vpr`` (time, rho_face_norm)
  Ratio of g0 to vpr [dimensionless].

``g1`` (time, rho_norm)
  Flux surface averaged :math:`(\nabla V)^2` [:math:`m^4`].

``g1_over_vpr`` (time, rho_norm)
  Ratio of g1 to vpr [dimensionless].

``g1_over_vpr2`` (time, rho_norm)
  Ratio of g1 to vpr-squared [dimensionless].

``g2`` (time, rho_norm)
  Flux surface averaged :math:`\frac{(\nabla V)^2}{R^2}`, where R is the major
  radius along the flux surface being averaged [:math:`m^2`].

``g2g3_over_rhon`` (time, rho_norm)
  Ratio of g2g3 to the normalized toroidal flux coordinate rho_norm
  [dimensionless].

``g3`` (time, rho_norm)
  Flux surface averaged :math:`\frac{1}{R^2}` [:math:`m^{-2}`].

``gm4`` (time, rho_norm)
  Flux surface averaged :math:`\frac{1}{B^2}` [:math:`T^{-2}`].

``gm5`` (time, rho_norm)
  Flux surface averaged :math:`B^2` [:math:`T^2`].

``gm9`` (time, rho_norm)
  Flux surface averaged :math:`\frac{1}{R}` [:math:`m^{-1}`].

``I_p_profile`` (time, rho_face_norm)
  Total cumulative current profile [:math:`A`].

``j_parallel_bootstrap`` (time, rho_norm)
  Parallel bootstrap current density [:math:`A/m^2`].

``j_parallel_ecrh`` (time, rho_cell_norm)
  Parallel electron cyclotron heating current density [:math:`A/m^2`]. Only output if
  ``ecrh`` source is active.

``j_parallel_external`` (time, rho_cell_norm)
  Total parallel external current density (including generic and ECRH current)
  [:math:`A/m^2`].

``j_parallel_generic_current`` (time, rho_cell_norm)
  Parallel generic external non-inductive current density [:math:`A/m^2`]. Only
  output if ``generic_current`` source is active.

``j_parallel_nbi`` (time, rho_cell_norm)
  Parallel neutral beam injection current density [:math:`A/m^2`]. Only output
  if ``nbi`` source is active.

``j_parallel_non_inductive`` (time, rho_cell_norm)
  Total parallel non-inductive current density (including bootstrap and external)
  [:math:`A/m^2`].

``j_parallel_ohmic`` (time, rho_cell_norm)
  Parallel Ohmic current density [:math:`A/m^2`]. When continuous sawteeth are
  active in ``anomalous_psi_diffusion`` mode, the effective current density
  ``auxiliary/sawtooth/j_parallel_anomalous_psi_diffusion`` is excluded so
  :math:`j_{\parallel,\text{ohmic}} + j_{\parallel,\text{non\_inductive}} + j_{\parallel,\text{anomalous\_psi\_diffusion}} = j_{\parallel,\text{total}}`
  (IMAS ``profiles_1d.j_ohmic`` exports ``-j_parallel_ohmic``).

``j_parallel_total`` (time, rho_cell_norm)
  Total parallel current density
  :math:`j_\parallel \equiv \frac{\langle \mathbf{j} \cdot \mathbf{B} \rangle}{B_0}`
  [:math:`A/m^2`].

``j_toroidal_bootstrap`` (time, rho_norm)
  Toroidal bootstrap current density [:math:`A/m^2`].

``j_toroidal_ecrh`` (time, rho_cell_norm)
  Toroidal electron cyclotron heating current density [:math:`A/m^2`]. Only output if
  ``ecrh`` source is active.

``j_toroidal_external`` (time, rho_cell_norm)
  Total toroidal external current density (including generic and ECRH current)
  [:math:`A/m^2`].

``j_toroidal_generic_current`` (time, rho_cell_norm)
  Toroidal generic external non-inductive current density [:math:`A/m^2`]. Only output if
  ``generic_current`` source is active.

``j_toroidal_nbi`` (time, rho_cell_norm)
  Toroidal neutral beam injection current density [:math:`A/m^2`].

``j_toroidal_non_inductive`` (time, rho_cell_norm)
  Total toroidal non-inductive current density (including bootstrap and external)
  [:math:`A/m^2`].

``j_toroidal_ohmic`` (time, rho_cell_norm)
  Toroidal ohmic current density [:math:`A/m^2`]. When continuous sawteeth are
  active in ``anomalous_psi_diffusion`` mode,
  ``auxiliary/sawtooth/j_toroidal_anomalous_psi_diffusion`` is excluded
  (consistent with ``j_parallel_ohmic``).

``j_toroidal_total`` (time, rho_norm)
  Total toroidal current density
  :math:`j_{\mathrm{toroidal}} \equiv \frac{\partial I}{\partial S} = \frac{\langle j_\phi / R \rangle}{\langle 1 / R \rangle}`
  [:math:`A/m^2`].

``magnetic_shear`` (time, rho_face_norm)
  Magnetic shear [dimensionless], defined as
  :math:`-\frac{\hat{\rho}}{\iota}\frac{\partial\iota}{\partial\hat{\rho}}`,
  where :math:`\iota \equiv 1/q` .

``main_ion_fractions`` (main_ion_symbol, time)
  Relative fractional abundance of each main ion species. [dimensionless].

``n_e`` (time, rho_norm)
  Electron density [:math:`m^{-3}`].

``n_i`` (time, rho_norm)
  Main ion density [:math:`m^{-3}`].

``n_impurity_bundled`` (time, rho_norm)
  Bundled impurity particle density for 2-ion transport models [:math:`m^{-3}`].

``n_impurity_species`` (impurity_symbol, time, rho_cell_norm)
  True impurity density per species [:math:`m^{-3}`].

``n_impurity_total`` (time, rho_norm)
  Total impurity particle density [:math:`m^{-3}`].

``p_alpha_e`` (time, rho_cell_norm)
  Fusion alpha heating power density to electrons [:math:`W/m^3`]. Only output
  if ``fusion`` source is active.

``p_alpha_i`` (time, rho_cell_norm)
  Fusion alpha heating power density to ions [:math:`W/m^3`]. Only output if
  ``fusion`` source is active.

``p_bremsstrahlung_e`` (time, rho_cell_norm) [:math:`W/m^3`]
  Bremsstrahlung heat sink density (only relevant for electrons). Only
  output if ``bremsstrahlung`` source is active.

``p_cyclotron_radiation_e`` (time, rho_cell_norm) [:math:`W/m^3`]
  Cyclotron radiation heat sink density (only relevant for electrons). Only
  output if ``cyclotron_radiation`` source is active.

``p_ecrh_e`` (time, rho_cell_norm)
  Electron cyclotron heating power density (only relevant for electrons)
  [:math:`W/m^3`]. Only output if ``ecrh`` source is active.

``p_ei_exchange_e`` (time, rho_cell_norm)
  Ion-electron heat exchange power density profile to electrons
  [:math:`W/m^3`]. Equal to ``-p_ei_exchange_i``.

``p_ei_exchange_i`` (time, rho_cell_norm)
  Ion-electron heat exchange power density profile to ions [:math:`W/m^3`].

``p_generic_heat_e`` (time, rho_cell_norm)
  Generic external heat source power density to electrons [:math:`W/m^3`]. Only
  output if ``generic_heat`` source is active.

``p_generic_heat_i`` (time, rho_cell_norm)
  Generic external heat source power density to ions [:math:`W/m^3`]. Only
  output if ``generic_heat`` source is active.

``p_icrh_e`` (time, rho_cell_norm)
  Ion cyclotron heating power density to electrons [:math:`W/m^3`]. Only output
  if ``icrh`` source is active.

``p_icrh_i`` (time, rho_cell_norm)
  Ion cyclotron heating power density to ions [:math:`W/m^3`]. Only output if
  ``icrh`` source is active.

``p_impurity_radiation_e`` (time, rho_cell_norm)
  Impurity radiation heat sink density (only relevant for electrons)
  [:math:`W/m^3`]. Only output if ``impurity_radiation`` source is active.

``p_nbi_e`` (time, rho_cell_norm)
  Neutral beam injection heating power density to electrons [:math:`W/m^3`].
  Only output if ``nbi`` source is active.

``p_nbi_i`` (time, rho_cell_norm)
  Neutral beam injection heating power density to ions [:math:`W/m^3`]. Only
  output if ``nbi`` source is active.

``p_ohmic_e`` (time, rho_cell_norm)
  Ohmic heating power density to electrons [:math:`W/m^3`], evaluating the
  total inductive electromagnetic work
  :math:`\langle \mathbf{E} \cdot \mathbf{j}_\mathrm{tot} \rangle` (including
  the non-inductive cross term, so it can be negative during current
  overdrive, whereas ``j_parallel_ohmic`` isolates the collisional current).
  See :ref:`output_auxiliary_ohmic` for the three-term breakdown. Only output
  if ``ohmic`` source is active.

``Phi`` (time, rho_norm)
  Toroidal magnetic flux at each radial grid point [:math:`Wb`].

``poloidal_velocity`` (time, rho_norm)
  Poloidal velocity on the face grid [:math:`m/s`].

``pprime`` (time, rho_face_norm)
  Derivative of total pressure with respect to poloidal flux [:math:`Pa/Wb`].

``pressure_thermal_e`` (time, rho_norm)
  Electron thermal pressure [:math:`Pa`].

``pressure_thermal_i`` (time, rho_norm)
  Ion thermal pressure  [:math:`Pa`].

``pressure_thermal_total`` (time, rho_norm)
  Total thermal pressure [:math:`Pa`].

``psi`` (time, rho_norm)
  Poloidal flux profile :math:`\psi` [:math:`Wb`].

``psi_from_geo`` (time, rho_cell_norm)
  Poloidal flux provided by the input geometry file (NOT psi calculated
  self-consistently by the TORAX PDE) on the cell grid [:math:`Wb`].

``psi_from_I_p`` (time, rho_norm)
  Poloidal flux calculated from the current profile provided by the input
  geometry file (NOT psi calculated self-consistently by the TORAX PDE)
  [:math:`Wb`].

``psi_norm`` (time, rho_face_norm)
  Normalized poloidal flux profile [dimensionless].

``q`` (time, rho_face_norm)
  Safety factor profile on the face grid [dimensionless].

``radial_electric_field`` (time, rho_norm)
  Radial electric field on the face grid [:math:`V/m`].

``radiation_impurity_species`` (impurity_symbol, time, rho_cell_norm)
  Impurity radiation power density per species [:math:`W/m^3`]. Only output
  if the ``mavrin_fit`` model is active for ``impurity_radiation``. In this
  case, the radiation corresponds to combined line radiation and Bremsstrahlung
  from the ADAS-based Mavrin fit model. When Mavrin is active, the separate
  ``bremsstrahlung`` source automatically excludes the impurity contribution
  to avoid double-counting (computing only main-ion Bremsstrahlung).

``R_in`` (time, rho_norm)
  Inner (minimum) radius of each flux surface [:math:`m`].

``r_mid`` (time, rho_norm)
  Mid-plane radius of each flux surface [:math:`m`].

``R_out`` (time, rho_norm)
  Outer (maximum) radius of each flux surface [:math:`m`].

``R_major_profile`` (time, rho_norm)
  Local major radius of each flux surface [:math:`m`].

``s_gas_puff`` (time, rho_cell_norm)
  Gas puff particle source density [:math:`s^{-1} m^{-3}`]. Only output if
  ``gas_puff`` source is active.

``s_generic_particle`` (time, rho_cell_norm)
  Generic particle source density [:math:`s^{-1} m^{-3}`]. Only output if
  ``generic_particle`` source is active.

``s_nbi`` (time, rho_cell_norm)
  Neutral beam injection particle source density [:math:`s^{-1} m^{-3}`]. Only
  output if ``nbi`` source is active.

``s_pellet`` (time, rho_cell_norm)
  Pellet particle source density [:math:`s^{-1} m^{-3}`]. Only output if
  ``pellet`` source is active.

``sigma_parallel`` (time, rho_norm)
  Plasma conductivity parallel to the magnetic field [:math:`S/m`]. When
  continuous sawteeth are active in ``anomalous_resistivity`` mode, this
  reflects the effective conductivity
  :math:`\sigma_{\text{eff}} = \sigma_{\text{neo}} \cdot \text{sigma\_multiplier}`.

``spr`` (time, rho_norm)
  Derivative of plasma surface area enclosed by each flux surface, with respect
  to the normalized toroidal flux coordinate rho_norm [:math:`m^2`].

``T_e`` (time, rho_norm)
  Electron temperature [:math:`keV`].

``T_i`` (time, rho_norm)
  Ion temperature [:math:`keV`].

``toroidal_angular_velocity`` (time, rho_norm)
  Toroidal angular velocity [:math:`rad/s`].

``v_loop`` (time, rho_norm)
  Loop voltage profile :math:`V_{loop}=\frac{\partial\psi}{\partial t}`
  [:math:`V`].

``volume`` (time, rho_norm)
  Plasma volume enclosed by each flux surface [:math:`m^3`].

``vpr`` (time, rho_norm)
  Derivative of plasma volume enclosed by each flux surface with respect to the
  normalized toroidal flux coordinate rho_norm [:math:`m^3`].

``V_neo_e`` (time, rho_face_norm)
  Neoclassical electron particle convection velocity [:math:`m/s`]. Contains
  all components apart from the Ware pinch, which is output separately. Set to
  zero if neoclassical transport is disabled or unconfigured.

``V_neo_ware_e`` (time, rho_face_norm)
  Ware pinch electron particle convection velocity [:math:`m/s`], i.e. the
  component of neoclassical convection arising from the parallel electric field.
  Set to zero if neoclassical transport is disabled or unconfigured.

``V_turb_e`` (time, rho_face_norm)
  Turbulent electron particle convection [:math:`m/s`].

``Z_eff`` (time, rho_norm)
  Effective charge profile defined as
  :math:`(Z_i^2 n_i + \sum_k Z_k^2 n_k) / n_e` [dimensionless].

``Z_i`` (time, rho_norm)
  Averaged main ion charge profile [dimensionless].

``Z_impurity_average`` (time, rho_norm)
  Mean impurity charge profile :math:`\langle Z \rangle = \sum_k f_k Z_k`,
  weighted by fractional impurity abundance [dimensionless].

``Z_impurity_bundled`` (time, rho_norm)
  Bundled impurity charge profile :math:`\langle Z^2 \rangle / \langle Z \rangle`
  [dimensionless].

``Z_impurity_species`` (impurity_symbol, time, rho_cell_norm)
  True averaged impurity charge state per species [dimensionless].

.. _output_scalars:

scalars
-------

This dataset contains time-dependent scalar quantities describing global plasma
properties and characteristics, as well as scalar edge geometry quantities.

``angle_of_incidence_target`` (time)
  Angle between magnetic field line and divertor target [degrees]. Only present
  if provided by MEQ geometry.

``a_minor`` (time)
  Minor radius [:math:`m`].

``A_i`` (time)
  Averaged main ion mass [amu].

``A_impurity`` (time)
  Averaged impurity mass [amu].

``B_0`` (time)
  Magnetic field strength at the magnetic axis [:math:`T`].

``B_pol_OMP`` (time)
  Poloidal magnetic field at the outboard midplane [:math:`T`]. Only present if
  provided by MEQ geometry.

``beta_N`` (time)
  Normalized beta (thermal) in percent [dimensionless]. Defined as
  :math:`\beta_N = 10^8\frac{a B_0}{I_p}\beta_t.`, with :math:`B_0` in T and
  :math:`I_p` in A.

``beta_pol`` (time)
  Volume-averaged plasma poloidal beta (thermal) [dimensionless]:
  :math:`\beta_p = \langle P_{th} \rangle_V/(B_{\theta,lcfs}^2/(2\mu_0))`
  Approximated by taking :math:`B_{\theta,lcfs} \approx \mu_0 I_p / (2\pi a_V)`,
  where :math:`a_V` is a minor radius definition satisfying the volume relation
  :math:`V = 2\pi^2R_0a_V^2`. This leads to:
  :math:`\beta_p = \frac{4V \langle P_{th} \rangle_V}{\mu_0 I_p^2 R_0}=\frac{8W_{th}}{3\mu_0 I_p^2 R_0}`.

``beta_tor`` (time)
  Volume-averaged plasma toroidal beta (thermal) [dimensionless]. Defined as
  :math:`\langle P_{th} \rangle_V/(B_0^2/(2\mu_0))`.

``connection_length_divertor`` (time)
  Parallel connection length from outboard midplane to X-point [:math:`m`]. Only
  present if provided by MEQ geometry.

``connection_length_target`` (time)
  Parallel connection length from outboard midplane to target [:math:`m`]. Only
  present if provided by MEQ geometry.

``diverted`` (time)
  Boolean flag indicating whether the geometry is diverted or limited. Only
  present if provided by MEQ geometry.

``dW_thermal_dt`` (time)
  Time derivative of the total thermal stored energy [:math:`W`], raw unsmoothed
  value.

``dW_thermal_dt_smoothed`` (time)
  Smoothed time derivative of total stored thermal energy [:math:`W`].
  Exponential moving average of ``dW_thermal_dt`` with a time window coefficient
  set in the ``numerics`` config.

``dW_thermal_e_dt_smoothed`` (time)
  Smoothed time derivative of electron stored thermal energy [:math:`W`].
  Exponential moving average of ``dW_thermal_dt`` with a time window coefficient
  set in the ``numerics`` config.

``dW_thermal_i_dt_smoothed`` (time)
  Smoothed time derivative of ion stored thermal energy [:math:`W`].
  Exponential moving average of ``dW_thermal_dt`` with a time window coefficient
  set in the ``numerics`` config.

``E_aux_total`` (time)
  Total (ion + electron) cumulative (integrated over time) auxiliary energy
  absorbed by the plasma. Corresponds to external heating sources like NBI,
  ICRH, ECRH. [:math:`J`].

``E_external_injected`` (time)
  Total (ion + electron) cumulative (integrated over time) auxiliary energy
  injected into the plasma. Corresponds to external heating sources like NBI,
  ICRH, ECRH. [:math:`J`]. Can be higher than ``E_aux_total`` since it
  includes the energy that is not absorbed by the plasma.

``E_external_total`` (time)
  Total (ion + electron) cumulative (integrated over time) external energy
  absorbed by the plasma [:math:`J`]. Equal to ``E_aux_total`` +
  ``E_ohmic_e``.

``E_fusion`` (time)
  Total (ion + electron) cumulative (integrated over time) fusion energy
  produced [:math:`J`].

``E_ohmic_e`` (time)
  Cumulative (integrated over time) Ohmic heating to electrons [:math:`J`].

``f_bootstrap`` (time)
  Fraction of the total plasma current that is bootstrap current [dimensionless].

``f_non_inductive`` (time)
  Fraction of the total plasma current that is non-inductive [dimensionless].

``f_GW_n_e_line_avg`` (time)
  Greenwald fraction from line-averaged electron density [dimensionless].

``f_GW_n_e_volume_avg`` (time)
  Greenwald fraction from volume-averaged electron density [dimensionless].

``H20`` (time)
  H-mode confinement quality factor with respect to the ITER20 scaling law
  [dimensionless].

``H89P`` (time)
  H-mode confinement quality factor with respect to the ITER89-P scaling law
  [dimensionless].

``H97L`` (time)
  L-mode confinement quality factor with respect to the ITER97L scaling law
  [dimensionless].

``H98`` (time)
  H-mode confinement quality factor with respect to the ITER98y2 scaling law
  [dimensionless].

``I_bootstrap`` (time)
  Total bootstrap current [:math:`A`].

``I_ecrh`` (time)
  Total electron cyclotron source current [:math:`A`].

``I_external`` (time)
  Total external current [:math:`A`].

``I_generic_current`` (time)
  Total generic current source current [:math:`A`].

``I_nbi`` (time)
  Total neutral beam injection source current [:math:`A`].

``I_non_inductive`` (time)
  Total non-inductive current (including bootstrap and external) [:math:`A`].

``I_p`` (time)
  Plasma current [:math:`A`].

``li3`` (time)
  Normalized plasma internal inductance (ITER convention) [dimensionless].

``n_e_line_avg`` (time)
  Line-averaged electron density [dimensionless].

``n_e_min_P_LH`` (time)
  Electron density at which the minimum H-mode transition power occurs
  [:math:`m^{-3}`].

``n_e_volume_avg`` (time)
  Volume-averaged electron density [:math:`m^{-3}`].

``n_i_line_avg`` (time)
  Line-averaged main ion density [dimensionless].

``n_i_volume_avg`` (time)
  Volume-averaged main ion density [:math:`m^{-3}`].

``P_alpha_e`` (time)
  Total fusion alpha heating power to electrons [:math:`W`].

``P_alpha_i`` (time)
  Total fusion alpha heating power to ions [:math:`W`].

``P_alpha_total`` (time)
  Total fusion alpha heating power [:math:`W`].

``P_aux_e`` (time)
  Total auxiliary electron heating power [:math:`W`].

``P_aux_i`` (time)
  Total auxiliary ion heating power [:math:`W`].

``P_aux_total`` (time)
  Total auxiliary heating power [:math:`W`] (sum of ion and electron auxiliary
  heating).

``P_bremsstrahlung_e`` (time)
  Total Bremsstrahlung electron heat sink power [:math:`W`].

``P_cyclotron_radiation_e`` (time)
  Total cyclotron radiation heat sink power (only relevant for electrons)
  [:math:`W`].

``P_ecrh_e`` (time)
  Total electron cyclotron source power (only relevant for electrons)
  [:math:`W`].

``P_ei_exchange_e`` (time)
  Total electron-ion heat exchange power to electrons [:math:`W`].

``P_ei_exchange_i`` (time)
  Total electron-ion heat exchange power to ions [:math:`W`].

``P_external_injected`` (time)
  Total externally injected power into the plasma [:math:`W`]. This will be
  larger than ``P_external_tot`` if any source has a value of
  ``absorption_fraction`` less than 1.

``P_external_total`` (time)
  Total external power absorbed by the plasma (including Ohmic) [:math:`W`].

``P_fusion`` (time)
  Total fusion power including neutrons (5*P_alpha_total) [:math:`W`].

``P_generic_heat_e`` (time)
  Total generic heat source power to electrons [:math:`W`].

``P_generic_heat_i`` (time)
  Total generic heat source power to ions [:math:`W`].

``P_generic_heat_total`` (time)
  Total generic heat source power [:math:`W`].

``P_heat_e`` (time)
  Total electron heating power: all sources - sinks. i.e. auxiliary heating +
  electron-ion heat exchange + Ohmic + fusion + (negative) radiation sinks
  [:math:`W`].

``P_heat_i`` (time)
  Total ion heating power: all sources. i.e. auxiliary heating +
  electron-ion exchange + fusion

``P_heat_total`` (time)
  Total heating power: all sources - sinks. i.e. auxiliary heating + Ohmic +
  fusion + (negative) radiation sinks [:math:`W`].

``P_icrh_e`` (time)
  Total ion cyclotron resonance heating power to electrons [:math:`W`].

``P_icrh_i`` (time)
  Total ion cyclotron resonance heating power to ions [:math:`W`].

``P_icrh_total`` (time)
  Total ion cyclotron resonance heating power [:math:`W`].

``P_impurity_radiation_e`` (time)
  Total impurity radiation heat sink power (only relevant for electrons)
  [:math:`W`].

``P_LH_martin`` (time)
  Calculated H-mode transition power, taken as the maximum of
  ``P_LH_martin_min`` and ``P_LH_martin_high_density``. This does not include an
  accurate calculation for the low density branch. [:math:`W`].

``P_LH_martin_high_density`` (time)
  H-mode transition power for the high density branch, according to the Martin
  2008 scaling law [:math:`W`].

``P_LH_martin_low_density`` (time)
  H-mode transition power from a heuristic extension of the Martin 2008 scaling
  law for the low density branch [:math:`W`].

``P_LH_martin_min`` (time)
  H-mode transition power at the density corresponding to the minimum transition
  power, from Ryter 2014. [:math:`W`].

``P_nbi_e`` (time)
  Total neutral beam injection heating power to electrons [:math:`W`].

``P_nbi_i`` (time)
  Total neutral beam injection heating power to ions [:math:`W`].

``P_nbi_total`` (time)
  Total neutral beam injection heating power [:math:`W`].

``P_ohmic_e`` (time)
  Total Ohmic heating power to electrons (volume integral of ``p_ohmic_e``,
  which can be negative during current overdrive) [:math:`W`].

``P_SOL_e`` (time)
  Total electron heating power exiting the plasma across the LCFS [:math:`W`].
  Calculated as ``P_heat_e - dW_thermal_e_dt_smoothed``.

``P_SOL_i`` (time)
  Total ion heating power exiting the plasma across the LCFS [:math:`W`].
  Calculated as ``P_heat_i - dW_thermal_i_dt_smoothed``.

``P_SOL_total`` (time)
  Total heating power exiting the plasma across the LCFS [:math:`W`].
  Calculated as ``P_heat_total - dW_thermal_dt_smoothed``.

``Phi_b`` (time)
  Total toroidal magnetic flux [:math:`Wb`].

``Phi_b_dot`` (time)
  Time derivative of the total toroidal magnetic flux at the LCFS [:math:`Wb/s`],
  carried in ``GeometryState`` as the backward interval secant across steps.

``q95`` (time)
  Safety factor at 95% of the normalized poloidal flux coordinate
  [dimensionless].

``Q_fusion`` (time)
  Fusion power gain [dimensionless].

``q_min`` (time)
  Minimum safety factor [dimensionless].

``R_major`` (time)
  Major radius [:math:`m`].

``R_OMP`` (time)
  Major radius of the outboard midplane [:math:`m`]. Only present if provided by
  FBT geometry.

``R_target`` (time)
  Major radius of the divertor target strike point [:math:`m`]. Only present if
  provided by MEQ geometry.

``rho_b`` (time)
  Value of the unnormalized rho coordinate at the boundary [:math:`m`].

``rho_q_2_1_first`` (time)
  Normalized toroidal flux coordinate of the first surface where q = 2
  [dimensionless]. Values of -inf indicate no such surface exists.

``rho_q_2_1_second`` (time)
  Normalized toroidal flux coordinate of the second surface where q = 2
  [dimensionless]. Values of -inf indicate no such surface exists.

``rho_q_3_1_first`` (time)
  Normalized toroidal flux coordinate of the first surface where q = 3
  [dimensionless]. Values of -inf indicate no such surface exists.

``rho_q_3_1_second`` (time)
  Normalized toroidal flux coordinate of the second surface where q = 3
  [dimensionless]. Values of -inf indicate no such surface exists.

``rho_q_3_2_first`` (time)
  Normalized toroidal flux coordinate of the first surface where q = 3/2
  [dimensionless]. Values of -inf indicate no such surface exists.

``rho_q_3_2_second`` (time)
  Normalized toroidal flux coordinate of the second surface where q = 3/2
  [dimensionless]. Values of -inf indicate no such surface exists.

``rho_q_min`` (time)
  Normalized toroidal flux coordinate at which the minimum safety factor occurs
  [dimensionless].

``S_gas_puff`` (time)
  Integrated gas puff particle source rate [:math:`s^{-1}`].

``S_generic_particle`` (time)
  Integrated generic particle source rate [:math:`s^{-1}`].

``S_nbi`` (time)
  Integrated neutral beam injection particle source rate [:math:`s^{-1}`].

``S_pellet`` (time)
  Integrated pellet particle source rate [:math:`s^{-1}`].

``S_total`` (time)
  Total particle source rate from all active sources [:math:`s^{-1}`].

``T_e_volume_avg`` (time)
  Volume-averaged electron temperature [:math:`keV`].

``T_i_volume_avg`` (time)
  Volume-averaged ion temperature [:math:`keV`].

``tau_E`` (time)
  Thermal energy confinement time [:math:`s`].

``v_loop_lcfs`` (time)
  Loop voltage at the last closed flux surface (LCFS) [:math:`Wb/s` or
  :math:`V`]. This is a scalar value derived from the ``v_loop`` profile.

``W_pol`` (time)
  Total poloidal magnetic energy [:math:`J`].

``W_thermal_e`` (time)
  Total electron thermal stored energy [:math:`J`].

``W_thermal_i`` (time)
  Total ion thermal stored energy [:math:`J`].

``W_thermal_total`` (time)
  Total thermal stored energy [:math:`J`].

``z_magnetic_axis`` (time)
  Vertical position of the magnetic axis [:math:`m`].

.. _output_edge:

edge
----
The ``edge`` dataset contains variables related to the edge physics model,
if one is active (e.g., :ref:`extended_lengyel <extended_lengyel>`).

``alpha_t`` (time)
  Turbulence broadening parameter [dimensionless].

``calculated_enrichment`` (impurity, time)
  Impurity enrichment factor (:math:`c_{div}/c_{core}`) for each species,
  as calculated by the Kallenbach 2024 model. For limited configurations,
  calculated enrichment is set to 1.

``pressure_neutral_divertor`` (time)
  Neutral pressure in the divertor [:math:`Pa`].

``q_parallel`` (time)
  Parallel heat flux density upstream [:math:`W/m^2`].

``q_perpendicular_target`` (time)
  Heat flux density perpendicular to the divertor target [:math:`W/m^2`].

``seed_impurity_concentrations`` (impurity, time)
  Concentration (:math:`n_z/n_e`) of seeded impurities required in inverse mode
  to match the imposed ``T_e_target``. In forward mode this field will not
  exist.

``T_e_separatrix`` (time)
  Electron temperature at the separatrix [:math:`keV`].

``T_e_target`` (time)
  Electron temperature at the divertor target [:math:`eV`].

``Z_eff_separatrix`` (time)
  Effective charge :math:`Z_{eff}` at the separatrix.

``solver_physics_outcome`` (time)
  Status code indicating the physical validity of the edge solution:

  * 0: Success.

  * 1: Inverse mode: negative impurity seeding calculated. This is unphysical
       and indicates that even with no seeded impurities, a value lower than the
       target temperature was reached.

  * 2: Forward mode: The heat flux at the convection-conduction interface was
       calculated to be negative. This is unphysical and is an indication of
       full detachment prediction.

``solver_iterations`` (time)
  Number of iterations performed by the edge solver (if Newton-Raphson used).

``solver_residual`` (time)
  Residual of the edge solver (if Newton-Raphson used).

``solver_error`` (time)
  Numeric error code from the edge solver (if Newton-Raphson used).

  * 0: No error. Solver converged within full tolerance.

  * 1: Solver did not converge.

  * 2: Solver not fully converged but is within coarse tolerance.

``valid_for_core_update`` (time)
  Boolean flag indicating whether the edge model outputs are valid to update
  core boundary conditions [dimensionless].

.. _output_auxiliary_sawtooth_continuous:

auxiliary/sawtooth (continuous sawtooth)
----------------------------------------

Present when ``mhd.sawtooth`` is configured with ``sawtooth_type: 'continuous'``.
Contains per-timestep continuous sawtooth diagnostics:

``chi_sawtooth_i`` (time, rho_face_norm)
  Additive continuous sawtooth ion heat diffusivity [:math:`m^2/s`].

``chi_sawtooth_e`` (time, rho_face_norm)
  Additive continuous sawtooth electron heat diffusivity [:math:`m^2/s`].

``D_sawtooth_e`` (time, rho_face_norm)
  Additive continuous sawtooth electron particle diffusivity [:math:`m^2/s`].

``sigma_multiplier`` (time, rho_norm)
  Multiplier applied to neoclassical parallel conductivity
  (:math:`\sigma_{\text{eff}} / \sigma_{\text{neo}}`) [dimensionless]. Present
  only for models that scale conductivity (e.g., ``anomalous_resistivity``);
  equal to 1 when ``evolve_current=False``.

``psi_diffusivity_multiplier`` (time, rho_face_norm)
  Multiplier applied to poloidal flux diffusivity ``d_face_psi``
  [dimensionless]. Present only for models that scale ``d_face_psi`` (e.g.,
  ``anomalous_psi_diffusion``); equal to 1 when ``evolve_current=False``.

``j_parallel_anomalous_psi_diffusion`` (time, rho_cell_norm)
  Effective parallel current density from anomalous poloidal-flux diffusion,
  :math:`\langle \mathbf{j}_{\psi\text{-diff}} \cdot \mathbf{B} \rangle / B_0`
  [:math:`A/m^2`]. Integrates to zero over the cross-section (redistributing
  current from inside :math:`q < 1` to around :math:`q \approx 1`). Present
  only for ``anomalous_psi_diffusion``; equal to 0 when
  ``evolve_current=False``.

``j_toroidal_anomalous_psi_diffusion`` (time, rho_cell_norm)
  Effective toroidal current density from anomalous poloidal-flux diffusion
  [:math:`A/m^2`] corresponding to ``j_parallel_anomalous_psi_diffusion``,
  satisfying
  :math:`j_{\text{toroidal,ohmic}} + j_{\text{toroidal,non\_inductive}} + j_{\text{toroidal,anomalous\_psi\_diffusion}} = j_{\text{toroidal,total}}`
  on interior cells ``rho_cell_norm`` (``j_toroidal_total`` is stored on
  ``rho_norm``). Present only for ``anomalous_psi_diffusion``.

.. _output_auxiliary_ohmic:

auxiliary/ohmic
---------------

Present when the ``ohmic`` heat source is configured in ``model_based`` mode.
Decomposes ``profiles/p_ohmic_e`` on ``rho_cell_norm`` such that
``p_ohmic_dissipative_e + p_ohmic_non_inductive_e +
p_ohmic_anomalous_psi_diffusion_e == p_ohmic_e``:

``p_ohmic_dissipative_e`` (time, rho_cell_norm)
  Non-negative collisional Joule dissipation
  :math:`\sigma_{\parallel} \langle \mathbf{E} \cdot \mathbf{B} \rangle^2 /
  \langle B^2 \rangle` [:math:`W/m^3`].

``p_ohmic_non_inductive_e`` (time, rho_cell_norm)
  Signed non-inductive cross term
  :math:`\langle \mathbf{E} \cdot \mathbf{B} \rangle
  \langle \mathbf{j}_\mathrm{ni} \cdot \mathbf{B} \rangle / \langle B^2 \rangle`
  [:math:`W/m^3`]. Negative during non-inductive current overdrive.

``p_ohmic_anomalous_psi_diffusion_e`` (time, rho_cell_norm)
  Continuous sawtooth ``anomalous_psi_diffusion`` and transient-floor
  contribution [:math:`W/m^3`]. Zero unless continuous sawteeth with
  ``model_name='anomalous_psi_diffusion'`` and ``evolve_current=True`` are
  active.

.. _output_examples:

Working with output data
========================

To demonstrate xarray and numpy manipulations of output data, the following
code carries out volume integration of ``p_alpha_e`` and ``p_alpha_i`` at the
time closest to t=1. The result equals the output quantity
``scalars.P_alpha_total`` at the time closest to t=1.

The netCDF file is assumed to be in the working directory.

.. code-block:: python

  import numpy as np
  import xarray as xr

  filepath = 'state_history.nc'
  data_tree = xr.open_datatree(filepath).sel(time=1.0, method='nearest')
  alpha_electron = data_tree.profiles.p_alpha_e
  alpha_ion = data_tree.profiles.p_alpha_i
  vpr = data_tree.profiles.vpr.sel(rho_norm=data_tree.rho_cell_norm)

  P_total = np.trapezoid((alpha_electron + alpha_ion) * vpr, data_tree.rho_cell_norm)

It is possible to retrieve the input config from the output for debugging
purposes or to rerun the simulation.

.. code-block:: python

  import json
  import torax
  import xarray as xr

  filepath = 'state_history.nc'
  data_tree = xr.open_datatree(filepath).sel(time=1.0, method='nearest')
  config_dict = json.loads(data_tree.config)
  # Check which transport models were used.
  print(list(config_dict['transport']['core_transport_models'].keys()))
  # We can also use ToraxConfig to run the simulation again.
  torax_config = torax.ToraxConfig.from_dict(config_dict)
  new_output = torax.run_simulation(torax_config).simulation_output_to_xr()

