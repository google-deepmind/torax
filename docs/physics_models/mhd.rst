.. _physics_mhd:

MHD models
##########

Currently only a sawtooth model is implemented, although the TORAX config and
internal APIs are designed to accommodate other models in the future.

Sawtooth Model
==============

Sawteeth are periodic oscillations in the core plasma temperature, density, and
current caused by the growth and subsequent rapid reconnection of an m=1, n=1
kink instability within the plasma volume where the safety factor, :math:`q`,
drops below unity. The sawtooth crash is triggered by a state-dependent critical
magnetic shear at the :math:`q=1` surface.

The TORAX sawtooth model comprises two components:

* Trigger Model: determines the conditions under which a sawtooth crash is
  initiated.

* Redistribution Model: Modifies the plasma profiles (temperature, density,
  poloidal flux) following a crash to simulate the rapid transport event.

Currently only simple Trigger and Redistribution models are implemented.

The ``simple`` trigger model checks for the following conditions at each time
step:

1.  **Existence of a q=1 surface:** The safety factor profile `q` must drop
    below 1.

2.  **Minimum radius:** The normalized radius of the q=1 surface
    (:math:`\hat{\rho}_{q=1}`) must be greater than a specified minimum value
    (``minimum_radius``). This prevents spurious triggers very close to the
    magnetic axis.

3.  **Critical magnetic shear:** The magnetic shear (:math:`\hat{s}`) at the
    :math:`q=1` surface must exceed a critical value (``s_critical``).

The ``simple`` redistribution model mplements a simplified redistribution
process based on conserving particle number, energy, and current within a
mixing radius.

1.  **Mixing Radius Calculation:** The mixing radius (:math:`\hat{\rho}_{mix}`)
    is calculated as ``mixing_radius_multiplier`` * :math:`\hat{\rho}_{q=1}`.

2.  **Profile Flattening:** Profiles
    (:math:`T_i`, :math:`T_e`, :math:`n_e`, :math:`j_{tot}`) within the mixing
    radius are partially flattened.

    *   Inside the q=1 surface (:math:`\hat{\rho} < \hat{\rho}_{q=1}`), a
        linear profile is created, where the value at :math:`\hat{\rho}=0` is
        set to a multiple ``flattening_factor`` of the value at
        :math:`\hat{\rho}_{q=1}`.

    *   Between the :math:`q=1` surface and the mixing radius
        (:math:`\hat{\rho}_{q=1} \le \hat{\rho} < \hat{\rho}_{mix}`),
        the profile is linearly interpolated between the flattened value at
        :math:`\hat{\rho}_{q=1}` and the original profile value at
        :math:`\hat{\rho}_{mix}`.

    The values at :math:`\hat{\rho}_{q=1}` are set by conservation laws.

3.  **Conservation:** The flattening process conserves the total number of
    particles (:math:`\int n_e dV`), total electron and ion thermal energy
    (:math:`\int \frac{3}{2} n_{e,i} T_{e,i} dV`), and total current
    (:math:`\int j_{tot} dS`) within the mixing radius.
    The values at :math:`\hat{\rho}_{q=1}` after flattening are adjusted to
    ensure these conservation laws are met. The poloidal flux profile is then
    recalculated to be consistent with the flattened current profile, and the
    pre-crash poloidal flux boundary condition.

4.  **Derived Quantities:** After redistribution, derived quantities like
    ion densities (:math:`n_i`, :math:`n_{imp}`), impurity charge states
    (:math:`Z_{imp}`), safety factor (:math:`q`), magnetic shear
    (:math:`\hat{s}`), and sources, are recalculated based on the modified
    profiles.

Simulation Step During Crash
----------------------------

When a sawtooth crash is triggered:

1.  The standard PDE time step is **skipped**.

2.  The redistribution model is applied to modify the ``core_profiles``.

3.  A short, fixed time step (user-configurable ``crash_step_duration``) is
    taken.

4.  Derived quantities are recalculated based on the redistributed profiles.

The simulation then always proceeds to the next regular PDE time step.
Subsequent sawtooth crashes are not allowed, to prevent continuous consecutive
crashes if the trigger condition is still met immediately after redistribution.

Continuous Sawtooth Model
-------------------------

For workflows requiring end-to-end differentiability (``jax.grad``),
stationary-state solves, or coarse-timestep pulse optimization without
impulsive crash events, TORAX provides a smooth continuous sawtooth model
configured with ``sawtooth_type: 'continuous'``. Instead of triggering discrete
crashes, it adds smooth, :math:`q`-dependent terms directly to the poloidal
flux and kinetic transport PDEs.

1.  **Current-Diffusion Closure (``model.model_name``):** Controlled by a
    smooth activation
    :math:`M(q) = 1 + \alpha \, \Delta q \, \operatorname{softplus}\!\left((q_{\text{target}} - q)/\Delta q\right)`
    with gain :math:`\alpha` (``q_clamping_gain``) and transition width
    :math:`\Delta q` (``q_width``). When ``evolve_current=False``, both
    sub-models reduce to the identity (:math:`M = 1`):

    *   ``anomalous_psi_diffusion``: Multiplies the poloidal flux diffusivity
        ``d_face_psi`` by :math:`M(q)` (pinned to :math:`1` at the LCFS),
        redistributing core current radially while keeping neoclassical
        conductivity :math:`\sigma_{\text{neo}}` unchanged. Because it acts on
        total enclosed current, :math:`q_0` stays clamped even under strong
        on-axis non-inductive current drive. Setting kinetic diffusivities to
        zero provides a phenomenological proxy for sawtooth-free hybrid flux
        pumping (without an explicit 3D MHD dynamo term or :math:`\beta_p`
        onset threshold; cf. |jardin2015|, |krebs2017|). Ohmic heating
        evaluates
        :math:`\langle \mathbf{E}_\mathrm{ind} \cdot \mathbf{B} \rangle
        \langle \mathbf{j}_\mathrm{tot} \cdot \mathbf{B} \rangle /
        \langle B^2 \rangle` (reconstructing
        :math:`\langle \mathbf{j}_\mathrm{tot} \cdot \mathbf{B} \rangle` from
        the collisional operator with the :math:`M = 1` lower bound during
        transients), and the neoclassical Ware pinch uses the inductive
        electric field at fixed toroidal flux.
    *   ``anomalous_resistivity``: Scales neoclassical conductivity as
        :math:`\sigma_{\text{eff}} = \sigma_{\text{neo}} / M(q)`
        (|pereverzev2002|; |geelen2015|, Eq. 16), increasing core resistive
        volt-second consumption.

2.  **Smooth Kinetic Mixing Envelope:** Adds smooth MHD diffusivities
    ``chi_e_sawtooth``, ``chi_i_sawtooth``, and ``D_e_sawtooth`` (zero particle
    pinch) weighted by a smooth radial envelope :math:`E(\hat{\rho}) \in [0, 1]`:

    .. math::

       q_{\text{driven}}(\hat{\rho}) = \frac{q(\hat{\rho})}{M(q(\hat{\rho}))},
       \qquad
       \hat{\rho}_{q=1} = \int_0^1 \sigma\!\left(
         \frac{4\,(q_{\text{target}} - q_{\text{driven}}(\hat{\rho}))}{\Delta q}
       \right) d\hat{\rho},

    .. math::

       E(\hat{\rho}) =
       \tanh\!\left(\frac{\hat{\rho}_{\text{mix}}}{w}\right)
       \sigma\!\left(\frac{\hat{\rho}_{\text{mix}} - \hat{\rho}}{w}\right),
       \qquad
       \hat{\rho}_{\text{mix}} = \text{mixing\_radius\_multiplier} \cdot \hat{\rho}_{q=1},

    where :math:`\sigma(x) = (1 + e^{-x})^{-1}` and :math:`w` is
    ``mixing_width`` (default ``0.05``). Defining :math:`\hat{\rho}_{q=1}` from
    the unregulated safety factor :math:`q_{\text{driven}}` keeps the mixing
    radius nearly invariant to ``q_clamping_gain``, integrating a sharpened
    sigmoid avoids root-finder discontinuities, and the
    :math:`\tanh(\hat{\rho}_{\text{mix}} / w)` factor smoothly turns off mixing
    as :math:`\hat{\rho}_{\text{mix}} \to 0`. All three diffusivities and
    ``mixing_radius_multiplier`` are required fields (set diffusivities to
    ``0.0`` to disable kinetic mixing).

3.  **Solver Guidance:** ``newton_raphson`` is recommended for stiff clamping
    (large ``q_clamping_gain`` or coarse timesteps), because undamped linear
    Picard iterations can oscillate around :math:`q = q_{\text{target}}`.

See the :ref:`sawtooth configuration details <sawtooth_config>` for a summary
of the input parameters.

The current sawtooth model is a simplified representation. Future development
plans include: Implementing more sophisticated trigger models
(e.g., based on the Porcelli model). Developing more physically detailed
redistribution models (e.g., Kadomtsev reconnection models).
