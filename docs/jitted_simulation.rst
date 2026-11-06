.. _jitted_simulation:

Running a completely JITted simulation
######################################

TORAX contains various helpers for running simulations completely under a
|jax_jit| context.
This can be useful for performance as well as making use of other
JAX functionality such as batching, automatic differentation and using
accelerators such as GPU or TPU.

Transforming run_simulation
===========================

``torax.run_simulation`` can be transformed by JAX, for example with |jax_jit|,
``jax.vmap`` or ``jax.grad``. A ``ToraxConfig`` is a JAX PyTree, so changing the
values of its non-static fields does not trigger a recompilation.

.. code-block:: python

  run_simulation = jax.jit(torax.run_simulation, static_argnames='max_steps')
  state_history = run_simulation(torax_config, max_steps=100)

  # Runs without recompiling.
  torax_config.update_fields({'profile_conditions.I_p': 12e6})
  state_history = run_simulation(torax_config, max_steps=100)

Array shapes are static under JAX transformations. ``max_steps`` can therefore
not be derived from a traced config, and must be passed as a static argument as
above or set as ``time_step_calculator.max_steps`` in the config. The returned
``StateHistory`` always contains ``max_steps + 1`` steps, where the steps after
the last valid one are padded with NaN; ``state_history.final_state`` and
``state_history.final_post_processed_outputs`` read the last valid step in a
traceable way, and ``StateHistory.simulation_output_to_xr`` removes the padding.
Neither the progress bar nor timestep info is logged.

JIT compatible version of run_loop
==================================

Under the experimental API we provide a ``run_loop_jit`` function that can be
used to run a simulation in a JITted context.

.. code-block:: python

  from torax import experimental as torax_experimental

  step_fn = torax_experimental.make_step_fn(torax_config)
  # The simulation loop will exit after executing at most this many time steps.
  # This is needed to provide a constant size graph for JAX to compile but also
  # means that a simulation could be incomplete if it needs to run for more than
  # the provided max_steps.
  max_steps = 100
  sim_states, post_processed_outputs, final_i = torax_experimental.run_loop_jit(
      step_fn=step_fn,
      max_steps=max_steps,
  )

Simulation overrides
====================

We also provide functionality for overriding runtime parameters for a
simulation. Importantly these helpers are themselves JIT compatible so can be
used as part of a larger JITted function involving a TORAX simulation.

The mechanism for providing overrides is via a ``RuntimeParamsProvider`` object.

We can call ``update_provider_from_mapping`` on this object with a mapping of
dot-separated parameters paths to override values and get a new provider with
the overridden values.

See ``examples/iter_hybrid_rampup_grad_and_vmap.ipynb`` for an example of how
to use this functionality and the docstrings of the methods below for more
details on usage.

.. code-block:: python

  # Replace the `TimeVaryingScalar` `I_p`.
  ip_update = torax_experimental.TimeVaryingScalarReplace(
      value=new_ip_value,
  )
  # Replace the `TimeVaryingArray` profile `T_e`.
  T_e_update = torax_experimental.TimeVaryingArrayReplace(
      cell_value=T_e_cell_value * 3.0,
      rho_norm=old_T_e.grid.cell_centers,
  )
  new_provider = step_fn.runtime_params_provider.update_provider_from_mapping(
      {
          'profile_conditions.I_p': ip_update,
          'profile_conditions.T_e': T_e_update,
          'sources.ei_exchange.Qei_multiplier': 2.0,
      }
  )
  sim_states, post_processed_outputs, final_i = torax_experimental.run_loop_jit(
      step_fn=step_fn,
      max_steps=max_steps,
      runtime_params_overrides=new_provider,
  )

Differentiating through a simulation
====================================

When modifying a ``ToraxConfig`` inside a differentiated or JIT-compiled
function (for example with ``equinox.tree_at``), note that
``TimeVaryingArray`` and ``geometry`` configs precompute and cache their
interpolated or equilibrium representations. Replacing ``TimeVaryingArray.value``
or ``geometry`` config fields directly with ``tree_at`` does not update those
caches and will silently produce zero gradients. Instead, update a
``TimeVaryingArray`` via
``param.update(torax.experimental.TimeVaryingArrayUpdate(...))`` (or use
``RuntimeParamsProvider.update_provider_from_mapping``). Because ``geometry``
configs precompute equilibria on the host, they cannot be updated with traced
values or differentiated through config fields; update geometry outside the
transformed function via ``torax_config.update_fields(...)`` instead.

When taking gradients through a simulation that uses the ``newton_raphson``
solver, derivatives through the solver step are computed via implicit
differentiation (``jax.lax.custom_root``), which requires each step to have
converged to a root. If the solver exits at the coarser tolerance
``residual_coarse_tol`` without converging to ``residual_tol``, the resulting
gradients may be inaccurate. Consider setting ``solver.residual_coarse_tol``
equal to ``solver.residual_tol`` to disable the coarse-tolerance fallback and
force ``dt`` backtracking until full convergence.


