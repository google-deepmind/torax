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
"""Methods for building simulation parameters.

 - `RuntimeParamsProvider` which provides a the `RuntimeParams` to
  use during time t of the sim.
 - `get_consistent_params_and_geometry` which returns a
`RuntimeParams` and a corresponding `Geometry` with consistent `I_p`. Also
  optionally updates temperature boundary conditions and impurity
  concentrations based on the edge model outputs.
"""

import dataclasses
from typing import Any, Callable, Mapping, Self, Sequence, TypeAlias

import chex
import equinox as eqx
import jax
from jax import numpy as jnp
from torax._src import array_typing
from torax._src import jax_utils
from torax._src.config import numerics as numerics_lib
from torax._src.config import runtime_params as runtime_params_lib
from torax._src.core_profiles import core_profiles as core_profiles_lib
from torax._src.core_profiles import getters as getters_lib
from torax._src.core_profiles import profile_conditions as profile_conditions_lib
from torax._src.core_profiles import runtime_params as core_profile_runtime_params
from torax._src.core_profiles.plasma_composition import plasma_composition as plasma_composition_lib
from torax._src.edge import base as edge_base
from torax._src.edge import updaters as edge_updaters
from torax._src.geometry import base as geometry_base
from torax._src.geometry import config as geometry_config
from torax._src.geometry import geometry
from torax._src.geometry import geometry_model as geometry_model_lib
from torax._src.geometry import geometry_state as geometry_state_lib
from torax._src.mhd import config as mhd_config
from torax._src.neoclassical import config as neoclassical_config
from torax._src.pedestal_model import config as pedestal_config
from torax._src.solver import config as solver_config
from torax._src.sources import config as sources_config
from torax._src.time_step_calculator import config as time_step_calculator_config
from torax._src.torax_pydantic import config
from torax._src.torax_pydantic import interpolated_param_1d
from torax._src.torax_pydantic import interpolated_param_2d
from torax._src.transport_model import config as transport_config

# pylint: disable=invalid-name


ReplaceablePytreeNodes: TypeAlias = (
    interpolated_param_1d.TimeVaryingScalar
    | interpolated_param_2d.TimeVaryingArray
    | geometry_base.GeometryConfigBase
    | chex.Numeric
)
ValidUpdates: TypeAlias = (
    interpolated_param_1d.TimeVaryingScalarUpdate
    | interpolated_param_2d.TimeVaryingArrayUpdate
    | geometry_base.GeometryConfigBase
    | chex.Numeric
)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class RuntimeParamsProvider:
  """Provides a RuntimeParamsSlice to use during time t of the sim.

  The RuntimeParams may change from time step to time step, so this
  class interpolates any time-dependent params in the input config to the values
  they should be at time t.

  NOTE: In order to maintain consistency between the RuntimeParams
  and the geometry, `get_consistent_runtime_params_and_geometry`
  should be used to get a slice of the RuntimeParams and a
  corresponding geometry.
  """

  sources: sources_config.SourcesConfig
  numerics: numerics_lib.NumericsConfig
  profile_conditions: profile_conditions_lib.ProfileConditions
  plasma_composition: plasma_composition_lib.PlasmaComposition
  transport_model: transport_config.TransportConfig
  solver: solver_config.SolverConfig
  pedestal: pedestal_config.PedestalConfig
  mhd: mhd_config.MHDConfig
  edge: edge_base.EdgeModelConfig | None
  neoclassical: neoclassical_config.NeoclassicalConfigBase
  time_step_calculator: time_step_calculator_config.TimeStepCalculatorConfig
  geometry: geometry_config.GeometryConfig

  @classmethod
  def from_config(
      cls,
      torax_config: config.ToraxConfig,
  ) -> Self:
    """Constructs a RuntimeParamsProvider from a ToraxConfig."""
    # TODO(b/398191165): Move geometry precomputation into Pydantic validation.
    # Warm the host-side cached property so that precomputation never runs
    # inside JAX JIT tracing.
    torax_config.geometry.precompute()
    return cls(
        sources=torax_config.sources,
        numerics=torax_config.numerics,
        profile_conditions=torax_config.profile_conditions,
        plasma_composition=torax_config.plasma_composition,
        transport_model=torax_config.transport,
        solver=torax_config.solver,
        pedestal=torax_config.pedestal,
        mhd=torax_config.mhd,
        edge=torax_config.edge,
        neoclassical=torax_config.neoclassical,
        time_step_calculator=torax_config.time_step_calculator,
        geometry=torax_config.geometry,
    )

  # TODO(b/460347309): investigate effect of jit here on overall compile time.
  def __call__(
      self,
      t: chex.Numeric,
  ) -> runtime_params_lib.RuntimeParams:
    """Returns a `RuntimeParams` instance evaluated at time `t`."""
    t_float = jnp.asarray(t, dtype=jax_utils.get_dtype())
    return runtime_params_lib.RuntimeParams(
        t=t_float,
        transport=self.transport_model.build_runtime_params(t),
        solver=self.solver.build_runtime_params,
        sources={
            source_name: source_config.build_runtime_params(t)
            for source_name, source_config in dict(self.sources).items()
            if source_config is not None
        },
        plasma_composition=self.plasma_composition.build_runtime_params(t),
        profile_conditions=self.profile_conditions.build_runtime_params(t),
        numerics=self.numerics.build_runtime_params(t),
        neoclassical=self.neoclassical.build_runtime_params(),
        pedestal=self.pedestal.build_runtime_params(t),
        mhd=self.mhd.build_runtime_params(t),
        time_step_calculator=self.time_step_calculator.build_runtime_params(t),
        edge=None if self.edge is None else self.edge.build_runtime_params(t),
        geometry=self.geometry.build_runtime_params(t_float),
    )

  def update_provider(
      self,
      get_nodes_to_replace: Callable[
          [Self],
          Sequence[ReplaceablePytreeNodes],
      ],
      replacement_values: Sequence[ValidUpdates],
  ) -> Self:
    """Updates a provider with new values. Works under `jax.jit`.

    Example usage:
    ```
    I_p_update = interpolated_param_1d.TimeVaryingScalarReplace(
        value=new_I_p_value,
    )
    T_e_update = interpolated_param_2d.TimeVaryingArrayReplace(
        value=T_e_cell_value * 3.0,
        rho_norm=T_e.grid.cell_centers,
    )
    new_provider = provider.update_provider(
        # ordering of the replace values and return values must match.
        lambda x: (x.profile_conditions.I_p, x.profile_conditions.T_e),
        (I_p_update, T_e_update),
    )
    ```

    Args:
      get_nodes_to_replace: A function that takes a provider and returns a tuple
        of nodes to replace. See above for an example. The returned nodes must
        be one of the following types: `TimeVaryingScalar`, `TimeVaryingArray`,
        `GeometryConfigBase`, `chex.Numeric`.
      replacement_values: A tuple of values to replace the nodes with.

    Returns:
      A new provider with the updated values.
    """
    # Parse `TimeVaryingArrayReplace` -> `TimeVaryingArray` and
    # `TimeVaryingScalarReplace` -> `TimeVaryingScalar`.
    new_provider_values = []
    for leaf, replace_value in zip(
        get_nodes_to_replace(self), replacement_values, strict=True
    ):
      new_provider_values.append(
          _get_provider_value_from_replace_value(leaf, replace_value)
      )

    return eqx.tree_at(get_nodes_to_replace, self, replace=new_provider_values)

  def get_node_from_path(self, path: str) -> Any:
    """Returns the node at `path`.

    Args:
      path: A dot-separated sequence of attributes or dictionary keys.

    Returns:
      The attribute or dictionary value located at `path`.

    Raises:
      ValueError: If any segment of `path` is not found.
    """

    x = self
    for attr in path.split("."):
      if isinstance(x, Mapping) and attr in x:
        x = x[attr]
      elif hasattr(x, attr):
        x = getattr(x, attr)
      else:
        raise ValueError(f"'{attr}' not found when traversing path '{path}'.")
    return x

  def update_provider_from_mapping(
      self, replacements: Mapping[str, ValidUpdates]
  ) -> Self:
    """Update a provider from a mapping of replacements.

    Example usage:
    ```
    I_p_update = interpolated_param_1d.TimeVaryingScalarReplace(
        value=new_I_p_value,
    )
    T_e_update = interpolated_param_2d.TimeVaryingArrayReplace(
        cell_value=T_e_cell_value * 3.0,
        rho_norm=T_e.grid.cell_centers,
    )
    new_provider = provider.update_provider_from_mapping(
        {
            'profile_conditions.I_p': I_p_update,
            'profile_conditions.T_e': T_e_update,
            'sources.ei_exchange.Qei_multiplier': 2.0,
        }
    )
    ```

    Args:
      replacements: A mapping of node paths to replacement values. Paths are of
        the form `'some.path.to.field_name'` and the `value` is the new value
        depending on the type of the node. The path can be dictionary keys or
        attribute names with field_name pointing to one of the following types:
        {`TimeVaryingScalar`, `TimeVaryingArray`, `chex.Numeric`}.

    Returns:
      A new provider with the updated values.
    """

    def get_replacements(
        provider: Self,
    ) -> list[ReplaceablePytreeNodes]:
      """Returns the nodes to replace."""
      nodes_to_replace: list[ReplaceablePytreeNodes] = []

      for key in replacements.keys():
        x = provider.get_node_from_path(key)
        nodes_to_replace.append(x)
      return nodes_to_replace

    return self.update_provider(get_replacements, tuple(replacements.values()))


def _get_provider_value_from_replace_value(
    leaf: ReplaceablePytreeNodes,
    replace_value: ValidUpdates,
) -> ReplaceablePytreeNodes:
  """Validate and convert any replacement value to the correct type."""
  match leaf:
    case geometry_base.GeometryConfigBase():
      if not isinstance(replace_value, geometry_base.GeometryConfigBase):
        raise ValueError(
            "To replace a `GeometryConfigBase` pass a `GeometryConfigBase`,"
            f" got {type(replace_value)} instead."
        )
      if leaf.model_name != replace_value.model_name:
        raise ValueError(
            f"Cannot replace geometry model '{leaf.model_name}' with"
            f" '{replace_value.model_name}'."
        )
      if leaf.get_grid() != replace_value.get_grid():
        raise ValueError(
            "Cannot replace geometry with a different grid:"
            f" {leaf.get_grid()} != {replace_value.get_grid()}."
        )
      replace_value.precompute()
      return replace_value
    case interpolated_param_1d.TimeVaryingScalar():
      if not isinstance(
          replace_value, interpolated_param_1d.TimeVaryingScalarUpdate
      ):
        raise ValueError(
            "To replace a `TimeVaryingScalar` use a"
            f" `TimeVaryingScalarUpdate`, got {type(replace_value)} instead."
        )
      return leaf.update(replace_value)
    case interpolated_param_2d.TimeVaryingArray():
      if not isinstance(
          replace_value, interpolated_param_2d.TimeVaryingArrayUpdate
      ):
        raise ValueError(
            "To replace a `TimeVaryingArray` use a `TimeVaryingArrayUpdate`,"
            f" got {type(replace_value)} instead."
        )
      return leaf.update(replace_value)
    case _ if isinstance(leaf, (array_typing.Array, float)):
      if not isinstance(
          replace_value, (array_typing.Array, float, jax.core.Tracer)
      ):
        raise ValueError(
            "To replace a scalar or `Array` pass a scalar or `Array`,"
            f" got {type(replace_value)} instead."
        )
      leaf = jnp.asarray(leaf)
      replace_value = jnp.asarray(replace_value)
      if leaf.shape != replace_value.shape or leaf.dtype != replace_value.dtype:
        raise ValueError(
            "The shape of the replacement value must match the shape of the"
            f" leaf, Got leaf: shape={leaf.shape}, dtype={leaf.dtype},"
            f" replace_value: shape={replace_value.shape},"
            f" dtype={replace_value.dtype}."
        )
      return replace_value
    case _:
      raise ValueError(
          "Only a scalar, `TimeVaryingScalar`, `TimeVaryingArray`, or"
          f" `GeometryConfigBase` can be replaced, got {type(leaf)} instead."
      )


# TODO(b/495937662): Refactor to a cleaner implementation.
def _update_ne_density_fraction_boundary_condition(
    runtime_params: runtime_params_lib.RuntimeParams,
    geo: geometry.Geometry,
    core_profiles: core_profiles_lib.CoreProfiles | None = None,
) -> runtime_params_lib.RuntimeParams:
  """Updates n_e boundary condition for ``density_fraction`` mode."""
  if (
      runtime_params.profile_conditions.n_e_right_bc_mode
      != core_profile_runtime_params.NeBoundaryConditionMode.DENSITY_FRACTION
  ):
    return runtime_params

  reference_rho = runtime_params.profile_conditions.n_e_right_bc_reference_rho
  multiplier = runtime_params.profile_conditions.n_e_right_bc_multiplier

  if core_profiles is not None:
    n_e_face_values = core_profiles.kinetic.n_e.face_value()
  else:  # Fall back to prescribed n_e profile (e.g. at initialization).
    n_e = getters_lib.get_updated_electron_density(
        runtime_params.profile_conditions, geo
    )
    n_e_face_values = n_e.face_value()

  n_e_at_ref = jnp.interp(reference_rho, geo.rho_face_norm, n_e_face_values)  # pyrefly: ignore[bad-argument-type]
  n_e_right_bc = n_e_at_ref * multiplier  # pyrefly: ignore[unsupported-operation]

  return dataclasses.replace(
      runtime_params,
      profile_conditions=dataclasses.replace(
          runtime_params.profile_conditions,
          n_e_right_bc=n_e_right_bc,
      ),
  )


def get_consistent_runtime_params_and_geometry(
    *,
    t: chex.Numeric,
    runtime_params_provider: RuntimeParamsProvider,
    geometry_model: geometry_model_lib.GeometryModel,
    edge_outputs: edge_base.EdgeModelOutputs | None = None,
    core_profiles: core_profiles_lib.CoreProfiles | None = None,
    geometry_state: geometry_state_lib.GeometryState | None = None,
    is_initialization: bool = False,
) -> tuple[runtime_params_lib.RuntimeParams, geometry.Geometry]:
  """Returns the runtime params and geometry for a given time.

  Args:
    t: The time at which to evaluate the runtime params and geometry.
    runtime_params_provider: Provider for runtime params.
    geometry_model: Model for evaluating geometry.
    edge_outputs: Optional edge model outputs for updating boundary conditions.
    core_profiles: Optional core profiles from the current state. Used by the
      ``density_fraction`` boundary condition mode to derive ``n_e_right_bc``
      from the evolved electron density. If ``None`` (e.g. at initialization),
      the prescribed ``n_e`` from the runtime params is used.
    geometry_state: Optional geometry state carried from the previous step,
      passed to `geometry_model.initialize` so that state-dependent geometry
      models can warm-start from it. `None` at initialization.
    is_initialization: Indicates if the simulation is currently initializing. If
      this is `False`, then `core_profiles` cannot be `None`.

  Returns:
    A tuple of (RuntimeParams, Geometry).
  """
  if core_profiles is None and not is_initialization:
    raise ValueError("`core_profiles` cannot be `None` after initialization.")

  runtime_params = runtime_params_provider(t=t)
  geo, _ = geometry_model.initialize(
      runtime_params,
      core_profiles=core_profiles,
      geometry_state=geometry_state,
  )
  runtime_params, geo = runtime_params_lib.make_I_p_consistent(
      runtime_params, geo
  )
  runtime_params = _update_ne_density_fraction_boundary_condition(
      runtime_params, geo, core_profiles
  )
  runtime_params = edge_updaters.update_runtime_params(
      runtime_params, edge_outputs
  )
  return runtime_params, geo


def step_consistent_runtime_params_and_geometry(
    *,
    t: chex.Numeric,
    dt: array_typing.FloatScalar,
    geometry_state: geometry_state_lib.GeometryState,
    runtime_params_provider: RuntimeParamsProvider,
    geometry_model: geometry_model_lib.GeometryModel,
    edge_outputs: edge_base.EdgeModelOutputs | None = None,
    core_profiles: core_profiles_lib.CoreProfiles | None = None,
) -> tuple[
    runtime_params_lib.RuntimeParams,
    geometry.Geometry,
    geometry_state_lib.GeometryState,
]:
  """Steps runtime params, geometry, and geometry state across time step dt."""
  if core_profiles is None:
    raise ValueError("`core_profiles` cannot be `None` when stepping.")

  runtime_params = runtime_params_provider(t=t)
  geo, updated_geometry_state = geometry_model(
      runtime_params,
      geometry_state,
      dt=dt,
      core_profiles=core_profiles,
  )
  runtime_params, geo = runtime_params_lib.make_I_p_consistent(
      runtime_params, geo
  )
  runtime_params = _update_ne_density_fraction_boundary_condition(
      runtime_params, geo, core_profiles
  )
  runtime_params = edge_updaters.update_runtime_params(
      runtime_params, edge_outputs
  )
  return runtime_params, geo, updated_geometry_state
