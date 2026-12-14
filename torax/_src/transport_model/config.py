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

"""Pydantic config for Transport models."""

import copy
from typing import Annotated, Any, Literal, Mapping, Self, Sequence
from absl import logging
import chex
from fusion_surrogates.qlknn.models import registry
import numpy as np
import pydantic
from torax._src.torax_pydantic import interpolated_param_1d
from torax._src.torax_pydantic import torax_pydantic
from torax._src.transport_model import bohm_gyrobohm
from torax._src.transport_model import config_base
from torax._src.transport_model import critical_gradient
from torax._src.transport_model import enums
from torax._src.transport_model import prescribed
from torax._src.transport_model import qlknn_10d
from torax._src.transport_model import qlknn_transport_model
from torax._src.transport_model import qualikiz_based_transport_model
from torax._src.transport_model import runtime_params
from torax._src.transport_model import tglf_based_transport_model
from torax._src.transport_model import tglfnn_ukaea_transport_model
from torax._src.transport_model import transport_model
from torax._src.transport_model.tglf import tglf_transport_model


def _resolve_qlknn_model_name(model_name: str, model_path: str) -> str:
  """Resolve the model name."""
  if model_name:
    if model_name == qlknn_10d.QLKNN10D_NAME:
      if not model_path:
        raise ValueError('QLKNN10D requires a model path to be provided.')
      if model_path.endswith('.qlknn'):
        raise ValueError(
            f'Model path "{model_path}" is not a valid path for a'
            f' {qlknn_10d.QLKNN10D_NAME} model.',
        )
    return model_name

  if not model_path:
    model_name = registry.DEFAULT_MODEL_NAME
  elif not model_path.endswith('.qlknn'):
    logging.info(
        'QLKNN model path "%s"does not end with ".qlknn", we assume this is'
        ' pointing to a qlknn-hyper (QLKNN10D) directory.',
        model_path,
    )
    model_name = qlknn_10d.QLKNN10D_NAME
  else:
    # We cannot resolve the model name. We are likely using a custom model.
    model_name = ''
  return model_name


# pylint: disable=invalid-name
class QLKNNTransportModelConfig(
    qualikiz_based_transport_model.QualikizBasedTransportModelConfig
):
  """Configuration model for the QLKNN turbulent transport surrogate model.

  To determine which model to load, TORAX uses the following logic:

  - If `model_path` is provided, the model is loaded from that path.
  - Otherwise, if `qlknn_model_name` is provided, that model is loaded from
    registered models in the `fusion_surrogates` library.
  - If neither is set, the default QLKNN model from `fusion_surrogates`
    (currently `QLKNN_7_11`) is loaded.

  It is recommended not to set `qlknn_model_name` or `model_path` in order
  to use the default QLKNN model.

  Attributes:
    model_name: Transport model identifier. Always set to `'qlknn'`.
    model_path: Path to the model file or directory. Takes precedence over
      `qlknn_model_name`.
    qlknn_model_name: Name of the model to load from the `fusion_surrogates`
      library.
    include_ITG: If `True`, includes ITG modes in the total fluxes.
    include_TEM: If `True`, includes TEM modes in the total fluxes.
    include_ETG: If `True`, includes ETG modes in the total electron heat flux.
    ITG_flux_ratio_correction: Factor multiplying the electron heat flux in ITG
      modes. Defaults to `2.0` when using `QLKNN10D` as a proxy for the impact
      of the upgraded QuaLiKiz collision operator.
    ETG_correction_factor: Correction factor for ETG electron heat flux.
    clip_inputs: Whether to clip inputs within `clip_margin` of the QLKNN
      training set boundaries.
    clip_margin: Margin used when clipping inputs within the QLKNN training set
      boundaries.
    shear_suppression_alpha: Alpha parameter for the Waltz rule shear
      suppression applied to poloidal/pressure contributions. Larger values
      increase the suppression effect.
    output_mode_contributions: If `True`, outputs individual ITG, TEM, and ETG
      contributions to transport coefficients in addition to total values.
  """

  model_name: Annotated[Literal['qlknn'], torax_pydantic.JAX_STATIC] = 'qlknn'
  model_path: Annotated[str, torax_pydantic.JAX_STATIC] = ''
  qlknn_model_name: Annotated[str, torax_pydantic.JAX_STATIC] = ''
  include_ITG: bool = True
  include_TEM: bool = True
  include_ETG: bool = True
  ITG_flux_ratio_correction: float = 1.0
  ETG_correction_factor: float = 1.0 / 3.0
  clip_inputs: bool = False
  clip_margin: float = 0.95
  shear_suppression_alpha: pydantic.NonNegativeFloat = 1.0
  output_mode_contributions: Annotated[bool, torax_pydantic.JAX_STATIC] = False

  @pydantic.model_validator(mode='before')
  @classmethod
  def _conform_data(cls, data: Any) -> Any:
    # If the input is not a dict (e.g. it is already a model instance), return
    # it as is.
    if not isinstance(data, dict):
      return data
    data = copy.deepcopy(data)

    data['qlknn_model_name'] = _resolve_qlknn_model_name(
        model_name=data.get('qlknn_model_name', ''),
        model_path=data.get('model_path', ''),
    )

    if data['qlknn_model_name'] == qlknn_10d.QLKNN10D_NAME:
      if 'collisionality_multiplier' not in data:
        # Correction factor to a more recent QLK collision operator.
        data['collisionality_multiplier'] = 0.25
      if 'ITG_flux_ratio_correction' not in data:
        # The QLK version this specific QLKNN was trained on tends to
        # underpredict ITG electron heat flux in shaped, high-beta scenarios.
        data['ITG_flux_ratio_correction'] = 2.0
    return data

  def build_transport_model(self) -> qlknn_transport_model.QLKNNTransportModel:
    return qlknn_transport_model.QLKNNTransportModel(
        path=self.model_path, name=self.qlknn_model_name
    )

  def build_runtime_params(
      self, t: chex.Numeric
  ) -> qlknn_transport_model.RuntimeParams:
    base_params = super().build_runtime_params(t)
    return qlknn_transport_model.RuntimeParams(
        include_ITG=self.include_ITG,
        include_TEM=self.include_TEM,
        include_ETG=self.include_ETG,
        ITG_flux_ratio_correction=self.ITG_flux_ratio_correction,
        ETG_correction_factor=self.ETG_correction_factor,
        clip_inputs=self.clip_inputs,
        clip_margin=self.clip_margin,
        shear_suppression_alpha=self.shear_suppression_alpha,
        output_mode_contributions=self.output_mode_contributions,
        **vars(base_params),
    )


class TGLFNNukaeaTransportModelConfig(
    tglf_based_transport_model.TGLFBasedTransportModelConfig
):
  """Configuration model for the TGLFNN-UKAEA surrogate transport model.

  Attributes:
    model_name: Transport model identifier. Always set to `'tglfnn_ukaea'`.
    machine: Machine type for TGLFNN-UKAEA: `'multimachine'` (trained on a
      hypercube covering a wide variety of conventional tokamaks) or `'step'`
      (trained specifically on the design space of UKAEA's Spherical Tokamak for
      Energy Production). See the |tglfnn_ukaea| repository for details.
      Currently only `'multimachine'` is publicly available.
    clip_inputs: Whether to clip inputs to the TGLFNN training set boundaries.
      Only supported for `machine='multimachine'`, which was trained on a
      hypercube with well-defined bounds.
  """

  model_name: Annotated[Literal['tglfnn_ukaea'], torax_pydantic.JAX_STATIC] = (
      'tglfnn_ukaea'
  )
  machine: Annotated[
      Literal['step', 'multimachine'], torax_pydantic.JAX_STATIC
  ] = 'multimachine'
  clip_inputs: Annotated[bool, torax_pydantic.JAX_STATIC] = False

  @pydantic.model_validator(mode='after')
  def _validate_clip_inputs(self) -> Self:
    if self.clip_inputs and self.machine != 'multimachine':
      raise ValueError(
          'clip_inputs is only supported for machine="multimachine", got'
          f' machine={self.machine!r}.'
      )
    return self

  def build_transport_model(
      self,
  ) -> tglfnn_ukaea_transport_model.TGLFNNukaeaTransportModel:
    return tglfnn_ukaea_transport_model.TGLFNNukaeaTransportModel(
        machine=self.machine,
    )

  def build_runtime_params(
      self, t: chex.Numeric
  ) -> tglfnn_ukaea_transport_model.RuntimeParams:
    base_params = super().build_runtime_params(t)
    return tglfnn_ukaea_transport_model.RuntimeParams(
        clip_inputs=self.clip_inputs,
        **vars(base_params),
    )


class PrescribedTransportModelConfig(config_base.ComponentTransportConfigBase):
  """Configuration model for prescribed transport coefficients.

  Attributes:
    model_name: Transport model identifier. Always set to `'prescribed'`.
    chi_i: Ion heat conductivity [m^2/s].
    chi_e: Electron heat conductivity [m^2/s].
    D_e: Electron particle diffusivity [m^2/s].
    V_e: Electron particle convection velocity [m/s].
  """

  model_name: Annotated[Literal['prescribed'], torax_pydantic.JAX_STATIC] = (
      'prescribed'
  )
  chi_i: torax_pydantic.PositiveTimeVaryingArray = (
      torax_pydantic.ValidatedDefault(1.0)
  )
  chi_e: torax_pydantic.PositiveTimeVaryingArray = (
      torax_pydantic.ValidatedDefault(1.0)
  )
  D_e: torax_pydantic.PositiveTimeVaryingArray = (
      torax_pydantic.ValidatedDefault(1.0)
  )
  V_e: torax_pydantic.TimeVaryingArray = torax_pydantic.ValidatedDefault(-0.33)

  def build_transport_model(self) -> prescribed.PrescribedTransportModel:
    return prescribed.PrescribedTransportModel()

  def build_runtime_params(self, t: chex.Numeric) -> prescribed.RuntimeParams:
    base_params = super().build_runtime_params(t)
    return prescribed.RuntimeParams(
        chi_i=self.chi_i.get_value(t, 'face'),
        chi_e=self.chi_e.get_value(t, 'face'),
        D_e=self.D_e.get_value(t, 'face'),
        V_e=self.V_e.get_value(t, 'face'),
        **vars(base_params),
    )


class CriticalGradientTransportModelConfig(
    config_base.ComponentTransportConfigBase
):
  """Configuration model for the Critical Gradient Model (CGM).

  Attributes:
    model_name: Transport model identifier. Always set to `'cgm'`.
    alpha: Exponent of the $chi$ power law: $chi propto (R_over_L_Ti -
      R_over_L_Ti_crit)^alpha$.
    chi_stiff: Stiffness parameter.
    chi_e_i_ratio: Ratio of ion to electron heat conductivity (ITG turbulence
      typically has values above 1).
    chi_D_ratio: Ratio of ion heat conductivity to electron particle
      diffusivity.
    VR_D_ratio: Ratio of major radius $*$ electron particle convection to
      electron particle diffusivity. Sets the electron particle convection in
      the model; negative values produce a peaked electron density profile in
      the absence of sources.
  """

  model_name: Annotated[Literal['cgm'], torax_pydantic.JAX_STATIC] = 'cgm'
  alpha: float = 2.0
  chi_stiff: float = 2.0
  chi_e_i_ratio: torax_pydantic.PositiveTimeVaryingScalar = (
      torax_pydantic.ValidatedDefault(2.0)
  )
  chi_D_ratio: torax_pydantic.PositiveTimeVaryingScalar = (
      torax_pydantic.ValidatedDefault(5.0)
  )
  VR_D_ratio: torax_pydantic.TimeVaryingScalar = (
      torax_pydantic.ValidatedDefault(0.0)
  )

  def build_transport_model(
      self,
  ) -> critical_gradient.CriticalGradientTransportModel:
    return critical_gradient.CriticalGradientTransportModel()

  def build_runtime_params(
      self, t: chex.Numeric
  ) -> critical_gradient.RuntimeParams:
    base_params = super().build_runtime_params(t)
    return critical_gradient.RuntimeParams(
        alpha=self.alpha,
        chi_stiff=self.chi_stiff,
        chi_e_i_ratio=self.chi_e_i_ratio.get_value(t),
        chi_D_ratio=self.chi_D_ratio.get_value(t),
        VR_D_ratio=self.VR_D_ratio.get_value(t),
        **vars(base_params),
    )


class BohmGyroBohmTransportModelConfig(
    config_base.ComponentTransportConfigBase
):
  """Configuration model for the Bohm-GyroBohm turbulent transport model.

  Attributes:
    model_name: Transport model identifier. Always set to `'bohm_gyrobohm'`.
    chi_e_bohm_coeff: Prefactor for Bohm term for electron heat conductivity.
    chi_e_gyrobohm_coeff: Prefactor for GyroBohm term for electron heat
      conductivity.
    chi_i_bohm_coeff: Prefactor for Bohm term for ion heat conductivity.
    chi_i_gyrobohm_coeff: Prefactor for GyroBohm term for ion heat conductivity.
    chi_e_bohm_multiplier: Multiplier for `chi_e_bohm_coeff`. Intended for
      user-friendly default modification.
    chi_e_gyrobohm_multiplier: Multiplier for `chi_e_gyrobohm_coeff`. Intended
      for user-friendly default modification.
    chi_i_bohm_multiplier: Multiplier for `chi_i_bohm_coeff`. Intended for
      user-friendly default modification.
    chi_i_gyrobohm_multiplier: Multiplier for `chi_i_gyrobohm_coeff`. Intended
      for user-friendly default modification.
    D_face_c1: Constant for the electron diffusivity weighting factor.
    D_face_c2: Constant for the electron diffusivity weighting factor.
    V_face_coeff: Proportionality factor between convectivity and diffusivity.
  """

  model_name: Annotated[Literal['bohm_gyrobohm'], torax_pydantic.JAX_STATIC] = (
      'bohm_gyrobohm'
  )
  chi_e_bohm_coeff: torax_pydantic.PositiveTimeVaryingScalar = (
      torax_pydantic.ValidatedDefault(8e-5)
  )
  chi_e_gyrobohm_coeff: torax_pydantic.PositiveTimeVaryingScalar = (
      torax_pydantic.ValidatedDefault(5e-6)
  )
  chi_i_bohm_coeff: torax_pydantic.PositiveTimeVaryingScalar = (
      torax_pydantic.ValidatedDefault(8e-5)
  )
  chi_i_gyrobohm_coeff: torax_pydantic.PositiveTimeVaryingScalar = (
      torax_pydantic.ValidatedDefault(5e-6)
  )
  chi_e_bohm_multiplier: torax_pydantic.PositiveTimeVaryingScalar = (
      torax_pydantic.ValidatedDefault(1.0)
  )
  chi_e_gyrobohm_multiplier: torax_pydantic.PositiveTimeVaryingScalar = (
      torax_pydantic.ValidatedDefault(1.0)
  )
  chi_i_bohm_multiplier: torax_pydantic.PositiveTimeVaryingScalar = (
      torax_pydantic.ValidatedDefault(1.0)
  )
  chi_i_gyrobohm_multiplier: torax_pydantic.PositiveTimeVaryingScalar = (
      torax_pydantic.ValidatedDefault(1.0)
  )
  D_face_c1: torax_pydantic.PositiveTimeVaryingScalar = (
      torax_pydantic.ValidatedDefault(1.0)
  )
  D_face_c2: torax_pydantic.PositiveTimeVaryingScalar = (
      torax_pydantic.ValidatedDefault(0.3)
  )
  V_face_coeff: torax_pydantic.TimeVaryingScalar = (
      torax_pydantic.ValidatedDefault(-0.1)
  )

  def build_transport_model(
      self,
  ) -> bohm_gyrobohm.BohmGyroBohmTransportModel:
    return bohm_gyrobohm.BohmGyroBohmTransportModel()

  def build_runtime_params(
      self, t: chex.Numeric
  ) -> bohm_gyrobohm.RuntimeParams:
    base_params = super().build_runtime_params(t)
    return bohm_gyrobohm.RuntimeParams(
        chi_e_bohm_coeff=self.chi_e_bohm_coeff.get_value(t),
        chi_e_gyrobohm_coeff=self.chi_e_gyrobohm_coeff.get_value(t),
        chi_i_bohm_coeff=self.chi_i_bohm_coeff.get_value(t),
        chi_i_gyrobohm_coeff=self.chi_i_gyrobohm_coeff.get_value(t),
        chi_e_bohm_multiplier=self.chi_e_bohm_multiplier.get_value(t),
        chi_e_gyrobohm_multiplier=self.chi_e_gyrobohm_multiplier.get_value(t),
        chi_i_bohm_multiplier=self.chi_i_bohm_multiplier.get_value(t),
        chi_i_gyrobohm_multiplier=self.chi_i_gyrobohm_multiplier.get_value(t),
        D_face_c1=self.D_face_c1.get_value(t),
        D_face_c2=self.D_face_c2.get_value(t),
        V_face_coeff=self.V_face_coeff.get_value(t),
        **vars(base_params),
    )


try:
  from torax._src.transport_model import qualikiz_transport_model  # pylint: disable=g-import-not-at-top

  # Since ComponentTransportModelConfig is not constant, because of the
  # try/except block, unions using this type will cause invalid-annotation
  # errors in pytype.
  ComponentTransportModelConfig = Annotated[
      QLKNNTransportModelConfig
      | TGLFNNukaeaTransportModelConfig
      | PrescribedTransportModelConfig
      | CriticalGradientTransportModelConfig
      | BohmGyroBohmTransportModelConfig
      | tglf_transport_model.TGLFTransportModelConfig
      | qualikiz_transport_model.QualikizTransportModelConfig,
      pydantic.Discriminator('model_name'),
  ]

except ImportError:
  ComponentTransportModelConfig = Annotated[
      QLKNNTransportModelConfig
      | TGLFNNukaeaTransportModelConfig
      | PrescribedTransportModelConfig
      | CriticalGradientTransportModelConfig
      | BohmGyroBohmTransportModelConfig
      | tglf_transport_model.TGLFTransportModelConfig,
      pydantic.Discriminator('model_name'),
  ]


class SmoothingZoneConfig(torax_pydantic.ConfigBase):
  """Defines a radial zone with a specific Gaussian smoothing width.

  Attributes:
    rho_min: Lower normalized radial boundary $rho_norm$ of the smoothing zone.
    rho_max: Upper normalized radial boundary $rho_norm$ of the smoothing zone.
    smoothing_width: HWHM Gaussian smoothing kernel width [$rho_norm$] within
      this radial zone. Setting `0.0` disables smoothing in this zone and
      excludes it from smoothing adjacent zones.
  """

  rho_min: torax_pydantic.UnitInterval
  rho_max: torax_pydantic.UnitInterval
  smoothing_width: pydantic.NonNegativeFloat

  @pydantic.model_validator(mode='after')
  def _check_fields(self) -> Self:
    if self.rho_max <= self.rho_min:
      raise ValueError('rho_max must be greater than rho_min.')
    return self


class TransportConfig(torax_pydantic.ConfigBase):
  """Top-level configuration model for core and pedestal turbulent transport.

  Attributes:
    chi_min: Lower allowed bound for heat conductivities $chi$ across all models
      [m^2/s].
    chi_max: Upper allowed bound for heat conductivities $chi$ across all models
      [m^2/s].
    D_e_min: Lower allowed bound for electron particle diffusivity $D_e$ across
      all models [m^2/s]. For quasilinear models with `DV_effective=True`, this
      floor is enforced smoothly with compensating counter-convection in $V_e$
      so net turbulent particle flux is conserved before transport smoothing;
      other models (and `DV_effective=False`) clip $D_e$ directly.
    D_e_max: Upper allowed bound for electron particle diffusivity $D_e$ across
      all models [m^2/s].
    V_e_min: Lower allowed bound for electron particle convection $V_e$ across
      all models [m/s].
    V_e_max: Upper allowed bound for electron particle convection $V_e$ across
      all models [m/s].
    V_heat_min: Lower allowed bound for convective heat transport velocity
      $V_heat$ across all models [m/s].
    V_heat_max: Upper allowed bound for convective heat transport velocity
      $V_heat$ across all models [m/s].
    smoothing_width: Width of HWHM Gaussian smoothing kernel [$rho_norm$]
      operating on combined transport model outputs. If a QLKNN surrogate model
      (such as `qlknn` / `QLKNN_7_11`) is used and `smoothing_width` is set to
      `0.0`, a warning is logged recommending non-zero smoothing to avoid sharp
      numerical artifacts. Used only when `smoothing_zones` is empty.
    pedestal_smoothing_width: Width of HWHM Gaussian smoothing kernel
      [$rho_norm$] operating on pedestal transport model outputs. If `0.0`, no
      smoothing is applied to pedestal models.
    core_transport_models: Dictionary mapping user-chosen names to configuration
      dictionaries for turbulent transport component models in the core. Each
      entry must specify `'model_name'` (e.g., `'prescribed'`, `'qlknn'`,
      `'cgm'`, `'bohm_gyrobohm'`, `'tglf'`, `'tglfnn_ukaea'`, `'qualikiz'`)
      along with model-specific parameters. For each component model, `rho_min`
      and `rho_max` define its active radial domain. If a pedestal is active and
      configured with an internal boundary condition, the core `rho_max` is
      bounded by `rho_norm_top` set in the `pedestal` configuration.
    pedestal_transport_models: Dictionary mapping user-chosen names to
      configuration dictionaries for turbulent transport component models in the
      pedestal. Pedestal transport models are active only for radii above
      `rho_norm_top`. Setting `rho_min` or `rho_max` is not supported for
      pedestal transport models, and an error is raised if they deviate from
      their defaults (`0.0` and `1.0`).
    smoothing_zones: Optional sequence of radial zones with distinct Gaussian
      smoothing widths (see `SmoothingZoneConfig`). When `smoothing_zones` is
      provided, the smoothing kernel width $sigma(rho_norm)$ varies spatially
      across the radial grid: inside each defined zone $(rho_min, rho_max]$,
      that zone's `smoothing_width` is used, while outside all defined zones (or
      in zones with `smoothing_width=0.0`), no smoothing is applied and those
      points do not contribute to smoothing neighboring zones.
  """

  chi_min: torax_pydantic.MeterSquaredPerSecond = 0.05
  chi_max: torax_pydantic.MeterSquaredPerSecond = 100.0
  D_e_min: torax_pydantic.MeterSquaredPerSecond = 0.05
  D_e_max: torax_pydantic.MeterSquaredPerSecond = 100.0
  V_e_min: torax_pydantic.MeterPerSecond = -50.0
  V_e_max: torax_pydantic.MeterPerSecond = 50.0
  V_heat_min: torax_pydantic.MeterPerSecond = -50.0
  V_heat_max: torax_pydantic.MeterPerSecond = 50.0
  smoothing_width: pydantic.NonNegativeFloat = 0.0
  pedestal_smoothing_width: pydantic.NonNegativeFloat = 0.0
  core_transport_models: dict[str, ComponentTransportModelConfig] = (
      pydantic.Field(default_factory=dict)
  )
  pedestal_transport_models: dict[str, ComponentTransportModelConfig] = (
      pydantic.Field(default_factory=dict)
  )
  smoothing_zones: Sequence[SmoothingZoneConfig] = pydantic.Field(
      default_factory=list
  )

  def build_transport_model(self) -> transport_model.TransportModel:
    core_transport_models = {
        name: model.build_transport_model()
        for name, model in self.core_transport_models.items()
    }
    pedestal_transport_models = {
        name: model.build_transport_model()
        for name, model in self.pedestal_transport_models.items()
    }

    return transport_model.TransportModel(
        core_transport_models=core_transport_models,
        pedestal_transport_models=pedestal_transport_models,
    )

  def build_runtime_params(
      self, t: chex.Numeric
  ) -> runtime_params.RuntimeParams:
    core_transport_model_params = {
        name: model.build_runtime_params(t)
        for name, model in self.core_transport_models.items()
    }
    pedestal_transport_model_params = {
        name: model.build_runtime_params(t)
        for name, model in self.pedestal_transport_models.items()
    }

    smoothing_zones = []
    for zone in self.smoothing_zones:
      smoothing_zones.append(
          runtime_params.SmoothingZoneParams(
              rho_min=zone.rho_min,
              rho_max=zone.rho_max,
              smoothing_width=zone.smoothing_width,
          )
      )
    return runtime_params.RuntimeParams(
        chi_min=self.chi_min,
        chi_max=self.chi_max,
        D_e_min=self.D_e_min,
        D_e_max=self.D_e_max,
        V_e_min=self.V_e_min,
        V_e_max=self.V_e_max,
        V_heat_min=self.V_heat_min,
        V_heat_max=self.V_heat_max,
        smoothing_width=self.smoothing_width,
        pedestal_smoothing_width=self.pedestal_smoothing_width,
        core_transport_model_params=core_transport_model_params,
        pedestal_transport_model_params=pedestal_transport_model_params,
        smoothing_zones=tuple(smoothing_zones),
    )

  @pydantic.model_validator(mode='after')
  def _check_smoothing_width_minimum(self) -> Self:
    smoothing_widths = [z.smoothing_width for z in self.smoothing_zones] + [
        self.smoothing_width,
        self.pedestal_smoothing_width,
    ]
    if any(w < 0.0 for w in smoothing_widths):
      raise ValueError(
          'Smoothing width must be positive in all smoothing zones.'
      )
    if any(
        0.0 < w < transport_model.MIN_SMOOTHING_WIDTH for w in smoothing_widths
    ):
      logging.warning(
          'Smoothing width < %f will be treated as 0.0. Please consider'
          ' setting to 0.0 or increasing to a larger value.',
          transport_model.MIN_SMOOTHING_WIDTH,
      )
    return self

  @pydantic.model_validator(mode='after')
  def _check_fields(self) -> Self:
    if not self.chi_min < self.chi_max:
      raise ValueError('chi_min must be less than chi_max.')
    if not self.D_e_min < self.D_e_max:
      raise ValueError('D_e_min must be less than D_e_max.')
    if not self.V_e_min < self.V_e_max:
      raise ValueError('V_e_min must be less than V_e_max.')
    if not self.V_heat_min < self.V_heat_max:
      raise ValueError('V_heat_min must be less than V_heat_max.')
    if any(
        np.any(model.rho_min.value != 0.0) or np.any(model.rho_max.value != 1.0)
        for model in self.pedestal_transport_models.values()
    ):
      raise ValueError(
          'rho_min and rho_max not supported for pedestal_transport_models, as '
          'their region of validity is set by the pedestal model.'
      )

    return self

  @pydantic.model_validator(mode='after')
  def _check_unique_overwrites_core(self) -> Self:
    _validate_unique_overwrites(self.core_transport_models, 'core')
    return self

  @pydantic.model_validator(mode='after')
  def _check_unique_overwrites_pedestal(self) -> Self:
    _validate_unique_overwrites(self.pedestal_transport_models, 'pedestal')
    return self


def _validate_unique_overwrites(
    models: Mapping[str, config_base.ComponentTransportConfigBase],
    domain: str,
) -> None:
  """Validates that models overwriting the same channel do not overlap."""

  model_items = list(models.items())
  for i, (name1, model1) in enumerate(model_items):
    # Only check models that overwrite
    if model1.merge_mode != enums.MergeMode.OVERWRITE:
      continue

    # Avoid self-comparison and duplicated checks
    for name2, model2 in model_items[i + 1 :]:
      # Only check models that overwrite
      if model2.merge_mode != enums.MergeMode.OVERWRITE:
        continue

      # Only check if there are shared enabled channels
      overlapping_channels = _get_overlapping_channels(model1, model2)
      if not overlapping_channels:
        continue

      # Check for spatial overlap
      if _ranges_overlap(model1, model2):
        m1_name = getattr(model1, 'model_name', type(model1).__name__)
        m2_name = getattr(model2, 'model_name', type(model2).__name__)
        raise ValueError(
            f'Multiple {domain} transport models are configured to'
            f' OVERWRITE the same channels {overlapping_channels} in'
            f' overlapping radial zones: '
            f"'{name1}' ({m1_name}) and '{name2}' ({m2_name})"
        )


def _get_overlapping_channels(
    model1: config_base.ComponentTransportConfigBase,
    model2: config_base.ComponentTransportConfigBase,
) -> list[str]:
  """Returns list of channels enabled in both models."""
  channels = []
  if _is_enabled(model1.disable_chi_i) and _is_enabled(model2.disable_chi_i):
    channels.append('chi_i')
  if _is_enabled(model1.disable_chi_e) and _is_enabled(model2.disable_chi_e):
    channels.append('chi_e')
  if _is_enabled(model1.disable_D_e) and _is_enabled(model2.disable_D_e):
    channels.append('D_e')
  if _is_enabled(model1.disable_V_e) and _is_enabled(model2.disable_V_e):
    channels.append('V_e')
  return channels


def _is_enabled(
    disabled_time_series: interpolated_param_1d.TimeVaryingScalar,
) -> bool:
  # If not explicitly disabled everywhere (all True), it is enabled.
  return not np.all(disabled_time_series.value)


def _get_range_bounds(
    model: config_base.ComponentTransportConfigBase,
) -> tuple[float, float]:
  """Returns global min/max for a model's active range."""
  return np.min(model.rho_min.value), np.max(model.rho_max.value)


def _ranges_overlap(
    model1: config_base.ComponentTransportConfigBase,
    model2: config_base.ComponentTransportConfigBase,
) -> bool:
  """Checks if global extents of two models overlap."""
  r1_min, r1_max = _get_range_bounds(model1)
  r2_min, r2_max = _get_range_bounds(model2)

  # Overlap condition: start1 < end2 AND start2 < end1
  return (r1_min < r2_max) and (r2_min < r1_max)
