.. _mhd_config:

mhd
###

Configuration for MHD models. Currently only the sawtooth model is implemented.
If the ``mhd`` key or the nested ``sawtooth`` key is absent or set to ``None``,
the sawtooth model will be disabled.

.. torax_config:: torax._src.mhd.config.MHDConfig

.. _sawtooth_config:

sawtooth
========

Discrete sawtooth model
-----------------------

.. torax_config:: torax._src.mhd.sawtooth.config.DiscreteSawtoothConfig

trigger_model
^^^^^^^^^^^^^

.. torax_config:: torax._src.mhd.sawtooth.simple_trigger.SimpleTriggerConfig

redistribution_model
^^^^^^^^^^^^^^^^^^^^

.. torax_config:: torax._src.mhd.sawtooth.simple_redistribution.SimpleRedistributionConfig

Continuous sawtooth model
-------------------------

.. torax_config:: torax._src.mhd.sawtooth.continuous_sawtooth.ContinuousSawtoothConfig

model
^^^^^

.. torax_config:: torax._src.mhd.sawtooth.continuous_sawtooth.AnomalousPsiDiffusionConfig

.. torax_config:: torax._src.mhd.sawtooth.continuous_sawtooth.AnomalousResistivityConfig
