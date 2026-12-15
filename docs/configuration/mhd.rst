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

.. torax_config:: torax._src.mhd.sawtooth.discrete.config.DiscreteSawtoothConfig

trigger_model
-------------

.. torax_config:: torax._src.mhd.sawtooth.discrete.simple_trigger.SimpleTriggerConfig

.. torax_config:: torax._src.mhd.sawtooth.discrete.prescribed_trigger.PrescribedTriggerConfig

redistribution_model
--------------------

.. torax_config:: torax._src.mhd.sawtooth.discrete.simple_redistribution.SimpleRedistributionConfig
