.. _checkpoint_config:

checkpoint
##########

If this optional entry is supplied, TORAX saves the latest state to a NetCDF
file every ``every_n_steps`` solver steps, so that a long simulation which is
interrupted can be resumed. The file is overwritten at each checkpoint and holds
a single time slice. No checkpoint is written for a state with an error.

.. torax_config:: torax._src.torax_pydantic.checkpoint.CheckpointConfig

.. code-block:: python

  'checkpoint': {
      'path': '/path/to/checkpoint.nc',
      'every_n_steps': 50,
  }

To resume, pass that file to :ref:`restart <restart_config>`, with ``time`` set
to (or near) the time of the last checkpoint:

.. code-block:: python

  'restart': {
      'filename': '/path/to/checkpoint.nc',
      'time': 10,
      'do_restart': True,
      'stitch': False,
  }
