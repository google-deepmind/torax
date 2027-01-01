# Copyright 2026 DeepMind Technologies Limited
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

"""Records per-test durations in `pytest-split` JSON format.

Used instead of `pytest-split --store-durations`, which fails under
`pytest-xdist` (`-n auto`). When `TORAX_DURATIONS_OUTPUT` is set, this plugin
writes a `{nodeid: seconds}` JSON file for the current shard so CI can merge
all shards into `.test_durations`.
"""

import json
import os

import pytest


class _DurationsRecorder:
  """Accumulates setup, call, and teardown durations per pytest node ID."""

  def __init__(self, output_path: str) -> None:
    self._output_path = output_path
    self._durations: dict[str, float] = {}

  def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
    if report.duration < 0:
      return
    self._durations[report.nodeid] = (
        self._durations.get(report.nodeid, 0.0) + report.duration
    )

  def pytest_sessionfinish(self) -> None:
    with open(self._output_path, 'w', encoding='utf-8') as f:
      json.dump(self._durations, f, indent=2, sort_keys=True)


def pytest_configure(config: pytest.Config) -> None:
  """Registers the duration recorder once per pytest run when enabled."""
  output_path = os.environ.get('TORAX_DURATIONS_OUTPUT')
  # Skip pytest-xdist worker subprocesses because the top-level process
  # receives all test reports.
  if not output_path or hasattr(config, 'workerinput'):
    return
  config.pluginmanager.register(_DurationsRecorder(output_path))
