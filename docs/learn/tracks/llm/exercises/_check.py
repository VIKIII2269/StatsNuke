"""Re-export the course's shared task checker (docs/learn/exercises/_check.py).

Exercise scripts here do ``from _check import close, run, task`` exactly like the StatsNuke ones.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

_path = Path(__file__).resolve().parents[3] / "exercises" / "_check.py"
_spec = importlib.util.spec_from_file_location("_learn_check", _path)
assert _spec is not None
assert _spec.loader is not None
_shared = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_shared)

task = _shared.task
close = _shared.close
run = _shared.run
