"""The job-array ledger (status.json): the orchestrator's single source of truth.

Every decision the orchestrator makes is reconstructed from this file + live squeue, so it is
written atomically (tmp + os.replace) and re-loadable at any point -- that is what makes the
orchestrator restartable after a crash.
"""
from __future__ import annotations

import os
import json
from typing import Any


def load_status(job_array_dir: str) -> dict[str, Any]:
    with open(os.path.join(job_array_dir, "status.json")) as f:
        return json.load(f)


def save_status(job_array_dir: str, status: dict[str, Any]) -> None:
    p = os.path.join(job_array_dir, "status.json")
    tmp = p + ".tmp"
    with open(tmp, "w") as f:
        json.dump(status, f, indent=2)
    os.replace(tmp, p)
