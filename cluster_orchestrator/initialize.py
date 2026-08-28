"""Initialize a raw job array (a folder of folders) IN PLACE for the orchestrator.

A job array is simply a directory whose immediate subdirectories each specify one job (the files a
worker will read as its inputs). Initializing it, non-destructively:

    <array>/                         <array>/
      <job_a>/<user files>    -->      <job_a>/<user files>      (untouched -- the read-only inputs)
      <job_b>/<user files>             <job_a>/results/          (created empty; round-trips)
                                       <job_b>/<user files>
                                       <job_b>/results/
                                       status.json               (the ledger, see ledger.py)

The orchestrator pushes each job's inputs (everything except results/) read-only to a cluster, the
worker writes into results/, and the orchestrator pulls results/ back. status.json is the ledger of
progress across all jobs.
"""
from __future__ import annotations

import os
import datetime
from typing import Any

from cluster_orchestrator.ledger import save_status
from cluster_orchestrator.resources import Resources, RESOURCES_FILE


def _new_job_entry() -> dict[str, Any]:
    # pull_failures: consecutive REACHABLE results/ pull-back failures (host answered but the pull
    # failed, e.g. its staging dir was deleted). The orchestrator abandons + requeues the job once
    # this crosses its threshold; a clean pull or an (unreachable) blip resets/skips it. See
    # orchestrator._drain_pulls.
    return dict(state="pending", attempts=0, assignment=None, updated_at=None, pull_failures=0)


def initialize_job_array(array_dir: str) -> str:
    """Add an empty results/ to every job subdir and write the root status.json. In place; refuses
    to touch an already-initialized array. Every job must carry a loadable resources.json (the
    per-job cpu/mem/gres request) in its inputs -- init validates this up front and fails fast."""
    status_path = os.path.join(array_dir, "status.json")
    assert not os.path.exists(status_path), f"already initialized (status.json exists): {array_dir}"

    job_names = sorted(n for n in os.listdir(array_dir)
                       if os.path.isdir(os.path.join(array_dir, n)))
    assert job_names, f"no job subdirs in {array_dir}"

    jobs: dict[str, Any] = {}
    for name in job_names:
        res_path = os.path.join(array_dir, name, RESOURCES_FILE)
        assert os.path.isfile(res_path), f"job '{name}' is missing its {RESOURCES_FILE} resource request"
        Resources.load(res_path)                          # validate it deserializes (raises if not)
        os.makedirs(os.path.join(array_dir, name, "results"), exist_ok=True)
        jobs[name] = _new_job_entry()

    status = dict(
        created_at=datetime.datetime.now().isoformat(timespec="seconds"),
        n_jobs=len(jobs),
        jobs=jobs,
    )
    save_status(array_dir, status)
    print(f"initialized {len(jobs)} jobs in {array_dir}")
    return array_dir
