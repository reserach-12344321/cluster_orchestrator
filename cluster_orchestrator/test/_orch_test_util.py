"""Shared helpers + a unittest base class for the orchestrator integration tests.

These run the REAL pipeline against the local single-node SLURM (setup_local_slurm.sh, next to this file):
real initialize_job_array + the real examples/counter_worker.py (or square_worker.py), over ssh+rsync
to localhost. The worker is deliberately jax-free (a resumable counter / a square) so the suite is
fast and self-contained; it still exercises the full push-inputs / round-trip-results / DONE-marker /
resume contract.

Several "clusters" in the scaling test are distinct Cluster objects that all ssh to the SAME local
SLURM but with different names + experiment_dirs -- enough to exercise multi-cluster routing. Give
them different PARTITIONS when a test depends on their capacity being independent: queue depth is
counted from squeue per real partition, so two stand-ins naming one partition correctly see one
shared queue rather than two.

`LocalSlurmTest` is the base TestCase: it skips (rather than fails) when the local SLURM / ssh is
unavailable, gives each test a fresh TMP, and cancels every submitted job on teardown.
"""
from __future__ import annotations

import os
import sys
import json
import time
import shutil
import tempfile
import unittest
from typing import Any, Callable

from cluster_orchestrator.cluster import Cluster, PhysicalPartition, LogicalPartition, ClusterRun
from cluster_orchestrator.resources import Resources, Gres, RESOURCES_FILE
from cluster_orchestrator.initialize import initialize_job_array
from cluster_orchestrator.ledger import load_status
from cluster_orchestrator import slurm

# This checkout, located from this file, so the suite runs wherever the repo happens to sit.
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORKER = os.path.join(REPO, "examples/counter_worker.py")
JOB_TEMPLATE = os.path.join(REPO, "cluster_orchestrator/test/local_python.job")


def _render_job_file() -> str:
    """Render the launcher template against this checkout and this interpreter.

    The .job needs a PYTHONPATH and a python, and neither is knowable until the suite runs, so the
    file that ships carries placeholders and the real values are filled in here. sbatch copies the
    script at submit time, so it cannot locate itself once it is running."""
    with open(JOB_TEMPLATE) as f:
        text = f.read()
    text = text.replace("@REPO@", REPO).replace("@PYTHON@", sys.executable)
    path = os.path.join(tempfile.mkdtemp(prefix="co_jobfile_"), "local_python.job")
    with open(path, "w") as f:
        f.write(text)
    os.chmod(path, 0o755)
    return path


JOB_FILE = _render_job_file()

# Static data the worker just echoes back into results/ (proves the {name: path} plumbing).
STATIC_DATA = {"tokens": "/tmp/some/tokens", "vocab": "/tmp/some/vocab.json"}

# SHORT: counts to 4 in ~a second -> trains to completion + DONE.
SHORT_CFG = {"target": 4, "sleep": 0.05}
SHORT_TARGET = SHORT_CFG["target"]
# RUN: enough steps to stay RUNNING for the whole observation window (tests scancel it).
RUN_CFG = {"target": 100_000, "sleep": 0.05}

# One CPU core, no mem override, no gres -> tiny test jobs pack onto the node and never touch the GPU.
TEST_RESOURCES = Resources(n_cpus=1)
# One GPU each: the local node has exactly ONE gpu, so two such jobs contend -> one RUNNING, one
# genuinely SLURM-PENDING. That forced-PENDING state is what the migration tests need to observe.
GPU_RESOURCES = Resources(n_cpus=1, gres=Gres("gpu", 1))


def test_partition(name: str, max_in_flight: int, n_gpus_possible: tuple[int, ...] = (0,),
                   allow_n_pending: int = 1, slurm_name: str | None = None) -> LogicalPartition:
    """One lane over its OWN physical partition -- the ordinary case, where a logical partition maps
    one-to-one onto a SLURM partition of the same name.

    cpu/mem/gres come from each job's Resources, so the lane carries no resource flags.
    `n_gpus_possible` is the set of gres counts a job may request (any gres name) to be placed here
    -- (0,) (default) is a cpu-only lane. `max_in_flight`/`allow_n_pending` belong to the physical
    partition (capacity is a property of the real queue), so they are forwarded to the one created
    here. Pass `slurm_name` when the lane's identity differs from SLURM's name for the queue; to give
    two lanes ONE shared queue, build the PhysicalPartition yourself and hand it to both."""
    return LogicalPartition(
        name, PhysicalPartition(slurm_name if slurm_name is not None else name,
                                max_in_flight=max_in_flight, allow_n_pending=allow_n_pending),
        n_gpus_possible=n_gpus_possible)


def make_cluster(experiment_dir: str, partitions: list[LogicalPartition] | None = None,
                 name: str = "local") -> Cluster:
    """A Cluster pointing at the local SLURM over ssh localhost. `partitions` defaults to one
    'debug' partition; pass an explicit list to model partition add/remove."""
    return Cluster(
        name=name, ssh_host="localhost", experiment_dir=experiment_dir, job_file=JOB_FILE,
        partitions=partitions if partitions is not None else [test_partition("debug", 4)],
    )


def make_run(static_data: dict[str, str] | None = None) -> ClusterRun:
    """The per-run overlay: the counter worker + some static data to echo back."""
    return ClusterRun(worker=WORKER, static_data=STATIC_DATA if static_data is None else static_data)


def run_map_for(*clusters: Cluster, static_data: dict[str, str] | None = None) -> dict[Cluster, ClusterRun]:
    """{Cluster: ClusterRun} for the given clusters (all sharing the counter worker)."""
    return {c: make_run(static_data) for c in clusters}


def build_array(tmp: str, array_name: str, jobs: dict[str, dict[str, Any]],
                resources: Resources | dict[str, Resources] | None = None) -> str:
    """jobs: {job_name: config_dict}. Writes each job's inputs (config.json + resources.json) then
    initializes the array in place. Returns the job-array dir.

    `resources` (default TEST_RESOURCES) is either ONE Resources used for every job, or a
    {job_name: Resources} map for a HETEROGENEOUS array -- which is what the migration swap needs,
    since it only trades jobs whose requests actually differ."""
    resources = resources if resources is not None else TEST_RESOURCES
    array = os.path.join(tmp, f"array_{array_name}")
    for jn, cfg in jobs.items():
        d = os.path.join(array, jn)
        os.makedirs(d)
        with open(os.path.join(d, "config.json"), "w") as f:
            json.dump(cfg, f)
        (resources[jn] if isinstance(resources, dict) else resources).save(
            os.path.join(d, RESOURCES_FILE))
    initialize_job_array(array)
    return array


def read_counter(array: str, name: str) -> int | None:
    """The pulled-back counter checkpoint for one job (or None if absent)."""
    p = os.path.join(array, name, "results", "counter.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)["count"]


def wait_until(predicate: Callable[[], bool], timeout: float, desc: str, interval: float = 0.5) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if predicate():
            return
        time.sleep(interval)
    raise TimeoutError(f"timed out after {timeout}s waiting for: {desc}")


def cancel_all(cluster: Cluster, *arrays: str) -> None:
    """Best-effort scancel of every slurm id assigned in the given arrays' ledgers (any cluster
    works -- they all ssh to the same local SLURM)."""
    for arr in arrays:
        try:
            for j in load_status(arr)["jobs"].values():
                if j.get("assignment"):
                    slurm.cancel(cluster, j["assignment"]["slurm_id"])
        except Exception:
            pass


class LocalSlurmTest(unittest.TestCase):
    """Base for integration tests needing the local single-node SLURM. Subclasses set `TMP`.

    setUp skips the test (does not fail it) when SLURM/ssh is unavailable, then gives the test a
    fresh TMP. tearDown cancels every job the test submitted -- both those still recorded in an
    array's ledger (via cancel_all) and any explicitly tracked orphaned slurm ids -- and removes TMP
    (which, on localhost, is also where remote staging lives).
    """
    TMP: str = "/tmp/cluster_orchestrator_test"

    def setUp(self) -> None:
        self._arrays: list[str] = []
        self._sids: list[tuple[Cluster, str]] = []
        self.probe = make_cluster(os.path.join(self.TMP, "_probe"))
        try:
            slurm.states(self.probe)
        except Exception as e:
            self.skipTest(f"local SLURM / ssh not available ({type(e).__name__}: {str(e)[:80]})")
        shutil.rmtree(self.TMP, ignore_errors=True)
        os.makedirs(self.TMP)

    def track_array(self, array: str) -> str:
        """Register a job array so tearDown scancels whatever its ledger still has assigned."""
        self._arrays.append(array)
        return array

    def track_sid(self, cluster: Cluster, sid: str) -> None:
        """Register a slurm id for scancel on teardown (use for ids no longer in any ledger)."""
        self._sids.append((cluster, sid))

    def tearDown(self) -> None:
        for cluster, sid in self._sids:
            try:
                slurm.cancel(cluster, sid)
            except Exception:
                pass
        cancel_all(self.probe, *self._arrays)
        shutil.rmtree(self.TMP, ignore_errors=True)
