"""Orchestrator capacity expansion/contraction test against the LOCAL single-node SLURM.

Verifies that editing the cluster/partition config between orchestrator restarts does the right
thing -- the "stop, reconfigure, restart" workflow -- driving the real counter worker over the local
SLURM one tick() at a time and simulating a restart by reloading status from disk with a DIFFERENT
cluster list. (Several "clusters" are distinct Cluster objects all ssh'ing to the same local SLURM
but with different names + experiment_dirs.)

The design split this pins down:
  * CAPACITY (where new/resubmitted jobs go) is PARTITION-level -- adding a partition or a whole
    cluster routes pending work onto it.
  * Removing a PARTITION does NOT disturb its running job: squeue is polled cluster-wide, so the job
    is still seen and drains in place; only NEW submissions avoid the dropped partition.
  * Removing a whole CLUSTER DOES requeue its job onto a surviving cluster, because reachability
    (ssh/experiment_dir) is a cluster property -- the removed cluster can no longer be polled/pulled.

Run: python -m unittest cluster_orchestrator.test.test_orchestrator_scaling
(Needs the local SLURM up + passwordless `ssh localhost`. Skips with a message if SLURM is absent.)
"""
from __future__ import annotations

import os
import unittest
from typing import Any

from cluster_orchestrator.orchestrator import tick
from cluster_orchestrator.ledger import load_status
from cluster_orchestrator import slurm
from cluster_orchestrator.test._orch_test_util import (
    LocalSlurmTest, RUN_CFG, make_cluster, test_partition, run_map_for, build_array, wait_until,
)


def _assigned(status: dict[str, Any], key: str) -> set:
    """Set of assignment[key] over all currently-assigned jobs in `status`."""
    return {j["assignment"][key] for j in status["jobs"].values() if j.get("assignment")}


class ScalingTest(LocalSlurmTest):
    TMP = "/tmp/cluster_orchestrator_scaling_test"

    def test_partition_expansion(self) -> None:
        """Adding a PARTITION routes the pending job onto it (capacity is partition-level)."""
        array = self.track_array(build_array(self.TMP, "pexp", {"a": RUN_CFG, "b": RUN_CFG}))
        expdir = os.path.join(self.TMP, "exp_pexp")
        one = make_cluster(expdir, partitions=[test_partition("debug", 1)])

        status = load_status(array)
        tick(array, run_map_for(one), status, verbose=False)   # debug(mif=1): one runs, one pends
        running = [n for n, j in status["jobs"].items() if j["state"] == "running"]
        pending = [n for n, j in status["jobs"].items() if j["state"] == "pending"]
        self.assertEqual(len(running), 1, f"expected 1 running: {running}")
        self.assertEqual(len(pending), 1, f"expected 1 pending: {pending}")
        sid0 = status["jobs"][running[0]]["assignment"]["slurm_id"]
        wait_until(lambda: sid0 in slurm.states(one), timeout=60, desc="first job queued (debug full)")

        # EXPAND: add the 'short' partition, restart
        two = make_cluster(expdir, partitions=[test_partition("debug", 1),
                                               test_partition("short", 1)])
        status = load_status(array)
        tick(array, run_map_for(two), status, verbose=False)   # debug full -> pending -> 'short'
        self.assertEqual(_assigned(status, "partition"), {"debug", "short"},
                         "expected work on both partitions after expansion")

    def test_cluster_expansion(self) -> None:
        """Adding a whole CLUSTER routes the pending job onto it (same mechanism, cluster granularity)."""
        array = self.track_array(build_array(self.TMP, "cexp", {"a": RUN_CFG, "b": RUN_CFG}))
        alpha = make_cluster(os.path.join(self.TMP, "exp_cexp_a"), name="alpha",
                             partitions=[test_partition("debug", 1)])

        status = load_status(array)
        tick(array, run_map_for(alpha), status, verbose=False)  # alpha(mif=1): one runs, one pends
        running = [n for n, j in status["jobs"].items() if j["state"] == "running"]
        self.assertEqual(len(running), 1, f"expected exactly 1 running on alpha: {running}")
        sid0 = status["jobs"][running[0]]["assignment"]["slurm_id"]
        wait_until(lambda: sid0 in slurm.states(alpha), timeout=60, desc="first job queued (alpha full)")

        # EXPAND: add cluster beta (alpha kept), restart.
        # beta declares 'short' rather than 'debug' because both "clusters" here ssh to the SAME
        # local SLURM: capacity is counted from squeue per real partition, so two Cluster objects
        # naming one queue would correctly see one queue -- alpha's job would fill beta's 'debug'
        # too and there would be nowhere for the second job to go. Distinct partitions are what makes
        # these stand-ins model genuinely separate schedulers, which is what the test is about.
        beta = make_cluster(os.path.join(self.TMP, "exp_cexp_b"), name="beta",
                            partitions=[test_partition("short", 1)])
        status = load_status(array)
        tick(array, run_map_for(alpha, beta), status, verbose=False)  # alpha full -> beta
        self.assertEqual(_assigned(status, "cluster"), {"alpha", "beta"},
                         "expected work on both clusters after expansion")

    def test_partition_contraction(self) -> None:
        """Removing a PARTITION leaves its running job in place (drains via cluster-wide squeue)."""
        array = self.track_array(build_array(self.TMP, "pcon", {"j": RUN_CFG}))
        expdir = os.path.join(self.TMP, "exp_pcon")
        on_short = make_cluster(expdir, partitions=[test_partition("short", 1)])

        status = load_status(array)
        tick(array, run_map_for(on_short), status, verbose=False)
        job = status["jobs"]["j"]
        self.assertEqual(job["assignment"]["partition"], "short", f"expected job on 'short': {job}")
        sid = job["assignment"]["slurm_id"]
        wait_until(lambda: slurm.states(on_short).get(sid) in ("PENDING", "RUNNING"), timeout=60,
                   desc="job in the queue on the 'short' partition")

        # REMOVE 'short' (cluster keeps only 'debug'), restart
        only_debug = make_cluster(expdir, partitions=[test_partition("debug", 1)])
        status = load_status(array)
        tick(array, run_map_for(only_debug), status, verbose=False)
        job = status["jobs"]["j"]
        self.assertEqual(job["state"], "running", "removing a partition must not disturb a running job")
        self.assertEqual(job["assignment"]["partition"], "short", "assignment unchanged (not migrated)")
        self.assertEqual(job["assignment"]["slurm_id"], sid, "same slurm job, not resubmitted")
        self.assertIn(sid, slurm.states(only_debug), "job still in the queue (drains in place)")

    def test_cluster_contraction(self) -> None:
        """Removing a whole CLUSTER requeues its job onto a surviving cluster."""
        array = self.track_array(build_array(self.TMP, "ccon", {"j": RUN_CFG}))
        alpha = make_cluster(os.path.join(self.TMP, "exp_ccon_a"), name="alpha")

        status = load_status(array)
        tick(array, run_map_for(alpha), status, verbose=False)
        job = status["jobs"]["j"]
        self.assertEqual(job["assignment"]["cluster"], "alpha", f"expected job on alpha: {job}")
        old_sid = job["assignment"]["slurm_id"]
        self.track_sid(alpha, old_sid)              # orphaned remote run on the removed cluster
        # RUNNING, not merely queued. alpha and beta are two names for ONE real SLURM, so the
        # orphan still counts against `debug` when the requeue below asks for room, and a
        # PENDING one fills allow_n_pending=1 by itself -- the tick then finds no room and
        # leaves the job pending. Waiting for the queued state alone is a race with the
        # scheduler: whether this passes turns on whether backfill happened to run yet.
        wait_until(lambda: slurm.states(alpha).get(old_sid) == "RUNNING", timeout=60,
                   desc="job RUNNING on alpha")

        # REMOVE alpha; only the surviving cluster beta is configured now -> restart
        beta = make_cluster(os.path.join(self.TMP, "exp_ccon_b"), name="beta")
        status = load_status(array)
        tick(array, run_map_for(beta), status, verbose=False)  # alpha gone -> requeue on beta
        job = status["jobs"]["j"]
        self.assertEqual(job["state"], "running", "job should be requeued + running on beta")
        self.assertEqual(job["assignment"]["cluster"], "beta", "job should have migrated to beta")
        self.assertNotEqual(job["assignment"]["slurm_id"], old_sid,
                            "should be a fresh submission, not the orphaned one")


if __name__ == "__main__":
    unittest.main()
