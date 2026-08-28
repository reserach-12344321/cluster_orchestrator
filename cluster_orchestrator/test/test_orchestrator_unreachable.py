"""Orchestrator resilience to a TRANSIENTLY unreachable cluster, against the local single-node SLURM.

The contrast this pins down (vs. test_orchestrator_scaling's cluster CONTRACTION):
  * Removing a cluster from the config is intentional -> its job is requeued onto a survivor.
  * A cluster that is still configured but momentarily unreachable over ssh (a transient network /
    login-node blip) must NOT crash the tick and must NOT disturb its jobs -- we have no fresh state
    for them, so a running job is LEFT IN PLACE and a pending job is simply not submitted there, both
    retried on the next tick once the cluster answers again.

Unreachability is simulated by making `slurm.poll` raise RemoteError (exactly what a failed ssh
poll raises) for the duration of one tick; the real SLURM job keeps running underneath, so when the
patch is lifted the next tick sees it again with no resubmission.

Run: python -m unittest cluster_orchestrator.test.test_orchestrator_unreachable
(Needs the local SLURM up + passwordless `ssh localhost`. Skips with a message if SLURM is absent.)
"""
from __future__ import annotations

import unittest
from unittest import mock

from cluster_orchestrator.orchestrator import tick
from cluster_orchestrator.ledger import load_status
from cluster_orchestrator import slurm
from cluster_orchestrator.remote import RemoteError
from cluster_orchestrator.test._orch_test_util import (
    LocalSlurmTest, RUN_CFG, make_cluster, test_partition, run_map_for, build_array, wait_until,
)


class UnreachableTest(LocalSlurmTest):
    TMP = "/tmp/cluster_orchestrator_unreachable_test"

    def test_transient_unreachable_leaves_running_job_in_place(self) -> None:
        """A tick during which the cluster's squeue can't be reached must not crash, must leave the
        running job untouched, and must pick it back up unchanged once the cluster answers again."""
        array = self.track_array(build_array(self.TMP, "unreach", {"j": RUN_CFG}))
        cl = make_cluster(self.TMP, partitions=[test_partition("debug", 1)])

        status = load_status(array)
        tick(array, run_map_for(cl), status, verbose=False)
        job = status["jobs"]["j"]
        self.assertEqual(job["state"], "running", f"expected job running: {job}")
        sid = job["assignment"]["slurm_id"]
        wait_until(lambda: sid in slurm.states(cl), timeout=60, desc="job in the queue")

        # BLIP: the login node stops answering ssh for one tick -> slurm.poll raises RemoteError.
        status = load_status(array)
        with mock.patch.object(slurm, "poll",
                               side_effect=RemoteError("[local] ssh unreachable (simulated)")):
            tick(array, run_map_for(cl), status, verbose=False)   # must NOT raise
        job = status["jobs"]["j"]
        self.assertEqual(job["state"], "running", "unreachable cluster must not disturb a running job")
        self.assertEqual(job["assignment"]["slurm_id"], sid, "same slurm job, not pulled/resubmitted")
        self.assertIsNotNone(job["assignment"], "assignment must be preserved across the blip")

        # RECOVER: cluster answers again -> the still-running job is seen in place, unchanged.
        status = load_status(array)
        tick(array, run_map_for(cl), status, verbose=False)
        job = status["jobs"]["j"]
        self.assertEqual(job["state"], "running", "job should still be running after recovery")
        self.assertEqual(job["assignment"]["slurm_id"], sid, "same slurm job (drained in place)")
        self.assertIn(sid, slurm.states(cl), "job still in the queue on the recovered cluster")

    def test_transient_unreachable_defers_pending_submission(self) -> None:
        """A pending job is not submitted to an unreachable cluster (no crash), then IS submitted once
        the cluster recovers."""
        array = self.track_array(build_array(self.TMP, "defer", {"j": RUN_CFG}))
        cl = make_cluster(self.TMP, partitions=[test_partition("debug", 1)])

        status = load_status(array)
        with mock.patch.object(slurm, "poll",
                               side_effect=RemoteError("[local] ssh unreachable (simulated)")):
            tick(array, run_map_for(cl), status, verbose=False)   # must NOT raise
        job = status["jobs"]["j"]
        self.assertEqual(job["state"], "pending", "nothing should be submitted to an unreachable cluster")
        self.assertIsNone(job.get("assignment"), "no assignment while unreachable")

        # RECOVER: now the pending job gets submitted.
        status = load_status(array)
        tick(array, run_map_for(cl), status, verbose=False)
        job = status["jobs"]["j"]
        self.assertEqual(job["state"], "running", "pending job should submit once the cluster recovers")
        self.assertIsNotNone(job["assignment"], "assignment recorded after recovery")


if __name__ == "__main__":
    unittest.main()
