"""Orchestrator crash-recovery test against the LOCAL single-node SLURM.

Exercises the REAL pipeline -- initialize_job_array scaffolds the array, the real
examples/counter_worker.py counts + checkpoints + writes DONE, and the orchestrator pushes /
sbatches / polls / pulls back over ssh+rsync. The counter worker is jax-free so each run is seconds.

It verifies the property that makes the orchestrator restartable: ALL run state lives in status.json,
so a fresh process (re-load_status) reconstructs every decision from the on-disk ledger + live
squeue. We drive the orchestrator one tick() at a time and simulate a crash+restart by THROWING AWAY
the in-memory status between ticks and reloading it from disk.

  * test_completion_detected_across_restart -- a job that finishes WHILE THE ORCHESTRATOR IS DOWN is
    detected on restart: its slurm id is gone, so results/ is pulled back, the DONE marker is seen,
    and it is marked done. Also asserts the pulled-back counter == target and static-data round-trip.

  * test_running_job_left_alone_across_restart -- a still-RUNNING job is left in place across a
    restart: same slurm id, not pulled back, not resubmitted (attempts unchanged).

Run: python -m unittest cluster_orchestrator.test.test_orchestrator_restart
(Needs the local SLURM up + passwordless `ssh localhost`. Skips with a message if SLURM is absent.)
"""
from __future__ import annotations

import os
import json
import unittest

from cluster_orchestrator.orchestrator import tick
from cluster_orchestrator.ledger import load_status
from cluster_orchestrator import slurm
from cluster_orchestrator.test._orch_test_util import (
    LocalSlurmTest, STATIC_DATA, SHORT_CFG, SHORT_TARGET, RUN_CFG,
    make_cluster, run_map_for, build_array, read_counter, wait_until,
)


class RestartRecoveryTest(LocalSlurmTest):
    TMP = "/tmp/cluster_orchestrator_restart_test"

    def setUp(self) -> None:
        super().setUp()
        self.cluster = make_cluster(os.path.join(self.TMP, "experiment"))
        self.run_map = run_map_for(self.cluster)

    def test_completion_detected_across_restart(self) -> None:
        """A) Detect (and finalize) a job that completed while the orchestrator was down."""
        array = self.track_array(build_array(self.TMP, "short", {"short": SHORT_CFG}))

        # --- session 1: one tick submits the job ---
        status = load_status(array)
        tick(array, self.run_map, status, verbose=False)
        job = status["jobs"]["short"]
        self.assertEqual(job["state"], "running")
        self.assertTrue(job["assignment"], "job should have an assignment after submit")
        sid = job["assignment"]["slurm_id"]

        # --- orchestrator is DOWN: do NOT tick; let the real worker count to DONE and exit ---
        # Two-phase wait: first confirm the job REGISTERED in the queue (sbatch returns the id a beat
        # before squeue lists it), THEN wait for it to leave -- else "not in queue yet" reads as done.
        wait_until(lambda: sid in slurm.states(self.cluster), timeout=60,
                   desc="short job to register in the queue")
        wait_until(lambda: sid not in slurm.states(self.cluster), timeout=300,
                   desc="short job to count to completion + leave the queue while we are 'down'")

        # --- RESTART: discard in-memory status, rebuild purely from disk ---
        status = load_status(array)
        self.assertEqual(status["jobs"]["short"]["state"], "running",
                         "ledger should still say running (we were down)")
        tick(array, self.run_map, status, verbose=False)  # reconcile -> pull -> done

        job = status["jobs"]["short"]
        self.assertEqual(job["state"], "done", f"job not marked done after restart: {job}")
        self.assertIsNone(job["assignment"], f"assignment should be cleared on completion: {job}")
        self.assertTrue(os.path.exists(os.path.join(array, "short", "results", "DONE")),
                        "DONE marker not pulled back")
        self.assertEqual(read_counter(array, "short"), SHORT_TARGET,
                         "pulled-back counter != trained target")
        with open(os.path.join(array, "short", "results", "static_seen.json")) as f:
            seen = json.load(f)
        self.assertEqual(seen, STATIC_DATA, "static-data map did not round-trip")
        self.assertEqual(load_status(array)["jobs"]["short"]["state"], "done",
                         "done state not persisted to disk")

    def test_running_job_left_alone_across_restart(self) -> None:
        """B) A still-running job is left in place across a restart (no pull-back, no resubmit)."""
        array = self.track_array(build_array(self.TMP, "run", {"run": RUN_CFG}))

        # --- session 1: submit, then wait until it is actually running on the node ---
        status = load_status(array)
        tick(array, self.run_map, status, verbose=False)
        job = status["jobs"]["run"]
        self.assertEqual(job["state"], "running")
        self.assertTrue(job["assignment"], "job should have an assignment after submit")
        sid, attempts = job["assignment"]["slurm_id"], job["attempts"]
        self.track_sid(self.cluster, sid)                    # scancel the long job on teardown
        wait_until(lambda: slurm.states(self.cluster).get(sid) == "RUNNING", timeout=60,
                   desc="run job to reach RUNNING on the node")

        # --- RESTART while the job is still running ---
        status = load_status(array)
        tick(array, self.run_map, status, verbose=False)
        job = status["jobs"]["run"]
        self.assertEqual(job["state"], "running", "running job should be left alone")
        self.assertEqual(job["assignment"]["slurm_id"], sid, "slurm id changed -> it was resubmitted")
        self.assertEqual(job["attempts"], attempts, "attempts bumped -> it was resubmitted")
        self.assertIn(sid, slurm.states(self.cluster), "job should still be in the queue")


if __name__ == "__main__":
    unittest.main()
