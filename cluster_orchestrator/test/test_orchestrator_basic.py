"""Basic happy-path test: does the orchestrator actually run a computation and return right results?

Unlike the restart/scaling suites (which drive tick() by hand to probe recovery + capacity edges),
this drives the REAL orchestrate() control loop end to end: initialize an array of several jobs, each
of which squares its input via examples/square_worker.py, run the loop to completion over the local
SLURM, then check every job's pulled-back results/output.json holds the correct answer and the ledger
marks the whole array done.

Run: python -m unittest cluster_orchestrator.test.test_orchestrator_basic
(Needs the local SLURM up + passwordless `ssh localhost`. Skips with a message if SLURM is absent.)
"""
from __future__ import annotations

import os
import json
import unittest

from cluster_orchestrator.cluster import ClusterRun
from cluster_orchestrator.orchestrator import orchestrate
from cluster_orchestrator.ledger import load_status
from cluster_orchestrator.test._orch_test_util import REPO, LocalSlurmTest, make_cluster, build_array

SQUARE_WORKER = os.path.join(REPO, "examples/square_worker.py")
INPUTS = {"j0": 0, "j1": 3, "j2": 7, "j3": 11}     # job_name -> x  (expected result = x*x)


class BasicOrchestratorTest(LocalSlurmTest):
    TMP = "/tmp/cluster_orchestrator_basic_test"

    def test_squares_computed_end_to_end(self) -> None:
        """Drive the real control loop over an array of square jobs; every result must be correct."""
        cluster = make_cluster(os.path.join(self.TMP, "experiment"))
        run_map = {cluster: ClusterRun(worker=SQUARE_WORKER, static_data={})}
        array = self.track_array(
            build_array(self.TMP, "square", {jn: {"x": x} for jn, x in INPUTS.items()}))

        orchestrate(array, run_map, poll_interval=0.25)

        status = load_status(array)
        self.assertTrue(status["jobs"], "no jobs in ledger")
        for jn, x in INPUTS.items():
            job = status["jobs"][jn]
            self.assertEqual(job["state"], "done", f"{jn}: ledger not done: {job}")
            self.assertIsNone(job["assignment"], f"{jn}: assignment not cleared: {job}")
            out_path = os.path.join(array, jn, "results", "output.json")
            self.assertTrue(os.path.exists(out_path), f"{jn}: results/output.json not pulled back")
            with open(out_path) as f:
                out = json.load(f)
            self.assertEqual(out["result"], x * x, f"{jn}: wrong result for x={x}")

        n_done = sum(1 for j in status["jobs"].values() if j["state"] == "done")
        self.assertEqual(n_done, len(INPUTS), "not all jobs reached done")


if __name__ == "__main__":
    unittest.main()
