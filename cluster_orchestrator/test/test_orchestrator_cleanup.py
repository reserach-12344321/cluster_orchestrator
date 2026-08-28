"""Cleanup test: does the orchestrator reap remote staging so it stops filling cluster disks?

The bug this guards against: staged job dirs ({experiment_dir}/{array_name}/{name}, holding
inputs/ + results/ + static_data.json) were pushed for every job but never removed, so each run
left its full input+results tree on the cluster's shared FS forever. On localhost the "remote"
staging dir IS a real local path, so we can just assert on the filesystem after the run.

Two cases:
  - cleanup=True (default): every done job's staged dir is gone afterwards.
  - cleanup=False: the staged dirs survive (opt-out for debugging still works).

Run: python -m unittest cluster_orchestrator.test.test_orchestrator_cleanup
(Needs the local SLURM up + passwordless `ssh localhost`. Skips with a message if SLURM is absent.)
"""
from __future__ import annotations

import os

from cluster_orchestrator.orchestrator import orchestrate
from cluster_orchestrator.ledger import load_status
from cluster_orchestrator.test._orch_test_util import (
    LocalSlurmTest, make_cluster, build_array, run_map_for, SHORT_CFG)

INPUTS = {"j0": SHORT_CFG, "j1": SHORT_CFG, "j2": SHORT_CFG}


class CleanupTest(LocalSlurmTest):
    TMP = "/tmp/cluster_orchestrator_cleanup_test"

    def _run(self, experiment_dir: str, array_name: str, cleanup: bool) -> str:
        cluster = make_cluster(experiment_dir)
        array = self.track_array(
            build_array(self.TMP, array_name, {jn: cfg for jn, cfg in INPUTS.items()}))
        orchestrate(array, run_map_for(cluster), poll_interval=0.25, cleanup=cleanup)
        status = load_status(array)
        for jn in INPUTS:
            self.assertEqual(status["jobs"][jn]["state"], "done", f"{jn} not done: {status['jobs'][jn]}")
        return array

    def _staged_dir(self, experiment_dir: str, array: str, name: str) -> str:
        # Mirror orchestrator._remote_job_dir: {experiment_dir}/{array_name}/{name}
        return os.path.join(experiment_dir, os.path.basename(array), name)

    def test_staging_reaped_when_done(self) -> None:
        """With cleanup on (default), no job leaves its inputs/results tree on the cluster."""
        experiment_dir = os.path.join(self.TMP, "experiment_clean")
        array = self._run(experiment_dir, "clean", cleanup=True)
        for jn in INPUTS:
            d = self._staged_dir(experiment_dir, array, jn)
            self.assertFalse(os.path.exists(d), f"{jn}: staged dir not reaped: {d}")
        # Results must still be present LOCALLY -- reaping the remote copy must not touch the pull-back.
        for jn in INPUTS:
            self.assertTrue(os.path.exists(os.path.join(array, jn, "results")),
                            f"{jn}: local results/ missing after cleanup")

    def test_staging_kept_when_disabled(self) -> None:
        """cleanup=False keeps the remote staging around (opt-out for debugging)."""
        experiment_dir = os.path.join(self.TMP, "experiment_keep")
        array = self._run(experiment_dir, "keep", cleanup=False)
        for jn in INPUTS:
            d = self._staged_dir(experiment_dir, array, jn)
            self.assertTrue(os.path.exists(d), f"{jn}: staged dir unexpectedly removed: {d}")


if __name__ == "__main__":
    import unittest
    unittest.main()
