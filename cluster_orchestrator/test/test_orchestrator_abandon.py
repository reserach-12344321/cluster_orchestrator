"""Fine-grained pull-back failure handling: does a job whose results/ pull keeps failing get
ABANDONED (requeued) when the host is reachable, but LEFT to retry when the host is merely
unreachable?

The contrast this pins down (vs. test_orchestrator_unreachable, which is about the squeue poll):
  * pull fails with UnreachableError (ssh blip)  -> job stays `pulling`, retried forever, no counter.
  * pull fails with RemoteCommandError (host up, e.g. staging dir deleted) -> after
    `abandon_after_failures` consecutive such failures the job is requeued to `pending` to restart
    from its last pulled results instead of retrying the doomed pull.

We drive a job into `pulling` cheaply -- give its ledger entry a bogus slurm id that isn't in the
real squeue, so the tick's reconcile moves RUNNING -> `pulling` and hands off a pull -- then patch
`remote.pull` to raise the failure under test. No real job is ever submitted; we only need the local
SLURM up for the (empty-of-our-id) squeue poll, so this still skips when SLURM/ssh is absent.

Run: python -m unittest cluster_orchestrator.test.test_orchestrator_abandon
"""
from __future__ import annotations

import unittest
from unittest import mock

from cluster_orchestrator import remote
from cluster_orchestrator.orchestrator import tick
from cluster_orchestrator.test._orch_test_util import (
    LocalSlurmTest, RUN_CFG, make_cluster, test_partition, run_map_for, build_array,
)

BOGUS_SID = "99999999"     # not in the real squeue -> the tick treats the job as having left the queue


class AbandonTest(LocalSlurmTest):
    TMP = "/tmp/cluster_orchestrator_abandon_test"

    def _make_pulling_job(self, cl, array):
        """A one-job array whose ledger says the job is RUNNING under a slurm id that isn't really in
        the queue -- so the next tick reconciles it to `pulling` and issues its results/ pull."""
        from cluster_orchestrator.ledger import load_status
        status = load_status(array)
        job = status["jobs"]["j"]
        job["state"] = "running"
        job["assignment"] = {"cluster": cl.name, "partition": "debug", "slurm_id": BOGUS_SID,
                             "remote_results": f"{cl.experiment_dir}/{array}/j/results",
                             "pending_since": None}
        return status

    def test_reachable_pull_failure_abandons_after_threshold(self) -> None:
        """A pull that keeps failing with the host REACHABLE requeues the job once the consecutive
        failures reach the threshold (here 2) -- and holds it in `pulling`, counting, before that."""
        array = self.track_array(build_array(self.TMP, "abandon", {"j": RUN_CFG}))
        cl = make_cluster(self.TMP, partitions=[test_partition("debug", 1)])
        status = self._make_pulling_job(cl, array)

        err = remote.RemoteCommandError("[local] rsync failed (rc=23): No such file or directory")
        with mock.patch.object(remote, "pull", side_effect=err):
            # tick 1: RUNNING -> pulling, pull fails reachably -> counted, NOT yet abandoned.
            tick(array, run_map_for(cl), status, verbose=False, migrate_after_seconds=None,
                 cleanup=False, abandon_after_failures=2)
            job = status["jobs"]["j"]
            self.assertEqual(job["state"], "pulling", "first reachable failure must not abandon yet")
            self.assertEqual(job["pull_failures"], 1, "one reachable failure counted")
            self.assertIsNotNone(job["assignment"], "assignment kept while still retrying")

            # tick 2: re-issues the pull (crash-recovery path), fails again -> threshold hit -> abandon.
            tick(array, run_map_for(cl), status, verbose=False, migrate_after_seconds=None,
                 cleanup=False, abandon_after_failures=2)
            job = status["jobs"]["j"]
            self.assertEqual(job["state"], "pending", "second reachable failure must abandon -> pending")
            self.assertIsNone(job["assignment"], "abandon clears the assignment")
            self.assertEqual(job.get("pull_failures", 0), 0, "counter reset on abandon")

    def test_unreachable_pull_failure_never_abandons(self) -> None:
        """A pull that fails because the host is UNREACHABLE is transient: the job stays `pulling` and
        keeps retrying across many ticks, and never accrues a reachable-failure count."""
        array = self.track_array(build_array(self.TMP, "retry", {"j": RUN_CFG}))
        cl = make_cluster(self.TMP, partitions=[test_partition("debug", 1)])
        status = self._make_pulling_job(cl, array)

        err = remote.UnreachableError("[local] rsync could not run: connection lost")
        with mock.patch.object(remote, "pull", side_effect=err):
            for _ in range(4):   # well past any threshold
                tick(array, run_map_for(cl), status, verbose=False, migrate_after_seconds=None,
                     cleanup=False, abandon_after_failures=2)
        job = status["jobs"]["j"]
        self.assertEqual(job["state"], "pulling", "an unreachable pull must be retried, not abandoned")
        self.assertEqual(job.get("pull_failures", 0), 0, "unreachable failures don't count toward abandon")
        self.assertIsNotNone(job["assignment"], "assignment preserved for the retry")


if __name__ == "__main__":
    unittest.main()
