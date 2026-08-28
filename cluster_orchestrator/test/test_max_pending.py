"""`max_pending`: a ceiling on how many jobs YOU have queued in TOTAL, whoever submitted them.

Both queue limits read the same squeue data and count every pending job it reports for your user --
this run's, other orchestrator instances', other projects', anything submitted by hand. What differs
is scope: a PhysicalPartition's `allow_n_pending` bounds ONE queue (don't pile onto a partition when
the work could go elsewhere), while `max_pending` is the sum across every partition and cluster
(bound the total footprint however widely it is spread). These tests pin down that division.

Pure and deterministic: `slurm.poll` returns a synthetic squeue snapshot and `_checkout_and_submit`
records submissions without touching a cluster, so these tests need no SLURM, no ssh, and -- importantly
-- are not perturbed by whatever else happens to be queued on the developer's machine, which is
exactly the state this feature reads.

Run: python -m unittest cluster_orchestrator.test.test_max_pending
"""
from __future__ import annotations

import os
import shutil
import unittest
from unittest import mock

from cluster_orchestrator import orchestrator, slurm
from cluster_orchestrator.orchestrator import tick
from cluster_orchestrator.ledger import load_status
from cluster_orchestrator.test._orch_test_util import (
    RUN_CFG, build_array, make_cluster, run_map_for, test_partition,
)


def _squeue(*jobs: tuple[str, str, str]) -> slurm.Squeue:
    """A synthetic snapshot from (slurm_id, state, slurm partition) triples -- the same two views
    slurm.poll builds from `squeue -o "%i %T %P"`."""
    sq = slurm.Squeue()
    for job_id, state, partition in jobs:
        sq.states[job_id] = state
        if state == "PENDING":
            sq.pending[partition] += 1
        if state in slurm.ACTIVE_STATES:
            sq.inflight[partition] += 1
    return sq


class MaxPendingTest(unittest.TestCase):
    TMP = "/tmp/cluster_orchestrator_max_pending_test"

    def setUp(self) -> None:
        shutil.rmtree(self.TMP, ignore_errors=True)
        os.makedirs(self.TMP)
        self.submitted: list[str] = []

    def tearDown(self) -> None:
        shutil.rmtree(self.TMP, ignore_errors=True)

    def _fake_submit(self, cluster, run, partition, job_array_dir, array_name, name, job, max_secs):
        """Stand-in for _checkout_and_submit: records the submission and mutates the ledger entry the
        same way the real one does, so the fill loop's bookkeeping behaves normally."""
        self.submitted.append(name)
        job["state"] = "running"
        job["attempts"] = job.get("attempts", 0) + 1
        job["assignment"] = {"cluster": cluster.name, "partition": partition.name,
                             "physical": partition.sbatch_partition,
                             "slurm_id": f"fake{len(self.submitted)}", "remote_results": "/x"}

    def _run_tick(self, array, clusters, squeue: dict[str, slurm.Squeue], max_pending):
        """One tick with a synthetic squeue. `squeue` maps cluster name -> Squeue."""
        status = load_status(array)
        with mock.patch.object(slurm, "poll",
                               side_effect=lambda c: squeue.get(c.name, slurm.Squeue())), \
             mock.patch.object(orchestrator, "_checkout_and_submit", side_effect=self._fake_submit):
            tick(array, run_map_for(*clusters), status, verbose=False, migrate_after_seconds=None,
                 cleanup=False, max_pending=max_pending)
        return status

    def _array(self, name: str, n_jobs: int = 6) -> str:
        return build_array(self.TMP, name, {f"j{i}": RUN_CFG for i in range(n_jobs)})

    # ---- the total cap counts jobs this orchestrator did not submit ----------------------------

    def test_foreign_queued_jobs_consume_the_budget(self) -> None:
        """Two jobs already queued by something else + a cap of 3 leaves room for exactly one."""
        array = self._array("foreign")
        cluster = make_cluster(self.TMP, partitions=[test_partition("debug", 10, allow_n_pending=10)])
        self._run_tick(array, [cluster],
                       {"local": _squeue(("900", "PENDING", "debug"), ("901", "PENDING", "debug"))},
                       max_pending=3)
        self.assertEqual(len(self.submitted), 1,
                         "the cap counts everything queued, not just this array's jobs")

    def test_cap_already_met_submits_nothing(self) -> None:
        """A queue already at the ceiling stops this run submitting at all."""
        array = self._array("met")
        cluster = make_cluster(self.TMP, partitions=[test_partition("debug", 10, allow_n_pending=10)])
        self._run_tick(array, [cluster],
                       {"local": _squeue(("900", "PENDING", "debug"), ("901", "PENDING", "debug"))},
                       max_pending=2)
        self.assertEqual(self.submitted, [], "no room left -> nothing submitted")

    def test_running_jobs_do_not_consume_the_budget(self) -> None:
        """The ceiling is on QUEUED work: jobs that are already running are not clogging the queue."""
        array = self._array("running")
        cluster = make_cluster(self.TMP, partitions=[test_partition("debug", 10, allow_n_pending=10)])
        self._run_tick(array, [cluster],
                       {"local": _squeue(("900", "RUNNING", "debug"), ("901", "RUNNING", "debug"))},
                       max_pending=2)
        self.assertEqual(len(self.submitted), 2, "only PENDING jobs count against max_pending")

    def test_budget_is_shared_across_clusters(self) -> None:
        """It is one global ceiling, not one per cluster: pending work anywhere counts."""
        array = self._array("multi")
        a = make_cluster(os.path.join(self.TMP, "a"), name="a",
                         partitions=[test_partition("debug", 10, allow_n_pending=10)])
        b = make_cluster(os.path.join(self.TMP, "b"), name="b",
                         partitions=[test_partition("debug", 10, allow_n_pending=10)])
        self._run_tick(array, [a, b], {"a": _squeue(("900", "PENDING", "debug")),
                                       "b": _squeue(("901", "PENDING", "debug"))},
                       max_pending=3)
        self.assertEqual(len(self.submitted), 1, "1 pending on each cluster leaves room for one more")

    # ---- the per-queue depth counts them too, but only on ITS partition ------------------------

    def test_foreign_jobs_consume_the_partition_depth(self) -> None:
        """The queue limit is not scoped to this array either. Two foreign jobs on `debug` occupy two
        of its four slots, so this run may add only two more -- which is the whole point: N
        orchestrators sharing a partition must not each fill it to the configured depth."""
        array = self._array("depth_foreign")
        cluster = make_cluster(self.TMP, partitions=[test_partition("debug", 10, allow_n_pending=4)])
        self._run_tick(array, [cluster],
                       {"local": _squeue(("900", "PENDING", "debug"), ("901", "PENDING", "debug"))},
                       max_pending=None)
        self.assertEqual(len(self.submitted), 2, "foreign jobs occupy this partition's queue depth")

    def test_the_depth_is_scoped_to_its_own_partition(self) -> None:
        """Congestion elsewhere is not this partition's problem: jobs queued on `other` leave
        `debug`'s depth untouched. That scoping is what distinguishes it from max_pending."""
        array = self._array("depth_elsewhere")
        cluster = make_cluster(self.TMP, partitions=[test_partition("debug", 10, allow_n_pending=4)])
        self._run_tick(array, [cluster],
                       {"local": _squeue(("900", "PENDING", "other"), ("901", "PENDING", "other"))},
                       max_pending=None)
        self.assertEqual(len(self.submitted), 4, "a full `other` says nothing about `debug`")

    def test_lanes_over_one_queue_share_the_depth(self) -> None:
        """Two logical partitions over one SLURM partition draw on ONE budget: the queue reaches its
        depth of 2 across both lanes, not 2 per lane."""
        from cluster_orchestrator.cluster import PhysicalPartition, LogicalPartition
        array = self._array("lanes")
        queue = PhysicalPartition("mit_normal_gpu", max_in_flight=10, allow_n_pending=2)
        cluster = make_cluster(self.TMP, partitions=[LogicalPartition("resv", queue),
                                                     LogicalPartition("general", queue)])
        self._run_tick(array, [cluster], {"local": slurm.Squeue()}, max_pending=None)
        self.assertEqual(len(self.submitted), 2,
                         "one shared queue reaches depth 2 in total, not 2 per entitlement")

    def test_distinct_queues_do_not_share_a_depth(self) -> None:
        """The contrast: two lanes over genuinely different SLURM partitions fill independently."""
        array = self._array("two_queues")
        cluster = make_cluster(self.TMP, partitions=[test_partition("debug", 10, allow_n_pending=2),
                                                     test_partition("short", 10, allow_n_pending=2)])
        self._run_tick(array, [cluster], {"local": slurm.Squeue()}, max_pending=None)
        self.assertEqual(len(self.submitted), 4, "2 on each of two real queues")

    # ---- it is an ADDITIONAL ceiling, not a replacement -----------------------------------------

    def test_none_means_unlimited(self) -> None:
        """The default changes nothing: the per-partition depth is the only limit."""
        array = self._array("unlimited")
        cluster = make_cluster(self.TMP, partitions=[test_partition("debug", 10, allow_n_pending=4)])
        self._run_tick(array, [cluster], {"local": slurm.Squeue()}, max_pending=None)
        self.assertEqual(len(self.submitted), 4, "fills to allow_n_pending with no total cap")

    def test_partition_depth_still_binds_below_the_cap(self) -> None:
        """A generous cap does not let a partition exceed its own allow_n_pending."""
        array = self._array("depth")
        cluster = make_cluster(self.TMP, partitions=[test_partition("debug", 10, allow_n_pending=2)])
        self._run_tick(array, [cluster], {"local": slurm.Squeue()}, max_pending=99)
        self.assertEqual(len(self.submitted), 2, "the tighter of the two limits wins")

    def test_cap_binds_across_partitions_of_one_cluster(self) -> None:
        """The ceiling is global, so it stops the fill loop part-way through a cluster's partitions
        rather than being applied afresh to each."""
        array = self._array("across")
        cluster = make_cluster(self.TMP, partitions=[test_partition("debug", 10, allow_n_pending=2),
                                                     test_partition("short", 10, allow_n_pending=2)])
        self._run_tick(array, [cluster], {"local": slurm.Squeue()}, max_pending=3)
        self.assertEqual(len(self.submitted), 3,
                         "2 on the first partition + 1 on the second, then the budget is spent")


if __name__ == "__main__":
    unittest.main()
