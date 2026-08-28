"""A job is placed only on a partition whose `n_gpus_possible` tuple CONTAINS its requested gres count.

The gate is on the COUNT alone, independent of the gres name (a job may ask for "gpu", "a100", ...),
and it is MEMBERSHIP: a 1-gpu job runs on any partition whose n_gpus_possible includes 1 (e.g. (1,)
or (0, 1, 2)), but not on (0,) or (2,) -- it is not a <=-the-max test. This holds for both the fill
loop and migration-target selection.

Two layers here:
  * GresDecisionTest -- pure unit tests of the two gating helpers (`_job_gres_count`, `_partition_fits`).
    No SLURM needed; this is where membership and gres-name-independence are pinned down precisely.
  * GresRoutingTest -- end-to-end routing through tick() against the local single-node SLURM, using
    only its real partitions (debug/short) and gres (gpu:1), like the migration suite.

Run: python -m unittest cluster_orchestrator.test.test_orchestrator_gres_gating
(The routing tests need the local SLURM up + passwordless `ssh localhost`; they skip if it's absent.)
"""
from __future__ import annotations

import os
import shutil
import unittest

from cluster_orchestrator import slurm
from cluster_orchestrator.orchestrator import (
    tick, _job_gres_count, _partition_fits, _plan_migration, _Capacity,
)
from cluster_orchestrator.ledger import load_status
from cluster_orchestrator.resources import Resources, Gres, RESOURCES_FILE
from cluster_orchestrator.cluster import Cluster, LogicalPartition
from cluster_orchestrator.test._orch_test_util import (
    LocalSlurmTest, RUN_CFG, make_cluster, test_partition, run_map_for, build_array,
)


def _lane(name: str, n_gpus_possible: tuple[int, ...]) -> LogicalPartition:
    """A lane over its own queue -- these tests are about the gres gate, not capacity."""
    return test_partition(name, max_in_flight=2, n_gpus_possible=n_gpus_possible)


class GresDecisionTest(unittest.TestCase):
    """The gating helpers in isolation -- deterministic, no SLURM/ssh."""
    TMP = "/tmp/cluster_orchestrator_gres_decision_test"

    def setUp(self) -> None:
        shutil.rmtree(self.TMP, ignore_errors=True)
        os.makedirs(self.TMP)

    def tearDown(self) -> None:
        shutil.rmtree(self.TMP, ignore_errors=True)

    def _job_with(self, name: str, resources: Resources) -> None:
        d = os.path.join(self.TMP, name)
        os.makedirs(d)
        resources.save(os.path.join(d, RESOURCES_FILE))

    def test_count_is_zero_without_gres(self) -> None:
        self._job_with("cpu", Resources(n_cpus=1))
        self.assertEqual(_job_gres_count(self.TMP, "cpu"), 0)

    def test_count_reads_gres_count(self) -> None:
        self._job_with("g", Resources(n_cpus=1, gres=Gres("gpu", 4)))
        self.assertEqual(_job_gres_count(self.TMP, "g"), 4)

    def test_count_ignores_gres_name(self) -> None:
        """The count is taken regardless of the gres name (gpu, a100, ...)."""
        self._job_with("a100", Resources(n_cpus=1, gres=Gres("a100", 2)))
        self.assertEqual(_job_gres_count(self.TMP, "a100"), 2)

    def test_fit_is_membership(self) -> None:
        """A count fits iff it is IN the partition's tuple -- not <= its max, not == a single value."""
        p = _lane("p", (0, 1, 2))
        self.assertTrue(_partition_fits(p, 0))
        self.assertTrue(_partition_fits(p, 1))
        self.assertTrue(_partition_fits(p, 2))
        self.assertFalse(_partition_fits(p, 3), "3 is not offered even though it is below the max member")
        self.assertFalse(_partition_fits(p, 4))

    def test_fit_excludes_gaps_in_the_tuple(self) -> None:
        """Only listed counts fit; a value between listed ones does NOT (it is not <=-based)."""
        p = _lane("p", (0, 4))
        self.assertTrue(_partition_fits(p, 4))
        self.assertFalse(_partition_fits(p, 1), "1 is not a member of (0, 4)")
        self.assertFalse(_partition_fits(p, 2))

    def test_cpu_only_partition_matches_no_gres(self) -> None:
        p0 = _lane("p", (0,))
        self.assertTrue(_partition_fits(p0, 0))
        self.assertFalse(_partition_fits(p0, 1), "a gpu job must not land on a cpu-only partition")


class GresRoutingTest(LocalSlurmTest):
    """End-to-end placement through tick(), using the local SLURM's real partitions + gpu:1 gres."""
    TMP = "/tmp/cluster_orchestrator_gres_routing_test"

    def _tick(self, array, cluster, status) -> None:
        tick(array, run_map_for(cluster), status, migrate_after_seconds=None, verbose=False)

    def test_gpu_job_routed_to_matching_partition(self) -> None:
        """A 1-gpu job lands on the partition that offers a 1-gpu count, never on the cpu-only one."""
        array = self.track_array(build_array(self.TMP, "route", {"a": RUN_CFG},
                                             resources=Resources(n_cpus=1, gres=Gres("gpu", 1))))
        cluster = make_cluster(self.TMP, partitions=[test_partition("debug", 2, n_gpus_possible=(0,)),
                                                     test_partition("short", 2, n_gpus_possible=(1,))])
        status = load_status(array)
        self._tick(array, cluster, status)
        a = status["jobs"]["a"]["assignment"]
        self.assertIsNotNone(a, "gpu job should have been submitted")
        self.assertEqual(a["partition"], "short", "must route to a partition that offers the count")

    def test_multi_count_partition_takes_a_member_count(self) -> None:
        """A partition offering (0, 1) accepts a 1-gpu job (membership, not a single fixed count)."""
        array = self.track_array(build_array(self.TMP, "multi", {"a": RUN_CFG},
                                             resources=Resources(n_cpus=1, gres=Gres("gpu", 1))))
        cluster = make_cluster(self.TMP, partitions=[test_partition("short", 2, n_gpus_possible=(0, 1))])
        status = load_status(array)
        self._tick(array, cluster, status)
        a = status["jobs"]["a"]["assignment"]
        self.assertIsNotNone(a, "1-gpu job fits a (0, 1) partition")
        self.assertEqual(a["partition"], "short")

    def test_gpu_job_not_submitted_when_no_partition_fits(self) -> None:
        """A 1-gpu job stays pending (never submitted) if only a cpu-only partition exists."""
        array = self.track_array(build_array(self.TMP, "nofit", {"a": RUN_CFG},
                                             resources=Resources(n_cpus=1, gres=Gres("gpu", 1))))
        cluster = make_cluster(self.TMP, partitions=[test_partition("debug", 2, n_gpus_possible=(0,))])
        status = load_status(array)
        self._tick(array, cluster, status)
        job = status["jobs"]["a"]
        self.assertEqual(job["state"], "pending", "no fitting partition -> left pending")
        self.assertIsNone(job.get("assignment"), "must not be submitted anywhere")

    def test_count_must_be_a_member_not_below_the_max(self) -> None:
        """A 1-gpu job does NOT run on a partition offering only (2,) -- membership, not <= max."""
        array = self.track_array(build_array(self.TMP, "member", {"a": RUN_CFG},
                                             resources=Resources(n_cpus=1, gres=Gres("gpu", 1))))
        cluster = make_cluster(self.TMP, partitions=[test_partition("debug", 2, n_gpus_possible=(2,))])
        status = load_status(array)
        self._tick(array, cluster, status)
        self.assertIsNone(status["jobs"]["a"].get("assignment"),
                          "a 1-gpu job must not land on a partition that only offers 2")

    def test_cpu_job_not_placed_on_gpu_only_partition(self) -> None:
        """A no-gres job (count 0) will not be placed on a partition that does not offer 0."""
        array = self.track_array(build_array(self.TMP, "cpuonly", {"a": RUN_CFG},
                                             resources=Resources(n_cpus=1)))
        cluster = make_cluster(self.TMP, partitions=[test_partition("short", 2, n_gpus_possible=(1,))])
        status = load_status(array)
        self._tick(array, cluster, status)
        self.assertIsNone(status["jobs"]["a"].get("assignment"),
                          "a cpu-only job must not occupy a gpu-only partition")


class MigrationFitTest(unittest.TestCase):
    """Migration-target selection honours n_gpus_possible -- deterministic, no SLURM/ssh. A stuck job
    is only ever relocated to a partition that offers its gres count; an unfit partition is skipped
    even when it is the only free slot, and if nothing fits the job is left where it is (target None).
    Its current partition is fit by construction (it was placed there through the same gate)."""

    def _cluster(self, partitions: list[LogicalPartition]) -> Cluster:
        return Cluster(name="c", ssh_host="h", experiment_dir="/e", job_file="/j",
                       partitions=partitions)

    def _job_on(self, partition: str, sid: str = "1") -> dict:
        return {"state": "running",
                "assignment": {"cluster": "c", "partition": partition, "slurm_id": sid,
                               "pending_since": "2026-01-01T00:00:00"}}

    def _target(self, job, gres_count, cluster):
        # The squeue snapshot holds only the victim's own PENDING job, so every OTHER queue reads as
        # a free slot -> any skip is due to the fit gate, not capacity, and the plan is always a
        # plain move (no swap partner exists to find).
        a = job["assignment"]
        sq = slurm.Squeue()
        sq.states[a["slurm_id"]] = "PENDING"
        sq.pending[a["partition"]] += 1
        sq.inflight[a["partition"]] += 1
        plan = _plan_migration("vic", job, gres_count, [cluster], set(), {"c": {"1": "PENDING"}},
                               {"vic": job}, {"c": cluster},
                               lambda nm: gres_count, lambda nm: Resources(n_cpus=1),
                               _Capacity({"c": sq}))
        if plan is None:
            return None
        cluster, partition, partner = plan
        self.assertIsNone(partner, "a free slot is a plain move, never a swap")
        return cluster, partition

    def test_no_fit_target_leaves_job_put(self) -> None:
        """A 1-gpu job on `debug` with only a cpu-only `short` free must NOT move (short is unfit)."""
        cluster = self._cluster([_lane("debug", (1,)),
                                 _lane("short", (0,))])
        self.assertIsNone(self._target(self._job_on("debug"), 1, cluster),
                          "no fitting partition to move to -> stay put")

    def test_migrates_only_to_a_fitting_partition(self) -> None:
        """With a cpu-only (unfit) AND a 1-gpu (fit) partition free, the fit one is the only target."""
        cluster = self._cluster([_lane("debug", (1,)),     # current (excluded)
                                 _lane("cpu", (0,)),        # unfit -> skipped
                                 _lane("gpu2", (1,))])      # fit -> chosen
        target = self._target(self._job_on("debug"), 1, cluster)
        self.assertIsNotNone(target)
        self.assertEqual(target[1].name, "gpu2", "must pick the fitting partition, not the cpu-only one")

    def test_membership_partition_is_a_valid_target(self) -> None:
        """A partition offering (0, 1, 2) is a valid target for a 1-gpu job (membership)."""
        cluster = self._cluster([_lane("debug", (1,)),
                                 _lane("multi", (0, 1, 2))])
        target = self._target(self._job_on("debug"), 1, cluster)
        self.assertIsNotNone(target)
        self.assertEqual(target[1].name, "multi")

    def test_cpu_job_not_migrated_onto_gpu_partition(self) -> None:
        """A no-gres job (count 0) is only relocated to a partition that offers 0, never a gpu one."""
        cluster = self._cluster([_lane("cpuA", (0,)),      # current (excluded)
                                 _lane("gpu", (1,)),        # unfit -> skipped
                                 _lane("cpuB", (0,))])      # fit -> chosen
        target = self._target(self._job_on("cpuA"), 0, cluster)
        self.assertIsNotNone(target)
        self.assertEqual(target[1].name, "cpuB", "cpu job must not be sent to a gpu-only partition")


if __name__ == "__main__":
    unittest.main()
