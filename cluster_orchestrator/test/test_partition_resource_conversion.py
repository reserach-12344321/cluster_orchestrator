"""A LogicalPartition may RE-SPELL a job's request for itself (`convert_resources`), and several of
them may submit to ONE PhysicalPartition.

Both exist for the same situation: a SLURM partition that must be asked for its resources in
different ways depending on which slice of it you are entitled to (e.g. a reservation that only
accepts a TYPED `--gres=gpu:h200:2` alongside a general pool that wants `--gres=gpu:l40s:1`).

What is pinned down here:
  * the default conversion is the identity, and no override may mutate the caller's Resources;
  * the conversion is applied at SUBMIT time and never written back to the job's resources.json, so
    the same job re-staged on another lane is re-spelled for that one instead;
  * `-p` carries the PHYSICAL partition's `slurm_name` while the ledger carries the LOGICAL name, so
    placement and capacity can key on different things;
  * lanes over one physical partition SHARE its capacity -- the queue is what gets congested, so
    splitting it into entitlements must not multiply what we put on it.

These are pure unit tests -- remote.run / remote.push are patched out, so no SLURM or ssh is needed.

Run: python -m unittest cluster_orchestrator.test.test_partition_resource_conversion
"""
from __future__ import annotations

import os
import json
import shutil
import unittest
from dataclasses import dataclass, replace
from unittest import mock

from cluster_orchestrator import slurm
from cluster_orchestrator.cluster import Cluster, PhysicalPartition, LogicalPartition, ClusterRun
from cluster_orchestrator.orchestrator import _Capacity, _checkout_and_submit
from cluster_orchestrator.resources import Resources, Gres, RESOURCES_FILE


@dataclass
class TypedGpuPartition(LogicalPartition):
    """Test double for a lane that pins the generic gpu request to one card type."""
    gpu_type: str = "h200"

    def convert_resources(self, resources: Resources) -> Resources:
        if resources.gres is None:
            return resources
        return replace(resources, gres=Gres(f"{resources.gres.name}:{self.gpu_type}",
                                            resources.gres.count))


def _lane(name: str, slurm_name: str | None = None, **kwargs) -> LogicalPartition:
    """A plain lane over its own queue (named `slurm_name`, else `name`)."""
    return LogicalPartition(name, PhysicalPartition(slurm_name or name), **kwargs)


def _typed_lane(name: str, slurm_name: str | None = None, **kwargs) -> TypedGpuPartition:
    return TypedGpuPartition(name, PhysicalPartition(slurm_name or name), **kwargs)


class ConvertResourcesTest(unittest.TestCase):
    """The hook itself, with no orchestrator around it."""

    def test_default_is_identity(self) -> None:
        r = Resources(n_cpus=4, mem="48G", gres=Gres("gpu", 2))
        self.assertEqual(_lane("p").convert_resources(r), r)

    def test_default_returns_the_same_object_untouched(self) -> None:
        r = Resources(n_cpus=1, gres=Gres("gpu", 1))
        self.assertIs(_lane("p").convert_resources(r), r)

    def test_override_rewrites_the_gres_name(self) -> None:
        p = _typed_lane("p", gpu_type="h200", n_gpus_possible=(2,))
        converted = p.convert_resources(Resources(n_cpus=4, mem="48G", gres=Gres("gpu", 2)))
        self.assertEqual(converted.gres, Gres("gpu:h200", 2))
        self.assertEqual(converted.to_sbatch_args()[-1], "--gres=gpu:h200:2")

    def test_override_preserves_everything_else(self) -> None:
        converted = _typed_lane("p").convert_resources(
            Resources(n_cpus=4, mem="48G", gres=Gres("gpu", 2)))
        self.assertEqual((converted.n_cpus, converted.mem), (4, "48G"))
        self.assertEqual(converted.gres.count, 2, "the gres COUNT must survive -- placement used it")

    def test_override_does_not_mutate_the_caller(self) -> None:
        """The tick memoizes each job's Resources and shares it across lanes, so a conversion that
        mutated in place would leak one lane's spelling into another's submission."""
        original = Resources(n_cpus=4, mem="48G", gres=Gres("gpu", 2))
        _typed_lane("p").convert_resources(original)
        self.assertEqual(original.gres, Gres("gpu", 2))


class SbatchPartitionTest(unittest.TestCase):
    """`name` is our identity; the physical partition's `slurm_name` is what SLURM is told."""

    def test_defaults_to_a_queue_of_the_same_name(self) -> None:
        self.assertEqual(_lane("mit_normal_gpu").sbatch_partition, "mit_normal_gpu")

    def test_slurm_name_overrides_only_the_sbatch_side(self) -> None:
        p = _lane("engaging_l40s", slurm_name="mit_normal_gpu")
        self.assertEqual(p.sbatch_partition, "mit_normal_gpu")
        self.assertEqual(p.name, "engaging_l40s")

    def test_lanes_can_share_one_queue_object(self) -> None:
        """Sharing is by REFERENCE, which is how capacity ends up shared (see PhysicalPartition)."""
        queue = PhysicalPartition("mit_normal_gpu")
        h200 = LogicalPartition("engaging_h200", queue)
        l40s = LogicalPartition("engaging_l40s", queue)
        self.assertIs(h200.physical, l40s.physical)
        self.assertEqual(h200.sbatch_partition, l40s.sbatch_partition)


class _SubmitCaptureTest(unittest.TestCase):
    """Base: runs a real _checkout_and_submit with every remote call stubbed, capturing the sbatch."""
    TMP = "/tmp/cluster_orchestrator_partition_conversion_test"

    def setUp(self) -> None:
        shutil.rmtree(self.TMP, ignore_errors=True)
        os.makedirs(os.path.join(self.TMP, "j", "results"))
        self.resources_path = os.path.join(self.TMP, "j", RESOURCES_FILE)
        Resources(n_cpus=4, mem="48G", gres=Gres("gpu", 2)).save(self.resources_path)
        self.cluster = Cluster(name="c", ssh_host="localhost", experiment_dir="/exp",
                               job_file="/launcher.job", partitions=[])
        self.run = ClusterRun(worker="/worker.py")

    def tearDown(self) -> None:
        shutil.rmtree(self.TMP, ignore_errors=True)

    def submit(self, partition: LogicalPartition) -> str:
        """_checkout_and_submit against `partition`; returns the sbatch command line."""
        cmds: list[str] = []

        def fake_run(cluster, cmd, *a, **kw):
            cmds.append(cmd)
            return 0, "12345", ""

        job: dict = {"state": "pending"}
        with mock.patch.object(slurm, "run", side_effect=fake_run), \
             mock.patch("cluster_orchestrator.orchestrator.remote.push"), \
             mock.patch("cluster_orchestrator.orchestrator.remote.put_file"):
            _checkout_and_submit(self.cluster, self.run, partition, self.TMP, "arr", "j", job, 60.0)
        self.job = job
        return next(c for c in cmds if c.startswith("sbatch"))


class SubmitAppliesConversionTest(_SubmitCaptureTest):
    def test_plain_partition_submits_the_generic_request(self) -> None:
        cmd = self.submit(_lane("gpu_part", n_gpus_possible=(2,)))
        self.assertIn("--gres=gpu:2", cmd)
        self.assertIn("-p gpu_part", cmd)

    def test_converting_partition_submits_the_typed_request(self) -> None:
        cmd = self.submit(_typed_lane("resv", gpu_type="h200", n_gpus_possible=(2,)))
        self.assertIn("--gres=gpu:h200:2", cmd)

    def test_conversion_is_not_written_back_to_the_job(self) -> None:
        """The job's stored request stays GENERIC -- that is what lets it move lanes later."""
        self.submit(_typed_lane("resv", gpu_type="h200", n_gpus_possible=(2,)))
        with open(self.resources_path) as f:
            self.assertEqual(json.load(f)["gres"], {"name": "gpu", "count": 2})

    def test_same_job_is_respelled_per_partition(self) -> None:
        """Submitting the same job dir to two lanes in turn gives each its own spelling."""
        first = self.submit(_typed_lane("resv", gpu_type="h200", n_gpus_possible=(2,)))
        second = self.submit(_typed_lane("general", gpu_type="l40s", n_gpus_possible=(2,)))
        self.assertIn("--gres=gpu:h200:2", first)
        self.assertIn("--gres=gpu:l40s:2", second)

    def test_slurm_name_is_what_reaches_sbatch(self) -> None:
        cmd = self.submit(_typed_lane("engaging_resv_h200", slurm_name="mit_normal_gpu",
                                      gpu_type="h200", n_gpus_possible=(2,)))
        self.assertIn("-p mit_normal_gpu", cmd)
        self.assertNotIn("-p engaging_resv_h200", cmd)

    def test_ledger_records_both_names(self) -> None:
        """The assignment carries the LOGICAL name (what placement, migration and swap matching key
        on) and the PHYSICAL one (what capacity is counted against, and what squeue reports)."""
        self.submit(_typed_lane("engaging_resv_h200", slurm_name="mit_normal_gpu",
                                gpu_type="h200", n_gpus_possible=(2,)))
        self.assertEqual(self.job["assignment"]["partition"], "engaging_resv_h200")
        self.assertEqual(self.job["assignment"]["physical"], "mit_normal_gpu")


class SharedQueueAccountingTest(unittest.TestCase):
    """Two lanes over one SLURM partition draw on ONE budget; two separate queues do not."""

    def _capacity(self, **pending_by_partition: int) -> _Capacity:
        sq = slurm.Squeue()
        sq.pending.update(pending_by_partition)
        sq.inflight.update(pending_by_partition)
        return _Capacity({"engaging": sq})

    def test_lanes_over_one_queue_share_its_depth(self) -> None:
        """This is the whole point of the split: a job submitted through the h200 reservation fills
        the same `mit_normal_gpu` queue depth that the l40s lane draws on. Giving each lane its own
        budget is what let one SLURM partition be filled once per entitlement declared over it."""
        queue = PhysicalPartition("mit_normal_gpu", allow_n_pending=2, max_in_flight=4)
        h200 = LogicalPartition("engaging_resv_h200", queue)
        l40s = LogicalPartition("engaging_l40s", queue)
        cap = self._capacity(mit_normal_gpu=2)
        self.assertFalse(cap.has_room("engaging", h200.physical))
        self.assertFalse(cap.has_room("engaging", l40s.physical),
                         "the sibling lane must not offer capacity the queue does not have")

    def test_a_submission_through_one_lane_charges_the_other(self) -> None:
        queue = PhysicalPartition("mit_normal_gpu", allow_n_pending=1, max_in_flight=2)
        h200 = LogicalPartition("engaging_resv_h200", queue)
        l40s = LogicalPartition("engaging_l40s", queue)
        cap = self._capacity()
        self.assertTrue(cap.has_room("engaging", l40s.physical))
        cap.charge("engaging", h200.sbatch_partition)
        self.assertFalse(cap.has_room("engaging", l40s.physical),
                         "filling the queue through one entitlement fills it for every other")

    def test_distinct_queues_keep_separate_budgets(self) -> None:
        """Lanes over genuinely different SLURM partitions are still independent."""
        cap = self._capacity(mit_normal_gpu=2, mit_preemptable=0)
        busy = PhysicalPartition("mit_normal_gpu", allow_n_pending=2)
        idle = PhysicalPartition("mit_preemptable", allow_n_pending=2)
        self.assertFalse(cap.has_room("engaging", busy))
        self.assertTrue(cap.has_room("engaging", idle))


if __name__ == "__main__":
    unittest.main()
