"""Tests for per-job Resources: serialization round-trip, sbatch-flag rendering, and an end-to-end
check that a job's requested resources actually reach SLURM.

The serde/rendering tests are pure (no cluster) and always run. The integration test submits a job
asking for 2 cpus over the local SLURM and reads them back out of `scontrol show job`.

Run: python -m unittest cluster_orchestrator.test.test_resources
"""
from __future__ import annotations

import os
import tempfile
import unittest

from cluster_orchestrator.resources import Resources, Gres
from cluster_orchestrator.orchestrator import tick
from cluster_orchestrator.ledger import load_status
from cluster_orchestrator import slurm, remote
from cluster_orchestrator.test._orch_test_util import (
    LocalSlurmTest, RUN_CFG, make_cluster, test_partition, run_map_for, build_array, wait_until,
)


class ResourcesSerdeTest(unittest.TestCase):
    def test_to_sbatch_args_minimal(self) -> None:
        self.assertEqual(Resources(n_cpus=4).to_sbatch_args(), ["--cpus-per-task=4"])

    def test_to_sbatch_args_full(self) -> None:
        r = Resources(n_cpus=8, mem="48G", gres=Gres("gpu", 2))
        self.assertEqual(r.to_sbatch_args(), ["--cpus-per-task=8", "--mem=48G", "--gres=gpu:2"])

    def test_to_sbatch_args_omits_unset(self) -> None:
        # mem=None and gres=None -> only the cpu flag is emitted.
        self.assertEqual(Resources(n_cpus=1).to_sbatch_args(), ["--cpus-per-task=1"])

    def test_roundtrip_file(self) -> None:
        for r in (Resources(),
                  Resources(n_cpus=16, mem="4000M"),
                  Resources(n_cpus=2, gres=Gres("gpu", 1)),
                  Resources(n_cpus=4, mem="8G", gres=Gres("mps", 10))):
            with tempfile.TemporaryDirectory() as d:
                p = os.path.join(d, "resources.json")
                r.save(p)
                self.assertEqual(Resources.load(p), r, f"round-trip changed {r}")

    def test_from_dict_gres_none(self) -> None:
        r = Resources.from_dict({"n_cpus": 1, "mem": None, "gres": None})
        self.assertIsNone(r.gres)


class ResourcesIntegrationTest(LocalSlurmTest):
    TMP = "/tmp/cluster_orchestrator_resources_test"

    def test_cpu_request_reaches_slurm(self) -> None:
        """A job asking for n_cpus=2 must be submitted with 2 cpus (verified via scontrol)."""
        cluster = make_cluster(os.path.join(self.TMP, "experiment"),
                               partitions=[test_partition("debug", 1)])
        array = self.track_array(
            build_array(self.TMP, "res", {"j": RUN_CFG}, resources=Resources(n_cpus=2)))

        status = load_status(array)
        tick(array, run_map_for(cluster), status, verbose=False)
        sid = status["jobs"]["j"]["assignment"]["slurm_id"]
        self.track_sid(cluster, sid)
        wait_until(lambda: sid in slurm.states(cluster), timeout=60, desc="job to register in queue")

        _, out, _ = remote.run(cluster, f"scontrol show job {sid}")
        self.assertTrue("NumCPUs=2" in out or "cpu=2" in out,
                        f"expected a 2-cpu request in scontrol output:\n{out}")


if __name__ == "__main__":
    unittest.main()
