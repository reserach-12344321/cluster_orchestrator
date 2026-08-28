"""The fill loop's two policies: WHICH job is submitted (a random draw) and HOW MANY (allow_n_pending).

Two layers, mirroring the gres suite:
  * PickPendingTest -- `_pick_pending` in isolation: which jobs are eligible, and that the draw ranges
    over ALL of them rather than taking the ledger's first (alphabetical) fit. No SLURM, no filesystem.
  * FillDepthTest -- end-to-end through tick() against the local single-node SLURM: a partition is
    topped up to its `allow_n_pending` queue depth in ONE tick, bounded by max_in_flight and by how
    many pending jobs actually fit it.

Run: python -m unittest cluster_orchestrator.test.test_orchestrator_fill
(FillDepthTest needs the local SLURM up + passwordless `ssh localhost`; it skips if SLURM is absent.)
"""
from __future__ import annotations

import os
import random
import unittest
from collections import Counter
from typing import Any

from cluster_orchestrator.orchestrator import tick, _pick_pending
from cluster_orchestrator.cluster import LogicalPartition
from cluster_orchestrator.ledger import load_status
from cluster_orchestrator.test._orch_test_util import (
    LocalSlurmTest, RUN_CFG, make_cluster, test_partition, run_map_for, build_array,
)

# _pick_pending only reads a lane's gres offer, so these need no capacity of their own.
CPU_PARTITION = test_partition("cpu", 2, n_gpus_possible=(0,))
GPU_PARTITION = test_partition("gpu", 2, n_gpus_possible=(1,))


def _ledger(**states: str) -> dict[str, Any]:
    """A minimal {name: job} ledger with the given states. A non-pending job also carries an
    assignment, as the real ledger does, so eligibility is exercised the way tick() sees it."""
    jobs: dict[str, Any] = {}
    for name, state in states.items():
        assignment = None if state == "pending" else {"cluster": "c", "partition": "p",
                                                      "slurm_id": "1"}
        jobs[name] = {"state": state, "assignment": assignment}
    return jobs


class PickPendingTest(unittest.TestCase):
    """_pick_pending in isolation -- gres counts are injected, so this needs no SLURM or job dirs."""

    def _pick(self, jobs: dict[str, Any], partition: LogicalPartition = CPU_PARTITION,
              gres: dict[str, int] | None = None) -> str | None:
        gres = gres or {}
        return _pick_pending(jobs, partition, lambda nm: gres.get(nm, 0))

    def test_only_pending_jobs_are_eligible(self) -> None:
        """running/done/pulling jobs are never re-submitted."""
        jobs = _ledger(a="running", b="pending", c="done", d="pulling")
        self.assertEqual({self._pick(jobs) for _ in range(50)}, {"b"},
                         "only the pending job may be picked")

    def test_pending_job_holding_an_assignment_is_skipped(self) -> None:
        """A `pending` job still carrying an assignment is mid-reconcile -- not free to submit yet."""
        jobs = _ledger(a="pending", b="pending")
        jobs["a"]["assignment"] = {"cluster": "c", "partition": "p", "slurm_id": "9"}
        self.assertEqual({self._pick(jobs) for _ in range(50)}, {"b"})

    def test_returns_none_when_nothing_is_eligible(self) -> None:
        self.assertIsNone(self._pick(_ledger(a="running", b="done")))
        self.assertIsNone(self._pick({}), "empty ledger")

    def test_respects_the_gres_fit_gate(self) -> None:
        """Only a job whose gres count the partition offers is a candidate for it."""
        jobs = _ledger(cpu_job="pending", gpu_job="pending")
        gres = {"cpu_job": 0, "gpu_job": 1}
        self.assertEqual({self._pick(jobs, GPU_PARTITION, gres) for _ in range(50)}, {"gpu_job"})
        self.assertEqual({self._pick(jobs, CPU_PARTITION, gres) for _ in range(50)}, {"cpu_job"})

    def test_no_fitting_job_returns_none(self) -> None:
        """A pending job that doesn't fit leaves the partition unfilled (rather than being forced on)."""
        self.assertIsNone(self._pick(_ledger(gpu_job="pending"), CPU_PARTITION, {"gpu_job": 1}))

    def test_draw_reaches_every_eligible_job(self) -> None:
        """The pick is a draw over ALL eligible jobs -- not the ledger's first (alphabetical) fit,
        which is what this replaced. Seeded for strict determinism, but with 200 draws over 5 jobs
        the assertion holds for any seed."""
        names = [f"j{i}" for i in range(5)]
        jobs = _ledger(**{nm: "pending" for nm in names})
        random.seed(0)
        picks = {self._pick(jobs) for _ in range(200)}
        self.assertEqual(picks, set(names), f"every eligible job should be reachable, got {picks}")

    def test_draw_is_roughly_uniform(self) -> None:
        """A coarse skew check (not a statistical test): a uniform draw over 4 jobs puts ~1000 of 4000
        on each, so a floor of 700 catches a systematically biased pick while never flaking."""
        names = [f"j{i}" for i in range(4)]
        jobs = _ledger(**{nm: "pending" for nm in names})
        random.seed(0)
        counts = Counter(self._pick(jobs) for _ in range(4000))
        for nm in names:
            self.assertGreater(counts[nm], 700, f"{nm} drawn {counts[nm]}/4000, expected ~1000")


class FillDepthTest(LocalSlurmTest):
    """How MANY jobs one tick submits to a partition: allow_n_pending, bounded by max_in_flight.

    Each test asserts on the ledger after a single tick from a clean array, which is deterministic
    regardless of what SLURM then does with the jobs: the tick counts its own submissions by hand
    (its squeue snapshot predates them), so the number submitted is decided entirely by the config.
    Jobs are long-running (RUN_CFG) so they stay put; teardown scancels them.
    """
    TMP = "/tmp/cluster_orchestrator_fill_test"

    def _cluster(self, allow_n_pending: int, max_in_flight: int):
        # experiment_dir must be a SUBDIR of TMP, not TMP itself: on localhost the remote staging path
        # would otherwise alias the local job array (see the migration suite's note).
        return make_cluster(os.path.join(self.TMP, "experiment"),
                            partitions=[test_partition("debug", max_in_flight,
                                                       allow_n_pending=allow_n_pending)])

    def _array(self, name: str, n_jobs: int) -> str:
        return self.track_array(build_array(self.TMP, name,
                                            {f"j{i}": RUN_CFG for i in range(n_jobs)}))

    def _submitted(self, array: str, allow_n_pending: int, max_in_flight: int, n_jobs: int) -> int:
        """One tick over a fresh `n_jobs` array against a partition with that config -> how many jobs
        it submitted."""
        cluster = self._cluster(allow_n_pending=allow_n_pending, max_in_flight=max_in_flight)
        status = load_status(array)
        tick(array, run_map_for(cluster), status, migrate_after_seconds=None, verbose=False)
        return sum(1 for j in status["jobs"].values() if j.get("assignment"))

    def test_default_depth_submits_one_job_per_tick(self) -> None:
        """Regression on the default (allow_n_pending=1): one submission per partition per tick, the
        behaviour before the field existed."""
        n = self._submitted(self._array("default", 4), allow_n_pending=1, max_in_flight=4, n_jobs=4)
        self.assertEqual(n, 1, "the default queue depth must submit exactly one job per tick")

    def test_fills_to_allow_n_pending_in_one_tick(self) -> None:
        """allow_n_pending=3 -> the partition reaches depth 3 in a SINGLE tick, not over 3 ticks."""
        n = self._submitted(self._array("depth", 5), allow_n_pending=3, max_in_flight=4, n_jobs=5)
        self.assertEqual(n, 3, "should reach the requested queue depth in one tick")

    def test_max_in_flight_caps_the_depth(self) -> None:
        """max_in_flight is the real ceiling: pending jobs count as in flight, so it binds first."""
        n = self._submitted(self._array("cap", 5), allow_n_pending=4, max_in_flight=2, n_jobs=5)
        self.assertEqual(n, 2, "max_in_flight must cap allow_n_pending")

    def test_fill_stops_when_no_pending_jobs_remain(self) -> None:
        """A depth deeper than the array submits everything and stops (it must not spin)."""
        n = self._submitted(self._array("small", 2), allow_n_pending=5, max_in_flight=9, n_jobs=2)
        self.assertEqual(n, 2, "submits every job there is, then stops")


if __name__ == "__main__":
    unittest.main()
