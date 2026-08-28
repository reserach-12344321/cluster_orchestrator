"""Migration of stuck-PENDING jobs, tested against the LOCAL single-node SLURM.

When a submitted job sits SLURM-PENDING (never started) for longer than `migrate_after_seconds`, the
orchestrator unsticks it -- at most one such move per tick, longest-waiting first. It moves onto a
fitting partition with a free slot; if none has one, it SWAPS with a differently-sized job parked on
a full one; if neither is available it stays put. Moving never-run jobs is lossless and every
resubmit resets the pending timer, so nothing ping-pongs within an interval.

The swap is what keeps a migration slot-neutral. Moving one-directionally into a full partition
would leave the source a slot short, the next tick's fill loop would top it back up, and the queue
would ratchet upward one job per migration. See test_migration_policy for the decision rules in
isolation; these tests are about the mechanics actually executing against real squeue state.

These drive tick() by hand (like the scaling/restart suites) so each decision is observed on real
squeue state. The node has exactly ONE gpu, so two `--gres=gpu:1` jobs contend -> one RUNNING, one
genuinely PENDING: that forced-PENDING job is the migration subject. Migration between two partitions
that map to the same single node can't make it start sooner, so these assert the RELOCATION mechanics
+ policy (which job moves, where, how many); test_migration_preserves_completion is the end-to-end
check that migration never loses work.

Since the pending clock is wall-time, we set a job's `pending_since` back in the ledger to simulate
"has waited a long time" instead of sleeping for real.

The fill loop picks which pending job to submit at RANDOM, so these tests can't name the gpu hog or
the victim up front. Their jobs are interchangeable by construction (identical config + resources) and
`_submit` drives ONE submission at a time, so the roles follow from the ORDER, not the name: whoever
goes first takes the lone gpu, whoever goes next pends behind it. Each `_submit` returns the name it
actually moved and the tests bind their roles from that.

Run: python -m unittest cluster_orchestrator.test.test_orchestrator_migration
(Needs the local SLURM up + passwordless `ssh localhost`. Skips with a message if SLURM is absent.)
"""
from __future__ import annotations

import datetime
import os
import unittest
from unittest import mock

from cluster_orchestrator import orchestrator
from cluster_orchestrator.orchestrator import tick
from cluster_orchestrator.ledger import load_status
from cluster_orchestrator.resources import Resources, Gres
from cluster_orchestrator import slurm
from cluster_orchestrator.test._orch_test_util import (
    LocalSlurmTest, RUN_CFG, GPU_RESOURCES, make_cluster, test_partition, run_map_for, build_array,
    wait_until, read_counter,
)

# A gpu job asking for MORE cpus than GPU_RESOURCES: same gres count (so the same partitions fit it)
# but a genuinely different request, which is what makes it swappable with a GPU_RESOURCES job.
WIDE_GPU_RESOURCES = Resources(n_cpus=2, gres=Gres("gpu", 1))


def _iso_ago(seconds: float) -> str:
    """An ISO timestamp `seconds` in the past, matching the ledger's pending_since format."""
    return (datetime.datetime.now() - datetime.timedelta(seconds=seconds)).isoformat(timespec="seconds")


class MigrationTest(LocalSlurmTest):
    TMP = "/tmp/cluster_orchestrator_migration_test"

    # All migration jobs request one gpu (GPU_RESOURCES), so the test partitions offer one gpu.
    # experiment_dir is a SUBDIR of TMP (not TMP itself): remote staging lives at
    # {experiment_dir}/{array_name}/{name}, and the local job array is at {TMP}/array_{name} -- if
    # experiment_dir were TMP those two would be the SAME path on localhost, so the cleanup reap
    # (rm -rf of the remote staging) would wipe the local results a completion test reads back.
    def _debug(self, mif: int = 2, anp: int = 1):
        return make_cluster(os.path.join(self.TMP, "experiment"),
                            partitions=[test_partition("debug", mif, n_gpus_possible=(1,),
                                                       allow_n_pending=anp)])

    def _debug_short(self, mif: int = 2, anp: int = 1):
        return make_cluster(os.path.join(self.TMP, "experiment"),
                            partitions=[test_partition("debug", mif, n_gpus_possible=(1,),
                                                       allow_n_pending=anp),
                                        test_partition("short", mif, n_gpus_possible=(1,))])

    def _wait_state(self, cluster, sid: str, state: str) -> None:
        wait_until(lambda: slurm.states(cluster).get(sid) == state, timeout=60,
                   desc=f"slurm {sid} -> {state}")

    def _submit(self, array, cluster, status, want: str) -> tuple[str, str]:
        """One tick (migration OFF) that submits exactly ONE fresh job, then waits for it to reach
        squeue state `want`. Returns (job_name, slurm_id).

        The caller can't name the job up front: the fill loop picks uniformly at random among the
        eligible pending jobs, so we discover whichever one moved. These tests' jobs are deliberately
        interchangeable (identical config + resources), so a role like "the job hogging the gpu" is
        bound from the OUTCOME rather than fixed in advance -- what matters is the order, which this
        drives one submission at a time: the first job submitted takes the node's lone gpu and RUNs,
        so the next necessarily PENDs behind it."""
        before = {nm for nm, j in status["jobs"].items() if j.get("assignment")}
        tick(array, run_map_for(cluster), status, migrate_after_seconds=None, verbose=False)
        fresh = [nm for nm, j in status["jobs"].items() if j.get("assignment") and nm not in before]
        self.assertEqual(len(fresh), 1, f"expected exactly one fresh submission this tick, got {fresh}")
        sid = status["jobs"][fresh[0]]["assignment"]["slurm_id"]
        self._wait_state(cluster, sid, want)
        return fresh[0], sid

    def _submit_named(self, array, cluster, status, name: str, want: str) -> str:
        """Like _submit, but forces WHICH job goes: the fill loop picks at random, so a test whose
        jobs are NOT interchangeable (the swap tests) has to pin the roles down. Patches the random
        draw to prefer `name` while still submitting exactly one job. Returns its slurm id."""
        with mock.patch.object(orchestrator.random, "choice",
                               lambda seq: name if name in seq else seq[0]):
            tick(array, run_map_for(cluster), status, migrate_after_seconds=None, verbose=False)
        a = status["jobs"][name].get("assignment")
        self.assertIsNotNone(a, f"expected {name} to be the job submitted this tick")
        self._wait_state(cluster, a["slurm_id"], want)
        return a["slurm_id"]

    # ---- tests -----------------------------------------------------------------------------------

    def test_stuck_pending_job_migrates_to_free_partition(self) -> None:
        """A job left PENDING past the threshold is relocated onto a partition with a free slot."""
        array = self.track_array(build_array(self.TMP, "free", {"j1": RUN_CFG, "j2": RUN_CFG},
                                             resources=GPU_RESOURCES))
        status = load_status(array)
        # Only 'debug' exists yet: the first job submitted grabs the lone gpu (RUNNING), the second
        # queues behind it (PENDING). Which NAME lands in which role is random -- bind from the result.
        hog, hog_sid = self._submit(array, self._debug(), status, "RUNNING")
        vic, vic_sid = self._submit(array, self._debug(), status, "PENDING")

        # Add 'short' (a free slot) and make vic look long-pending -> it should move there.
        status["jobs"][vic]["assignment"]["pending_since"] = _iso_ago(3600)
        tick(array, run_map_for(self._debug_short()), status, migrate_after_seconds=900, verbose=False)

        vic_a = status["jobs"][vic]["assignment"]
        self.assertEqual(vic_a["partition"], "short", "stuck job should migrate to the free partition")
        self.assertNotEqual(vic_a["slurm_id"], vic_sid, "migration is a fresh submission (new slurm id)")
        self.assertIsNone(vic_a.get("pending_since"), "pending timer resets on resubmit")
        self.assertEqual(status["jobs"][vic]["attempts"], 2, "one submit + one migration")
        hog_job = status["jobs"][hog]
        self.assertEqual(hog_job["state"], "running", "the RUNNING job is never a migration candidate")
        self.assertEqual(hog_job["assignment"]["slurm_id"], hog_sid,
                         "RUNNING job left in place, same slurm id")

    def test_recent_pending_job_is_not_migrated(self) -> None:
        """A job that has only just gone PENDING is left alone (even with a free partition available)."""
        array = self.track_array(build_array(self.TMP, "recent", {"j1": RUN_CFG, "j2": RUN_CFG},
                                             resources=GPU_RESOURCES))
        status = load_status(array)
        self._submit(array, self._debug(), status, "RUNNING")            # takes the lone gpu
        vic, vic_sid = self._submit(array, self._debug(), status, "PENDING")

        # 'short' is free, but vic's pending clock starts ~now this tick -> below the 900s threshold.
        tick(array, run_map_for(self._debug_short()), status, migrate_after_seconds=900, verbose=False)

        vic_a = status["jobs"][vic]["assignment"]
        self.assertEqual(vic_a["partition"], "debug", "a recently-pending job must not migrate")
        self.assertEqual(vic_a["slurm_id"], vic_sid, "not resubmitted")
        self.assertEqual(status["jobs"][vic]["attempts"], 1, "still just the one submission")
        self.assertIsNotNone(vic_a.get("pending_since"), "its pending clock is now being tracked")

    def test_at_most_one_migration_per_tick_longest_first(self) -> None:
        """Two jobs are eligible; only ONE moves per tick, and it is the longest-waiting one.

        'debug' is deepened to hold BOTH victims pending while 'short' stays genuinely free -- one
        free slot, two claimants, so the tie-break is what is under test. Its depth is raised only
        once the previous job has landed, since _submit drives exactly one submission at a time and
        a partition is filled to its full depth within a single tick."""
        array = self.track_array(build_array(self.TMP, "cap",
                                             {"j1": RUN_CFG, "j2": RUN_CFG, "j3": RUN_CFG},
                                             resources=GPU_RESOURCES))
        status = load_status(array)
        self._submit(array, self._debug(), status, "RUNNING")                      # takes the gpu
        vic1, vic1_sid = self._submit(array, self._debug(), status, "PENDING")      # pends on debug
        vic2, vic2_sid = self._submit(array, self._debug(mif=4, anp=2), status, "PENDING")

        # Every job is now assigned, so the fill loop has nothing left to put on 'short' -- it is the
        # one free slot. Both victims are eligible; vic1 has waited longer, so exactly vic1 takes it.
        status["jobs"][vic1]["assignment"]["pending_since"] = _iso_ago(7200)
        status["jobs"][vic2]["assignment"]["pending_since"] = _iso_ago(3600)
        tick(array, run_map_for(self._debug_short(mif=4, anp=2)), status, migrate_after_seconds=900,
             verbose=False)

        vic1_a = status["jobs"][vic1]["assignment"]
        self.assertEqual(vic1_a["partition"], "short", "longest-waiting job took the free slot")
        self.assertEqual(status["jobs"][vic1]["attempts"], 2, "longest-waiting job migrated")
        self.assertNotEqual(vic1_a["slurm_id"], vic1_sid)
        self.assertEqual(status["jobs"][vic2]["attempts"], 1, "second eligible job did NOT move")
        self.assertEqual(status["jobs"][vic2]["assignment"]["slurm_id"], vic2_sid, "vic2 untouched")

    def test_saturated_interchangeable_jobs_stay_put(self) -> None:
        """With no free slot anywhere and every job asking for the SAME resources, a stuck job is
        left exactly where it is.

        This is the homogeneous-sweep case. Trading two interchangeable jobs between two saturated
        partitions cannot change what SLURM does with either of them, so the old speculative move was
        pure churn -- and, because it left the source partition a slot short for the fill loop to
        backfill, it ratcheted one more job out of the pending pool on every single migration."""
        array = self.track_array(build_array(self.TMP, "sat",
                                             {"j1": RUN_CFG, "j2": RUN_CFG, "j3": RUN_CFG},
                                             resources=GPU_RESOURCES))
        status = load_status(array)
        self._submit(array, self._debug(), status, "RUNNING")                 # takes the lone gpu
        vic, vic_sid = self._submit(array, self._debug(), status, "PENDING")   # pends on debug
        # The last job fills 'short', so BOTH partitions now hold a pending job -> no free slot anywhere.
        other, other_sid = self._submit(array, self._debug_short(), status, "PENDING")
        self.assertEqual(status["jobs"][other]["assignment"]["partition"], "short")

        status["jobs"][vic]["assignment"]["pending_since"] = _iso_ago(3600)
        tick(array, run_map_for(self._debug_short()), status, migrate_after_seconds=900, verbose=False)

        vic_a = status["jobs"][vic]["assignment"]
        self.assertEqual((vic_a["partition"], vic_a["slurm_id"]), ("debug", vic_sid),
                         "no useful move exists -> the stuck job is left alone, not resubmitted")
        self.assertEqual(status["jobs"][vic]["attempts"], 1, "no pointless resubmission")
        other_a = status["jobs"][other]["assignment"]
        self.assertEqual((other_a["partition"], other_a["slurm_id"]), ("short", other_sid),
                         "the other pending job is left in place too")

    def test_stuck_job_swaps_with_a_differently_sized_job(self) -> None:
        """With no free slot but a DIFFERENTLY-sized job parked on the other partition, the two
        trade places -- and each partition keeps exactly the queue depth it had.

        That conservation is the whole point: a one-directional move would leave 'debug' a slot
        short, and the next tick's fill loop would backfill it, growing the queue by one job per
        migration. Here nothing is backfilled because nothing came free.

        j1/j2 carry GPU_RESOURCES and j3 the wider request, so roles are pinned with _submit_named
        rather than discovered -- these jobs are deliberately NOT interchangeable."""
        array = self.track_array(build_array(
            self.TMP, "swap", {"j1": RUN_CFG, "j2": RUN_CFG, "j3": RUN_CFG},
            resources={"j1": GPU_RESOURCES, "j2": GPU_RESOURCES, "j3": WIDE_GPU_RESOURCES}))
        status = load_status(array)
        hog_sid = self._submit_named(array, self._debug(), status, "j1", "RUNNING")  # takes the gpu
        vic_sid = self._submit_named(array, self._debug(), status, "j2", "PENDING")  # pends on debug
        # 'debug' is now at its queue depth, so the last job lands on 'short' -> no free slot anywhere.
        par_sid = self._submit_named(array, self._debug_short(), status, "j3", "PENDING")
        self.assertEqual(status["jobs"]["j3"]["assignment"]["partition"], "short")

        status["jobs"]["j2"]["assignment"]["pending_since"] = _iso_ago(3600)
        tick(array, run_map_for(self._debug_short()), status, migrate_after_seconds=900, verbose=False)

        vic_a, par_a = status["jobs"]["j2"]["assignment"], status["jobs"]["j3"]["assignment"]
        self.assertEqual(vic_a["partition"], "short", "the stuck job moved onto the full partition")
        self.assertEqual(par_a["partition"], "debug", "its partner moved the other way")
        self.assertNotEqual(vic_a["slurm_id"], vic_sid, "both sides are fresh submissions")
        self.assertNotEqual(par_a["slurm_id"], par_sid)
        for jn in ("j2", "j3"):
            self.assertEqual(status["jobs"][jn]["attempts"], 2, f"{jn}: one submit + one swap")
            self.assertIsNone(status["jobs"][jn]["assignment"].get("pending_since"),
                              f"{jn}: pending timer resets, so the pair cannot ping-pong immediately")
        hog = status["jobs"]["j1"]
        self.assertEqual(hog["assignment"]["slurm_id"], hog_sid, "the RUNNING job is never touched")
        self.assertEqual(hog["assignment"]["partition"], "debug")
        # Depth conserved: each partition still holds exactly one of our pending jobs.
        for partition in ("debug", "short"):
            held = [jn for jn, j in status["jobs"].items()
                    if j.get("assignment") and j["assignment"]["partition"] == partition]
            self.assertEqual(len(held), 2 if partition == "debug" else 1,
                             f"{partition} should hold the same number of jobs it started with")

    def test_migration_preserves_completion(self) -> None:
        """End to end with migration ON: gpu-contended jobs still all finish with correct results
        (moving never-run jobs around must never lose or corrupt work). Jobs run ~3s while the
        threshold is 1s, so a job queued behind the gpu holder gets migrated at least once mid-run --
        the point being that completion and correctness survive that churn."""
        target = 60
        cfgs = {jn: {"target": target, "sleep": 0.05} for jn in ("a", "b", "c")}
        array = self.track_array(build_array(self.TMP, "complete", cfgs, resources=GPU_RESOURCES))
        cluster = self._debug_short()
        status = load_status(array)

        def step() -> bool:                                   # driven with a hard timeout
            n_done, n_total = tick(array, run_map_for(cluster), status,
                                   migrate_after_seconds=1.0, verbose=False)
            return n_done == n_total
        wait_until(step, timeout=180, desc="array completes with migration enabled", interval=0.5)

        status = load_status(array)
        for jn in cfgs:
            job = status["jobs"][jn]
            self.assertEqual(job["state"], "done", f"{jn} not done: {job}")
            self.assertIsNone(job["assignment"], f"{jn} assignment not cleared")
            self.assertEqual(read_counter(array, jn), target, f"{jn} wrong/absent counter result")
        self.assertGreater(sum(j["attempts"] for j in status["jobs"].values()), len(cfgs),
                           "expected at least one migration (a resubmission) during the run")


if __name__ == "__main__":
    unittest.main()
