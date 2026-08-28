"""Pull-backs run OFF the tick's critical path, so submission is never blocked waiting on rsync.

When a running job's slurm id leaves the queue, the orchestrator moves it to the `pulling` state and
hands its results/ pull to a background pool; the freed slot is backfilled the SAME tick, and the
pull is applied to the ledger by a later tick's step 0. These tests pin that down deterministically
with a manually-driven executor (we choose exactly when a pull "completes"), plus a crash-recovery
check that a `pulling` job left in the ledger is re-pulled idempotently on restart.

Run: python -m unittest cluster_orchestrator.test.test_orchestrator_async_pull
(Needs the local SLURM up + passwordless `ssh localhost`. Skips with a message if SLURM is absent.)
"""
from __future__ import annotations

import os
import shutil
import functools
import unittest
from concurrent.futures import Future

from cluster_orchestrator.orchestrator import tick, _PullPool, _remote_job_dir
from cluster_orchestrator.ledger import load_status
from cluster_orchestrator import slurm
from cluster_orchestrator.test._orch_test_util import (
    LocalSlurmTest, SHORT_CFG, SHORT_TARGET, RUN_CFG, make_cluster, test_partition, run_map_for,
    build_array, wait_until, read_counter,
)


class ManualExecutor:
    """A stand-in executor whose futures finish only when the test says so (run_all). Lets us observe
    the window where a pull is in flight but not yet applied -- i.e. the decoupling we care about."""

    def __init__(self) -> None:
        self._tasks: list[tuple[Future, object]] = []

    def submit(self, fn, *args, **kwargs) -> Future:
        f: Future = Future()
        self._tasks.append((f, functools.partial(fn, *args, **kwargs)))
        return f

    def run_all(self) -> None:
        """Complete every outstanding future, capturing its result/exception like a real worker."""
        for f, call in self._tasks:
            if f.done():
                continue
            try:
                f.set_result(call())
            except Exception as e:      # mirror ThreadPoolExecutor: exception rides the future
                f.set_exception(e)

    def shutdown(self, wait: bool = True) -> None:
        pass


class AsyncPullTest(LocalSlurmTest):
    TMP = "/tmp/cluster_orchestrator_async_pull_test"

    def _cluster(self, mif: int = 1):
        # experiment_dir is a subdir of TMP so remote staging != the local array (cleanup can't wipe
        # local results); one cpu-only partition (n_gpus_possible=0) matches the no-gres test jobs.
        return make_cluster(os.path.join(self.TMP, "experiment"),
                            partitions=[test_partition("debug", mif)])

    def test_pull_handed_off_and_slot_backfilled_same_tick(self) -> None:
        """A finished job becomes `pulling` and its slot is filled by the next job in the SAME tick,
        before its pull has been applied -- submission does not wait on the rsync."""
        array = self.track_array(build_array(self.TMP, "handoff",
                                             {"short": SHORT_CFG, "long": RUN_CFG}))
        cluster = self._cluster(mif=1)
        status = load_status(array)

        # Unlike most suites' jobs these two are NOT interchangeable: `short` must go first (it has to
        # finish, to free the slot `long` then backfills). The fill loop picks at random among the
        # eligible pending jobs, so park `long` as done -- an inert state every step of the tick skips
        # -- making `short` the only candidate for this setup tick, then hand it back as pending so it
        # is the backfill candidate below.
        status["jobs"]["long"]["state"] = "done"
        tick(array, run_map_for(cluster), status, migrate_after_seconds=None, verbose=False)
        status["jobs"]["long"]["state"] = "pending"

        a = status["jobs"]["short"]["assignment"]
        self.assertIsNotNone(a, "short should have been submitted by the setup tick")
        sid = a["slurm_id"]
        # Let it run to completion so its slurm id leaves the queue.
        wait_until(lambda: sid not in slurm.states(cluster), timeout=60, desc="short leaves queue")

        # Async tick: hand off the pull (manual pool, drain=False) and observe the same-tick backfill.
        pool = _PullPool(executor=ManualExecutor())
        tick(array, run_map_for(cluster), status, migrate_after_seconds=None, verbose=False,
             pool=pool, drain=False)

        self.assertEqual(status["jobs"]["short"]["state"], "pulling",
                         "finished job is handed off, not yet finalized")
        self.assertIn("short", pool.pulls, "its pull is in flight in the background pool")
        self.assertFalse(pool.pulls["short"].done(), "pull has not been run yet")
        lj = status["jobs"]["long"]
        self.assertEqual(lj["state"], "running", "the freed slot was backfilled this same tick")
        self.assertIsNotNone(lj.get("assignment"), "backfilled job got a real assignment")

        # Complete the pull, then the next tick's step 0 applies it -> short done, long untouched.
        pool.executor.run_all()
        long_sid = lj["assignment"]["slurm_id"]
        tick(array, run_map_for(cluster), status, migrate_after_seconds=None, verbose=False,
             pool=pool, drain=False)
        self.assertEqual(status["jobs"]["short"]["state"], "done", "pull applied on the next tick")
        self.assertEqual(read_counter(array, "short"), SHORT_TARGET, "pulled-back result is correct")
        self.assertEqual(status["jobs"]["long"]["assignment"]["slurm_id"], long_sid,
                         "the running backfill job is left in place")

    def test_restart_reenqueues_orphan_pulling_job(self) -> None:
        """A `pulling` job left in the ledger by a crash (no live pull future) is re-pulled on the
        next tick and finalized -- and the re-pull is idempotent (additive rsync)."""
        array = self.track_array(build_array(self.TMP, "recover", {"j": SHORT_CFG}))
        cluster = self._cluster(mif=1)
        status = load_status(array)

        # Run j to completion WITHOUT cleanup so its remote staging (results/ + DONE) survives.
        def done() -> bool:
            n_done, n_total = tick(array, run_map_for(cluster), status, migrate_after_seconds=None,
                                   cleanup=False, verbose=False)
            return n_done == n_total
        wait_until(done, timeout=60, desc="j completes", interval=0.3)
        self.assertEqual(status["jobs"]["j"]["state"], "done")

        # Simulate a crash mid-pull: drop the local results and rewrite the ledger entry as `pulling`
        # with an assignment pointing back at the (still-present) remote results.
        shutil.rmtree(os.path.join(array, "j", "results"), ignore_errors=True)
        array_name = os.path.basename(os.path.normpath(array))
        rjob = _remote_job_dir(cluster, array_name, "j")
        status["jobs"]["j"].update(state="pulling", assignment={
            "cluster": cluster.name, "partition": "debug", "slurm_id": "999999",
            "remote_results": f"{rjob}/results"})

        # A fresh tick (empty pool) must re-enqueue and finalize the orphaned pull.
        tick(array, run_map_for(cluster), status, migrate_after_seconds=None, cleanup=False,
             verbose=False)
        self.assertEqual(status["jobs"]["j"]["state"], "done", "orphan pull re-issued and finalized")
        self.assertIsNone(status["jobs"]["j"]["assignment"], "assignment cleared on finalize")
        self.assertEqual(read_counter(array, "j"), SHORT_TARGET, "re-pull restored the result")


if __name__ == "__main__":
    unittest.main()
