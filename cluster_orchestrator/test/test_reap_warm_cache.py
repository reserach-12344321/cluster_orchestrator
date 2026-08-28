"""Reaping a job's staging from the clusters it is NOT on, while it is still in flight.

Before this, `_reap_remote_job` ran only once a job reached `done`. A job that migrates therefore
kept a full, superseded checkpoint on every cluster it had ever visited for its whole life -- on the
FineWeb sweeps, 133 of the 140 job dirs staged on one cluster (95%) belonged to jobs that were by
then running somewhere else.

The rule under test: on a pull that MOVED THE CHECKPOINT, reap the job everywhere except the cluster
we just pulled from. The split is about what a remote copy is worth, not about safety:

  * a copy that is now STALE is worth nothing -- local moved past it, so a later push re-sends the
    whole checkpoint anyway (and under remote.WHOLE_FILE it re-sends in full regardless);
  * the SOURCE copy is still byte-identical to local, so rsync's size+mtime quick check skips the
    checkpoint entirely and a resubmit there costs a few KB of logs. That is a warm cache worth
    keeping. WarmCachePremiseTest measures both halves of that claim against real rsync.

And "the checkpoint moved" is deliberately NOT "anything changed": the worker appends to console.log,
run_log.jsonl and train_loss.jsonl on every segment, so a whole-directory test would fire on
essentially every pull and reap the warm caches it is meant to protect.

Run: python -m unittest cluster_orchestrator.test.test_reap_warm_cache
"""
from __future__ import annotations

import os
import re
import json
import shutil
import subprocess
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

from cluster_orchestrator import remote, worker_api
from cluster_orchestrator.cluster import Cluster, ClusterRun
from cluster_orchestrator.orchestrator import tick
from cluster_orchestrator.test._orch_test_util import (
    LocalSlurmTest, RUN_CFG, make_cluster, make_run, test_partition, build_array,
)
from cluster_orchestrator.orchestrator import (
    _PullPool, _do_pull, _drain_pulls, _reap_remote_job, _remote_job_dir,
)

# What nano_llama's worker declares via ClusterRun.resume_paths -- results/checkpoint/ is its resume
# state. The orchestrator itself knows no such name; these tests supply it the way a deployment does.
RESUME = ("checkpoint/",)


def _cluster(name: str, exp: str = "/exp", ssh_host: str | None = None) -> Cluster:
    """A Cluster stub. `ssh_host` defaults to an unroutable name so a test that reaches the network by
    accident fails loudly instead of quietly touching something real; the real-rsync test passes
    "localhost"."""
    return Cluster(name=name, ssh_host=ssh_host or f"{name}.invalid", experiment_dir=f"{exp}/{name}",
                   job_file="/job.sh", partitions=[])


# ======================================================================================
# 1. Parsing rsync --itemize-changes
# ======================================================================================
class ChangedPathsTest(unittest.TestCase):
    """remote.changed_paths: which itemized lines count as 'content came over'."""

    def test_received_file_counts(self) -> None:
        self.assertEqual(remote.changed_paths(">f..t...... checkpoint/model.eqx"),
                         ["checkpoint/model.eqx"])

    def test_new_file_counts(self) -> None:
        self.assertEqual(remote.changed_paths(">f+++++++++ metrics.json"), ["metrics.json"])

    def test_attribute_only_change_does_not_count(self) -> None:
        """A leading '.' means the file was already up to date and only mtime/permissions moved. No
        data crossed the wire, so it must not read as a change."""
        self.assertEqual(remote.changed_paths(".f...p..... console.log"), [])

    def test_bare_directory_entry_does_not_count(self) -> None:
        """The trap this guards: `cd+++++++++ checkpoint/` is a mkdir, and a caller testing
        startswith('checkpoint/') would read it as a checkpoint change though nothing transferred."""
        self.assertEqual(remote.changed_paths("cd+++++++++ checkpoint/"), [])

    def test_empty_and_noise(self) -> None:
        self.assertEqual(remote.changed_paths(""), [])
        self.assertEqual(remote.changed_paths("sending incremental file list\n\nsent 1 bytes"), [])

    def test_path_with_spaces_is_kept_whole(self) -> None:
        self.assertEqual(remote.changed_paths(">f+++++++++ a dir/my file.bin"), ["a dir/my file.bin"])

    def test_mixed_block(self) -> None:
        out = ("cd+++++++++ checkpoint/\n"
               ">f..t...... checkpoint/opt_state.eqx\n"
               ".f...p..... run_log.jsonl\n"
               ">f..t...... console.log")
        self.assertEqual(remote.changed_paths(out), ["checkpoint/opt_state.eqx", "console.log"])


# ======================================================================================
# 2. _do_pull's (done, checkpoint_changed) predicate
# ======================================================================================
class DoPullPredicateTest(unittest.TestCase):
    """_do_pull turns changed paths into the one bit the reap rule needs."""

    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="co_do_pull_")
        os.makedirs(os.path.join(self.tmp, "j", "results"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def _pull(self, changed: list[str], done: bool = False,
              resume_paths: tuple = RESUME) -> tuple[bool, bool]:
        with mock.patch.object(remote, "pull", return_value=changed), \
             mock.patch.object(worker_api, "is_done", return_value=done):
            return _do_pull(_cluster("a"), self.tmp, "j", "/remote/results", resume_paths)

    def test_checkpoint_file_marks_changed(self) -> None:
        self.assertEqual(self._pull(["checkpoint/model.eqx"]), (False, True))

    def test_logs_only_does_not_mark_changed(self) -> None:
        """The case the whole refinement exists for -- a job preempted before its next checkpoint
        still appends to all three logs, and its checkpoint elsewhere is still worth reusing."""
        self.assertEqual(self._pull(["console.log", "run_log.jsonl", "train_loss.jsonl"]),
                         (False, False))

    def test_nothing_changed(self) -> None:
        self.assertEqual(self._pull([]), (False, False))

    def test_metrics_alone_does_not_mark_changed(self) -> None:
        self.assertEqual(self._pull(["metrics.json"]), (False, False))

    def test_done_flag_is_independent_of_changed(self) -> None:
        self.assertEqual(self._pull([], done=True), (True, False))
        self.assertEqual(self._pull(["checkpoint/meta.json"], done=True), (True, True))

    def test_prefix_is_anchored_not_substring(self) -> None:
        """`results/checkpoint.tmp/...` and a stray `my_checkpoint/` are NOT the resume state."""
        self.assertEqual(self._pull(["checkpoint.tmp/opt_state.eqx"]), (False, False))
        self.assertEqual(self._pull(["notes/checkpoint/x"]), (False, False))
        self.assertTrue(all(p.endswith("/") for p in RESUME), "prefixes must be dir-anchored")

    def test_no_declared_resume_paths_falls_back_to_any_change(self) -> None:
        """The generic default: a deployment that declares nothing gets "any content change counts".
        Still correct -- any change does make the other copies differ -- just pessimistic."""
        self.assertEqual(self._pull(["console.log"], resume_paths=())[1], True)
        self.assertEqual(self._pull([], resume_paths=())[1], False)

    def test_multiple_declared_prefixes_are_all_honoured(self) -> None:
        both = ("checkpoint/", "state/")
        self.assertTrue(self._pull(["state/x.bin"], resume_paths=both)[1])
        self.assertTrue(self._pull(["checkpoint/x"], resume_paths=both)[1])
        self.assertFalse(self._pull(["console.log"], resume_paths=both)[1])


# ======================================================================================
# 3. _reap_remote_job's `keep`
# ======================================================================================
class ReapKeepTest(unittest.TestCase):
    """Which clusters get the rm -rf."""

    def setUp(self) -> None:
        self.clusters = [_cluster("alpha"), _cluster("beta"), _cluster("gamma")]
        self.calls: list[tuple[str, str]] = []

    def _run(self, keep: Cluster | None) -> list[str]:
        def fake_run(cluster, cmd, **kw):
            self.calls.append((cluster.name, cmd))
            return (0, "", "")
        with mock.patch.object(remote, "run", side_effect=fake_run):
            _reap_remote_job(self.clusters, "arr", "job1", keep)
        return [c for c, _ in self.calls]

    def test_keep_none_reaps_everywhere(self) -> None:
        self.assertEqual(self._run(None), ["alpha", "beta", "gamma"])

    def test_keep_spares_exactly_one(self) -> None:
        self.assertEqual(self._run(self.clusters[1]), ["alpha", "gamma"])

    def test_reap_targets_the_job_dir_on_each_cluster(self) -> None:
        self._run(None)
        for c, cmd in self.calls:
            cl = next(x for x in self.clusters if x.name == c)
            self.assertIn(_remote_job_dir(cl, "arr", "job1"), cmd)
            self.assertTrue(cmd.startswith("rm -rf "), f"unexpected reap command: {cmd}")

    def test_keep_matched_by_name_not_identity(self) -> None:
        """The ledger records a cluster NAME; the object handed to the reaper may be a different
        instance describing the same cluster, and must still be spared."""
        self.assertEqual(self._run(_cluster("beta")), ["alpha", "gamma"])

    def test_unreachable_cluster_does_not_stop_the_others(self) -> None:
        def fake_run(cluster, cmd, **kw):
            if cluster.name == "alpha":
                raise remote.UnreachableError("down")
            self.calls.append((cluster.name, cmd))
            return (0, "", "")
        with mock.patch.object(remote, "run", side_effect=fake_run):
            _reap_remote_job(self.clusters, "arr", "job1")       # must not raise
        self.assertEqual([c for c, _ in self.calls], ["beta", "gamma"])


# ======================================================================================
# 4. _drain_pulls: the rule, end to end over the ledger
# ======================================================================================
class DrainPullsReapTest(unittest.TestCase):
    """The four (done x checkpoint_changed) outcomes, plus the cleanup switch."""

    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="co_drain_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.clusters = [_cluster("src"), _cluster("other")]
        self.reaped: list[tuple[str, str | None]] = []          # (job, keep-name or None)

    def _status(self) -> dict:
        st = {"created_at": "t0", "n_jobs": 1, "jobs": {"j": {
            "state": "pulling", "attempts": 1,
            "assignment": {"cluster": "src", "partition": "p", "slurm_id": "1",
                           "remote_results": "/exp/src/arr/j/results"},
            "updated_at": "t0"}}}
        with open(os.path.join(self.tmp, "status.json"), "w") as f:
            json.dump(st, f)
        return st

    def _drain(self, done: bool, ckpt: bool, cleanup: bool = True) -> dict:
        status = self._status()
        pool = _PullPool(executor=ThreadPoolExecutor(max_workers=1))
        pool.submit_pull("j", lambda: (done, ckpt))

        def fake_reap(clusters, array_name, name, keep=None):
            self.reaped.append((name, None if keep is None else keep.name))
        with mock.patch("cluster_orchestrator.orchestrator._reap_remote_job", side_effect=fake_reap):
            _drain_pulls(pool, status["jobs"], self.tmp, status, self.clusters, "arr",
                         cleanup=cleanup, block=True)
            pool.wait_all()
        pool.close()
        return status["jobs"]["j"]

    def test_done_reaps_everywhere(self) -> None:
        job = self._drain(done=True, ckpt=True)
        self.assertEqual(job["state"], "done")
        self.assertEqual(self.reaped, [("j", None)], "a done job keeps no copy anywhere")

    def test_done_without_checkpoint_change_still_reaps_everywhere(self) -> None:
        """`done` is terminal -- the job is never resubmitted, so even the source copy is dead."""
        self.assertEqual(self._drain(done=True, ckpt=False)["state"], "done")
        self.assertEqual(self.reaped, [("j", None)])

    def test_not_done_with_checkpoint_change_spares_the_source(self) -> None:
        job = self._drain(done=False, ckpt=True)
        self.assertEqual(job["state"], "pending", "not done -> requeued")
        self.assertEqual(self.reaped, [("j", "src")], "stale copies go, the warm source stays")

    def test_not_done_without_checkpoint_change_reaps_nothing(self) -> None:
        """Nothing moved past the other clusters' copies, so they are all still exact matches and
        still free to push to. Reaping them would throw away working caches."""
        self.assertEqual(self._drain(done=False, ckpt=False)["state"], "pending")
        self.assertEqual(self.reaped, [], "no copy is stale, so none should be reaped")

    def test_cleanup_false_disables_both_paths(self) -> None:
        self._drain(done=True, ckpt=True, cleanup=False)
        self._drain(done=False, ckpt=True, cleanup=False)
        self.assertEqual(self.reaped, [], "cleanup=False must keep every staged copy")

    def test_assignment_cleared_before_reap_decision_still_finds_source(self) -> None:
        """_drain_pulls clears job['assignment'] as part of finishing the pull, so the source name
        must be captured BEFORE that -- otherwise `keep` silently becomes None and we would reap the
        warm copy we meant to spare."""
        job = self._drain(done=False, ckpt=True)
        self.assertIsNone(job["assignment"], "assignment is cleared on a completed pull")
        self.assertEqual(self.reaped, [("j", "src")], "source still identified after clearing")


# ======================================================================================
# 5. The premise: is a spared copy actually cheaper to push to?
# ======================================================================================
class WarmCachePremiseTest(unittest.TestCase):
    """Measure, with real rsync, the thing the rule trades on: pushing to a copy that still matches
    local moves ~nothing, while pushing to a stale one moves the whole checkpoint. If this ever stops
    holding, sparing the source buys nothing and the rule should go."""

    SIZE = 8 << 20        # 8 MiB stands in for the ~12 B/param checkpoint

    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="co_warm_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.local = os.path.join(self.tmp, "local")
        os.makedirs(os.path.join(self.local, "checkpoint"))
        self._write_ckpt(b"\x01", age_s=3600)      # "written an hour ago", as a real checkpoint would be
        with open(os.path.join(self.local, "console.log"), "w") as f:
            f.write("segment 1\n")

    def _write_ckpt(self, fill: bytes, age_s: float = 0.0) -> None:
        """Write the stand-in checkpoint, optionally back-dating it by `age_s`.

        The back-dating is not cosmetic. rsync's quick check is (size, mtime) at ONE-SECOND
        granularity, and successive checkpoints have IDENTICAL size -- so two written inside the same
        second are indistinguishable to it and the second one would not be sent. Real checkpoints are
        at least CHECKPOINT_SECONDS (600 s) apart, so this reproduces the production spacing instead
        of an artificial same-second rewrite."""
        path = os.path.join(self.local, "checkpoint", "opt_state.eqx")
        with open(path, "wb") as f:
            f.write(fill * self.SIZE)
        if age_s:
            t = os.stat(path).st_mtime - age_s
            os.utime(path, (t, t))

    def _push(self, dst: str) -> int:
        """rsync local -> dst the way remote.push does; return bytes actually transferred."""
        argv = ["rsync", "-a", "--partial", "--whole-file", "--stats",
                self.local.rstrip("/") + "/", dst.rstrip("/") + "/"]
        out = subprocess.run(argv, capture_output=True, text=True, check=True).stdout
        m = re.search(r"Total transferred file size: ([\d,]+)", out)
        self.assertIsNotNone(m, f"could not parse rsync --stats:\n{out}")
        return int(m.group(1).replace(",", ""))

    def test_matching_copy_is_nearly_free_and_stale_copy_is_not(self) -> None:
        warm = os.path.join(self.tmp, "warm")      # the spared source: in sync with local
        stale = os.path.join(self.tmp, "stale")    # another cluster: in sync as of an older step
        self._push(warm)
        self._push(stale)

        # The job runs on the source: logs grow AND the checkpoint is rewritten. `warm` is where we
        # pulled from, so it holds the new state; `stale` still holds the old one.
        self._write_ckpt(b"\x02")
        with open(os.path.join(self.local, "console.log"), "a") as f:
            f.write("segment 2\n")
        self._push(warm)

        warm_cost = self._push(warm)
        stale_cost = self._push(stale)
        self.assertLess(warm_cost, 4096, f"pushing to the spared copy should move ~0, moved {warm_cost}")
        self.assertGreaterEqual(stale_cost, self.SIZE,
                                f"stale copy must re-send the checkpoint, moved only {stale_cost}")

    def test_log_only_progress_leaves_other_copies_cheap(self) -> None:
        """The scenario the checkpoint-specific predicate protects: a preempted job appends to its
        logs but writes no new checkpoint. Another cluster's copy is then still ~free to push to, so
        the rule correctly declines to reap it."""
        other = os.path.join(self.tmp, "other")
        self._push(other)
        with open(os.path.join(self.local, "console.log"), "a") as f:
            f.write("segment 2 (preempted before checkpointing)\n")
        cost = self._push(other)
        self.assertLess(cost, 4096, f"log-only progress should cost ~0 to push, moved {cost}")


# ======================================================================================
# 6. The parser against REAL rsync output (not hand-written lines)
# ======================================================================================
def _ssh_localhost_ok() -> bool:
    try:
        return subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "localhost",
                               "true"], capture_output=True, timeout=15).returncode == 0
    except Exception:
        return False


@unittest.skipUnless(_ssh_localhost_ok(), "needs passwordless ssh localhost")
class RealRsyncItemizeTest(unittest.TestCase):
    """Everything above trusts that rsync's --itemize-changes lines look the way ITEMIZE_RE expects.
    That is an assumption about another program's output format, so pin it with the real thing --
    driven through remote.pull, the function the orchestrator actually calls."""

    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="co_realrsync_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.src = os.path.join(self.tmp, "remote_results")
        self.dst = os.path.join(self.tmp, "local_results")
        os.makedirs(os.path.join(self.src, "checkpoint"))
        with open(os.path.join(self.src, "checkpoint", "opt_state.eqx"), "wb") as f:
            f.write(b"\x00" * (1 << 20))
        with open(os.path.join(self.src, "console.log"), "w") as f:
            f.write("segment 1\n")
        self.cluster = _cluster("local", ssh_host="localhost")

    def _pull(self) -> list[str]:
        return remote.pull(self.cluster, self.src, self.dst)

    def test_first_pull_lists_real_files_and_no_bare_directories(self) -> None:
        changed = self._pull()
        self.assertIn("checkpoint/opt_state.eqx", changed)
        self.assertIn("console.log", changed)
        self.assertNotIn("checkpoint/", changed, "a bare mkdir line must not survive the parse")
        self.assertNotIn("./", changed)

    def test_second_identical_pull_reports_nothing(self) -> None:
        self._pull()
        self.assertEqual(self._pull(), [], "an unchanged tree must parse as no changes")

    def test_log_only_growth_is_seen_without_the_checkpoint(self) -> None:
        """The production-shaped case: the worker appended to its log and wrote no checkpoint."""
        self._pull()
        with open(os.path.join(self.src, "console.log"), "a") as f:
            f.write("segment 2\n")
        changed = self._pull()
        self.assertEqual(changed, ["console.log"])
        self.assertFalse(any(c.startswith(RESUME[0]) for c in changed),
                         "log growth must not read as the checkpoint moving")

    def test_checkpoint_rewrite_is_seen(self) -> None:
        self._pull()
        path = os.path.join(self.src, "checkpoint", "opt_state.eqx")
        with open(path, "wb") as f:
            f.write(b"\x01" * (1 << 20))
        t = os.stat(path).st_mtime - 3600          # real checkpoints are >=600 s apart; see _write_ckpt
        os.utime(path, (t, t))
        changed = self._pull()
        self.assertTrue(any(c.startswith(RESUME[0]) for c in changed),
                        f"a rewritten checkpoint must be detected, got {changed}")


# ======================================================================================
# 7. The WIRING: does the declared resume_paths actually reach _do_pull?
# ======================================================================================
class ResumePathsWiringTest(LocalSlurmTest):
    """Everything above tests _do_pull with resume_paths handed to it directly. In production the
    value travels ClusterRun -> run_map -> tick -> functools.partial(_do_pull, ...), and THAT is the
    part that fails silently: resume_paths defaults to (), so a wiring mistake does not raise -- it
    quietly reverts to "any content change counts" and the warm caches are reaped forever with no
    symptom anyone would notice. This drives the real tick() and asserts what _do_pull received.

    tick() submits pulls from two places (the crash-recovery sweep over `pulling` jobs, and the
    reconcile of a RUNNING job whose slurm id left the queue); both are covered here."""

    TMP = "/tmp/cluster_orchestrator_wiring_test"
    DECLARED = ("checkpoint/", "state/")

    def _spy(self):
        """Patch _do_pull to record the resume_paths it is called with (and do no I/O)."""
        seen: list[tuple] = []

        def fake(cluster, job_array_dir, name, remote_results, resume_paths=()):
            seen.append(resume_paths)
            return (False, False)                       # not done, nothing changed -> no reap
        return seen, mock.patch("cluster_orchestrator.orchestrator._do_pull", side_effect=fake)

    def _array_with_running_job(self, cl, array_name: str):
        from cluster_orchestrator.ledger import load_status
        array = self.track_array(build_array(self.TMP, array_name, {"j": RUN_CFG}))
        status = load_status(array)
        status["jobs"]["j"].update(state="running", assignment={
            "cluster": cl.name, "partition": "debug", "slurm_id": "99999999",
            "remote_results": f"{cl.experiment_dir}/{array}/j/results", "pending_since": None})
        return array, status

    def test_declared_paths_reach_do_pull_via_tick(self) -> None:
        cl = make_cluster(os.path.join(self.TMP, "exp"), partitions=[test_partition("debug", 1)])
        array, status = self._array_with_running_job(cl, "wiring")
        run_map = {cl: ClusterRun(worker=make_run().worker, static_data={},
                                  resume_paths=self.DECLARED)}
        seen, patcher = self._spy()
        with patcher:
            tick(array, run_map, status, verbose=False, migrate_after_seconds=None, cleanup=False)
        self.assertTrue(seen, "tick should have submitted a pull for the vanished slurm id")
        self.assertEqual(seen[0], self.DECLARED,
                         "the ClusterRun's resume_paths must reach _do_pull unchanged")

    def test_undeclared_reaches_do_pull_as_empty(self) -> None:
        """The default path, pinned so the two modes can't be confused: an undeclared ClusterRun must
        arrive as (), which _do_pull reads as 'any content change counts'."""
        cl = make_cluster(os.path.join(self.TMP, "exp2"), partitions=[test_partition("debug", 1)])
        array, status = self._array_with_running_job(cl, "wiring_default")
        run_map = {cl: ClusterRun(worker=make_run().worker, static_data={})}
        seen, patcher = self._spy()
        with patcher:
            tick(array, run_map, status, verbose=False, migrate_after_seconds=None, cleanup=False)
        self.assertTrue(seen)
        self.assertEqual(seen[0], (), "an undeclared ClusterRun must arrive as the empty default")

    def test_crash_recovery_pull_also_carries_the_paths(self) -> None:
        """The OTHER submit_pull site: a job left in `pulling` by a crash is re-pulled on the next
        tick, and that path builds its own partial -- it must carry resume_paths too."""
        cl = make_cluster(os.path.join(self.TMP, "exp3"), partitions=[test_partition("debug", 1)])
        array, status = self._array_with_running_job(cl, "wiring_recovery")
        status["jobs"]["j"]["state"] = "pulling"          # as a crash would leave it
        run_map = {cl: ClusterRun(worker=make_run().worker, static_data={},
                                  resume_paths=self.DECLARED)}
        seen, patcher = self._spy()
        with patcher:
            tick(array, run_map, status, verbose=False, migrate_after_seconds=None, cleanup=False)
        self.assertTrue(seen, "a `pulling` job must be re-pulled on restart")
        self.assertEqual(seen[0], self.DECLARED)


# ======================================================================================
# 8. The reap for real: does a directory actually disappear, and the right one survive?
# ======================================================================================
@unittest.skipUnless(_ssh_localhost_ok(), "needs passwordless ssh localhost")
class RealReapTest(unittest.TestCase):
    """_reap_remote_job with NOTHING mocked -- real ssh, real `rm -rf`, real directories. The other
    tests assert which clusters we would call; this asserts that the call does what we think."""

    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="co_realreap_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.a = _cluster("alpha", exp=self.tmp, ssh_host="localhost")
        self.b = _cluster("beta", exp=self.tmp, ssh_host="localhost")
        for c in (self.a, self.b):
            d = _remote_job_dir(c, "arr", "j")
            os.makedirs(os.path.join(d, "results", "checkpoint"))
            with open(os.path.join(d, "results", "checkpoint", "opt_state.eqx"), "wb") as f:
                f.write(b"x" * 4096)

    def _exists(self, c: Cluster) -> bool:
        return os.path.isdir(_remote_job_dir(c, "arr", "j"))

    def test_keep_leaves_the_source_and_removes_the_other(self) -> None:
        _reap_remote_job([self.a, self.b], "arr", "j", keep=self.a)
        self.assertTrue(self._exists(self.a), "the warm source copy must survive")
        self.assertFalse(self._exists(self.b), "the stale copy must actually be gone from disk")

    def test_keep_none_removes_both(self) -> None:
        _reap_remote_job([self.a, self.b], "arr", "j", keep=None)
        self.assertFalse(self._exists(self.a))
        self.assertFalse(self._exists(self.b))

    def test_reap_is_idempotent(self) -> None:
        """Reaps are fire-and-forget and a crash-recovery tick can re-issue one, so removing an
        already-removed dir must be a no-op rather than an error."""
        _reap_remote_job([self.a, self.b], "arr", "j", keep=None)
        _reap_remote_job([self.a, self.b], "arr", "j", keep=None)     # must not raise
        self.assertFalse(self._exists(self.a))

    def test_reap_touches_only_this_job(self) -> None:
        """The rm is scoped to {experiment_dir}/{array}/{job} -- a sibling job in the same array, and
        the array dir itself, must be untouched."""
        sibling = os.path.join(os.path.dirname(_remote_job_dir(self.b, "arr", "j")), "other_job")
        os.makedirs(sibling)
        _reap_remote_job([self.a, self.b], "arr", "j", keep=None)
        self.assertTrue(os.path.isdir(sibling), "a sibling job must not be collateral")

    def test_unresolvable_keep_spares_nothing_configured(self) -> None:
        """If the ledger names a cluster that is no longer in run_map, `keep` resolves to None. The
        configured clusters are then all reaped -- correct, and the unconfigured one is untouched
        simply because the loop never visits it."""
        _reap_remote_job([self.b], "arr", "j", keep=None)     # `a` not in the list at all
        self.assertTrue(self._exists(self.a), "a cluster absent from the list is never visited")
        self.assertFalse(self._exists(self.b))


if __name__ == "__main__":
    unittest.main()
