"""The orchestrator control loop.

Drives an initialized job array (initialize.py output) to completion across one or more Clusters,
each carrying a per-run ClusterRun overlay (worker + static data). Each pass:
  0. apply any background results/ pull-backs that have finished -> mark those jobs done (DONE marker)
     or pending (resubmit/resume);
  1. poll every enabled cluster's squeue (per-job states AND per-partition congestion);
  2. for any RUNNING job whose SLURM id has left the queue (finished OR killed for ANY reason), move
     it to `pulling` and hand its results/ pull to a background pool -- its slot frees immediately so
     step 3 can backfill it this same tick instead of blocking on rsync;
  3. top every enabled partition up to its allow_n_pending queue depth with randomly-chosen pending
     jobs (push inputs+results -> sbatch the worker);
  4. unstick at most one job that has sat PENDING too long -- move it onto a partition with a free
     slot, or SWAP it with a differently-sized job parked on a full one;
  5. persist status.json; sleep; repeat until all jobs are done.

The ledger (status.json) is the source of truth for every job's STATE; a job's inputs/ are pushed
read-only and its results/ round-trips (pushed out so a worker resumes from its own checkpoint,
pulled back). Re-running the orchestrator after a crash reconciles from status.json + live squeue: a
still-running job stays put; an orphaned one is pulled back.

CAPACITY, though, is read from squeue rather than from the ledger (see _Capacity). A SLURM partition
is a shared queue: the jobs congesting it include this run's, every other orchestrator instance's,
and anything you submitted by hand. A depth enforced over one job array's ledger bounds nothing --
N instances would each fill to it, blind to one another -- so `allow_n_pending`/`max_in_flight` are
counted over everything squeue reports for your user on that partition.
"""
from __future__ import annotations

import os
import time
import json
import shlex
import random
import datetime
import functools
from typing import Any, Callable
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor, wait

from cluster_orchestrator import remote, slurm, worker_api
from cluster_orchestrator.cluster import Cluster, LogicalPartition, PhysicalPartition, ClusterRun
from cluster_orchestrator.resources import Resources, RESOURCES_FILE
from cluster_orchestrator.ledger import load_status, save_status


def _now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def _remote_job_dir(cluster: Cluster, array_name: str, name: str) -> str:
    return f"{cluster.experiment_dir}/{array_name}/{name}"


def _job_resources(job_array_dir: str, name: str) -> Resources:
    """Job `name`'s saved per-job request. Two jobs whose Resources compare EQUAL are interchangeable
    to the scheduler, which is what the migration planner uses to reject a pointless swap."""
    return Resources.load(os.path.join(job_array_dir, name, RESOURCES_FILE))


def _job_gres_count(job_array_dir: str, name: str) -> int:
    """The gres count job `name` requests (any gres name; 0 if it asks for no gres). Read from the
    job's saved Resources -- this is what a partition's `n_gpus_possible` is matched against."""
    resources = _job_resources(job_array_dir, name)
    return 0 if resources.gres is None else resources.gres.count


def _partition_fits(partition: LogicalPartition, gres_count: int) -> bool:
    """A lane may run a job only if the job's requested gres count (any gres name) is one of the
    counts the lane offers -- i.e. it is a member of n_gpus_possible. (0,) is a cpu-only lane (only
    no-gres jobs); (0, 1, 2) also takes 1- and 2-gpu jobs."""
    return gres_count in partition.n_gpus_possible


def _assigned_physical(assignment: dict[str, Any]) -> str:
    """The SLURM partition an assignment sits on. Ledgers written before logical and physical
    partitions were split carry no `physical` field -- back then a partition's name WAS its slurm
    name, so the recorded logical name is exactly the right fallback."""
    return assignment.get("physical") or assignment["partition"]


def _pick_pending(jobs: dict[str, Any], partition: LogicalPartition,
                  gres_of: Callable[[str], int]) -> str | None:
    """The next job to submit to `partition`: chosen UNIFORMLY AT RANDOM among the jobs that are
    pending, unassigned, and whose gres request fits it. None if none are eligible.

    Random rather than first-fit over the ledger's job order (which is sorted job name, so first-fit
    submits alphabetically) because a job array is usually a parameter sweep whose folder names encode
    the parameters -- in name order, a partially-complete array is a biased sample (all of one corner
    of the sweep), and any partial read of the results tells you about that corner only. Drawing at
    random makes whatever has finished so far an unbiased sample of the whole sweep.

    `gres_of` is memoized by the caller: unlike the old first-match scan, a random pick has to
    enumerate every eligible job, so this reads each candidate's resources.json once per tick rather
    than once per candidate per partition."""
    cands = [nm for nm, j in jobs.items()
             if j["state"] == "pending" and not j.get("assignment")
             and _partition_fits(partition, gres_of(nm))]
    return random.choice(cands) if cands else None


def _checkout_and_submit(cluster: Cluster, run: ClusterRun, partition: LogicalPartition,
                         job_array_dir: str, array_name: str, name: str, job: dict[str, Any],
                         max_seconds: float) -> None:
    """Stage one job onto a cluster and sbatch its worker. Pushes inputs/ read-only and results/
    (so a resumable worker picks up its own checkpoint), writes the resolved static-data map."""
    ljob = os.path.join(job_array_dir, name)
    rjob = _remote_job_dir(cluster, array_name, name)
    r_inputs, r_results, r_static = f"{rjob}/inputs", f"{rjob}/results", f"{rjob}/static_data.json"

    # The job's saved cpu/mem/gres request, adapted to this lane (identity unless the lane overrides
    # convert_resources -- e.g. to pin a generic gpu request to a specific card type). The conversion
    # is per SUBMISSION and never written back: the job's resources.json stays generic, so the same
    # job re-staged elsewhere is re-spelled for wherever it lands next.
    resources = partition.convert_resources(Resources.load(os.path.join(ljob, RESOURCES_FILE)))
    remote.push(cluster, ljob, r_inputs, exclude=["results"])          # read-only inputs
    remote.push(cluster, os.path.join(ljob, "results"), r_results)     # round-trips (resume state)
    remote.put_file(cluster, r_static, json.dumps(run.static_data))

    jid = slurm.submit(cluster, partition, run.worker, r_inputs, r_results, r_static, max_seconds,
                       resources.to_sbatch_args())
    job["state"] = "running"
    job["attempts"] = job.get("attempts", 0) + 1
    # `partition` is the LOGICAL lane (placement, migration and swap matching key on it); `physical`
    # is the SLURM partition underneath (what capacity is counted against, and what squeue reports).
    # Both are recorded so neither has to be recovered by looking the lane up in a config that may
    # have changed since -- or been dropped entirely -- by the time the job is reconciled.
    job["assignment"] = {"cluster": cluster.name, "partition": partition.name,
                         "physical": partition.sbatch_partition,
                         "slurm_id": jid, "remote_results": r_results}
    job["updated_at"] = _now()
    print(f"  + submitted {name} -> {cluster.name}/{partition.name} (job {jid})")


class _Capacity:
    """How full each PHYSICAL partition is this tick, keyed (cluster_name, slurm_partition_name).

    Counts come from squeue, NOT from this array's ledger. A SLURM partition is a shared queue, so
    the jobs congesting it include this run's, every other orchestrator instance's, and anything you
    submitted by hand. Counting only our own ledger is no bound on the queue at all: N orchestrators
    would each fill it to the configured depth, each blind to the others.

    Lanes (LogicalPartitions) referencing the same PhysicalPartition share one entry here, because
    squeue cannot tell them apart anyway -- what separates two entitlements lives in account/qos
    flags, not in the partition field. That is exactly why capacity had to become a property of the
    physical partition before it could be counted from squeue at all.

    The snapshot is taken once at the top of the tick, so it cannot see this tick's own submissions.
    `charge()` records them by hand as they happen (and `release()` a cancellation), and every later
    reader -- the rest of the fill loop, then the migration planner -- sees them. This replaces the
    old _submitted_this_tick inference: the count is now MAINTAINED rather than re-derived, so every
    path that submits or cancels must keep it up to date or a partition just topped up will read as
    having room."""

    def __init__(self, squeues: dict[str, slurm.Squeue]) -> None:
        self.pending: Counter[tuple[str, str]] = Counter()
        self.inflight: Counter[tuple[str, str]] = Counter()
        for cluster_name, sq in squeues.items():
            for partition, n in sq.pending.items():
                self.pending[(cluster_name, partition)] += n
            for partition, n in sq.inflight.items():
                self.inflight[(cluster_name, partition)] += n

    def has_room(self, cluster_name: str, physical: PhysicalPartition,
                 vacating: tuple[str, str] | None = None) -> bool:
        """Is there room for one more job on this queue, against its two configured limits?

        `vacating` is a (cluster, slurm partition) key whose count to discount by one. The migration
        planner passes the victim's CURRENT queue, so capacity is judged as if the victim had already
        left. For a target on a different queue that changes nothing -- the victim was never counted
        there. For a target lane on the SAME queue it is what makes the move possible: without it the
        victim's own pending job fills the depth it is trying to move within, so relocating between
        two entitlements over one partition (the one thing that might actually unstick it) could
        never be seen as a plain move."""
        k = (cluster_name, physical.slurm_name)
        d = 1 if vacating == k else 0
        return (self.pending[k] - d < physical.allow_n_pending
                and self.inflight[k] - d < physical.max_in_flight)

    def charge(self, cluster_name: str, physical_name: str) -> None:
        """Record a job we just sbatched (squeue cannot see it until the next tick)."""
        self.pending[(cluster_name, physical_name)] += 1
        self.inflight[(cluster_name, physical_name)] += 1

    def release(self, cluster_name: str, physical_name: str) -> None:
        """Give back a slot we just scancel'd. Only ever used on never-run PENDING jobs (migration),
        so both counts drop together."""
        self.pending[(cluster_name, physical_name)] -= 1
        self.inflight[(cluster_name, physical_name)] -= 1


def _find_partition(cluster: Cluster | None, name: str) -> LogicalPartition | None:
    """The named lane on `cluster` (None if the cluster is gone or no longer declares it)."""
    if cluster is None:
        return None
    return next((p for p in cluster.partitions if p.name == name), None)


def _swap_partner(source: LogicalPartition, victim_name: str, cluster_name: str, physical_name: str,
                  jobs: dict[str, Any], st: dict[str, str], gres_of: Callable[[str], int],
                  resources_of: Callable[[str], Resources]) -> str | None:
    """The job to trade places with `victim_name` on a SATURATED target QUEUE: one of our jobs parked
    on the physical partition (cluster_name, physical_name) that

      * sits on ANY lane over that queue, not just the lane being targeted. The budget the victim is
        blocked by is the queue's, so the job holding the slot may well have been submitted through a
        different entitlement -- searching only the target lane would report "no partner" while the
        queue is full of our own swappable work. A partner on a sibling lane is just as good: the
        queue loses one job and gains one either way, so the trade stays slot-neutral;

      * SLURM currently reports PENDING -- it has never started, so moving it is lossless (the same
        rule that makes the victim eligible). This also excludes jobs submitted earlier in THIS tick,
        which squeue has not seen yet and which should not be churned the moment they land;
      * FITS `source`, the victim's partition, since it is about to be submitted there; and
      * asks for DIFFERENT resources than the victim.

    That last gate is what keeps a swap from being pointless work. Two jobs with identical Resources
    are interchangeable to the scheduler, so trading them between two partitions leaves the global
    scheduling state exactly as it was -- it costs two scancels and two full stagings to change
    nothing. This is the common case in a homogeneous parameter sweep, where every job carries the
    same resources.json. Only a genuinely different request can turn a stuck pair into a running one.

    Longest-pending partner first: it is the one with the most evidence that its current partition is
    not going to run it. None if the target holds no usable partner."""
    best: tuple[str, str] | None = None                    # (pending_since, name); oldest wins
    for nm, j in jobs.items():
        a = j.get("assignment")
        if nm == victim_name or j["state"] != "running" or not a:
            continue
        if a["cluster"] != cluster_name or _assigned_physical(a) != physical_name:
            continue
        if st.get(a["slurm_id"]) != "PENDING":
            continue
        ps = a.get("pending_since")
        if ps is None or not _partition_fits(source, gres_of(nm)):
            continue
        if resources_of(nm) == resources_of(victim_name):
            continue                                       # interchangeable -> swapping changes nothing
        # pending_since is _now()'s fixed-width local ISO format, so string order IS time order.
        if best is None or ps < best[0]:
            best = (ps, nm)
    return None if best is None else best[1]


def _plan_migration(victim_name: str, job: dict[str, Any], gres_count: int,
                    active_clusters: list[Cluster], unreachable: set[str],
                    cstates: dict[str, dict[str, str]], jobs: dict[str, Any],
                    by_name: dict[str, Cluster], gres_of: Callable[[str], int],
                    resources_of: Callable[[str], Resources], cap: _Capacity,
                    ) -> tuple[Cluster, LogicalPartition, str | None] | None:
    """Where to relocate a stuck-PENDING job, and whether the move has to be a SWAP. Returns
    (cluster, lane, partner_name or None), or None to leave the job exactly where it is.

    A candidate lane is always a DIFFERENT enabled one than the job is on now that FITS its gres
    request (gres_count in partition.n_gpus_possible). It may well sit over the SAME physical
    partition the job is already on -- a reservation and the general pool are genuinely different
    scheduling contexts, so re-submitting through the other entitlement is one of the few moves that
    can actually unstick a job. Capacity for every candidate is judged as if the victim had already
    vacated its current queue (see _Capacity.has_room), which is what makes such a move readable as
    the net-zero relocation it is rather than one the victim blocks itself out of.

    Among the candidates, only a move that could plausibly change the job's scheduling outcome is
    worth making:

      1. One whose QUEUE has a genuinely FREE slot -> move there (partner None). This is real
         capacity that nothing else can use: the fill loop cannot place this job, because it is
         already assigned.
      2. Otherwise one whose queue is FULL but holds a swappable partner (see _swap_partner) -> the
         two jobs TRADE PLACES. This conserves queue depth exactly -- every partition ends the tick
         holding the same number of our jobs it started with, so the next tick's fill loop finds no
         hole to backfill. A one-directional move into a full queue would instead leave the source a
         slot short; the fill loop would top it back up from the pending pool, and every migration
         would ratchet one more job out of that pool and into the queue, without bound.
      3. Neither -> None. Moving into a saturated queue whose parked jobs are all interchangeable
         with this one cannot change what SLURM does with any of them, so it is pure churn -- and it
         was the engine of that ratchet.

    Because capacity is now counted from squeue, "full" no longer implies "full of jobs we can
    rearrange": the queue may be saturated by another orchestrator instance's work, or another
    project's. Those can never be swap partners -- they are not in our ledger and not ours to move --
    so case 3 is reached more often as more instances share a cluster. That is the honest outcome:
    there is no relocation available, and declining to churn is better than pretending otherwise.

    A DISABLED source lane can still be migrated off (case 1) but is never a swap destination: it is
    being drained on purpose, so pushing a partner back onto it would fight that."""
    a = job["assignment"]
    cur = (a["cluster"], a["partition"])
    vacating = (a["cluster"], _assigned_physical(a))
    source = _find_partition(by_name.get(a["cluster"]), a["partition"])
    free: list[tuple[Cluster, LogicalPartition]] = []
    swaps: list[tuple[str, Cluster, LogicalPartition, str]] = []  # (partner_pending_since, c, p, partner)
    for c in active_clusters:
        if c.name in unreachable:
            continue
        st = cstates.get(c.name, {})
        for p in c.partitions:
            if not p.enabled or (c.name, p.name) == cur or not _partition_fits(p, gres_count):
                continue
            if cap.has_room(c.name, p.physical, vacating=vacating):
                free.append((c, p))
            elif source is not None and source.enabled:
                partner = _swap_partner(source, victim_name, c.name, p.sbatch_partition, jobs, st,
                                        gres_of, resources_of)
                if partner is not None:
                    swaps.append((jobs[partner]["assignment"]["pending_since"], c, p, partner))
    if free:
        # Draw a QUEUE first, then a lane over it. Drawing uniformly over (cluster, lane) pairs would
        # favour whichever physical partition happens to declare the most entitlements -- which has
        # nothing to do with how much room it has, and biases work toward exactly the partitions we
        # are trying not to pile onto. Two stages keeps the draw uniform over real queues.
        by_queue: dict[tuple[str, str], list[tuple[Cluster, LogicalPartition]]] = {}
        for c, p in free:
            by_queue.setdefault((c.name, p.sbatch_partition), []).append((c, p))
        c, p = random.choice(by_queue[random.choice(sorted(by_queue))])
        return c, p, None
    if swaps:
        _, c, p, partner = min(swaps, key=lambda t: t[0])   # longest-pending partner across targets
        return c, p, partner
    return None


class _PullPool:
    """Owns the background thread pool that pulls finished jobs' results/ back (and reaps done jobs'
    remote staging), OFF the tick's critical path so submission is never blocked waiting on rsync.

    The one hard rule that keeps this safe: workers do filesystem/network I/O ONLY and never touch the
    ledger. The main thread is the sole writer of `status`/caller of save_status -- it enqueues pulls
    here, and later (drain_pulls) reads each finished future's result and applies it. `pulls` maps a
    job name to its in-flight pull future (a bool: is the job done); `reaps` are fire-and-forget.

    workers=1 (default) keeps exactly one rsync/ssh session in flight at a time -- gentlest on a shared
    login node and simplest to reason about; it still unblocks submission (pulls just run one at a
    time in the background). Raise it to drain bursts of completions faster at the cost of more
    concurrent sessions per login node. rsync's --timeout (remote.RSYNC_TIMEOUT) bounds a hung pull so
    it can't wedge the queue behind it."""

    def __init__(self, executor: Any = None, workers: int = 1) -> None:
        self._own = executor is None
        self.executor = executor if executor is not None else ThreadPoolExecutor(max_workers=workers)
        self.pulls: dict[str, Future] = {}
        self.reaps: list[Future] = []

    def submit_pull(self, name: str, fn: Callable[[], bool]) -> None:
        self.pulls[name] = self.executor.submit(fn)

    def submit_reap(self, fn: Callable[[], None]) -> None:
        self.reaps.append(self.executor.submit(fn))

    def wait_all(self) -> None:
        """Block until every outstanding pull AND reap future has finished (used for drain=True)."""
        wait(list(self.pulls.values()) + self.reaps)

    def close(self) -> None:
        """Shut the pool down, waiting for outstanding work (only closes a pool we created)."""
        if self._own:
            self.executor.shutdown(wait=True)


def _do_pull(cluster: Cluster, job_array_dir: str, name: str, remote_results: str,
             resume_paths: tuple[str, ...] = ()) -> tuple[bool, bool]:
    """WORKER-THREAD ONLY: pull a finished/killed job's results/ back. Returns
    ``(is_done, resume_changed)``.

    Pure I/O -- mutates no ledger state. Raises remote.RemoteError on transport failure (carried by
    the future, applied by the main thread in drain_pulls). The pull is additive (rsync, no --delete)
    so re-running it after a partial/failed transfer is idempotent.

    `resume_changed` says whether this pull brought back state that makes the job's copies on OTHER
    clusters stale -- what lets _drain_pulls reap them while the job is still in flight (see
    _reap_remote_job's `keep`).

    WHAT COUNTS is the deployment's call, via ClusterRun.resume_paths, because the layout of results/
    belongs to the worker and not to this package. With no prefixes declared, ANY content change
    counts: always correct, but a worker that appends to a log every segment then looks changed on
    every pull. With prefixes declared (a training worker passes ("checkpoint/",)), only changes under them
    count, so a pull that merely grew some logs leaves the other copies -- still identical in the
    parts that cost anything -- in place."""
    local_results = os.path.join(job_array_dir, name, "results")
    changed = remote.pull(cluster, remote_results, local_results)
    resume_changed = (bool(changed) if not resume_paths
                      else any(c.startswith(p) for c in changed for p in resume_paths))
    return worker_api.is_done(local_results), resume_changed


def _drain_pulls(pool: _PullPool, jobs: dict[str, Any], job_array_dir: str, status: dict[str, Any],
                 clusters: list[Cluster], array_name: str, cleanup: bool, block: bool,
                 abandon_after_failures: int = 3) -> None:
    """MAIN-THREAD ONLY: apply every finished pull future to the ledger. For each: mark the job done
    (DONE marker) or pending (resubmit/resume), clear its assignment, persist. A freshly-done job is
    persisted BEFORE its reap is enqueued -- so a `pulling` job's remote dir is never reaped, which is
    what makes a crash-recovery re-pull safe.

    A FAILED pull is triaged by which kind of RemoteError it raised (see remote.py):
      * UnreachableError -- we couldn't reach the cluster (transient network/login blip). Leave the
        job in `pulling` and retry next tick; do NOT count it against the abandon threshold, since a
        blip says nothing about whether the results are still there.
      * RemoteCommandError -- the host answered but the pull failed for its own reason (e.g. the
        staging dir was deleted). Retrying the identical rsync will keep failing, so count consecutive
        such failures on the job (`pull_failures`) and, once they reach `abandon_after_failures`,
        ABANDON it: requeue to `pending` (resuming from the last results/ we DID pull back) so it
        resubmits fresh -- possibly onto another cluster. A successful pull resets the counter.

    block=True first waits for ALL outstanding pulls (and reaps) -- the drain=True path used by tests
    and by orchestrate() at shutdown, so results are applied synchronously."""
    if block:
        pool.wait_all()
    for name in list(pool.pulls):
        fut = pool.pulls[name]
        if not fut.done():
            continue
        del pool.pulls[name]
        job = jobs[name]
        src_name = (job.get("assignment") or {}).get("cluster")   # capture before we clear it below
        try:
            done, resume_changed = fut.result()
        except remote.UnreachableError as e:
            print(f"  ! {name}: pull-back unreachable, leaving in `pulling` -- will retry ({e})")
            continue
        except remote.RemoteCommandError as e:
            n = job.get("pull_failures", 0) + 1
            job["pull_failures"] = n
            job["updated_at"] = _now()
            if n < abandon_after_failures:
                print(f"  ! {name}: pull-back failed while reachable "
                      f"({n}/{abandon_after_failures}), leaving in `pulling` -- will retry ({e})")
                save_status(job_array_dir, status)
                continue
            print(f"  ! {name}: pull-back failed while reachable {n}x -> abandoning, requeue from "
                  f"last pulled results ({e})")
            job["state"] = "pending"
            job["assignment"] = None
            job.pop("pull_failures", None)
            save_status(job_array_dir, status)
            continue
        job["state"] = "done" if done else "pending"
        job["assignment"] = None
        job.pop("pull_failures", None)                     # a clean pull resets the failure streak
        job["updated_at"] = _now()
        print(f"  - pulled {name} -> {job['state']}")
        save_status(job_array_dir, status)                 # persist BEFORE reaping (see docstring)
        if cleanup and job["state"] == "done":
            pool.submit_reap(functools.partial(_reap_remote_job, clusters, array_name, name))
        elif cleanup and resume_changed:
            # NOT done, so it will be resubmitted -- but this pull moved local past whatever the other
            # clusters hold (in the parts the deployment called expensive; see ClusterRun.resume_paths),
            # so their copies are now stale and a push there would re-send everything.
            # Reap them, sparing the cluster we just pulled from: that one still matches local, so a
            # resubmit there costs a few KB instead of the whole checkpoint. See _reap_remote_job.
            keep = next((c for c in clusters if c.name == src_name), None)
            pool.submit_reap(functools.partial(_reap_remote_job, clusters, array_name, name, keep))
    pool.reaps = [f for f in pool.reaps if not f.done()]   # prune finished fire-and-forget reaps


def _reap_remote_job(clusters: list[Cluster], array_name: str, name: str,
                     keep: Cluster | None = None) -> None:
    """Remove a job's staged dir (inputs/results/static_data.json) from every cluster but `keep`.

    Called on two paths. With `keep=None`, once a job has reached `done` -- its results/ are already
    pulled back locally, so deleting every remote copy is lossless. We reap from all clusters (not
    just the one it last ran on) because a migrated job leaves an orphaned staging dir on each source
    cluster it passed through; a blanket `rm -rf {experiment_dir}/{array_name}/{name}` cleans them all
    without tracking history.

    With `keep=<the cluster we just pulled from>`, for a job that is NOT done and will be resubmitted.
    Its copies elsewhere are now superseded and worth nothing -- the local results/ moved ahead of
    them, so a later push there re-sends the whole checkpoint anyway (and under
    remote.WHOLE_FILE it re-sends it in full regardless). The SOURCE copy is spared because it is
    still byte-identical to local: if the job lands back on that cluster, rsync's size+mtime quick
    check skips the checkpoint entirely and the push costs a few KB of logs instead of ~12 B/param.
    That is the whole point of the split -- a stale copy is pure cost, a current one is a warm cache.

    THE INVARIANT this maintains: every surviving remote copy of a job equals the local one. A copy
    only ever appears via _submit's push (which makes it equal to local by construction), and is
    reaped here the first time a pull moves local ahead of it. So sparing `keep` is safe without
    comparing anything on that cluster -- we know it matches because nothing has changed since.

    Best-effort per cluster: a transiently-unreachable cluster is skipped (logged, not raised) and
    simply keeps its copy -- the job is done and won't be revisited, so that copy lingers until the
    experiment_dir is otherwise cleared. Everything reachable is freed immediately."""
    for c in clusters:
        if keep is not None and c.name == keep.name:
            continue
        rdir = _remote_job_dir(c, array_name, name)
        try:
            remote.run(c, f"rm -rf {shlex.quote(rdir)}")
        except remote.RemoteError as e:
            print(f"  ! cleanup of {name} on {c.name} failed, leaving staged files ({e})")


def tick(job_array_dir: str, run_map: dict[Cluster, ClusterRun], status: dict[str, Any],
         worker_max_seconds: float = 0, migrate_after_seconds: float | None = 900,
         cleanup: bool = True, verbose: bool = True, pool: "_PullPool | None" = None,
         drain: bool = True, pull_workers: int = 1, abandon_after_failures: int = 3,
         max_pending: int | None = None) -> tuple[int, int]:
    """One reconcile+submit pass over the job array, driven entirely by `status` (the on-disk ledger
    the caller loaded) + live squeue. Mutates and persists `status`; returns (n_done, n_total).

    This is the unit of crash recovery: every decision is reconstructed from status.json + squeue, so
    the caller may discard the in-memory `status` at any point and re-load it from disk before the
    next tick with nothing lost -- a still-queued running job is left alone; one whose slurm id left
    the queue while we were down is pulled back (-> done or resubmit); a pending job is submitted to
    fill a free slot.

    run_map: {Cluster: ClusterRun}. Its keys ARE the clusters to drive -- each is polled + reconciled
    and (via its ClusterRun) submitted to. Keyed by the Cluster object; the ledger still records each
    assignment by cluster.name (the identifier that survives a restart -- object identity does not).

    Which job fills a free slot is chosen at RANDOM among the eligible (pending, unassigned, fitting)
    jobs, so a partially-complete array is an unbiased sample of the sweep rather than an alphabetical
    prefix of it (see _pick_pending). Each partition is filled to its `allow_n_pending` queue depth
    within this single tick, so raising that depth takes effect immediately.

    Capacity (`allow_n_pending`/`max_in_flight`) belongs to the PhysicalPartition -- one real SLURM
    queue -- and is counted from squeue over every job of yours on it, not from this array's ledger
    (see _Capacity). Two consequences worth knowing. Several LogicalPartitions over one queue share
    its budget, so splitting a partition into entitlements cannot multiply what you put on it; they
    are filled in c.partitions order, which therefore acts as a priority order over that shared
    budget. And the budget is consumed by other orchestrator instances and other projects of yours
    too, so a queue someone else has filled will correctly stop this run from adding to it -- the
    limit binding on the queue rather than on this run's view of it.

    migrate_after_seconds: if set, a submitted job that SLURM has left PENDING (never started) for
    longer than this is unstuck -- at most ONE such move per tick, longest-waiting job first. It goes
    to a different fitting partition with a free slot, or, if none has one, TRADES PLACES with a
    differently-sized job parked on a full one; if neither is available it stays put (see
    _plan_migration). Moving never-run jobs is lossless, the swap keeps every partition at its
    configured queue depth, and both jobs' pending timers reset on resubmit so nothing can ping-pong
    inside one interval. None disables this entirely.

    cleanup: if True (default), as soon as a job reaches `done` its staged dir is `rm -rf`'d from every
    cluster (its results/ are already pulled back, so this is lossless). Without it, each job's
    inputs+results tree is left on the cluster's shared FS forever, filling the disk over many runs.
    Set False to keep the remote staging around for debugging a specific run.

    Pull-backs run OFF the critical path: a job whose slurm id has left the queue is moved to the
    `pulling` state and its results/ pull is handed to a background pool, so this tick's fill step
    submits new work into the freed slot immediately instead of blocking on rsync. `pool` is the
    persistent pool (orchestrate() supplies one and passes drain=False so pulls span ticks); when None
    a throwaway pool is created for this call. `drain` (default True) blocks at the end until every
    outstanding pull/reap has been applied to the ledger -- so a direct tick() call is fully
    synchronous (what the tests rely on); orchestrate() passes drain=False and the NEXT tick drains
    whatever finished during the sleep. `pull_workers` sizes a pool we create (see _PullPool).

    abandon_after_failures: how many CONSECUTIVE reachable pull-back failures a job may hit before it
    is abandoned and requeued (see _drain_pulls). A pull that fails because the host is unreachable is
    transient and never counts; one that fails with the host reachable (e.g. its staging dir was
    deleted) will keep failing, so after this many in a row the job restarts from its last pulled
    results instead of retrying the doomed pull forever. Default 3.

    max_pending: a ceiling on how many jobs YOU may have queued (SLURM-PENDING) in total, across
    every cluster polled this tick. None (default) means no ceiling and nothing changes.

    It reads the same squeue data as `allow_n_pending` and shares its "count everything of yours"
    semantics; what differs is the SCOPE. `allow_n_pending` bounds one queue, and stops you piling
    onto a partition when the work could go elsewhere. `max_pending` is the sum across every
    partition and cluster, and bounds your total footprint however widely the work is spread.

    It gates only the FILL step. Migration needs no check against it: relocating a stuck job cancels
    one pending job and submits one, and a swap cancels two and submits two, so both are neutral in
    total. They are NOT neutral per partition -- a plain move adds one job to the target's queue --
    which is why the migration planner still tests that queue's own capacity before moving there.

    Both limits are best-effort against concurrent submitters: two instances polling before either
    sbatches will both see room, so a queue can overshoot by a little before the next tick re-reads
    the truth.
    """
    array_name = os.path.basename(os.path.normpath(job_array_dir))
    jobs = status["jobs"]
    clusters = list(run_map)
    by_name = {c.name: c for c in clusters}
    now_dt = datetime.datetime.now()
    own_pool = pool is None
    if own_pool:
        pool = _PullPool(workers=pull_workers)

    # Per-tick memo of each job's request (read from its resources.json). Scoped to the tick, not the
    # process: a job's resources are read-only inputs, but re-reading them each tick keeps the "every
    # decision is re-derived from disk" property that makes restarts safe. It exists because the
    # random fill pick (_pick_pending) must enumerate every eligible job on every partition, where
    # the old first-match scan short-circuited on the first hit. The migration planner needs the full
    # Resources (to tell interchangeable jobs apart), the gres count is derived from it.
    _resource_cache: dict[str, Resources] = {}

    def resources_of(name: str) -> Resources:
        if name not in _resource_cache:
            _resource_cache[name] = _job_resources(job_array_dir, name)
        return _resource_cache[name]

    def gres_of(name: str) -> int:
        gres = resources_of(name).gres
        return 0 if gres is None else gres.count

    # poll every cluster that has at least one enabled partition, tolerating transient
    # unreachability: a cluster whose squeue we can't reach right now is set aside (`unreachable`)
    # and skipped for this whole tick -- its jobs are LEFT IN PLACE (we don't know their state, so we
    # must not touch them) and it is retried on the next tick. Only ssh/rsync failures are swallowed
    # here (remote.RemoteError); a real bug still propagates.
    active_clusters = [c for c in clusters if any(p.enabled for p in c.partitions)]
    squeues: dict[str, slurm.Squeue] = {}
    cstates: dict[str, dict[str, str]] = {}
    unreachable: set[str] = set()
    for c in active_clusters:
        try:
            sq = slurm.poll(c)
        except remote.RemoteError as e:
            unreachable.add(c.name)
            print(f"  ! {c.name}: unreachable this tick, leaving its jobs in place -- will retry ({e})")
        else:
            squeues[c.name] = sq
            cstates[c.name] = sq.states

    # How full each physical partition is, over EVERY job of ours squeue reported there (see
    # _Capacity). Mutated in place as this tick submits and cancels, and read by both the fill loop
    # and the migration planner, so the two always agree on what is full.
    cap = _Capacity(squeues)

    # How many jobs YOU already have queued (SLURM-PENDING) across every cluster we could poll --
    # your total queue footprint, everywhere, whoever submitted it. `allow_n_pending` reads the same
    # squeue data but per PARTITION; this is the sum over all of them, which is what makes it the
    # bound that still holds when work spreads across partitions and clusters rather than piling on
    # one.
    #
    # A cluster we could not reach is not counted -- we have no state for it. We also cannot submit
    # there this tick, so the cap still binds everywhere it is able to act.
    n_queued = sum(n for sq in squeues.values() for n in sq.pending.values())
    if max_pending is not None and n_queued >= max_pending:
        print(f"  . {n_queued} job(s) already queued >= max_pending={max_pending}, submitting none")

    # 0) apply any background pulls that have finished (main-thread ledger writes), then re-enqueue
    #    any `pulling` job we are NOT already pulling -- this is the crash-recovery path: after a
    #    restart the ledger holds `pulling` jobs but the pool is empty, so we re-issue their (additive,
    #    idempotent) pulls from the recorded remote_results. A `pulling` job whose cluster is gone or
    #    unreachable is requeued/left, mirroring the running-job reconcile below.
    _drain_pulls(pool, jobs, job_array_dir, status, clusters, array_name, cleanup, block=False,
                 abandon_after_failures=abandon_after_failures)
    for name, job in jobs.items():
        if job["state"] != "pulling" or name in pool.pulls:
            continue
        a = job.get("assignment")
        cluster = by_name.get(a["cluster"]) if a else None
        if a is None or cluster is None:
            print(f"  ! {name}: `pulling` but cluster gone -> requeue (resume from last pulled results)")
            job["state"] = "pending"
            job["assignment"] = None
            job["updated_at"] = _now()
            save_status(job_array_dir, status)
        elif a["cluster"] not in unreachable:
            pool.submit_pull(name, functools.partial(_do_pull, cluster, job_array_dir, name,
                                                     a["remote_results"],
                                                     run_map[cluster].resume_paths))

    # 1) reconcile RUNNING jobs: hand off a background pull for any whose slurm id left the queue,
    #    requeue any whose cluster was dropped from the config (we can't poll/pull an unconfigured
    #    cluster), and track how long each still-queued job has been PENDING (for migration below). A
    #    job on a transiently-unreachable cluster is skipped -- we have no fresh state for it this tick.
    for name, job in jobs.items():
        a = job.get("assignment")
        if job["state"] != "running" or not a:
            continue
        cluster = by_name.get(a["cluster"])
        if cluster is None:
            # Cluster removed from the config: orphan the (now-unreachable) remote run and requeue
            # the job onto a remaining cluster, resuming from its last pulled-back results/.
            print(f"  ! {name}: cluster '{a['cluster']}' no longer configured -> requeue "
                  f"(orphaning remote job {a['slurm_id']})")
            job["state"] = "pending"
            job["assignment"] = None
            job["updated_at"] = _now()
            save_status(job_array_dir, status)
        elif a["cluster"] in unreachable:
            continue
        else:
            state = cstates.get(a["cluster"], {}).get(a["slurm_id"])
            if state is None:
                # Its slurm id left the queue -> move to `pulling` and hand the results/ pull to the
                # background pool. Its slot is now free (slurm id gone from squeue), so step 2 can fill
                # it this same tick without waiting on rsync. The pull is applied later by _drain_pulls
                # (-> done or pending), and a transient pull failure just leaves it `pulling` to retry.
                job["state"] = "pulling"
                job["updated_at"] = _now()
                save_status(job_array_dir, status)
                pool.submit_pull(name, functools.partial(_do_pull, cluster, job_array_dir, name,
                                                         a["remote_results"],
                                                         run_map[cluster].resume_paths))
            elif state == "PENDING":
                # Stamp when it first went PENDING; the migration step ages off this (reset on start).
                if a.get("pending_since") is None:
                    a["pending_since"] = _now()
                    save_status(job_array_dir, status)
            elif a.get("pending_since") is not None:
                # It started running -> clear the pending timer so it isn't a migration candidate.
                a["pending_since"] = None
                save_status(job_array_dir, status)

    # 2) top every enabled lane back up to its queue's allow_n_pending depth (bounded by
    #    max_in_flight), all in THIS tick -- so a partition asked to hold a deep queue reaches that
    #    depth immediately rather than one job per poll_interval. Each pick is random among the
    #    eligible pending jobs. Lanes over one physical partition draw on ONE shared budget, so
    #    filling them in order means earlier lanes in c.partitions get first claim on it -- list
    #    order is a priority order. Skip any cluster we couldn't poll this tick -- we have no squeue
    #    to reason about and staging to it would just fail. `max_pending`, if set, is an additional
    #    ceiling across every partition and cluster at once.
    for c in active_clusters:
        if c.name in unreachable or (max_pending is not None and n_queued >= max_pending):
            continue
        run = run_map[c]
        skip_cluster = False
        for p in c.partitions:
            if skip_cluster:
                break
            if not p.enabled:
                continue
            while (cap.has_room(c.name, p.physical)
                   and (max_pending is None or n_queued < max_pending)):
                cand = _pick_pending(jobs, p, gres_of)
                if cand is None:
                    break                 # nothing pending fits this partition -- try the next one
                # Staging pushes results/inputs and sbatches; whichever way it fails the RemoteError
                # leaves the job's ledger entry untouched (still pending, no assignment --
                # _checkout_and_submit only mutates it after a successful sbatch), so we just log and
                # let a later tick retry, here or on another cluster. A submit failure is a property
                # of the cluster (its login node / shared FS), not of this one partition, so we stop
                # filling the WHOLE cluster this tick rather than re-failing on every partition:
                #   * UnreachableError -- ssh dropped; the cluster is momentarily gone.
                #   * RemoteCommandError -- the host answered but staging failed (FS full, path gone);
                #     retrying the same push keeps failing, so back off and let another cluster take it.
                try:
                    _checkout_and_submit(c, run, p, job_array_dir, array_name, cand, jobs[cand],
                                         worker_max_seconds)
                except remote.RemoteError as e:
                    kind = ("unreachable" if isinstance(e, remote.UnreachableError)
                            else "reachable but staging failed")
                    print(f"  ! submit of {cand} -> {c.name}/{p.name} failed ({kind}), skipping "
                          f"{c.name} this tick -- will retry ({e})")
                    skip_cluster = True
                    break                 # stop filling this cluster this tick (see comment above)
                save_status(job_array_dir, status)
                # Charge what we just submitted against its QUEUE's depth: the squeue snapshot was
                # captured before the sbatch, so nothing else will see this job until the next tick.
                # Sibling lanes over the same physical partition read the same counter, as does the
                # migration step below -- which is what stops it targeting a queue we just topped up.
                cap.charge(c.name, p.sbatch_partition)
                n_queued += 1             # and against your global queue footprint (max_pending)

    # 3) unstick at most ONE long-pending job. Filling free slots with fresh work above takes
    #    precedence (no cancel, no waste); this is the fallback that redistributes work already
    #    parked -- badly -- on a busy/ill-fitting partition. Only never-run PENDING jobs move
    #    (lossless), longest-waiting first, and every resubmit resets pending_since so nothing can
    #    ping-pong within an interval. A move into a full partition is done as a SWAP so the source
    #    is not left a slot short for the fill loop to backfill -- see _plan_migration for why that
    #    would otherwise ratchet the queue upward, and when a job is better left alone.
    if migrate_after_seconds is not None:
        eligible = []
        for name, job in jobs.items():
            a = job.get("assignment")
            if job["state"] != "running" or not a or a["cluster"] in unreachable:
                continue
            if cstates.get(a["cluster"], {}).get(a["slurm_id"]) != "PENDING":
                continue
            ps = a.get("pending_since")
            if ps is None:
                continue
            waited = (now_dt - datetime.datetime.fromisoformat(ps)).total_seconds()
            if waited >= migrate_after_seconds:
                eligible.append((waited, name, job))
        for waited, name, job in sorted(eligible, key=lambda t: t[0], reverse=True):
            plan = _plan_migration(name, job, gres_of(name), active_clusters, unreachable, cstates,
                                   jobs, by_name, gres_of, resources_of, cap)
            if plan is None:
                continue                          # no move that could change anything -- leave it
            tcluster, tpartition, partner = plan
            a = job["assignment"]
            src = by_name[a["cluster"]]
            old = f"{a['cluster']}/{a['partition']} (job {a['slurm_id']}, pending {int(waited)}s)"
            try:
                # Cancel FIRST -- and, for a swap, cancel BOTH before submitting either -- so no job
                # can be running in two places. If a resubmit then fails, the ledger still points at
                # the (now-cancelled) slurm id(s) -> the next tick reconciles each through `pulling`
                # -> no DONE -> pending -> a fresh submit. Only never-run jobs reach here, so nothing
                # is lost either way.
                if partner is None:
                    print(f"  ~ migrating {name}: {old} -> {tcluster.name}/{tpartition.name}")
                    slurm.cancel(src, a["slurm_id"])
                    # Keep the capacity view honest across the move (read `a` before the resubmit
                    # replaces it). Nothing else reads it this tick at one migration per tick, but
                    # the counter is maintained rather than re-derived, so every cancel and submit
                    # has to be recorded or raising that limit would silently overshoot.
                    cap.release(a["cluster"], _assigned_physical(a))
                    _checkout_and_submit(tcluster, run_map[tcluster], tpartition, job_array_dir,
                                         array_name, name, job, worker_max_seconds)
                    cap.charge(tcluster.name, tpartition.sbatch_partition)
                else:
                    # Swap: the two jobs trade lanes, so neither QUEUE's depth changes and the fill
                    # loop finds no hole to backfill next tick (see _plan_migration). The partner may
                    # have been parked on a sibling lane of the target queue rather than the lane we
                    # are aiming at -- still neutral, since the queue loses one job and gains one.
                    # The source lane is a real, enabled one here: the planner only offers a swap
                    # when it is.
                    pjob = jobs[partner]
                    pa = pjob["assignment"]
                    spartition = _find_partition(src, a["partition"])
                    print(f"  ~ swapping {name}: {old} <-> {partner}: "
                          f"{tcluster.name}/{tpartition.name} (job {pa['slurm_id']})")
                    slurm.cancel(src, a["slurm_id"])
                    slurm.cancel(by_name[pa["cluster"]], pa["slurm_id"])
                    cap.release(a["cluster"], _assigned_physical(a))
                    cap.release(pa["cluster"], _assigned_physical(pa))
                    _checkout_and_submit(tcluster, run_map[tcluster], tpartition, job_array_dir,
                                         array_name, name, job, worker_max_seconds)
                    cap.charge(tcluster.name, tpartition.sbatch_partition)
                    _checkout_and_submit(src, run_map[src], spartition, job_array_dir,
                                         array_name, partner, pjob, worker_max_seconds)
                    cap.charge(src.name, spartition.sbatch_partition)
            except remote.RemoteError as e:
                print(f"  ! migration of {name} failed, will retry ({e})")
            save_status(job_array_dir, status)
            break                                 # at most one migration event per tick

    # drain=True: block until every outstanding pull/reap is applied, so this tick is fully
    # synchronous (tests + orchestrate()'s shutdown rely on this). drain=False: leave pulls running;
    # the next tick's step 0 applies whatever finished during the sleep. Always close a pool we own.
    if drain:
        _drain_pulls(pool, jobs, job_array_dir, status, clusters, array_name, cleanup, block=True,
                     abandon_after_failures=abandon_after_failures)
        wait(pool.reaps)                          # reaps enqueued by the drain above must finish too
    if own_pool:
        pool.close()

    counts = Counter(j["state"] for j in jobs.values())
    if verbose:
        print(f"[{datetime.datetime.now():%H:%M:%S}] " + " ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    return counts.get("done", 0), len(jobs)


def orchestrate(job_array_dir: str, run_map: dict[Cluster, ClusterRun], poll_interval: float = 8,
                worker_max_seconds: float = 0, migrate_after_seconds: float | None = 900,
                cleanup: bool = True, pull_workers: int = 1, abandon_after_failures: int = 3,
                max_pending: int | None = None) -> None:
    """Drive a job array to completion: tick(), sleep, repeat. Re-running after a crash reconciles
    purely from status.json + live squeue (see tick), so a still-running job is resumed in place and
    one that finished while we were down is pulled back. `migrate_after_seconds` unsticks a job left
    PENDING for that long -- onto a partition with a free slot, or by swapping it with a
    differently-sized job on a full one (see tick; None disables). `cleanup` (default True)
    reaps each job's remote staging from every cluster once it's done so runs don't fill the disk,
    and -- for a job that is not done yet -- reaps the copies on every cluster BUT the one just pulled
    from, whenever that pull brought back new resume state (see _reap_remote_job and
    ClusterRun.resume_paths; False keeps it all for debugging). Without the second rule an in-flight
    job that migrates holds a full, superseded copy of its resume state on every cluster it has ever
    visited until the day it finally completes.

    Owns a single background pull pool (see tick / _PullPool) shared across ticks and passes
    drain=False, so results/ pull-backs run OFF the critical path and never stall submission: a job
    whose slurm id has just left the queue is handed off as a `pulling` job and its freed slot is
    backfilled the same tick, while the pull is applied by a later tick's step 0. `pull_workers` sizes
    the pool (default 1 -- one rsync session at a time; raise to drain completion bursts faster).
    `abandon_after_failures` (default 3) is how many consecutive REACHABLE pull-back failures a job
    survives before it is abandoned and requeued rather than retried forever (see tick / _drain_pulls).
    `max_pending` (default None = unlimited) caps how many jobs you may have QUEUED in TOTAL, across
    every partition and cluster; each PhysicalPartition's own `allow_n_pending` caps one queue. Both
    count every pending job your squeue reports rather than just this array's, so they still bind
    when several orchestrators, or other projects entirely, share the same clusters (see tick)."""
    status = load_status(job_array_dir)
    pool = _PullPool(workers=pull_workers)
    try:
        while True:
            n_done, n_total = tick(job_array_dir, run_map, status, worker_max_seconds,
                                   migrate_after_seconds, cleanup, pool=pool, drain=False,
                                   abandon_after_failures=abandon_after_failures,
                                   max_pending=max_pending)
            if n_done == n_total:
                print("all jobs done.")
                return
            time.sleep(poll_interval)
    finally:
        pool.close()                              # wait out any in-flight pulls/reaps before exit
