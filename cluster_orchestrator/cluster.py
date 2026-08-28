"""The orchestrator's view of the compute it can use, and the per-run overlay bound to it.

A `Cluster` is the STABLE, reusable inventory of a compute resource: how to reach it, where to
stage work, and its partitions. It knows nothing about any particular workload -- its `job_file` is
a generic python launcher for that cluster's environment (`srun python -u "$@"`), reusable for any
code.

Partitions come in two layers, because "a queue" and "a way of reaching that queue" are different
things:

  * a `PhysicalPartition` is ONE REAL SLURM PARTITION on one cluster -- the thing that actually holds
    a queue, and therefore the thing capacity is a property of (`max_in_flight`, `allow_n_pending`);
  * a `LogicalPartition` is one WAY OF SUBMITTING to that queue -- an entitlement, spelled as a set
    of sbatch flags (account / qos / reservation), together with which gres counts it offers and how
    a job's resource request must be re-spelled for it.

Several logical partitions may reference the SAME physical partition object; that is how you model
one SLURM partition reachable under different entitlements. They then SHARE its capacity, which is
what keeps the real queue bounded no matter how many lanes you declare over it.

A `ClusterRun` is the per-run OVERLAY: the things that are specific to *what you are running* but
happen to live at cluster-specific filesystem paths -- the worker script and the static data dirs.
You pass a `{Cluster: ClusterRun}` map to `orchestrate()`, so one cluster can serve many different
runs and one run can span many clusters.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from cluster_orchestrator.resources import Resources


# eq=False keeps identity-based __eq__/__hash__ (the same choice Cluster makes, for the same reason).
# Lanes share a queue by REFERENCING one PhysicalPartition object, so identity is the relationship
# that matters; two separately-constructed partitions with equal fields are still different queues.
@dataclass(eq=False)
class PhysicalPartition:
    """One real SLURM partition on one cluster: the queue itself, and how deep we may fill it.

    Capacity lives here rather than on the logical partition because a queue is what actually gets
    congested. Every LogicalPartition pointing at this object draws on these same two budgets, so
    splitting one SLURM partition into several entitlements cannot multiply what we put on it.

    Both limits are counted from `squeue`, over EVERY job of yours on this partition -- this run's,
    other orchestrator instances', and anything you submitted by hand. That is deliberate: the queue
    is shared, so a bound scoped to one job array's ledger is not a bound on the queue at all (N
    orchestrators would each fill to the configured depth, blind to one another). It does mean an
    unrelated workload of yours can consume this budget and stop this run submitting here -- which
    is the cap binding as asked, since the point is to send work elsewhere when a partition is busy.

    Declare ONE of these per real queue per cluster. Two objects sharing a `slurm_name` on one
    cluster describe the same queue, so they will read each other's jobs in the count while enforcing
    their own separate limits -- coherent but confusing, and never what you want.
    """
    slurm_name: str                # what goes to `sbatch -p`, i.e. SLURM's own name for the queue
    max_in_flight: int = 2         # jobs of yours that may hold an allocation here at once (pending
                                   # jobs count too -- so this is the real ceiling on the depth below)
    allow_n_pending: int = 1       # jobs of yours that may sit PENDING here at once: each tick tops
                                   # the queue back up to this depth. 1 (the default) is the classic
                                   # "keep ~1 job queued". Raise it to park a deeper queue so SLURM
                                   # backfills a freed slot instantly instead of idling until the
                                   # next poll -- and raise max_in_flight alongside it, or it binds
                                   # first (allow_n_pending=3 needs max_in_flight>=4 to also keep one
                                   # running).


@dataclass
class LogicalPartition:
    """One way of submitting to a PhysicalPartition: an entitlement plus what it accepts.

    This is the orchestrator's unit of PLACEMENT -- `name` is what the ledger records for an
    assignment, what migration targets, and what a swap matches on, so it must be UNIQUE within a
    cluster. It is not the unit of CAPACITY: that belongs to `physical`, which several logical
    partitions may share.

    Use several over one physical partition when the same queue must be asked for in different ways
    -- e.g. a reservation reached with `--account`/`--qos` flags alongside the general pool, or one
    queue whose GPU models need different gres spellings. Each lane keeps its own flags, gres offer
    and conversion, while the queue underneath keeps one shared budget.
    """
    name: str                                              # our identity for this lane (ledger key)
    physical: PhysicalPartition                            # the real queue it submits to
    sbatch_args: List[str] = field(default_factory=list)   # entitlement/qos flags, e.g. ["--qos=high"]
    enabled: bool = True                                   # False drains this lane: no new work is
                                                           # placed here and it is never a swap
                                                           # destination, but jobs already on it are
                                                           # left to finish. Draining a whole QUEUE
                                                           # means disabling every lane over it.
    n_gpus_possible: Tuple[int, ...] = (0,)                # gres counts this lane offers; a job is
                                                           # only placed here if its requested gres
                                                           # count (any gres name) is IN this tuple.
                                                           # (0,) == cpu-only (only no-gres jobs);
                                                           # e.g. (0, 1, 2) also takes 1- and 2-gpu jobs

    @property
    def sbatch_partition(self) -> str:
        """The SLURM partition to submit to (`-p`), as opposed to `name`, our internal identity."""
        return self.physical.slurm_name

    def convert_resources(self, resources: Resources) -> Resources:
        """This lane's per-job request, adapted to whatever it needs to be accepted HERE. Called once
        per submission, just before the request is rendered into sbatch flags.

        The default is the identity: most lanes take a job's saved request verbatim. Override it (in
        a subclass) for one that needs a job's request RE-SPELLED -- the motivating case is a SLURM
        partition holding several GPU models, where a generic `--gres=gpu:2` has to become a specific
        `--gres=gpu:h200:2`. Keeping that here rather than in the job's stored resources.json is what
        lets one job move between clusters/lanes and be spelled correctly for each one in turn.

        Two rules for an override:
          * Be PURE -- return a new Resources (dataclasses.replace), never mutate the argument. The
            caller's Resources may be shared with the tick's memo, which other lanes read.
          * PRESERVE the gres count. Placement has already happened by the time this is called, and it
            was decided against the ORIGINAL count via `n_gpus_possible`; changing the count here would
            quietly break the gate the job was admitted under (and every slot count derived from it).
        """
        return resources


# eq=False keeps identity-based __eq__/__hash__, so a Cluster can be used as a dict key -- the
# orchestrator's run map is {Cluster: ClusterRun}. (Value equality is pointless here anyway, and a
# value hash is impossible: `partitions` is a list. The durable, cross-restart identifier stays
# `name`, which the ledger records; the object is only ever the in-memory key.)
@dataclass(eq=False)
class Cluster:
    name: str
    ssh_host: str            # destination for ssh + rsync (e.g. "localhost", "trevor@cluster1")
    experiment_dir: str      # scratch on the cluster's shared FS (jobs are staged here)
    job_file: str            # path ON the cluster to the generic python-launcher sbatch .job
    partitions: List[LogicalPartition]   # the lanes we may submit through; the physical partitions
                                         # they reference are discovered by walking them, so a queue
                                         # cannot be declared without a way of reaching it
    # Passed to both ssh and rsync's -e. Keepalives let a dead TCP connection be detected and torn
    # down (~ServerAliveInterval * ServerAliveCountMax s) so a pull/push against a vanished node fails
    # promptly instead of hanging -- complements rsync's own --timeout (remote.RSYNC_TIMEOUT).
    ssh_opts: str = "-o BatchMode=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3"


@dataclass
class ClusterRun:
    worker: str                                      # path ON the cluster to the worker .py
    static_data: Dict[str, str] = field(default_factory=dict)  # {name: path} static data on the cluster
    # Path prefixes WITHIN results/ that hold this worker's expensive RESUME STATE (e.g.
    # ("checkpoint/",) for a worker that writes results/checkpoint/). Purely an optimisation hint for
    # in-flight reaping, and the orchestrator's only way to know it -- the layout of results/ is the
    # worker's business, not this package's.
    #
    # WHAT IT CHANGES. When a pull brings back new state, the job's staging on OTHER clusters is
    # superseded and gets reaped (see orchestrator._reap_remote_job). The question is what counts as
    # "new state":
    #   * DEFAULT (empty) -- any content change at all. Always correct, since any change does make the
    #     other copies differ from local, but pessimistic: a worker that appends to a log on every
    #     segment then looks changed on every pull, and copies whose big files are still identical --
    #     and which rsync's size+mtime quick check would have skipped for free -- get reaped anyway.
    #   * DECLARED -- only changes under these prefixes count. A pull that merely grew some logs then
    #     leaves the other copies in place, still byte-identical in the parts that cost anything.
    # Either way the reaping is CORRECT; declaring these only buys back warm caches.
    resume_paths: Tuple[str, ...] = ()
