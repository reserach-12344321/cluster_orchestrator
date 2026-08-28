"""Submit / poll / cancel SLURM jobs on a Cluster over ssh."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from cluster_orchestrator.cluster import Cluster, LogicalPartition
from cluster_orchestrator.remote import run

# squeue states that mean the job still holds (or will hold) the allocation.
ACTIVE_STATES = {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "RESIZING", "SUSPENDED", "REQUEUED"}


@dataclass
class Squeue:
    """One cluster's live queue, as `poll` reports it -- two views of the same snapshot.

    `states` answers "what is MY job 12345 doing?" and drives every per-job decision (has it left the
    queue, has it started, how long has it been pending).

    `pending`/`inflight` answer "how congested is this PARTITION?", counted over every job the poll
    returned -- this run's, other orchestrator instances', and anything submitted by hand. They are
    keyed by SLURM's own partition name, which is all squeue knows: two entitlements over one queue
    are indistinguishable here, since what separates them lives in account/qos flags rather than in
    the partition field. That is precisely why capacity is a property of the PhysicalPartition.
    """
    states: dict[str, str] = field(default_factory=dict)        # {slurm_job_id: STATE}
    pending: Counter = field(default_factory=Counter)           # {slurm partition: n PENDING}
    inflight: Counter = field(default_factory=Counter)          # {slurm partition: n in ACTIVE_STATES}


def submit(cluster: Cluster, partition: LogicalPartition, worker: str, inputs_dir: str,
           results_dir: str, static_data_json: str, max_seconds: float,
           resource_args: list[str] | None = None) -> str:
    """sbatch the cluster's generic launcher .job, which runs
    `python <worker> <inputs_dir> <results_dir> <static_data_json> <max_seconds>`.

    Resource requests come from the job's per-job `resource_args` (Resources.to_sbatch_args()) and any
    lane-level `partition.sbatch_args`, not the .job file. Per-job resource flags go LAST so they
    override any lane-level defaults (sbatch honors the last occurrence). Returns the job id.

    `-p` takes `partition.sbatch_partition` -- its physical partition's `slurm_name`. Several logical
    partitions may submit to one SLURM partition under different flags, and only SLURM's name goes on
    the command line."""
    log = f"{cluster.experiment_dir}/slurm_logs"
    run(cluster, f"mkdir -p {log}")
    extra = " ".join(partition.sbatch_args + list(resource_args or []))
    cmd = (f"sbatch --parsable -p {partition.sbatch_partition} {extra} --output={log}/%j.out "
           f"{cluster.job_file} {worker} {inputs_dir} {results_dir} {static_data_json} {max_seconds}")
    _, out, _ = run(cluster, cmd)
    return out.strip().split(";")[0]   # --parsable -> "jobid" (or "jobid;clustername")


def poll(cluster: Cluster) -> Squeue:
    """One `squeue` call for this user, projected into both views a tick needs (see Squeue).

    `%P` is what makes the per-partition counts possible: without it we could only ever count jobs we
    could find in our own ledger, which is no bound at all on a queue several orchestrators share."""
    _, out, _ = run(cluster, 'squeue -h -o "%i %T %P" -u "$USER"')
    sq = Squeue()
    for line in out.splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        job_id, state = parts[0], parts[1]
        sq.states[job_id] = state
        if len(parts) < 3:              # no partition reported -- still a usable per-job state
            continue
        partition = parts[2]
        if state == "PENDING":
            sq.pending[partition] += 1
        if state in ACTIVE_STATES:
            sq.inflight[partition] += 1
    return sq


def states(cluster: Cluster) -> dict[str, str]:
    """{slurm_job_id: STATE} for this user's jobs currently known to the controller."""
    return poll(cluster).states


def cancel(cluster: Cluster, job_id: str) -> None:
    run(cluster, f"scancel {job_id}", check=False)
