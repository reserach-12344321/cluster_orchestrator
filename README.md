# cluster_orchestrator

Deploy arbitrary python job arrays across a collection of SLURM clusters. You give it a
directory of jobs and a set of clusters to use, and it keeps every queue topped up until all of
the jobs are done. It is meant to survive the things that actually happen on shared clusters:
wall-time limits, jobs killed for reasons you never find out, a login node that stops answering,
and the orchestrator process itself dying.

Nothing in here knows what your jobs compute. A job is a folder of files, a worker is a python
script that reads that folder, and the only signal read back is a DONE marker.

## How it works

A job array is a folder of folders. Each immediate subdirectory specifies one job, and
[initialize.py](cluster_orchestrator/initialize.py) prepares it in place, non-destructively: it
creates an empty `results/` inside each job and writes the ledger, `status.json`. Your own files
are left alone.

Once initialized, [orchestrator.py](cluster_orchestrator/orchestrator.py) drives it. Each tick:

1. apply any background `results/` pull-backs that have finished, marking those jobs done or
   putting them back to pending,
2. poll every enabled cluster's squeue, both for per-job states and for how congested each
   partition is,
3. any running job whose SLURM id has left the queue moves to `pulling` and its pull is handed
   to a background pool, so its slot frees immediately and can be backfilled on the same tick
   instead of blocking on rsync,
4. top every partition up to its queue depth with randomly chosen pending jobs,
5. unstick at most one job that has sat pending too long, either by moving it to a partition
   with a free slot or by swapping it with a differently sized job parked on a full one,
6. write `status.json` and sleep.

A job's inputs are pushed read-only and its `results/` round-trips, pushed out so a worker
resumes from its own checkpoint and pulled back when it stops. `status.json` is the single
source of truth for state and is written atomically, so re-running the orchestrator after a
crash reconciles from the ledger plus live squeue. Capacity is read from squeue rather than
from the ledger, since the queue is shared with everyone else on the machine.

## The worker contract

A worker is invoked with four arguments:

```
python <worker> <inputs_dir> <results_dir> <static_data_json> <max_seconds>
```

It reads its spec out of `inputs_dir`, reads the resolved `{name: path}` static-data map for
whichever cluster it landed on from the JSON at `static_data_json`, writes everything it
produces into `results_dir`, and calls `mark_done(results_dir)` when it has reached its target.
If `max_seconds` is positive it should checkpoint into `results_dir` and exit before the budget
runs out. The orchestrator will resubmit it and it picks up where it left off. No DONE marker
means resubmit, so a worker that dies halfway costs a resume and nothing else.
[worker_api.py](cluster_orchestrator/worker_api.py) is the whole of the contract, and it is 29
lines.

## Layout

* [cluster.py](cluster_orchestrator/cluster.py) is the orchestrator's view of the compute. A
  `Cluster` is the stable inventory of one machine, how to reach it and where to stage work, and
  knows nothing about any particular workload. Partitions come in two layers: a
  `PhysicalPartition` is one real SLURM partition, which is the thing that holds a queue and so
  the thing capacity belongs to, and a `LogicalPartition` is one way of submitting to it, spelled
  as a set of sbatch flags. Several logical partitions can point at the same physical one, which
  is how you model one queue reachable under different accounts or QOS, and they then share its
  capacity. A `ClusterRun` is the per-run overlay, the worker and static data paths that depend
  on what you are running rather than on the machine.
* [orchestrator.py](cluster_orchestrator/orchestrator.py) is the control loop above, plus the
  placement, migration and reaping policies.
* [initialize.py](cluster_orchestrator/initialize.py) scaffolds a raw array,
  [ledger.py](cluster_orchestrator/ledger.py) loads and atomically saves `status.json`.
* [resources.py](cluster_orchestrator/resources.py) is the per-job cpu / mem / gres request that
  every job carries in `inputs/resources.json`, rendered into sbatch flags at submit time. The
  cluster's `.job` file stays a pure launcher with no resource directives in it.
* [slurm.py](cluster_orchestrator/slurm.py) submits, polls and cancels over ssh.
  [remote.py](cluster_orchestrator/remote.py) is the ssh and rsync layer underneath, and it
  classifies failures, since "the cluster is unreachable" and "the command failed" have to be
  handled differently.
* [worker_api.py](cluster_orchestrator/worker_api.py) is what a worker imports.

## examples/

Two jax-free workers that implement the contract and are used by the tests.
[square_worker.py](examples/square_worker.py) reads a number and writes its square, which is the
simplest computation whose answer is trivial to check.
[counter_worker.py](examples/counter_worker.py) counts to a target, checkpointing every step and
self-exiting on a wall-time budget, so it exercises the resume path.

## tests

`python -m unittest discover cluster_orchestrator/test`

The integration tests run the real pipeline over ssh and rsync to localhost against a
single-node SLURM, with the demo workers standing in for real compute. To get that SLURM, on a
Debian or Ubuntu box:

```
sudo bash cluster_orchestrator/test/setup_local_slurm.sh
```

It installs slurm and munge, reads the machine's own cpu, memory and gpu, and writes one node
with a `debug` partition and a `short` one capped at ten minutes, which is what the tests that
exercise wall-time checkpointing need. It is idempotent. The tests also need an sshd you can key
into as yourself, since they reach the local SLURM over `ssh localhost` exactly as they would a
real cluster.

`LocalSlurmTest` skips rather than fails when SLURM or ssh is missing, so the suite still runs
without any of this, it just does less. The multi-cluster tests build several `Cluster` objects
that all ssh to the same local SLURM under different names.

The launcher the tests submit, `local_python.job`, is a template. Nothing in it names a checkout
or an interpreter: `_orch_test_util` fills those in at test time from the location of the repo
and from whichever python is running the suite.
