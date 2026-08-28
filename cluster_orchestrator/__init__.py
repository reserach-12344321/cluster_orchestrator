"""cluster_orchestrator: deploy arbitrary python job arrays across a collection of SLURM clusters.

A job array is a folder of folders (one subdir per job). `initialize_job_array` scaffolds it, then
`orchestrate` drives it to completion across `Cluster`s, each carrying a per-run `ClusterRun` overlay
(worker + static data). Workers use `worker_api` to signal completion. See README.md.
"""
from cluster_orchestrator.cluster import (Cluster, PhysicalPartition, LogicalPartition, ClusterRun)
from cluster_orchestrator.resources import Resources, Gres
from cluster_orchestrator.initialize import initialize_job_array
from cluster_orchestrator.orchestrator import orchestrate, tick
from cluster_orchestrator.ledger import load_status, save_status
from cluster_orchestrator import worker_api

__all__ = ["Cluster", "PhysicalPartition", "LogicalPartition", "ClusterRun", "Resources", "Gres",
           "initialize_job_array", "orchestrate", "tick", "load_status", "save_status", "worker_api"]
