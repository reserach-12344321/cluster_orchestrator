"""Per-job SLURM resource requests.

Every job carries a serialized `Resources` in its inputs (inputs/resources.json). At submit time the
orchestrator loads it and turns it into sbatch flags, so each job can ask for exactly the cpus / mem
/ gres it needs -- the cluster's .job file stays a pure launcher with no resource directives baked in.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

RESOURCES_FILE = "resources.json"


@dataclass
class Gres:
    name: str          # e.g. "gpu"
    count: int         # e.g. 1

    def to_flag(self) -> str:
        return f"{self.name}:{self.count}"


@dataclass
class Resources:
    n_cpus: int = 1
    mem: str | None = None       # SLURM --mem value, e.g. "48G" / "4000M"; None -> cluster default
    gres: Gres | None = None     # generic resource, e.g. Gres("gpu", 1); None -> no --gres

    def to_sbatch_args(self) -> list[str]:
        """The sbatch flags for this request (appended after any partition-level flags)."""
        args = [f"--cpus-per-task={self.n_cpus}"]
        if self.mem is not None:
            args.append(f"--mem={self.mem}")
        if self.gres is not None:
            args.append(f"--gres={self.gres.to_flag()}")
        return args

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_cpus": self.n_cpus,
            "mem": self.mem,
            "gres": None if self.gres is None else {"name": self.gres.name, "count": self.gres.count},
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Resources":
        g = d.get("gres")
        return cls(
            n_cpus=d["n_cpus"],
            mem=d.get("mem"),
            gres=None if not g else Gres(name=g["name"], count=g["count"]),
        )

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "Resources":
        with open(path) as f:
            return cls.from_dict(json.load(f))
