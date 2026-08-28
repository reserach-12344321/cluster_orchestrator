"""A minimal compute worker: read a number, write its square. Used by the basic end-to-end test.

Reads inputs/config.json = {"x": n}, computes n*n, writes results/output.json = {"x": n,
"result": n*n}, and calls worker_api.mark_done. This is the simplest possible "real computation"
whose answer is trivial to check independently.

Invoked as:  python square_worker.py <inputs_dir> <results_dir> <static_data_json> <max_seconds>
"""
from __future__ import annotations

import os
import sys
import json

from cluster_orchestrator import worker_api


def main() -> None:
    inputs_dir, results_dir, static_data_json, _max_seconds = sys.argv[1:5]

    with open(os.path.join(inputs_dir, "config.json")) as f:
        cfg = json.load(f)
    x = cfg["x"]
    result = x * x

    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, "output.json"), "w") as f:
        json.dump({"x": x, "result": result}, f)

    worker_api.mark_done(results_dir)
    print(f"square_worker: {x}^2 = {result}")


if __name__ == "__main__":
    main()
