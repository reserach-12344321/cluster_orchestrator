"""A tiny, jax-free demo/test worker exercising the full worker contract.

Reads inputs/config.json = {"target": N, "sleep": s}, counts from 0 up to N (sleeping `s` per step),
CHECKPOINTING its counter into results/counter.json every step so it is resumable, and calls
worker_api.mark_done when it reaches N. If a wall-time budget (max_seconds) is given it self-exits
before the budget elapses -- the orchestrator resubmits it and it resumes from results/counter.json.

It also records the static-data map it was handed into results/static_seen.json, so tests can prove
the {name: path} plumbing arrived intact.

Invoked as:  python counter_worker.py <inputs_dir> <results_dir> <static_data_json> <max_seconds>
"""
from __future__ import annotations

import os
import sys
import json
import time

from cluster_orchestrator import worker_api


def main() -> None:
    inputs_dir, results_dir, static_data_json, max_seconds = sys.argv[1:5]
    max_seconds = float(max_seconds)
    budget = max_seconds if max_seconds > 0 else None

    with open(os.path.join(inputs_dir, "config.json")) as f:
        cfg = json.load(f)
    target = int(cfg["target"])
    sleep_s = float(cfg.get("sleep", 0.05))

    os.makedirs(results_dir, exist_ok=True)
    # Record the resolved static-data map (proof the plumbing works).
    with open(static_data_json) as f:
        static = json.load(f)
    with open(os.path.join(results_dir, "static_seen.json"), "w") as f:
        json.dump(static, f)

    ckpt = os.path.join(results_dir, "counter.json")
    if os.path.exists(ckpt):
        with open(ckpt) as f:
            count = json.load(f)["count"]
    else:
        count = 0

    if count >= target:
        worker_api.mark_done(results_dir)
        print(f"counter_worker: already complete at {count}")
        return

    print(f"counter_worker: start={count} target={target} sleep={sleep_s} budget={budget}")
    t0 = time.time()
    while count < target:
        count += 1
        time.sleep(sleep_s)
        tmp = ckpt + ".tmp"                       # atomic checkpoint every step
        with open(tmp, "w") as f:
            json.dump({"count": count}, f)
        os.replace(tmp, ckpt)
        if budget is not None and time.time() - t0 > budget:
            print(f"counter_worker: budget hit at {count}/{target} -- exiting to resume next allocation")
            return

    worker_api.mark_done(results_dir)
    print(f"counter_worker: COMPLETE at {count}")


if __name__ == "__main__":
    main()
