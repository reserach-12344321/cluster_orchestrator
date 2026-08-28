"""The tiny contract a worker uses to talk back to the orchestrator.

A worker is invoked as:  python <worker> <inputs_dir> <results_dir> <static_data_json> <max_seconds>

  * it reads its job spec from `inputs_dir` (read-only; whatever the user put in the job folder),
  * reads the resolved {name: path} static-data map for the cluster it landed on from the JSON file
    at `static_data_json` (a plain `json.load` -- the worker owns that),
  * writes ALL of its output (including any resumable checkpoint) into `results_dir`, and
  * calls `mark_done(results_dir)` when the job has reached its target.

`results_dir` round-trips to the orchestrator: it is pushed out (so a worker resumes from its own
checkpoint) and pulled back. If `max_seconds > 0` the worker should checkpoint into `results_dir`
and self-exit before the budget elapses; the orchestrator will resubmit it and it resumes. The only
signal the orchestrator reads back is the DONE marker -- no DONE means "resubmit".
"""
import os

DONE_MARKER = "DONE"


def mark_done(results_dir: str) -> None:
    """Signal the orchestrator that this job is COMPLETE (drops results_dir/DONE)."""
    os.makedirs(results_dir, exist_ok=True)
    open(os.path.join(results_dir, DONE_MARKER), "w").close()


def is_done(results_dir: str) -> bool:
    """True iff the job wrote its DONE marker into results_dir."""
    return os.path.exists(os.path.join(results_dir, DONE_MARKER))
