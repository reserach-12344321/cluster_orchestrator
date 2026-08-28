"""Thin ssh + rsync wrappers for talking to a Cluster over its ssh_host."""
from __future__ import annotations

import os
import re
import shlex
import subprocess

from cluster_orchestrator.cluster import Cluster

# rsync's --timeout is an I/O *stall* timeout, not a total-duration cap: it aborts only when no data
# has moved for this many seconds. That is what we want when per-job results/ sizes vary widely -- a
# genuinely large pull keeps transferring and is never killed, while a hung connection (no bytes for
# RSYNC_TIMEOUT s) dies and is retried. Pair it with ssh keepalives (Cluster.ssh_opts) so a dead TCP
# connection is torn down even if rsync's own timer doesn't fire.
RSYNC_TIMEOUT = 120

# rsync's delta algorithm (a rolling checksum + MD5 pass over BOTH copies of a file) buys nothing on
# this workload and costs a great deal. Every large file we move is a training checkpoint --
# model.eqx / opt_state.eqx -- whose every byte changes between allocations, so the block-match search
# finds no matches and the whole file is sent anyway, after both ends have scanned it end to end.
#
# That scan is the binding constraint, not the network. One cluster's login node caps a user's ENTIRE
# session at 1.0 CPU (/sys/fs/cgroup/user.slice/user-*.slice/cpu.max = "100000 100000"; ~70% of
# scheduling periods throttled), shared by every rsync, sshd and squeue we run there. Plain ssh is
# cheap (AES-NI) and streams at ~40 MB/s; the checksum pass is what saturates the core. Measured
# against a 439 MB checkpoint pulled from that cluster onto a destination differing in every byte:
#     delta (no flag)        18.7 MB/s
#     --whole-file           32.6 MB/s
#     no destination at all  35.0 MB/s   <- the ceiling for one ssh stream through that login node
# The production streams sat at 12 MB/s with two of them sharing the one core.
#
# THE COST, deliberately accepted: --whole-file disables the delta matching that makes --partial a
# RESUME. Today an interrupted transfer retries by matching the partial prefix and sending only the
# tail; with this on, the retry re-sends from byte 0. It is bounded by the transfer being ~2.8x
# shorter (a top-rung 11 GB pull: ~15.5 min -> ~5.6 min), which shrinks the window an interruption
# can strike in by about as much. Set this False to restore delta if interrupted transfers ever prove
# frequent enough to pay for the checksum pass.
#
# DO NOT reach for --append / --append-verify as a way to keep resume as well: rsync SKIPS a file
# whose receiver-side size is >= the sender's, and consecutive checkpoints have identical sizes with
# entirely different contents -- so a changed checkpoint would be silently skipped and stale weights
# kept, with no error raised.
WHOLE_FILE = True

# Seconds for the liveness probe (`reachable`) -- a trivial `ssh host true`. Short: it only has to
# open a session, and it runs on the failure path where we're already deciding whether a host is up.
REACHABILITY_TIMEOUT = 30

# rsync exit codes that mean the transport itself failed (connection lost / stalled / never opened),
# NOT that a remote command ran and rejected the request. We map these to UnreachableError so a slow
# or dropped network is treated as transient, never mistaken for a "the host answered, but the
# operation is broken" failure. 5: error starting client-server protocol; 10: socket I/O error; 12:
# protocol data-stream error (usually the ssh channel died); 30/35: data / daemon timeout; 255: ssh's
# own connection-failure code, passed through.
RSYNC_TRANSPORT_CODES = {5, 10, 12, 30, 35, 255}


class RemoteError(RuntimeError):
    """Base for any failure of a command against a cluster over ssh/rsync. Distinct from a normal
    RuntimeError so the orchestrator can catch transport trouble without crashing the whole run.

    The orchestrator reacts to the two SUBCLASSES differently -- see UnreachableError (transient,
    leave jobs in place) vs. RemoteCommandError (host answered, the operation is broken)."""


class UnreachableError(RemoteError):
    """We could not reach the cluster: ssh could not be spawned, the session timed out, or the
    connection dropped/stalled (ssh exit 255, or an rsync transport exit code). Treated as TRANSIENT
    -- the orchestrator leaves the cluster's jobs in place and retries on a later tick, because we
    have no fresh state and the network is probably just blipping."""


class RemoteCommandError(RemoteError):
    """We reached the cluster over ssh, but the remote command exited nonzero for its own reason (any
    ssh exit code but 255; a non-transport rsync exit against a host we can still probe) -- e.g. the
    staging dir was deleted, a path is missing, or the FS is full. NOT a reachability problem: the
    host answered, the *operation* is broken, so retrying the identical command will keep failing.
    The orchestrator abandons + requeues a job after enough consecutive such failures."""


def _ssh_argv(cluster: Cluster) -> list[str]:
    return ["ssh"] + shlex.split(cluster.ssh_opts) + [cluster.ssh_host]


def _rsync_e(cluster: Cluster) -> str:
    return "ssh " + cluster.ssh_opts


def run(cluster: Cluster, cmd: str, check: bool = True, timeout: int = 300,
        input: str | None = None) -> tuple[int, str, str]:
    """Run a shell command on the cluster's login node. Returns (rc, stdout, stderr).

    On failure raises the specific RemoteError subclass so the orchestrator can tell "couldn't reach
    the host" from "reached it, the command failed": an UnreachableError if the ssh transport itself
    fails (timeout / cannot spawn ssh, or ssh's own connection-failure exit code 255), otherwise --
    when check=True and the remote command exits nonzero for any other reason -- a RemoteCommandError."""
    try:
        r = subprocess.run(_ssh_argv(cluster) + [cmd], capture_output=True, text=True,
                           timeout=timeout, input=input)
    except (subprocess.TimeoutExpired, OSError) as e:
        raise UnreachableError(f"[{cluster.name}] ssh {cmd!r} could not run: {e}") from e
    if check and r.returncode != 0:
        # ssh returns 255 for its OWN errors (couldn't connect, connection lost); any other nonzero
        # code is the remote command having run and failed -> the host is reachable, the op is broken.
        err = UnreachableError if r.returncode == 255 else RemoteCommandError
        raise err(f"[{cluster.name}] ssh {cmd!r} failed (rc={r.returncode}): {r.stderr.strip()}")
    return r.returncode, r.stdout, r.stderr


def reachable(cluster: Cluster) -> bool:
    """Can we open an ssh session to the cluster and run a trivial command right now? A cheap liveness
    probe used to disambiguate a non-transport rsync failure (host up, operation broken) from an ssh
    outage. True unless ssh itself can't connect."""
    try:
        run(cluster, "true", timeout=REACHABILITY_TIMEOUT)
    except UnreachableError:
        return False
    except RemoteCommandError:
        pass                    # ssh connected but `true` somehow failed -> still reachable
    return True


def put_file(cluster: Cluster, remote_path: str, content: str) -> None:
    """Write `content` to a file on the cluster (creating parent dirs)."""
    d = os.path.dirname(remote_path)
    run(cluster, f"mkdir -p {shlex.quote(d)} && cat > {shlex.quote(remote_path)}", input=content)


def _rsync_flags(cluster: Cluster) -> list[str]:
    """The rsync invocation every transfer shares: archive mode, keep partials, the stall timeout, the
    delta bypass (see WHOLE_FILE) and the ssh command. Option ORDER is not significant to rsync, so a
    caller needing more (push's --delete) just concatenates."""
    argv = ["rsync", "-a", "--partial", f"--timeout={RSYNC_TIMEOUT}"]
    if WHOLE_FILE:
        argv.append("--whole-file")
    return argv + ["-e", _rsync_e(cluster)]


ITEMIZE_RE = re.compile(r"^[<>ch][fLDS]\S{9} (.+)$")


def changed_paths(itemize_output: str) -> list[str]:
    """Relative paths whose CONTENT was transferred, parsed from `rsync --itemize-changes` output.

    rsync itemizes one line per entry it touched, as an 11-character change string then the path.
    We keep only lines whose FIRST character is an actual update type -- `>` (received), `<` (sent),
    `c` (created locally), `h` (hard-linked) -- and drop the ones that begin with `.`, which mean the
    file was already up to date and only its ATTRIBUTES (mtime/permissions) were adjusted. An
    attribute touch moves no data and must not be read as the file having changed.

    DIRECTORY entries (second character `d`) are excluded outright. Creating a directory moves no
    data, and returning it would be an active trap for the caller this exists for: a prefix test like
    `startswith("checkpoint/")` would match the bare `cd+++++++++ checkpoint/` mkdir line and report a
    checkpoint change where nothing was transferred. Any file inside is itemized on its own line, so
    dropping the directory loses nothing."""
    return [m.group(1) for m in (ITEMIZE_RE.match(l) for l in itemize_output.splitlines()) if m]


def push(cluster: Cluster, local_dir: str, remote_dir: str, exclude: list[str] | None = None) -> None:
    """Mirror local_dir -> cluster:remote_dir (rsync --delete, so the remote is a clean checkout).
    `exclude` is a list of rsync --exclude patterns (e.g. ["results"] to push inputs only)."""
    run(cluster, f"mkdir -p {shlex.quote(remote_dir)}")
    argv = _rsync_flags(cluster) + ["--delete"]
    for pat in (exclude or []):
        argv += ["--exclude", pat]
    argv += [local_dir.rstrip("/") + "/", f"{cluster.ssh_host}:{remote_dir}/"]
    _rsync(cluster, argv)


def pull(cluster: Cluster, remote_dir: str, local_dir: str) -> list[str]:
    """Copy cluster:remote_dir -> local_dir (additive; brings back the latest results).

    Returns the RELATIVE PATHS whose CONTENT this pull actually brought over (see
    :func:`changed_paths`) -- [] when the remote was already byte-identical to the local copy. The
    orchestrator uses that to decide whether the job's staging on OTHER clusters is now stale: a
    checkpoint that did not move leaves those copies still exactly equal to local, hence still free
    to push to, so they are worth keeping rather than reaping."""
    os.makedirs(local_dir, exist_ok=True)
    out = _rsync(cluster, _rsync_flags(cluster) + ["--itemize-changes"]
                 + [f"{cluster.ssh_host}:{remote_dir.rstrip('/')}/", local_dir.rstrip("/") + "/"])
    return changed_paths(out)


def _rsync(cluster: Cluster, argv: list[str]) -> str:
    """Run an rsync argv, returning its stdout, and raising the right RemoteError subclass on failure
    so the orchestrator can tell a transport problem from a broken operation:

      * couldn't spawn rsync, or a transport/timeout exit code (RSYNC_TRANSPORT_CODES) -> the
        connection never opened / dropped / stalled -> UnreachableError (transient).
      * any other nonzero exit -> rsync ran on the host and rejected the request (e.g. the source
        dir is gone). Confirm with a liveness probe: if we truly can't reach the host after all it's
        UnreachableError; otherwise the host is up and the op is genuinely broken -> RemoteCommandError."""
    try:
        r = subprocess.run(argv, capture_output=True, text=True)
    except OSError as e:
        raise UnreachableError(f"[{cluster.name}] rsync could not run: {e}") from e
    if r.returncode == 0:
        return r.stdout
    msg = f"[{cluster.name}] rsync failed (rc={r.returncode}): {r.stderr.strip()}"
    if r.returncode in RSYNC_TRANSPORT_CODES or not reachable(cluster):
        raise UnreachableError(msg)
    raise RemoteCommandError(msg)
