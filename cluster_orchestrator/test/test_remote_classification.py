"""Unit tests for remote.py's failure classification -- the split that makes unreachability
fine-grained: does a given ssh/rsync failure mean "couldn't reach the host" (UnreachableError,
transient) or "reached it, the command failed" (RemoteCommandError, abandon-worthy)?

Pure + fast: no SLURM, no real ssh. We patch `subprocess.run` to fake each failure mode and assert
the exception TYPE. Run: python -m unittest cluster_orchestrator.test.test_remote_classification
"""
from __future__ import annotations

import subprocess
import unittest
from unittest import mock

from cluster_orchestrator import remote
from cluster_orchestrator.cluster import Cluster
from cluster_orchestrator.remote import RemoteError, UnreachableError, RemoteCommandError


def _cluster() -> Cluster:
    return Cluster(name="c", ssh_host="nowhere", experiment_dir="/x", job_file="/x.job", partitions=[])


def _completed(rc: int, stderr: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=[], returncode=rc, stdout="", stderr=stderr)


class RunClassificationTest(unittest.TestCase):
    """remote.run: transport failure vs. remote-command failure."""

    def test_timeout_is_unreachable(self) -> None:
        with mock.patch.object(subprocess, "run", side_effect=subprocess.TimeoutExpired("ssh", 1)):
            with self.assertRaises(UnreachableError):
                remote.run(_cluster(), "true")

    def test_oserror_is_unreachable(self) -> None:
        with mock.patch.object(subprocess, "run", side_effect=OSError("no ssh binary")):
            with self.assertRaises(UnreachableError):
                remote.run(_cluster(), "true")

    def test_ssh_255_is_unreachable(self) -> None:
        # ssh's own connection-failure exit code.
        with mock.patch.object(subprocess, "run", return_value=_completed(255, "Connection refused")):
            with self.assertRaises(UnreachableError):
                remote.run(_cluster(), "true")

    def test_other_nonzero_is_command_error(self) -> None:
        # ssh connected; the remote command ran and exited nonzero -> reachable, op broken.
        with mock.patch.object(subprocess, "run", return_value=_completed(1, "No such file")):
            with self.assertRaises(RemoteCommandError):
                remote.run(_cluster(), "cat /gone")

    def test_both_subclasses_are_remote_errors(self) -> None:
        # Every existing `except remote.RemoteError` must still catch both, so callers that don't care
        # about the distinction (poll, reap) are unchanged.
        self.assertTrue(issubclass(UnreachableError, RemoteError))
        self.assertTrue(issubclass(RemoteCommandError, RemoteError))

    def test_check_false_does_not_raise_on_nonzero(self) -> None:
        with mock.patch.object(subprocess, "run", return_value=_completed(1, "nope")):
            rc, _, _ = remote.run(_cluster(), "false", check=False)
        self.assertEqual(rc, 1)


class RsyncClassificationTest(unittest.TestCase):
    """remote._rsync (exercised via push/pull): transport codes vs. a reachability probe."""

    def test_oserror_is_unreachable(self) -> None:
        with mock.patch.object(subprocess, "run", side_effect=OSError("no rsync binary")):
            with self.assertRaises(UnreachableError):
                remote.pull(_cluster(), "/remote", "/tmp/local_rsync_test")

    def test_transport_exit_code_is_unreachable_without_probing(self) -> None:
        # A transport/timeout rsync code (30 = data timeout) is unreachable directly -- no probe, so a
        # stalled network is never mistaken for "reachable" if it happens to recover a moment later.
        with mock.patch.object(subprocess, "run", return_value=_completed(30, "timeout")) as sr:
            with mock.patch.object(remote, "reachable", return_value=True) as probe:
                with self.assertRaises(UnreachableError):
                    remote.pull(_cluster(), "/remote", "/tmp/local_rsync_test")
        probe.assert_not_called()
        # exactly one subprocess call: the rsync itself, no probe.
        self.assertEqual(sr.call_count, 1)

    def test_file_error_with_host_reachable_is_command_error(self) -> None:
        # Non-transport code (23 = partial transfer / source vanished) + host answers the probe ->
        # the "job files were deleted" case: reachable, op broken.
        with mock.patch.object(subprocess, "run", return_value=_completed(23, "No such file or directory")):
            with mock.patch.object(remote, "reachable", return_value=True):
                with self.assertRaises(RemoteCommandError):
                    remote.pull(_cluster(), "/remote", "/tmp/local_rsync_test")

    def test_file_error_with_host_unreachable_is_unreachable(self) -> None:
        # Same non-transport code, but the probe can't reach the host -> it was a reachability problem
        # after all, so we stay conservative and call it unreachable.
        with mock.patch.object(subprocess, "run", return_value=_completed(23, "closed")):
            with mock.patch.object(remote, "reachable", return_value=False):
                with self.assertRaises(UnreachableError):
                    remote.pull(_cluster(), "/remote", "/tmp/local_rsync_test")


if __name__ == "__main__":
    unittest.main()
