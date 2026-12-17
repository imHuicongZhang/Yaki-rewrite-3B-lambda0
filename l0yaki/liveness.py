"""Process liveness that survives pid reuse and zombies, and the claim directory built on it.

A process is identified by (host, boot_id, pid, start_ticks): /proc/<pid>/stat field 22 is the start
time in clock ticks since boot, so a later process that reuses the pid has a different start time, and a
reboot changes boot_id.  A zombie (state Z/X) has exited: it is dead even though its pid still exists.
"""
from __future__ import annotations

import os
import socket
from pathlib import Path


def boot_id() -> str:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return "unknown"


def proc_start(pid: int) -> tuple[str, str] | None:
    """(state, start ticks) of a pid from /proc, or None if it does not exist."""
    try:
        f = Path(f"/proc/{int(pid)}/stat").read_text().rsplit(")", 1)[1].split()
        return f[0], f[19]
    except (FileNotFoundError, ProcessLookupError, IndexError, ValueError, PermissionError):
        return None


def my_identity() -> dict:
    st = proc_start(os.getpid())
    return dict(host=socket.gethostname(), boot_id=boot_id(), pid=os.getpid(), start_ticks=st[1] if st else None)


def alive(pid: int, start_ticks: str | None = None, host: str | None = None, boot: str | None = None) -> bool | None:
    """True/False for a process on THIS host (same boot); None when it cannot be judged from here."""
    if host is not None and host != socket.gethostname():
        return None
    if boot is not None and boot != "unknown" and boot != boot_id():
        return False            # recorded before a reboot of this host
    st = proc_start(pid)
    if st is None:
        return False
    state, ticks = st
    if state in ("Z", "X"):
        try:                    # our own child: reap it
            os.waitpid(int(pid), os.WNOHANG)
        except (ChildProcessError, OSError):
            pass
        return False
    if start_ticks is not None and str(start_ticks) != ticks:
        return False            # the pid now belongs to a different process
    return True


def make_claims(directory, stale_seconds):
    """Vendored kys3b.claims.ClaimDir with identity = (host, boot, pid, start time) on this host.

    Same-host claims are judged by process identity immediately (dead, zombie or reused pid => stale);
    other hosts' claims keep the vendored rules (heartbeat age, Slurm job gone)."""
    from kys3b.claims import ClaimDir

    class _C(ClaimDir):
        @staticmethod
        def identity() -> dict:
            d = ClaimDir.identity()
            me = my_identity()
            d.update(boot_id=me["boot_id"], start_ticks=me["start_ticks"])
            return d

        def _is_mine(self, meta: dict) -> bool:
            me = self.identity()
            return (meta.get("pid") == me["pid"] and meta.get("host") == me["host"]
                    and meta.get("start_ticks") == me["start_ticks"] and meta.get("boot_id") == me["boot_id"])

        def _meta_is_stale(self, meta, path=None):  # noqa: D401
            if meta and meta.get("host") == socket.gethostname() and meta.get("pid"):
                a = alive(int(meta["pid"]), meta.get("start_ticks"), meta.get("host"), meta.get("boot_id"))
                if a is False:
                    return True
                if a is True and meta.get("start_ticks") is None:
                    pass        # legacy claim without start time: fall through to the age rule
            return super()._meta_is_stale(meta, path)

    return _C(directory, stale_seconds=stale_seconds)
