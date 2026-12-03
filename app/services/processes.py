"""Safe execution of external model and media processes.

Every child process is started in its own process group and is polled while it
runs.  This gives workers a chance to observe cancellation and, importantly,
ensures that a timeout, cancellation, or unexpected exception cannot leave a
model/ffmpeg process running in the background.
"""

from __future__ import annotations

import os
import signal
import subprocess
import time
from collections.abc import Callable, Sequence
from typing import Optional


def _terminate_process(process: subprocess.Popen[str]) -> None:
    """Terminate a process and its descendants, escalating to SIGKILL."""
    # On POSIX the parent may have exited while a descendant is still alive in
    # the same process group, so do not return early just because poll() is
    # non-null.  The group kill is harmless when the group has already gone.
    if process.poll() is not None and os.name == "nt":
        return
    try:
        if os.name == "nt":
            process.terminate()
        else:
            os.killpg(process.pid, signal.SIGTERM)
    except (OSError, ProcessLookupError):
        pass
    try:
        process.wait(timeout=2)
        return
    except (OSError, subprocess.TimeoutExpired):
        pass
    try:
        if os.name == "nt":
            process.kill()
        else:
            os.killpg(process.pid, signal.SIGKILL)
    except (OSError, ProcessLookupError):
        pass
    try:
        process.wait(timeout=2)
    except (OSError, subprocess.TimeoutExpired):
        # There is no useful recovery here; the caller will still receive the
        # original cancellation/timeout/error rather than masking it.
        pass


def run_process(
    command: Sequence[str],
    *,
    timeout: float,
    cancel_check: Optional[Callable[[], None]] = None,
    heartbeat: Optional[Callable[[], None]] = None,
    heartbeat_interval: float = 2.0,
    cwd: Optional[str] = None,
) -> subprocess.CompletedProcess[str]:
    """Run *command* with cancellation-aware polling and guaranteed cleanup.

    ``communicate(timeout=...)`` is deliberately used in short intervals, so
    stdout/stderr are drained continuously and a verbose child cannot block on
    a full pipe.  Any exception from ``cancel_check`` is propagated after the
    whole process group is stopped.
    """
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    popen_kwargs: dict[str, object] = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "cwd": cwd,
    }
    if os.name == "nt":
        # CREATE_NEW_PROCESS_GROUP lets terminate/kill target the child group
        # when this code is eventually used on Windows as well.
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        popen_kwargs["start_new_session"] = True

    process: Optional[subprocess.Popen[str]] = None
    started = time.monotonic()
    last_heartbeat = started
    try:
        process = subprocess.Popen([str(part) for part in command], **popen_kwargs)
        while True:
            if cancel_check is not None:
                cancel_check()
            elapsed = time.monotonic() - started
            if elapsed >= timeout:
                raise subprocess.TimeoutExpired(list(command), timeout)
            now = time.monotonic()
            if heartbeat is not None and now - last_heartbeat >= max(0.1, heartbeat_interval):
                heartbeat()
                last_heartbeat = now
            try:
                stdout, stderr = process.communicate(timeout=min(0.5, max(0.05, timeout - elapsed)))
                return subprocess.CompletedProcess(process.args, process.returncode, stdout, stderr)
            except subprocess.TimeoutExpired:
                continue
    except BaseException:
        if process is not None:
            _terminate_process(process)
        raise


__all__ = ["run_process"]
