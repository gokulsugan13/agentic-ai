"""Isolated Python code-execution sandbox (no network, confined to mounted workdir) (Challenge 10)."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

_SANDBOX_BOOTSTRAP = r'''
import builtins, os, pathlib, socket

_ALLOWED_ROOT = pathlib.Path(os.environ["DESK_SANDBOX_WORKDIR"]).resolve()
_REAL_OPEN = builtins.open

def _is_allowed(p):
    try:
        rp = pathlib.Path(p).resolve()
        return rp == _ALLOWED_ROOT or _ALLOWED_ROOT in rp.parents
    except Exception:
        return False

def _guarded_open(file, mode="r", *args, **kwargs):
    # Allow Python stdlib / site-packages reads only if needed? No: enforce strict workdir for user open()
    if isinstance(file, (str, bytes, os.PathLike)):
        if not _is_allowed(file):
            raise PermissionError(f"Sandbox denied file access outside mounted workdir: {file}")
    return _REAL_OPEN(file, mode, *args, **kwargs)

def _no_network(*args, **kwargs):
    raise PermissionError("Sandbox denied network access (no-network policy).")

class _BlockedSocket(socket.socket):
    def __init__(self, *args, **kwargs):
        raise PermissionError("Sandbox denied network access (no-network policy).")

builtins.open = _guarded_open
socket.socket = _BlockedSocket
socket.create_connection = _no_network
socket.getaddrinfo = _no_network

user_code = os.environ["DESK_SANDBOX_CODE"]
exec(compile(user_code, "<sandbox>", "exec"), {"__name__": "__main__"})
'''


def run_sandboxed_python(
    code: str,
    mounted_workdir: Path,
    *,
    timeout_seconds: float = 10.0,
) -> dict[str, Any]:
    """Execute Python code in an isolated subprocess with network disabled and filesystem confined to mounted_workdir."""
    workdir = mounted_workdir.resolve()
    if not workdir.is_dir():
        return {"ok": False, "error": f"Mounted workdir does not exist: {workdir}"}

    with tempfile.TemporaryDirectory() as fake_home:
        clean_env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": fake_home,
            "PYTHONDONTWRITEBYTECODE": "1",
            "DESK_SANDBOX_WORKDIR": str(workdir),
            "DESK_SANDBOX_CODE": code,
        }
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", _SANDBOX_BOOTSTRAP],
                cwd=str(workdir),
                env=clean_env,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
            )
            return {
                "ok": proc.returncode == 0,
                "returncode": proc.returncode,
                "stdout": proc.stdout[:4000],
                "stderr": proc.stderr[:4000],
            }
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": f"Sandbox execution timed out after {timeout_seconds}s"}
