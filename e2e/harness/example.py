"""Run an example (a script under `getting_started/examples`) as the agent under test.

The example runs unchanged, as a user would run it: `python <example>`, in its
own process, reading `getting_started/examples/.env` itself. pytest captures its
output and shows it under "Captured stdout/stderr" when a test fails.
"""

from __future__ import annotations

import socket
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _listening(port: int) -> bool:
    # "localhost" tries both ::1 and 127.0.0.1, so an IPv6-only server is found too.
    try:
        with socket.create_connection(("localhost", port), timeout=1):
            return True
    except OSError:
        return False


class ExampleServer:
    """One example script, given by its path from the repo root.

    `port` is where the example listens: `TWILIO_SERVER_PORT`, or 8000, as
    `TACServerConfig.from_env()` decides it.
    """

    def __init__(self, example: str, port: int) -> None:
        self.path = REPO_ROOT / example
        self.port = port
        self._process: subprocess.Popen[bytes] | None = None

    def start(self, timeout: float = 30.0) -> None:
        if not self.path.is_file():
            raise RuntimeError(f"Example not found: {self.path}")
        if _listening(self.port):
            raise RuntimeError(f"Port {self.port} is already in use; stop whatever holds it.")
        self._process = subprocess.Popen([sys.executable, str(self.path)], cwd=REPO_ROOT)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                raise RuntimeError(
                    f"{self.path.name} exited with code {self._process.returncode} before "
                    "serving; see its output under 'Captured stdout/stderr' below."
                )
            if _listening(self.port):
                return
            time.sleep(0.2)
        self.stop()
        raise RuntimeError(f"{self.path.name} did not listen on port {self.port} in {timeout:.0f}s")

    def stop(self) -> None:
        if self._process is not None and self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
        self._process = None
