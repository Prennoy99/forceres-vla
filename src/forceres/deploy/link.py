"""The connection between the simulator process and the ROS 2 container (D-040).

The simulator and the VLA run in the project's Python environment, the bridge node and the C++
controller in the container. They exchange one JSON line per control step over a Unix socket in the
repository folder, which the container mounts. JSON keeps float64 values exactly.
"""

from __future__ import annotations

import json
import socket
import time
from pathlib import Path

import numpy as np

from forceres.sensors.models import SensorFrame


def encode_step(frame: SensorFrame, vla_action: np.ndarray, chunk_phase: int) -> dict:
    values = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in vars(frame).items()}
    return {"frame": values, "vla_action": vla_action.tolist(), "chunk_phase": chunk_phase}


def decode_step(message: dict) -> tuple[SensorFrame, np.ndarray, int]:
    values = {k: np.array(v) if isinstance(v, list) else v for k, v in message["frame"].items()}
    action = np.array(message["vla_action"], dtype=np.float32)
    return SensorFrame(**values), action, message["chunk_phase"]


class Link:
    """One JSON object per line, in both directions."""

    def __init__(self, connection: socket.socket) -> None:
        self.connection = connection
        self.file = connection.makefile("rwb")

    def send(self, message: dict) -> None:
        self.file.write(json.dumps(message).encode() + b"\n")
        self.file.flush()

    def receive(self) -> dict | None:
        """None once the other side has closed the connection."""
        line = self.file.readline()
        return json.loads(line) if line else None

    def close(self) -> None:
        self.file.close()
        self.connection.close()


def listen(path: Path, timeout_s: float = 300.0) -> Link:
    """The simulator's side: wait for the bridge. The socket file is gone again afterwards."""
    with socket.socket(socket.AF_UNIX) as server:
        server.bind(str(path))
        try:
            path.chmod(0o600)
            server.listen(1)
            server.settimeout(timeout_s)
            connection, _ = server.accept()
        finally:
            path.unlink()
    connection.settimeout(60.0)
    return Link(connection)


def connect(path: Path, timeout_s: float = 300.0) -> Link:
    """The bridge's side: wait until the simulator listens."""
    end = time.monotonic() + timeout_s
    while True:
        connection = socket.socket(socket.AF_UNIX)
        try:
            connection.connect(str(path))
            return Link(connection)
        except (FileNotFoundError, ConnectionRefusedError):
            connection.close()
            if time.monotonic() > end:
                raise TimeoutError(f"nothing listens on {path}") from None
            time.sleep(0.2)
