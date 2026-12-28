"""Connects the running simulator to the C++ node (D-040).

  ros2 run forceres_bridge sim_bridge --folder outputs/deploy/drawer

The simulator side is `forceres-closed-loop`, outside the container. It sends the modelled sensor
readings and the VLA action of each control step. This node publishes them, waits for the
correction and sends it back. It ends when the simulator closes the connection.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import rclpy

from forceres.deploy.link import Link, connect, decode_step
from forceres_bridge.lockstep import Lockstep, start_controller

REPO = Path("/repo")


def serve(link: Link, node: Lockstep) -> int:
    """Answer until the simulator closes the connection. Returns the number of steps."""
    steps = 0
    while (message := link.receive()) is not None:
        correction = node.step(*decode_step(message))
        link.send(
            {
                "correction": correction.tolist(),
                "position": [float(v) for v in node.state.position],
                "contact": bool(node.state.contact),
                "compute_us": float(node.residual.compute_us),
            }
        )
        steps += 1
    return steps


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--task", default="drawer")
    p.add_argument("--folder", type=Path, default=Path("outputs/deploy/drawer"))
    p.add_argument("--socket", type=Path, default=Path("outputs/bridge.sock"))
    args = p.parse_args()

    link = connect(REPO / args.socket)
    rclpy.init()
    controller = start_controller(args.task, REPO / args.folder, REPO / "configs")
    try:
        node = Lockstep()
        node.wait_for_controller()
        print(f"{serve(link, node)} steps served")
    finally:
        link.close()
        controller.terminate()
        controller.wait(timeout=10)


if __name__ == "__main__":
    main()
