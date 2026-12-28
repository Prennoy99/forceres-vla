"""The running C++ node must give the Python results, through real topics."""

import subprocess
from pathlib import Path

import numpy as np
import pytest
import rclpy
from forceres_bridge.lockstep import Lockstep, start_controller
from forceres_bridge.replay import frame_at, replay

from forceres.deploy.link import encode_step, listen
from forceres.fusion.reference import read_reference

REPO = Path("/repo")
DATA = REPO / "ros2_ws/src/forceres_controller/test/data"


@pytest.fixture(scope="module")
def ros():
    rclpy.init()
    yield
    rclpy.shutdown()


@pytest.mark.parametrize("task", ["drawer", "plate"])
def test_corrections_match_python(ros, task):
    controller = start_controller(task, DATA, REPO / "configs")
    node = Lockstep()
    try:
        node.wait_for_controller()
        logs = sorted(DATA.glob(f"{task}_*.bin"))
        assert logs
        # In a row, so each new episode has to reset the node. One log starts with a lost reading.
        for path in logs:
            worst, _ = replay(node, read_reference(path))
            assert worst["correction"] < 1e-4 and worst["position"] < 1e-6, path.stem
            assert worst["wrench"] < 1e-6, path.stem
    finally:
        node.destroy_node()
        controller.terminate()
        controller.wait(timeout=10)


def test_simulator_bridge_end_to_end(tmp_path):
    """The bridge as its own process, fed through the socket as forceres-closed-loop does it."""
    path = tmp_path / "bridge.sock"
    command = ["ros2", "run", "forceres_bridge", "sim_bridge", "--socket", str(path)]
    bridge = subprocess.Popen([*command, "--folder", str(DATA)])
    try:
        link = listen(path, 30)
        for name in ("drawer_10000", "drawer_10000_noisy", "drawer_10001"):
            log = read_reference(DATA / f"{name}.bin")
            for i in range(len(log["step"])):
                link.send(encode_step(frame_at(log, i), log["vla_action"][i], i % 10))
                reply = link.receive()
                worst = np.abs(np.array(reply["correction"]) - log["out_correction"][i]).max()
                assert worst < 1e-4, (name, i)
                assert reply["contact"] == bool(log["out_contact"][i, 0]), (name, i)
        link.close()
        assert bridge.wait(timeout=20) == 0
    finally:
        bridge.kill()
