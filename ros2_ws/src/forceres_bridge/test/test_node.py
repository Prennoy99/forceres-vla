"""The running C++ node must give the Python results, through real topics."""

from pathlib import Path

import pytest
import rclpy
from forceres_bridge.lockstep import Lockstep, start_controller
from forceres_bridge.replay import replay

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
