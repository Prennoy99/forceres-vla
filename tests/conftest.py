import os

import pytest

# MuJoCo picks its renderer when it is first imported, so choose headless rendering before that.
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])

SIM_TEST_MEMORY_GB = 6  # a simulator test needs up to 3 GB; leave room for everything else


def _available_memory_gb() -> float:
    with open("/proc/meminfo") as f:
        fields = dict(line.split(":") for line in f)
    return int(fields["MemAvailable"].split()[0]) / 1e6


def pytest_collection_modifyitems(items):
    """Skip simulator tests on a machine that they could push out of memory."""
    free = _available_memory_gb()
    if free < SIM_TEST_MEMORY_GB:
        skip = pytest.mark.skip(reason=f"needs {SIM_TEST_MEMORY_GB} GB free, found {free:.1f}")
        for item in items:
            if "sim" in item.keywords:
                item.add_marker(skip)
