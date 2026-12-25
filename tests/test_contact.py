"""The contact recorder must not keep an old simulator in memory."""

import gc
import weakref
from types import SimpleNamespace

from forceres.envs.contact import ContactForceRecorder


class FakeSim:
    def __init__(self) -> None:
        geoms = [SimpleNamespace(name=n) for n in ("table", "robot0_link", "gripper0_finger")]
        self.model = SimpleNamespace(
            _model=SimpleNamespace(ngeom=len(geoms), geom=lambda i: geoms[i])
        )
        self.data = SimpleNamespace(_data=SimpleNamespace(ncon=0))
        self.steps = 0

    def step(self) -> None:
        self.steps += 1


def test_records_every_substep_until_released():
    sim = FakeSim()
    recorder = ContactForceRecorder(sim)
    sim.step()
    sim.step()
    assert sim.steps == 2 and len(recorder.drain()) == 2
    recorder.release()
    sim.step()
    assert sim.steps == 3 and len(recorder.drain()) == 0
    recorder.release()  # a second call does nothing


def test_released_simulator_is_freed_at_once():
    gc.disable()  # it must not depend on the garbage collector
    try:
        sim = FakeSim()
        recorder, old = ContactForceRecorder(sim), weakref.ref(sim)
        recorder.release()
        del sim
        assert old() is None
    finally:
        gc.enable()
