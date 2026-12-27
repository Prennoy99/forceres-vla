"""Track a drawer handle with a noisy camera, with and without the fusion layer. CPU only."""

import numpy as np

from forceres.fusion.layer import FusionLayer
from forceres.sensors.kinematics import PinholeCamera, forward_kinematics
from forceres.sensors.models import CleanSignals, SensorSuite

# A camera above the table, and a drawer handle that does not move.
R = np.array([[0, 1, 0], [0.6, 0, -0.8], [-0.8, 0, -0.6]])
camera = PinholeCamera(309, 309, 128, 128, 256, 256, R, np.array([0.0, -0.1, 1.5]))
handle = np.array([0.693, -0.138, 0.103])
joints = np.array([0.0, -0.16, 0.0, -2.44, 0.0, 2.23, 0.785])
grip = forward_kinematics(joints).grip
truth = CleanSignals(np.zeros(6), joints, np.array([0.04, -0.04]), grip, handle)

sensors, fusion = SensorSuite(camera, k=1.0), FusionLayer("drawer", camera)
raw, fused = [], []
for step in range(200):  # 10 s at 20 Hz
    frame = sensors.reset(0, truth) if step == 0 else sensors.step(truth)
    state = fusion.step(frame)
    if frame.camera is not None:
        raw.append(camera.back_project(frame.camera) - handle)
    fused.append(state.position - handle)


def rmse_mm(errors):
    return 1000 * np.sqrt(np.mean(np.sum(np.square(errors), axis=1)))


print(f"raw camera: {rmse_mm(raw):.1f} mm   fused: {rmse_mm(fused):.1f} mm")
