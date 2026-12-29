<h1 align="center">ForceRes-VLA</h1>

<p align="center">
  <b>A small, force-aware correction that keeps a vision-language-action robot policy working when the physics change.</b>
</p>

<p align="center">
  <a href="https://github.com/Prennoy99/forceres-vla/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/Prennoy99/forceres-vla/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch 2.11" src="https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="MuJoCo" src="https://img.shields.io/badge/simulator-MuJoCo-444444">
  <img alt="Base policy: SmolVLA" src="https://img.shields.io/badge/base%20policy-SmolVLA-FFD21E?logo=huggingface&logoColor=black">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-green"></a>
</p>

<p align="center">
  <a href="#results">Results</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#c--ros-2-controller">C++ / ROS 2</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#reproduce-the-experiments">Reproduce</a> ·
  <a href="#status">Status</a> ·
  <a href="#limitations">Limitations</a>
</p>

<p align="center">
  <img src="docs/media/vla_plate_friction.gif" width="720" alt="Two simulated robot arms push a plate towards a stove. With normal friction the arm succeeds; with 1.6 times the friction the gripper slips off the plate and the arm fails.">
  <br>
  <sub><b>The problem.</b> The same pretrained policy, task and starting layout. With 1.6× table friction, the gripper slips off the plate and the policy never recovers.</sub>
</p>

<p align="center">
  <img src="docs/media/plate_corrected.gif" width="720" alt="The same episode twice, with 1.4 times the normal friction. The policy alone slips off the plate and fails; with the learned correction the arm pushes the plate to the stove.">
  <br>
  <sub><b>The correction.</b> The same episode with 1.4× friction, without and with the learned correction. It was picked to show a success: over the whole plate test, success rises from 51% to 80%.</sub>
</p>

Vision-language-action models (VLAs) act on camera images. They can't feel that a drawer is stiffer or a table is rougher than in their training data.

ForceRes-VLA leaves the pretrained VLA frozen and adds a small reinforcement-learning policy on top. That policy never sees an image. It reads a force sensor, joint encoders and an estimate of the object's position, and nudges the VLA's action at every step.

**Success rises from 52% to 85% on a stiffened drawer and from 51% to 80% on a plate with changed weight and friction,** with no loss under normal physics. The sensors are modelled with noise, drift, delay and dropouts, not read from the simulator's ground truth.

The [short report](docs/report.md) explains the method, the results and what didn't work in about seven minutes.

## Results

Final tests on two tasks: 3 training seeds, 150 unseen episodes per cell. Brackets show 95% Wilson intervals.

| Policy | Stiffened drawer | Normal drawer | Changed plate | Normal plate |
| --- | --- | --- | --- | --- |
| SmolVLA alone | 52% (44–60) | 99% | 51% (43–59) | 93% |
| + correction, raw sensors | 71% (63–77) | 97% | 65% (57–73) | 85% |
| + correction, fusion without force | 73% (65–79) | 99% | 67% (60–74) | 89% |
| **+ correction, fusion with force** | **85% (78–90)** | **99%** | **80% (73–86)** | **94%** |
| + correction, simulator ground truth (upper bound) | 100% (98–100) | 97% | 91% (85–94) | 96% |

<img src="results/figures/results_drawer.png" alt="Bar charts of success and hard pushing for the five policies on the perturbed and normal drawer, with one dot per training seed.">
<img src="results/figures/results_plate.png" alt="The same bar charts for the plate task.">

### What didn't work

The hypotheses and the rules for judging them were written down before the final test. Only part of them held.

| Hypothesis | Drawer | Plate | Evidence |
| --- | --- | --- | --- |
| The correction recovers what the VLA loses | **Supported** | **Supported** | It wins back 49 of 70 lost successes on the drawer and 44 of 63 on the plate |
| Fused estimates beat raw sensor readings | **Supported, narrowly** | **Supported, narrowly** | 85% against 71% and 80% against 65%, but both pairs of intervals miss each other by less than one point |
| Fusion helps more as sensor noise grows | **Inconclusive** | **Inconclusive** | The data show the opposite: at 4× noise, fusion falls to 11% and 25%, raw sensors stay at 68% and 60% |
| Force sensing matters, most of all on the drawer | **Inconclusive** | **Inconclusive** | Without force, the policy solves 12 points fewer on the drawer and 13 on the plate. But one drawer seed disagrees and the plate intervals overlap slightly |
| The correction pushes less hard | **Inconclusive** | **Inconclusive** | It exceeds the force limit more often than the VLA alone: 21% against 13%, and 20% against 12% |

<p align="center">
  <img src="results/figures/noise_drawer.png" width="49%" alt="Drawer: success against sensor noise. Fusion drops from 85% to 39% and 11% at two and four times the noise; raw sensors stay near 70%.">
  <img src="results/figures/noise_plate.png" width="49%" alt="Plate: fusion drops from 80% to 69% and 25% at two and four times the noise; raw sensors stay near 60%.">
</p>

The noise result is the most useful failure. The fusion layer is tuned for the noise level used in training, so the obvious suspect was that it trusts bad sensors too much. A follow-up on separate drawer episodes ruled that out as the full explanation: telling the fusion layer the true noise level cut its position error at 4× noise from 58 mm to 25 mm, but success at 2× noise did not recover ([D-036](DECISIONS.md), [data](results/noise_followup)). The policy itself has only ever seen inputs at one noise level. Training with varying noise is the natural next experiment.

## How it works

```mermaid
flowchart LR
    CAM["Camera images<br/>+ instruction"] --> VLA["SmolVLA<br/>(frozen)"]
    SIM["Robot in MuJoCo<br/>(LIBERO)"] --> CAM
    SIM --> SENS["Sensor models<br/>noise, drift, delay, dropout"]
    SENS --> FT["Force pipeline<br/>gravity, bias, contact"]
    SENS --> EKF["Object tracker<br/>(EKF)"]
    FT --> EKF
    FT --> RES["Residual policy<br/>(SAC, small MLP)"]
    EKF --> RES
    SENS -- "joint encoders" --> RES
    VLA -- "action" --> RES
    VLA -- "action" --> SUM(("+"))
    RES -- "bounded correction" --> SUM
    SUM -- "20 Hz" --> SIM
```

1. **Base policy.** [`lerobot/smolvla_libero`](https://huggingface.co/lerobot/smolvla_libero) plans 10 steps at a time from two camera views and the instruction. Its weights never change.
2. **Sensor models.** Force/torque, joint encoders and a 10 Hz object camera, each with realistic faults. One multiplier scales the noise ([configs/sensors.yaml](configs/sensors.yaml)).
3. **Fusion.** The force pipeline removes gravity and drift and detects contact. An extended Kalman filter combines late, noisy images with contact information. On held-out episodes it cuts the drawer handle's position error from 12.8 mm to 6.6 mm.
4. **Residual policy.** Soft Actor-Critic learns a correction of at most 30% of the largest action. It starts at zero, so training begins from the VLA's own behaviour.

The fused estimate against the raw camera, for one drawer episode:

<img src="results/figures/fusion_drawer_10011.png" alt="Four plots of one drawer episode: object position, position error, filter consistency and contact force, comparing raw camera, truth and fused estimate.">

**No hidden ground truth.** Only the upper-bound policy may see the simulator's state. The tests fail if ground truth reaches any other policy.

## C++ / ROS 2 controller

The fusion layer and the residual policy also exist as a C++ node for ROS 2 Jazzy, with the policy in ONNX Runtime. It takes the sensor readings and the VLA's action, and publishes the correction.

| Time per step at 20 Hz, laptop CPU | Median | 99th percentile |
| --- | --- | --- |
| **C++** | **0.28 ms** | **0.41 ms** |
| Python | 1.95 ms | 3.58 ms |

- **Same results as Python.** On 30 recorded drawer episodes, the largest difference between the corrections is 0.0000011.
- **Same success in the simulator.** With the C++ node moving the robot, one trained policy solved 37 of 50 drawer episodes with changed physics; the Python version solved 36 of the same 50. Both versions ran side by side for all 9,576 steps, and the largest difference between the corrections was 0.000001 ([data](results/m7/closed_loop)). Contact magnifies even that, so single episodes can end differently ([details](docs/report.md#running-it-as-a-robot-controller)).

Build and test it with Docker. The tests replay recorded episodes and need neither a GPU nor the simulator:

```bash
scripts/ros.sh image && scripts/ros.sh build && scripts/ros.sh test
```

## Quick start

No GPU or simulator needed. You need Linux and [uv](https://docs.astral.sh/uv/getting-started/installation/), which installs Python 3.12 if it is missing.

```bash
git clone https://github.com/Prennoy99/forceres-vla.git
cd forceres-vla
uv sync --frozen --extra cpu --extra rl
```

**Try the fusion layer.** This tracks a drawer handle through a noisy, delayed camera:

```console
$ uv run --no-sync python examples/fusion_demo.py
raw camera: 13.0 mm   fused: 6.0 mm
```

**Rebuild the results.** This recomputes the results, the verdicts and the figures from the recorded test episodes in [results/m6](results/m6):

```bash
uv run --no-sync forceres-report
```

**Run the tests:**

```bash
uv run --no-sync pytest -m "not sim"
```

## Reproduce the experiments

Training and evaluation need the simulator and an NVIDIA GPU. One run uses about 40 GB of RAM and took about 1.2 hours on an RTX A6000, with two runs sharing the GPU.

```bash
uv sync --frozen --extra sim --extra cu126 --extra rl

# Check the installation: one short episode, saved as a video in outputs/smoke/
uv run --no-sync forceres-smoke --task-id 0 --steps 100

# Train the main policy. Tasks: drawer, plate. Seeds: 0, 1, 2. Conditions: privileged, raw, fused, fused_no_force
uv run --no-sync forceres-train --task drawer --condition fused --seed 0

# Final test of the three trained policies. Add --nominal for the normal drawer, --noise 4 for 4x sensor noise
uv run --no-sync forceres-evaluate --test --name drawer_e4 --out results/m6 \
    --runs drawer_fused_s0 drawer_fused_s1 drawer_fused_s2
```

Training resumes by itself from the last checkpoint. The 24 final policies are in [trained/](trained), so the evaluation also works without training. Repeated training runs don't match exactly, so expect results near the table, not identical to it.

**The stiffened drawer:** 20 to 60 N of dry friction and 0.5 to 4 times the damping, drawn per episode. **The changed plate:** 0.5 to 3 times the weight and 0.5 to 2 times the friction ([configs/perturbations.yaml](configs/perturbations.yaml)). Tuning, checks and the final test use separate episodes. The test episodes were run once.

## Repository layout

```text
configs/        sensor noise, fusion, perturbations and training settings
examples/       small CPU-only demo
src/forceres/
  envs/         LIBERO wrapper, perturbations, batched VLA and residual loop
  sensors/      sensor models and arm kinematics
  fusion/       force pipeline and extended Kalman filter
  policies/     SmolVLA wrapper, residual policy and its observations
  train/        SAC and rewards
  eval/, viz/   statistics, verdict rules and figures
  deploy/       link between the simulator and the C++ controller
ros2_ws/        C++ controller, ROS 2 messages and the simulator bridge
results/        every recorded table and figure
trained/        the 24 final policies
tests/          unit tests, and simulator tests marked "sim"
```

The design is documented too: [DECISIONS.md](DECISIONS.md) records each decision and its reason, [PLAN.md](PLAN.md) has every result, and the [technical brief](ForceRes-VLA%20Technical%20Brief.md) is the original specification.

## Status

- [x] Baseline, sensor models, fusion layer and training setup
- [x] Drawer: 12 training runs and the final test
- [x] Follow-up on fusion at higher sensor noise
- [x] Plate: 12 training runs and the final test
- [x] C++ / ROS 2 controller, latency benchmark and closed-loop check
- [x] Trained policies and [short report](docs/report.md)

## Limitations

- **Simulation only.** Nothing here has run on a real robot.
- **Two tasks.** A third, turning a stove knob, was dropped: the VLA alone already solves 48 of 50 episodes with changed physics, which leaves almost nothing to correct ([D-041](DECISIONS.md)).
- **The comparison without force may be too easy to beat on the plate.** Without contact information its tracker loses the moving plate, so part of the gap may come from the tracker, not from the missing force input.
- **Three seeds.** Training runs differ a lot from each other, so gaps between the corrected policies are uncertain.
- **Sensitive to sensor noise.** The main policy does worse than the VLA alone at twice the training noise on the drawer, and at four times on the plate.
- **Partly familiar layouts.** The 150 test episodes use LIBERO's 50 official layouts. Ten of them were seen once, with normal physics, when the base checkpoint was chosen. Without those ten, fusion against raw sensors is inconclusive on the drawer; the plate verdict stays.
- **Simplified vision.** The object camera is a noise model, not an image-based detector.

## Built on

- [SmolVLA](https://arxiv.org/abs/2506.01844) through [LeRobot](https://github.com/huggingface/lerobot): the base policy
- [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) ([paper](https://arxiv.org/abs/2306.03310)), [robosuite](https://robosuite.ai) and [MuJoCo](https://mujoco.org): the tasks and simulator
- [Soft Actor-Critic](https://arxiv.org/abs/1801.01290) through [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3): training
- [Residual reinforcement learning for robot control](https://arxiv.org/abs/1812.03201): the idea of learning a correction on top of an existing controller

## License

[MIT](LICENSE) for the code in this repository. SmolVLA, LIBERO and the other projects above have their own licenses.
