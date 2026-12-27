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

Vision-language-action models (VLAs) act on camera images. They can't feel that a drawer is stiffer or a table is rougher than in their training data.

ForceRes-VLA leaves the pretrained VLA frozen and adds a small reinforcement-learning policy on top. That policy never sees an image. It reads a force sensor, joint encoders and an estimate of the object's position, and nudges the VLA's action at every step.

**On a stiffened drawer, success rises from 52% to 85%,** with no loss on the normal one. The sensors are modelled with noise, drift, delay and dropouts, not read from the simulator's ground truth.

## Results

Final test on the drawer task: 3 training seeds, 150 unseen episodes per row, 95% Wilson intervals.

| Policy | Stiffened drawer | 95% interval | Normal drawer |
| --- | --- | --- | --- |
| SmolVLA alone | 52% | 44–60% | 99% |
| + correction, raw sensors | 71% | 63–77% | 97% |
| + correction, fusion without force | 73% | 65–79% | 99% |
| **+ correction, fusion with force** | **85%** | **78–90%** | **99%** |
| + correction, simulator ground truth (upper bound) | 100% | 98–100% | 97% |

<img src="results/figures/results_drawer.png" alt="Bar charts of success and hard pushing for the five policies on the perturbed and normal drawer, with one dot per training seed.">

### What didn't work

The hypotheses and the rules for judging them were written down before the final test. Only part of them held.

| Hypothesis | Verdict on the drawer | Evidence |
| --- | --- | --- |
| The correction recovers what the VLA loses | **Supported** | The stiffened drawer costs the VLA 70 successes; the correction wins back 49 |
| Fused estimates beat raw sensor readings | **Supported, narrowly** | 85% against 71%, but the intervals miss each other by less than one point |
| Fusion helps more as sensor noise grows | **Inconclusive; the data show the opposite** | At 4× noise, fusion falls to 11% while raw sensors stay at 68% |
| Force sensing matters | **Inconclusive** | 85% against 73%, but one of three seeds disagrees |
| The correction pushes less hard | **Inconclusive** | It exceeds 160 N in 21% of episodes, the VLA alone in 13% |

<p align="center">
  <img src="results/figures/noise_drawer.png" width="620" alt="Success against sensor noise. Fusion drops from 85% to 39% and 11% at two and four times the noise; raw sensors stay near 70%.">
</p>

The noise result is the most useful failure. The fusion layer is tuned for the noise level used in training, so the obvious suspect was that it trusts bad sensors too much. A follow-up on separate episodes ruled that out as the full explanation: telling the fusion layer the true noise level cut its position error at 4× noise from 58 mm to 25 mm, but success at 2× noise did not recover ([D-036](DECISIONS.md), [data](results/noise_followup)). The policy itself has only ever seen inputs at one noise level. Training with varying noise is the natural next experiment.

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
4. **Residual policy.** Soft Actor-Critic learns a correction of at most 30% of the action range. It starts at zero, so training begins from the VLA's own behaviour.

The fused estimate against the raw camera, for one drawer episode:

<img src="results/figures/fusion_drawer_10011.png" alt="Four plots of one drawer episode: object position, position error, filter consistency and contact force, comparing raw camera, truth and fused estimate.">

**No hidden ground truth.** Only the upper-bound policy may see the simulator's state. The tests fail if ground truth reaches any other policy.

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

**Rebuild the results.** This recomputes the results table, the verdicts and both result figures from the recorded test episodes in [results/m6](results/m6):

```bash
uv run --no-sync forceres-report --task drawer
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

# Train the main policy. Seeds: 0, 1, 2. Conditions: privileged, raw, fused, fused_no_force
uv run --no-sync forceres-train --task drawer --condition fused --seed 0

# Final test of the three trained policies. Add --nominal for the normal drawer, --noise 4 for 4x sensor noise
uv run --no-sync forceres-evaluate --test --name drawer_e4 --out results/m6 \
    --runs drawer_fused_s0 drawer_fused_s1 drawer_fused_s2
```

Training resumes by itself from the last checkpoint. The trained policies are not in this repository yet. Repeated training runs don't match exactly, so expect results near the table, not identical to it.

**The stiffened drawer:** 20 to 60 N of dry friction and 0.5 to 4 times the damping, drawn per episode ([configs/perturbations.yaml](configs/perturbations.yaml)). Tuning, checks and the final test use separate episodes. The test episodes were run once.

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
results/        every recorded table and figure
tests/          unit tests, and simulator tests marked "sim"
```

The design is documented too: [DECISIONS.md](DECISIONS.md) records each decision and its reason, [PLAN.md](PLAN.md) has every result, and the [technical brief](ForceRes-VLA%20Technical%20Brief.md) is the original specification.

## Status

- [x] Baseline, sensor models, fusion layer and training setup
- [x] Drawer: 12 training runs and the final test
- [x] Follow-up on fusion at higher sensor noise
- [ ] Plate task: training and final test
- [ ] C++ / ROS 2 node with a latency benchmark
- [ ] Release of the trained policies

## Limitations

- **Simulation only.** Nothing here has run on a real robot.
- **One task so far.** The final results cover the drawer. A second task, pushing a plate, is next.
- **Three seeds.** Training runs differ a lot from each other, so gaps between the corrected policies are uncertain.
- **Sensitive to sensor noise.** At twice the training noise, the main policy does worse than the VLA alone.
- **Partly familiar layouts.** The 150 test episodes use LIBERO's 50 official layouts. Ten of them were seen once, with normal physics, when the base checkpoint was chosen. Without those ten, fusion against raw sensors is inconclusive.
- **Simplified vision.** The object camera is a noise model, not an image-based detector.

## Built on

- [SmolVLA](https://arxiv.org/abs/2506.01844) through [LeRobot](https://github.com/huggingface/lerobot): the base policy
- [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) ([paper](https://arxiv.org/abs/2306.03310)), [robosuite](https://robosuite.ai) and [MuJoCo](https://mujoco.org): the tasks and simulator
- [Soft Actor-Critic](https://arxiv.org/abs/1801.01290) through [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3): training
- [Residual reinforcement learning for robot control](https://arxiv.org/abs/1812.03201): the idea of learning a correction on top of an existing controller

## License

[MIT](LICENSE) for the code in this repository. SmolVLA, LIBERO and the other projects above have their own licenses.
