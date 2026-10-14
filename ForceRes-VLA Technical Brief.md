# ForceRes-VLA: Force-Aware Residual RL for Vision-Language-Action Policies

Oct 13, 2026 · @pb

## Summary

ForceRes-VLA adds a small, force-aware reinforcement-learning correction on top of a pretrained Vision-Language-Action model, fed by a realistic sensor-fusion layer instead of perfect simulator data.

**Pitch for the README:** "A vision-only VLA succeeds X% on contact-heavy tasks under perturbation. A residual RL policy that sees fused force/torque and object-pose estimates raises that to Y%, and keeps working when sensor noise is doubled."

- **Base policy:** SmolVLA (pretrained, LIBERO-finetuned checkpoint) via Hugging Face LeRobot.
- **Correction:** residual RL policy (SAC primary, PPO ablation) that outputs a small delta on the VLA's end-effector action.
- **Sensing:** simulated force/torque, joint encoders and camera-based object pose, each with realistic noise, bias, delay and dropouts.
- **Fusion:** F/T signal processing + an EKF that fuses vision and contact information into an object-state estimate.
- **Deployment:** residual policy exported to ONNX, run with the estimator in a C++ ROS2 node in Docker, with a latency benchmark.
- **Constraints:** zero cost. Python first, C++ only for deployment. GPU work on Kaggle (long runs) and Colab (short runs); everything else on a Linux Mint laptop.

Working title; rename freely.

## Research question and hypotheses

**Question:** Can a lightweight residual RL policy that uses fused force and contact information fix the failures of a vision-only VLA on contact-rich manipulation, and does sensor fusion matter compared with raw sensor readings?

- **H1:** Under physical perturbations (friction, damping, mass, object pose), the VLA's success rate drops clearly. Residual RL recovers a large part of that drop.
- **H2:** A residual policy using fused estimates beats one using raw noisy sensors, and the gap widens as noise increases.
- **H3:** Removing force/torque input from the residual policy hurts most on the most contact-heavy task (drawer).
- **H4:** The residual reduces peak contact force, not just failure rate (a safety benefit).

**Success criteria for the project (not the hypotheses):**

- Every hypothesis is tested and reported honestly, including any that fail. A negative result with clean analysis still counts.
- Results use at least 3 seeds and 50 evaluation episodes per condition, with 95% confidence intervals.
- A stranger can reproduce the headline table from the README with one command per experiment.

## System architecture

&#91;embedded content: system architecture · one control step\]

The VLA sees only images and the instruction. The residual sees only modelled sensors, after fusion. Their actions add up before reaching the simulator, and the highlighted part is what gets re-implemented in C++ for deployment.

## Simulation setup, tasks and perturbations

The project runs on LIBERO through LeRobot: a Franka Panda arm in MuJoCo (built on robosuite), 7-D actions (3 position deltas, 3 rotation deltas, 1 gripper) at 20 Hz, with an agent-view and a wrist camera.

**Tasks** (three from the LIBERO-Goal suite, chosen because contact matters; exact names to confirm in M1):

| Task | Why it is contact-rich | Main perturbation |
| --- | --- | --- |
| Open the middle drawer of the cabinet | Handle grasp + pulling against resistance | Drawer joint friction and damping x0.5 to x4 |
| Push the plate to the front of the stove | Sustained sliding contact | Plate mass x0.5 to x3, table friction x0.5 to x2 |
| Turn on the stove | Small knob, precise contact | Knob position offset up to 2 cm, knob damping x1 to x3 |

**Two evaluation settings per task:**

- **Nominal:** the original LIBERO initial states.
- **Perturbed:** the perturbations above, sampled per episode from a fixed, seeded distribution. Training uses a wider range than evaluation to avoid overfitting to the test set.

**Headroom gate (M1):** if the pretrained VLA already succeeds above \~90% in the perturbed setting, increase perturbation strength or swap the task. If it succeeds below \~10%, reduce strength. The residual needs a base policy that is "close but failing".

**Force/torque access:** robosuite exposes end-effector force and torque from a sensor at the gripper mount. M1 must confirm the exact attribute or sensor name and that values change on contact.

## Sensor models and sensor fusion

The residual policy never sees simulator ground truth in the main experiments. Every signal passes through a sensor model, then through the fusion layer. Ground truth is used only for the "privileged" upper-bound baseline and for scoring the estimator.

### Sensor models

All parameters live in one config file and scale with a global noise multiplier k (k = 1 is the default; the sweep uses 0.5, 1, 2, 4). Starting values below are reasonable guesses to tune in M2.

| Sensor | Rate | Noise (k = 1) | Bias | Delay | Dropout |
| --- | --- | --- | --- | --- | --- |
| Force/torque (6-D) | Every physics substep if reachable, else 20 Hz | Gaussian, 0.5 N / 0.02 Nm | Random walk (drift) | 1 control step | 1% of samples |
| Joint encoders (7) | 20 Hz | Gaussian, 0.001 rad | None | None | None |
| Camera object observation (u, v, depth) | 10 Hz | 2 px, 1 cm depth | None | 2 control steps (100 ms) | 10%, rising to 50% when the gripper is within 5 cm (occlusion) |

### Force/torque processing pipeline

1. **Gravity compensation:** estimate the gripper's mass and centre of mass by least squares from free-space poses, then subtract its weight in the current orientation.
2. **Bias tracking:** while no contact is detected, update the bias slowly with an exponential moving average.
3. **Filtering:** causal low-pass (2nd-order Butterworth or first-order IIR; pick by measured lag vs noise trade-off).
4. **Contact detection:** hysteresis on force magnitude (for example, on above 3 N, off below 1.5 N), outputting a contact flag and contact duration.
5. **Frame transform:** express the filtered wrench in the robot base frame.

### Object-state EKF

State: object position and velocity in the base frame (6-D), constant-velocity process model. The tracked point is the drawer handle, plate centre or knob, depending on the task.

- **Vision update (nonlinear):** the camera measures pixel coordinates and depth through a pinhole projection, so the update needs a Jacobian. This is what makes it an EKF rather than a plain Kalman filter.
- **Contact update (linear):** while in contact and grasping, the object position is close to the end-effector position plus a fixed offset, with a small measurement noise.
- **Outlier gating:** reject vision updates whose Mahalanobis distance exceeds the 99% chi-square threshold (3 DoF).
- **Delay handling:** buffer recent states and apply delayed vision measurements at the time they were taken (or document the simpler choice if this proves too costly).

Vision measurement model:

```latex
z_v = h(p) + n_v, \quad h(p) = \begin{bmatrix} f_x \, x_c / z_c + c_x \\ f_y \, y_c / z_c + c_y \\ z_c \end{bmatrix}, \quad \begin{bmatrix} x_c \\ y_c \\ z_c \end{bmatrix} = R_{cb} \, p + t_{cb}
```

**Estimator quality metrics:** position RMSE against ground truth, and NIS/NEES consistency checks showing the filter's uncertainty is honest.

**Stretch:** replace the synthetic (u, v, depth) measurement with a real vision pipeline: MuJoCo segmentation and depth renders, mask centroid, depth lookup.

## Residual RL design

The VLA becomes part of the environment, so any standard RL library can train the residual. The executed action is the VLA action plus a small, bounded correction.

```latex
a_t = a_t^{VLA} + \alpha \odot \tanh\left(\pi_\theta(o_t)\right)
```

### Wrapper design

- **Vectorised wrapper (`VecResidualVLA`):** wraps several LIBERO environments and batches all their VLA calls into one GPU forward pass. Per-environment VLA calls would waste most of the GPU time.
- **Replanning:** SmolVLA predicts a chunk of future actions. Query it every N steps (start with N = 10, configurable) and step through the chunk in between.
- **Residual scale α:** per dimension, starting at 10–30% of the action range for position and rotation. The gripper residual is off by default (the VLA keeps gripper control).
- **Start as the VLA:** zero-initialise the actor's final layer, and fill the replay buffer's warm-up phase with zero-residual actions plus small noise instead of uniform random actions.

### Policy observation (about 40-D, normalised with running statistics)

- Proprioception from the encoder model: end-effector pose, gripper opening, joint positions and velocities
- Filtered wrench (6) in the base frame, contact flag and contact duration
- EKF object position and velocity (6) plus the diagonal of its covariance (uncertainty)
- The current VLA action (7) and the normalised episode step

No images go into the residual. Vision information reaches it only through the VLA action and the EKF estimate.

### Reward (training only, so it may use privileged simulator state)

- +1 on task success (episode ends)
- Small penalty on residual magnitude, to stay close to the VLA unless deviating helps
- Penalty on contact force above a safety threshold
- Optional dense progress term per task (for example, drawer opening distance), tested as an ablation

### Algorithm and budget

- **Primary:** SAC (Stable-Baselines3). Off-policy reuse matters because every environment step includes an expensive VLA call.
- **Ablation:** PPO with the same wrapper, if the budget allows.
- **Training:** one residual policy per task. Starting budget 200k–500k environment steps per task and seed; M1 timing decides the final number.
- **Stretch:** asymmetric actor-critic (the critic sees privileged state, the actor does not). This needs a custom SAC variant.
- **Stretch:** a single multi-task residual with a task one-hot input.

## Experiments and metrics

The headline comparison is E1 vs E4 in the perturbed setting; every other row explains why the difference exists.

| ID | Condition | Residual observation | Tests |
| --- | --- | --- | --- |
| E1 | VLA only | none | Baseline, nominal and perturbed |
| E2 | VLA + residual, privileged | Simulator ground truth | Upper bound |
| E3 | VLA + residual, raw sensors | Noisy sensors, no fusion | H2 |
| E4 | VLA + residual, fused | F/T pipeline + EKF output | H1, H2 (main result) |
| E5 | E3 and E4 with noise k = 0.5, 1, 2, 4 | as E3 / E4 | H2 (gap vs noise) |
| E6 | E4 without force/torque inputs | Fusion output, F/T removed | H3 |
| E7 | E4 with SAC vs PPO | as E4 | Algorithm choice (if budget allows) |

**Protocol:** 3 seeds per trained condition, 50 evaluation episodes per seed and setting, fixed evaluation seeds shared by all conditions. Policies are trained at k = 1; the noise sweep re-evaluates the same policies.

**Metrics:**

- Success rate with 95% Wilson confidence intervals (primary)
- Peak and mean contact force per episode (H4)
- Episode length for successful episodes
- Mean residual magnitude (how much the correction intervenes)
- Estimator RMSE and NIS for E4 runs

**Report figures:** success rate per condition and task (grouped bars with intervals), success vs noise multiplier for E3 and E4, a force-over-time trace for one drawer episode with and without the residual, and rollout GIFs of failure vs fix.

## ROS2 + C++ deployment

The sensor-processing pipeline, the EKF and the residual policy are re-implemented in C++ as one ROS2 node. The simulator and the VLA stay in Python. This mirrors a real robot, where the fast control loop runs in C++ and the large model runs separately.

### Nodes and topics

- **`sim_bridge` (Python, rclpy):** runs LIBERO and the VLA. Publishes `/joint_states` (sensor\_msgs/JointState), `/ft_sensor/raw` (geometry\_msgs/WrenchStamped), `/object_observation` (custom message: u, v, depth, valid flag) and `/vla_action`. Subscribes to `/residual_action`.
- **`residual_controller` (C++, rclcpp):** F/T pipeline + EKF (Eigen) + residual policy (ONNX Runtime C++ API). Publishes `/residual_action` and `/object_state_estimate` for visualisation.
- **Lockstep mode:** the bridge waits for each residual before stepping the simulator, so ROS2 results stay reproducible and comparable to Python runs.

### Verification

- **Parity test (GoogleTest):** replay recorded sensor logs through the Python and C++ pipelines. Filter outputs, EKF states and policy outputs must match within 1e-4.
- **Closed-loop check:** E4 success rate through ROS2 must fall inside the Python E4 confidence interval on one task.

### Latency benchmark

Measure on the laptop CPU and report p50, p95 and p99 for: C++ node compute time per step, ONNX inference alone, and the full message round trip. Target: p99 node compute below 2 ms against the 50 ms control period. Report Python inference of the same residual for comparison.

**Environment:** ROS2 Jazzy in a Docker image (Ubuntu 24.04 base), built with colcon. Optional docker-compose with Foxglove or RViz2 for live plots of force and estimated object position.

## Tech stack, compute plan and repo structure

**Stack:** Python 3.10+ (or whatever version the current LeRobot release requires), PyTorch, LeRobot with the LIBERO and SmolVLA extras, MuJoCo, Gymnasium, Stable-Baselines3, NumPy/SciPy, Hydra or plain YAML configs, TensorBoard (or the W&B free tier), pytest, ONNX + ONNX Runtime. C++17, ROS2 Jazzy, Eigen, ONNX Runtime C++, GoogleTest, Docker, GitHub Actions. Every version is pinned in M0 after checking the current releases.

### Where each workload runs

| Workload | Where | Why |
| --- | --- | --- |
| Sensor models, F/T pipeline, EKF, unit tests | Laptop (CPU) | No GPU needed; fastest iteration |
| Environment setup, wrapper debugging, short smoke runs | Colab (T4) | Interactive; disconnects are acceptable for short runs |
| Baseline VLA evaluation and residual training runs | Kaggle (GPU, background execution) | Longer sessions, runs continue after closing the tab |
| ROS2 + C++ node, Docker, latency benchmark | Laptop | Matches a real deployment target |
| Optional SmolVLA fine-tuning (stretch) | Kaggle | Longest GPU job |

**Rules for free compute:**

- Checkpoint model, optimizer, replay buffer and RNG state every \~20–30 minutes to the Hugging Face Hub (free), and make every training script resume automatically from the latest checkpoint.
- One codebase, installed with `pip install -e .`, driven by configs. Notebooks only clone the repo, set secrets and call the same CLI entry points.
- Record the GPU-hours used per run in a small log, to plan around the weekly Kaggle quota.

### Repo structure

```
forceres-vla/
  configs/            # task, sensor, fusion, rl, eval configs
  src/forceres/
    envs/             # LIBERO wrapper, perturbations, VecResidualVLA
    sensors/          # sensor models (noise, bias, delay, dropout)
    fusion/           # F/T pipeline, contact detection, EKF
    policies/         # VLA loader, residual policy, ONNX export
    train/            # SAC/PPO entry points, checkpoint + resume
    eval/             # evaluation runner, metrics, confidence intervals
    viz/              # plots, GIFs
  ros2_ws/src/
    forceres_msgs/    # custom messages
    forceres_bridge/  # Python sim_bridge node
    forceres_controller/  # C++ node + GoogleTest parity tests
  notebooks/          # thin Colab/Kaggle launchers only
  docker/             # ROS2 Jazzy image, compose file
  tests/              # pytest unit tests (CPU only)
  results/            # result tables (CSV), figures
  .github/workflows/  # CI: lint, pytest, C++ build + tests
  README.md
```

## Milestones

Nine milestones, each confirmed before the next starts; M1 is a go/no-go gate that can change the task list or base policy before any expensive training.

1. **M0: Scaffold and environment.** Repo skeleton as above, pinned versions, CI running lint and an empty test. LeRobot + LIBERO installed and rendering headless on Colab and the laptop.
   - Accept: one LIBERO episode runs and saves a video on both machines; CI is green.
2. **M1: Baseline and feasibility spike (gate).** Load the LIBERO-finetuned SmolVLA checkpoint, evaluate the three tasks (nominal, 50 episodes each). Implement the perturbations and evaluate the perturbed setting. Measure VLA inference time per call and environment step time. Confirm force/torque access.
   - Accept: baseline table with confidence intervals; headroom gate passed or tasks/strengths adjusted; a written time and GPU-hour estimate for M5. Stop and report if the estimate exceeds the quota.
3. **M2: Sensor models.** Noise, bias drift, delay, dropout and occlusion for all three sensors, with the global multiplier k.
   - Accept: unit tests check each effect statistically (for example, measured noise standard deviation within 10% of the configured value); plots of clean vs modelled signals for one episode.
4. **M3: Fusion layer.** F/T pipeline, contact detection and EKF, developed offline on logged VLA rollouts with ground truth.
   - Accept: EKF RMSE clearly below raw vision error, NIS inside its 95% band most of the time, contact detection precision and recall reported; all CPU-only unit tests pass.
5. **M4: Residual RL infrastructure.** `VecResidualVLA`, batched VLA calls, checkpoint/resume, SAC with zero-initialised residual.
   - Accept: with the residual forced to zero, success matches E1 within its interval; a killed run resumes correctly; a short E2 (privileged) run on the drawer task shows learning progress.
6. **M5: Main training.** E2, E3, E4 and E6 on all three tasks, 3 seeds each, on Kaggle.
   - Accept: all checkpoints on the Hub, training curves logged, GPU-hours recorded.
7. **M6: Evaluation and analysis.** Perturbed and nominal evaluation of all policies, noise sweep E5, force analysis, figures and GIFs.
   - Accept: one CSV of all results, every figure generated by one script, each hypothesis marked supported or not with the evidence.
8. **M7: ROS2 + C++ deployment.** Messages, `sim_bridge`, `residual_controller`, Docker image, parity tests, latency benchmark.
   - Accept: parity within 1e-4; closed-loop success inside the Python interval on one task; latency table reported.
9. **M8: Write-up.** README with pitch, architecture diagram, results table, figures, GIFs, honest limitations, and exact reproduction commands; CI green.

**Stretch (only after M8):** asymmetric actor-critic · real segmentation + depth vision pipeline · own SmolVLA fine-tune on the perturbed tasks · multi-task residual · PPO comparison (E7).

## Risks, fallbacks and non-goals

The biggest risk is compute: if the VLA in the RL loop is too slow for the weekly quota, the fallbacks below keep the project's story intact.

| Risk | Early signal | Fallback |
| --- | --- | --- |
| VLA calls make RL too slow | M1 estimate exceeds the GPU budget | Replan less often (larger N); fewer tasks (drawer first); run the VLA in half precision; as a last resort, swap the base policy for a smaller imitation policy (ACT or diffusion) trained on LIBERO, and keep SmolVLA for the E1 baseline |
| No headroom (VLA too good or too bad) | M1 headroom gate | Tune perturbation strength; swap tasks within LIBERO-Goal |
| Force/torque not exposed or uninformative | M1 check | Compute contact wrench from MuJoCo contact data at the fingertips and model it as the sensor |
| Residual RL does not learn | M4 privileged run flat | Add dense progress reward; reduce α; longer warm-up; check normalisation |
| Dependency breakage (LeRobot changes often) | Install fails | Pin the commit hash in M0; keep a Docker image for training too |
| Session loss on Colab/Kaggle | Disconnects | Resume from Hub checkpoints (M4 tests this) |

**Non-goals:** real hardware, training a VLA from scratch, Isaac Sim/Isaac Lab, humanoid robots, a web demo, and beating published LIBERO numbers. The claim is about robustness under perturbation and noise, not state-of-the-art success rates.

## Working rules and deliverables

- **Work milestone by milestone.** At the end of each milestone, stop, summarise what was built, and record the acceptance results before starting the next one.
- **Verify before building.** Check current package versions, checkpoint names, LIBERO task names and the force/torque sensor API against the installed code. Where this brief disagrees with reality, record the change as a decision instead of guessing.
- **No hidden ground truth.** The residual policy's observation must come only from the sensor models and the fusion layer, except in the explicitly privileged E2 condition. Add a test that fails if a ground-truth key leaks into the policy observation.
- **Tests first for maths.** Sensor models, filters and the EKF get unit tests before use. Keep tests CPU-only so CI stays free.
- **Reproducibility.** Every run is defined by a config file and a seed. Every result in the README comes from a script, never from hand-copied numbers.
- **Notebooks stay thin.** Colab/Kaggle notebooks only install, set secrets and call CLI entry points.
- **Small commits** with clear messages; update the README results section at M6 and M8.

### Final deliverables

- [ ] Public GitHub repo with green CI
- [ ] README: pitch, architecture diagram, results table with confidence intervals, figures, rollout GIFs, limitations, reproduction commands
- [ ] Trained residual checkpoints and result CSVs on the Hugging Face Hub
- [ ] Docker image for the ROS2 + C++ deployment, with parity tests and the latency table
- [ ] Short technical write-up (blog post or PDF) of the method and findings

### Further reading (cited from memory; verify before quoting)

- Silver et al., Residual Policy Learning (2018)
- Johannink et al., Residual Reinforcement Learning for Robot Control (2019)
- Ankile et al., From Imitation to Refinement: Residual RL for Precise Assembly (2024)
- Liu et al., LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning (2023)
- Shukor et al., SmolVLA (2025)

### Sources

- [LeRobot documentation: LIBERO](https://huggingface.co/docs/lerobot/en/libero)
- [LeRobot documentation: SmolVLA on LIBERO (model card)](https://huggingface.co/KotaroT1/smolvla_libero_object_ft)
- [Free cloud GPUs in 2026 (Kaggle and Colab limits)](https://gpuperhour.com/blog/free-cloud-gpus-and-credits)
