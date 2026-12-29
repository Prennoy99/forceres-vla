# Decisions

Design decisions for ForceRes-VLA. Where an entry here conflicts with the [technical brief](ForceRes-VLA%20Technical%20Brief.md), this file wins.

**How to maintain:** add new entries at the bottom with the next ID. Never rewrite an accepted entry; add a new one and mark the old one `Superseded by D-0xx`. If a decision changes milestones or acceptance criteria, update [PLAN.md](PLAN.md) in the same change.

## Index

| ID | Area | Decision | Status |
| --- | --- | --- | --- |
| D-001 | Architecture | Base checkpoint must cover LIBERO-Goal | Accepted |
| D-002 | Architecture | F/T at 20 Hz; H4 peak force from ground-truth substeps | Accepted |
| D-003 | Architecture | Chunk-phase input; replanning interval N frozen at M1 | Accepted |
| D-004 | Architecture | Per-task EKF process models | Accepted |
| D-005 | Data | E3 "raw sensors" observation definition | Accepted |
| D-006 | Data | Statistics and the "supported" rule | Accepted |
| D-007 | Data | Train/dev/test seed splits; training range 25% wider | Accepted |
| D-008 | Data | Storage: private checkpoints, public finals | Accepted |
| D-009 | Deployment | ROS2 split: sensors in bridge, normalisation in ONNX | Accepted |
| D-010 | Deployment | Parity tests per stage plus one chained | Accepted |
| D-011 | Deployment | Closed-loop check: laptop, drawer, 1 seed × 50 | Accepted |
| D-012 | Edge cases | EKF initialisation and gating-lockout recovery | Accepted |
| D-013 | Edge cases | Action clipping, time-outs, force threshold | Accepted |
| D-014 | Edge cases | Gravity compensation calibrated once offline | Accepted |
| D-015 | Scope | No fixed deadline; M5 compute estimate | Accepted |
| D-016 | Scope | Drawer vertical slice first; M7 in parallel | Accepted |
| D-017 | Process | Living docs: DECISIONS.md, PLAN.md | Accepted |
| D-018 | Tooling | uv, Python 3.12, pinned stack, CPU/CUDA torch extras | Accepted |
| D-019 | Process | Local git first; private GitHub repo until M8; repo names | Accepted |
| D-020 | Compute | University A6000 server replaces Colab and Kaggle; GPU 1 only | Accepted |
| D-021 | Architecture | Base checkpoint: `lerobot/smolvla_libero` (completes D-001) | Accepted |
| D-022 | Data | Generated layouts for train and dev; the 50 official layouts for test only | Accepted |
| D-023 | Architecture | Replanning interval N = 10 (completes D-003) | Accepted |
| D-024 | Scope | Perturbation definitions and ranges after the headroom gate; knob task put on hold | Accepted |
| D-025 | Data | Contact force averaged over one control step for H4 and the force penalty | Accepted |
| D-026 | Data | Sensor model details the brief leaves open; k scales noise, not timing | Accepted |
| D-027 | Data | M3 rollout logs stay on the server and laptop for now | Accepted |
| D-028 | Architecture | Contact update: the object moves with the hand, for drawer and plate (amends D-004, D-012) | Accepted |
| D-029 | Data | Training checkpoints stay on the server for now (amends D-008) | Accepted |
| D-030 | Architecture | Residual training setup: shared VLA calls, stabilised SAC, drawer progress reward | Accepted |
| D-031 | Data | 20% normal episodes in training; check seeds 20000–20049 | Accepted |
| D-032 | Architecture | Plate progress reward: distance to the goal square | Accepted |
| D-033 | Architecture | M5 runs: 300,000 steps, two at a time; force penalty stays 0.005 | Accepted |
| D-034 | Data | Test seeds 30000–30149, one block of 50 per training seed | Accepted |
| D-035 | Data | Rules for the noise part of H2 and for H4 | Accepted |
| D-036 | Architecture | Follow-up: does fusion that knows the noise level restore E4? | Accepted |
| D-037 | Process | The GitHub repo is public now; MIT licence | Accepted |
| D-038 | Deployment | M7: build and measure on the laptop, closed-loop check on the server (amends D-011) | Accepted |
| D-039 | Deployment | ROS message conventions for the lockstep | Accepted |
| D-040 | Deployment | Closed-loop check on check seeds, with a comparison at every step (amends D-011, D-038) | Accepted |
| D-041 | Scope | Knob task dropped (closes D-024's open point, amends D-016) | Accepted |
| D-042 | Data | The final policies are part of the repository (amends D-008, D-019, D-029) | Accepted |

---

## D-001 · Base checkpoint must cover LIBERO-Goal
2026-10-14 · Architecture · Accepted

- **Context:** The brief links `smolvla_libero_object_ft`, which is fine-tuned on LIBERO-Object. All three tasks are from LIBERO-Goal. An Object-only checkpoint would probably fail because the tasks are out of distribution, and that would break the headroom gate for the wrong reason.
- **Decision:** Use a SmolVLA checkpoint fine-tuned on LIBERO-Goal, or on all four LIBERO suites.
- **Consequences:** M1 confirms the exact checkpoint name and records it here as an amendment.

## D-002 · F/T at 20 Hz; H4 peak force from ground-truth substeps
2026-10-14 · Architecture · Accepted

- **Context:** robosuite runs about 25 physics substeps per 20 Hz control step, and `env.step` returns only the last one. Sensing at substep rate would need a hook into the sim loop and a two-rate pipeline in both Python and C++.
- **Decision:** The F/T sensor model and processing pipeline run at 20 Hz everywhere. For H4, peak and mean contact force come from simulator ground truth at every physics substep. This is used for evaluation only and never enters the observation.
- **Consequences:** The F/T rate in the brief's sensor table becomes 20 Hz. M1 confirms that ground-truth contact force can be read at substep resolution. The ground-truth leakage test also covers this force log.

## D-003 · Chunk-phase input; replanning interval N frozen at M1
2026-10-14 · Architecture · Accepted

- **Context:** SmolVLA plays its action chunk open-loop between replans while the residual changes the trajectory underneath it.
- **Decision:** Add "steps since last replan", normalised, to the residual observation, which becomes about 41-D. At the M1 gate, choose N from {5, 10} by baseline success on dev seeds and step time, then keep it fixed for all experiments.
- **Consequences:** "Replan less often (larger N)" is no longer a fallback after M1, because changing N changes the MDP and invalidates trained residuals.

## D-004 · Per-task EKF process models
2026-10-14 · Architecture · Accepted

- **Context:** The brief's single model (constant velocity plus a grasp-contact update) fits only the drawer. The plate is pushed, never grasped, so "end-effector plus fixed offset" doesn't hold. The knob rotates in place, and its position is uncertain only because of the 2 cm offset perturbation.
- **Decision:** One EKF class with a per-task config:

  | Task | Process model | Updates |
  | --- | --- | --- |
  | Drawer handle | Constant velocity | Vision + grasp contact |
  | Plate centre | Constant velocity, process noise inflated while the contact flag is on | Vision only |
  | Stove knob | Static (zero velocity, tiny process noise) | Vision only |

- **Consequences:** Every task outputs the same shape: 6-D position and velocity plus the covariance diagonal. The network input size doesn't change between tasks.

## D-005 · E3 "raw sensors" observation definition
2026-10-14 · Data · Accepted

- **Context:** H2 depends on E3 vs E4 being a fair comparison, and the brief didn't define E3's observation.
- **Decision:** E3 uses the same sensor models as E4 (noise, bias, delay, dropout), with fusion removed:
  - F/T: raw 6-D wrench in the sensor frame. No gravity compensation, bias tracking, filtering, contact flag or contact duration.
  - Camera: the last received (u, v, depth), held through dropouts, plus a valid flag and the age since the last valid measurement. No back-projection to 3-D.
  - Proprioception, VLA action, episode step and chunk phase are identical to E4.
- **Consequences:** The observation size differs from E4. Each condition trains its own network, so this is fine.

## D-006 · Statistics and the "supported" rule
2026-10-14 · Data · Accepted

- **Context:** Wilson intervals on 150 pooled episodes ignore seed-to-seed variance, so they come out too narrow.
- **Decision:**
  - Headline: Wilson 95% CI on the pooled 150 episodes (3 seeds × 50 test episodes).
  - Per-seed success shown as points on every bar, plus a min/max-across-seeds column in the tables.
  - A hypothesis is **supported** only if the intervals don't overlap **and** all 3 seeds point the same way. Otherwise it is reported as inconclusive.
  - E1 is evaluated on the same 150 test episodes, so every condition has the same n.

## D-007 · Train/dev/test seed splits; training range 25% wider
2026-10-14 · Data · Accepted

- **Context:** M1 tunes perturbation strength for the headroom gate. If that tuning used the final test episodes, E1's headline number would be tuned on the test set.
- **Decision:**
  - Three disjoint seed sets. **Train:** any seeds. **Dev:** 50 episodes per task, used for M1 tuning, gates and debugging. **Test:** 3 × 50 fixed seeds, used only in M6.
  - Training range = evaluation range widened 25% in log space around ×1: each multiplier bound is raised to the power 1.25. The knob offset is widened linearly from 2 cm to 2.5 cm.

    | Perturbation | Eval range (brief) | Train range |
    | --- | --- | --- |
    | Drawer friction / damping | ×0.5 – ×4 | ×0.42 – ×5.66 |
    | Plate mass | ×0.5 – ×3 | ×0.42 – ×3.95 |
    | Table friction | ×0.5 – ×2 | ×0.42 – ×2.38 |
    | Knob position offset | ≤ 2 cm | ≤ 2.5 cm |
    | Knob damping | ×1 – ×3 | ×1 – ×3.95 |

  - Final E1 numbers are re-run on the test seeds in M6, not copied from M1.
- **Consequences:** If the M1 headroom gate changes an evaluation range, its training range is recomputed with the same rule.

## D-008 · Storage: private checkpoints, public finals
2026-10-14 · Data · Accepted

- **Decision:**
  - **Private** Hugging Face Hub repo (working name `forceres-ckpt`): resumable checkpoints per run (model, optimizer, replay buffer, RNG), and the M3 rollout logs (one HDF5 file per episode: ground truth, clean signals, sensor-model outputs).
  - Replay buffers are deleted once a run is final (about 180 MB each at 500k steps).
  - **Public** Hub repo (working name `forceres-vla`): final policies, ONNX exports (normalisation included, see D-009) and result CSVs, published at M6 and M8.
- **Consequences:** The M3 rollout logs double as inputs for the M7 parity tests.

## D-009 · ROS2 split: sensors in bridge, normalisation in ONNX
2026-10-14 · Deployment · Accepted

- **Decision:**
  - `sim_bridge` (Python): simulator, VLA **and the sensor models**. Header stamps hold the sim time when each measurement was taken, so the EKF handles delay from stamps.
  - `/vla_action`: custom message with the 7-D action, episode step and chunk phase.
  - `residual_controller` (C++): only the F/T pipeline, the EKF and the ONNX policy.
  - Observation normalisation is built into the ONNX graph. C++ does no normalisation.
  - Lockstep runs on `/clock` sim time.
- **Why:** This matches a real robot, where the hardware produces noisy signals. The C++ node never sees ground truth, and a whole class of normalisation parity bugs disappears.

## D-010 · Parity tests per stage plus one chained
2026-10-14 · Deployment · Accepted

- **Decision:**
  - Fusion runs in float64 on both sides (NumPy and Eigen `double`).
  - Per-stage tests take their inputs from the Python logs. The F/T pipeline and the EKF must match within **1e-6** absolute. Policy outputs must match within **1e-4** across PyTorch, Python ONNX Runtime and C++ ONNX Runtime.
  - One chained test over a full logged episode, within **1e-4**.
  - The contact flag must match exactly, except for samples within 1e-9 of a hysteresis threshold.

## D-011 · Closed-loop check: laptop, drawer, 1 seed × 50
2026-10-14 · Deployment · Accepted

- **Context:** The laptop is an i5-8350U (4 cores / 8 threads) with 7.6 GB RAM and no GPU. SmolVLA on this CPU is estimated at 1–3 s per call, about 1 min per episode.
- **Decision:** Run on the laptop, drawer task, one seed's E4 policy × 50 test episodes. It passes if the ROS2 success rate falls inside **that seed's** Python E4 Wilson CI on the same 50 test seeds. The VLA runs in fp32 on CPU, with bf16 as a documented fallback if RAM runs out. Expect an overnight run.

## D-012 · EKF initialisation and gating-lockout recovery
2026-10-14 · Edge cases · Accepted

- **Decision:**
  - Initialise at the nominal object position from the scene file (prior knowledge, not ground truth) with zero velocity. The covariance is sized to the perturbation range (e.g. σ = 2 cm for the knob, wider along the drawer axis).
  - After **5 consecutive valid vision measurements** are rejected by the 99% gate, re-initialise the position from the current back-projected measurement, set velocity to 0 and reset the covariance.
  - Log the reset count as an estimator metric alongside RMSE and NIS.
  - The grasp-contact update (drawer) applies only while the contact flag is on **and** the gripper is closed beyond a threshold (from the encoder model).

## D-013 · Action clipping, time-outs, force threshold
2026-10-14 · Edge cases · Accepted

- **Decision:**
  - Clip the VLA + residual sum to the action bounds. The residual-magnitude penalty is computed on the residual before clipping.
  - Time-outs count as **truncation**, not termination. `VecResidualVLA` passes `TimeLimit.truncated` through correctly, with a unit test.
  - The force-penalty and H4 safety threshold for each task is the **95th percentile of peak contact force across the VLA's successful nominal episodes** (dev seeds), set in M1.

## D-014 · Gravity compensation calibrated once offline
2026-10-14 · Edge cases · Accepted

- **Context:** Gripper mass doesn't change between episodes. Only object properties are perturbed.
- **Decision:** Calibrate once, offline. Run a scripted free-space trajectory with about 20 wrist orientations through the sensor model, solve for mass, centre of mass and initial bias by least squares, and save the result to the fusion config. Python and C++ load the same file. Per-episode drift is handled only by the EMA bias tracker during non-contact phases.

## D-015 · No fixed deadline; M5 compute estimate
2026-10-14 · Scope · Accepted

- **Decision:** No fixed deadline (portfolio project). Rough estimate: 3–5 GPU-hours per 300k-step run. With 36 runs in M5, that's about 110–180 GPU-hours, or 4–6 weeks of Kaggle quota.
- **Consequences:** The measured M1 estimate replaces these numbers. Record it here as an amendment.

## D-016 · Drawer vertical slice first; M7 in parallel
2026-10-14 · Scope · Accepted

- **Decision:**
  - Order: drawer (E2 → E4 → E3 → E6, 3 seeds each) → mini-M6 on the drawer → plate → knob.
  - **E2 gate per task:** if E2 doesn't beat E1 on dev seeds, skip the remaining conditions for that task and report it as having no residual headroom.
  - M7 starts on the laptop after the drawer slice and runs in parallel with plate and knob training on Kaggle.
- **Why:** A complete H1–H4 result on one task comes early, and laptop work doesn't compete with Kaggle quota.

## D-017 · Living docs: DECISIONS.md, PLAN.md
2026-10-14 · Process · Accepted

- **Decision:** The brief is kept as the frozen original spec. This file holds decisions and [PLAN.md](PLAN.md) holds milestone status. Both are kept up to date as work goes on.

## D-018 · uv, Python 3.12, pinned stack, CPU/CUDA torch extras
2026-10-14 · Tooling · Accepted

- **Context:** The brief asked for Python 3.10+ with every version pinned in M0. LeRobot 0.6.1 (current, Aug 2026) requires Python ≥ 3.12. Its `libero` extra pulls in `hf-libero 0.1.4`, which pins robosuite 1.4.0 and MuJoCo < 3.9.
- **Decision:**
  - uv with one `uv.lock` for the laptop, Colab and Kaggle. Python is pinned to 3.12 (`requires-python >=3.12,<3.13`).
  - Key pins: lerobot 0.6.1, hf-libero 0.1.4, robosuite 1.4.0, mujoco 3.8.1, torch 2.11.0, torchvision 0.26.0, transformers 5.5.4, gymnasium 1.4.0, numpy 2.2.6.
  - Torch comes through two mutually exclusive extras: `cpu` (laptop, CI) and `cu126` (Colab/Kaggle T4, sm_75). CUDA 12.6 is chosen over 12.8 because it tolerates older drivers.
  - The simulator stack sits in a `sim` extra. CI installs only the core and dev dependencies, so the CPU maths tests stay fast.
  - The `egl-probe` build (via robomimic) gets CMake 3.x as an extra build dependency, so no system CMake is needed. CMake 4 rejects its old `CMakeLists.txt`.
  - `forceres.envs.headless.configure()` must run before LIBERO is imported. It writes `~/.libero/config.yaml` (LIBERO otherwise blocks on an interactive stdin prompt) and defaults `MUJOCO_GL` to `egl`.
- **Consequences:** Every sim command is `uv run --extra sim --extra cpu|cu126 …`. The brief's fallback "pin the LeRobot commit hash" is covered by the lockfile. LIBERO assets download automatically on first use from the HF dataset `lerobot/libero-assets` into `~/.cache/libero/assets`.

## D-019 · Local git first; private GitHub repo until M8; repo names
2026-10-14 · Process · Accepted

- **Decision:**
  - The repo is local-only for now. No GitHub remote yet, so the M0 "CI is green" check is deferred until one is added. Until then the CI steps are replayed locally in a clean core-only environment.
  - Once the repo is pushed it stays private until M8, then becomes public for the write-up.
  - Names: GitHub `Prennoy99/forceres-vla`. Hugging Face: `forceres-ckpt` (private) and `forceres-vla` (public), created when first needed, under my Hugging Face account.
- **Consequences:** Colab gets the code from a `git archive` tarball until the remote exists. The notebook also accepts a clone URL with a `GH_TOKEN` secret.

## D-020 · University A6000 server replaces Colab and Kaggle; GPU 1 only
2026-12-24 · Compute · Accepted

- **Context:** The brief, D-015 and D-016 plan GPU work around Colab sessions and Kaggle's weekly quota of about 30 GPU-hours. Two university servers are now available. The A100 server (4 × 40 GB) had only 59 GB of free disk; the A6000 server (2 × 48 GB, 64 CPU threads, 125 GB RAM) had 394 GB.
- **Decision:**
  - All GPU work runs on the A6000 server (SSH alias `adserver`). Colab and Kaggle are no longer used. The A100 server is the fallback if M1 shows that more GPUs or CPU threads are needed.
  - Use **GPU 1 only**, for compute and rendering. GPU 0 stays free for other work. Whether to add GPU 0 is decided after M1, before M5.
  - Everything lives in `~/forceres-vla` on the server: `repo/` (checkout and `.venv`), `bin/` (uv) and `home/` (caches, models, assets). `scripts/server_env.sh` redirects `HOME` for project shells and sets the GPU. No admin rights and no system-wide installs.
  - Code is copied from the laptop with rsync, so no GitHub remote is needed. Results are copied back after every run. The folder is deleted only when the project's GPU work is finished and the copies are checked.
- **Consequences:**
  - Replaces the Colab/Kaggle parts of D-015, D-016, D-018 and D-019. The rest of those decisions stands, including the `cu126` extra, which the server uses.
  - The weekly quota no longer applies. The M5 estimate becomes wall-clock days on the server, bounded by its shared CPU, memory and disk.
  - M0 acceptance changes from "laptop and Colab" to "laptop and server".

## D-021 · Base checkpoint: `lerobot/smolvla_libero`
2026-12-24 · Architecture · Accepted

- **Context:** D-001 requires a SmolVLA checkpoint that covers LIBERO-Goal and leaves the exact name to M1. Two well-used candidates load in LeRobot 0.6.1. The dataset `lerobot/libero` that the chosen one was trained on contains 40 tasks, including our three.
- **Evidence:** 10 nominal episodes per task, replanning every 10 steps, seed 1000. A selection check, not a headline result.

  | Checkpoint | Drawer | Plate | Knob |
  | --- | --- | --- | --- |
  | `lerobot/smolvla_libero` | 10/10 | 10/10 | 10/10 |
  | `HuggingFaceVLA/smolvla_libero` | 6/10 | 6/10 | 9/10 |

- **Decision:** Use `lerobot/smolvla_libero`, pinned to revision `1611e7bf8e0769ca05e39c7604fdee32a96dd82d`.
- **Consequences:**
  - It expects cameras named `camera1` and `camera2`, so `observation.images.image` and `observation.images.image2` must be renamed to those.
  - Nominal success is near its ceiling, so any headroom for the residual has to come from the perturbations. The M1 headroom gate decides whether they are strong enough.

## D-022 · Generated layouts for train and dev; the 50 official layouts for test only
2026-12-24 · Data · Accepted

- **Context:** D-007 asks for disjoint train, dev and test seeds, but LIBERO ships only 50 fixed initial states per task. Splitting by seed alone would reuse the same scene layouts everywhere.
- **Evidence:** Without the fixed states, LIBERO samples a layout from the seed. Object positions cover nearly the same area as the fixed ones, and a seed always gives the same layout. The VLA solved 27/30 nominal episodes on sampled layouts and 30/30 on fixed ones.
- **Decision:**
  - **Train and dev:** sampled layouts. Dev seeds are 10000 to 10049; training seeds start at 1000000.
  - **Test:** the 50 official layouts, each used once per trained policy with its own perturbation draw. This keeps 3 × 50 = 150 episodes (D-006).
- **Consequences:** "Nominal" in M1 means original physics on sampled layouts. The first 10 official layouts were used once, under nominal physics, to choose the checkpoint (D-021). They are not used again before M6.

## D-023 · Replanning interval N = 10
2026-12-24 · Architecture · Accepted

- **Context:** D-003 picks N from {5, 10} by dev-seed success and step time, then freezes it.
- **Evidence** (`results/m1/gate_summary.csv`, 50 dev episodes per cell): on the perturbed drawer, N = 10 solved 26/50 and N = 5 solved 18/50 on the same seeds. The other tasks differ by at most 2 episodes. N = 10 also needs half as many VLA calls.
- **Decision:** N = 10, fixed for all experiments.

## D-024 · Perturbation definitions and ranges after the headroom gate; knob task put on hold
2026-12-24 · Scope · Accepted

- **Context:** Three of the brief's perturbations do little or nothing in LIBERO as written:
  - The drawer's dry friction is 0, so a multiplier has no effect.
  - MuJoCo takes the larger friction of two touching geoms (plate 0.95, table 0.6), so scaling only the table is hidden by the plate.
  - The plate weighs 11.5 g, so x3 is still negligible.

  A 2 cm knob offset can also place the knob inside the burner, which made the simulation unstable.
- **Decision:**

  | Task | Evaluation range | VLA alone, nominal | VLA alone, perturbed |
  | --- | --- | --- | --- |
  | Drawer | dry friction 20–60 N, damping x0.5–x4 | 47/50 | 26/50 |
  | Plate | sliding friction x0.5–x2 (plate and table together), mass x0.5–x3 | 46/50 | 24/50 |
  | Knob | offset up to 2 cm, damping x1–x3 | 49/50 | 48/50 |

  - Drawer and plate pass the headroom gate and go ahead. Training ranges are 25% wider on both sides (D-007).
  - The knob fails the gate: the VLA is above 90% when perturbed. Single changes only stop it at unrealistic levels: dry friction of 8 Nm still gives 9/10 and 15 Nm gives 0/10, and 15 Nm means over 400 N at the knob's 3.4 cm radius. It is put on hold, and whether to replace it with another LIBERO-Goal task is decided after the drawer slice (D-016).
  - Collisions between a shifted knob and the stove body are switched off.
- **Consequences:** M5 has 24 runs instead of 36. The plate failures come from dragging the plate by friction from above, which stops working at about x1.2. Whether a small residual can fix that is open, and the E2 gate (D-016) will show it.

## D-025 · Contact force averaged over one control step for H4 and the force penalty
2026-12-24 · Data · Accepted

- **Context:** D-002 and D-013 use the highest force of any single 2 ms substep. In successful nominal episodes the 95th percentile of that is 725 N (drawer) and 513 N (plate). These are very short impacts between stiff simulated contacts, well above what the arm sustains.
- **Decision:** Average the ground-truth contact force over each control step (25 substeps, 50 ms) and use the highest such value per episode. The thresholds from D-013 become **160 N** (drawer) and **122 N** (plate). The single-substep peak is still logged.
- **Consequences:** The force penalty and H4 react to sustained pushing, which the residual can control, and not to solver spikes.

## D-026 · Sensor model details the brief leaves open; k scales noise, not timing
2026-12-24 · Data · Accepted

- **Context:** The brief gives the main sensor values and says that all parameters scale with k. Some values were missing, and scaling delays would give half steps at k = 0.5 and change what "delay" means between conditions.
- **Decision**, in `configs/sensors.yaml`:
  - k scales noise, bias, drift and dropout. Rates and delays stay fixed. Dropout is capped at 95% (occlusion at k = 4 would be 200%).
  - Force/torque bias: a random offset per episode (0.5 N, 0.02 Nm) plus a random walk of 0.03 N and 0.0012 Nm per step, about 0.5 N after a full episode.
  - A lost force sample repeats the last received value and is flagged. A lost image simply never arrives.
  - Gripper finger encoders: 0.2 mm noise.
  - Joint velocities are finite differences of the noisy positions, and the hand pose comes from forward kinematics of the noisy joints.
  - Tracked points: centre of the drawer's handle bar, plate centre, centre of the knob's grip. The camera is `agentview`.
  - Every sensor has its own random stream, so the same seed gives the same draws for every k and every condition.
- **Consequences:** At k = 1 a camera measurement is off by about 12 mm in 3-D. That is the raw vision error the EKF has to beat in M3.

## D-027 · M3 rollout logs stay on the server and laptop for now
2026-12-24 · Data · Accepted

- **Context:** D-008 stores rollout logs in a private Hugging Face repo. That made sense with short-lived Colab and Kaggle sessions. The server (D-020) keeps its files, and the logs are small.
- **Decision:** Keep the logs in `outputs/rollouts/` on the server, copied to the laptop with `scripts/sync_server.sh pull`. A Hugging Face repo is created when checkpoints or public results need one.

## D-028 · Contact update: the object moves with the hand, for drawer and plate
2026-12-24 · Architecture · Accepted · amends D-004 and D-012

- **Context:** D-004 and D-012 planned a contact update for the drawer only: handle position = hand position plus a fixed offset, used while the gripper is closed. The recorded episodes don't fit that. The VLA hooks the handle with open fingers (gap about 78 mm), so the "gripper closed" condition would never be met. The plate, planned as vision only, moves at almost the same speed as the hand while it is dragged.
- **Decision:**
  - While the contact flag is on and the hand is within a set distance of the estimate (5 cm drawer, 9 cm plate), the EKF gets the hand's velocity as a measurement of the object's velocity. It is gated like a camera measurement. The gripper-closed condition is dropped.
  - Contact is decided on the unfiltered load (3 N on, 1.5 N off), so the filter adds no delay. The output wrench uses a first-order 3 Hz low-pass, which has less lag than the brief's second-order filter and doesn't overshoot.
  - Of the offline calibration (D-014), only the mass and centre of mass are used. Each episode has its own bias (D-026), which the running average finds.
- **Evidence:** On the tuning episodes (10000-10009), RMSE fell from 7.7 mm with the fixed offset to 6.5 mm on the drawer, and from 16.7 mm with the camera only to 10.0 mm on the plate. Results on the 20 held-out episodes are in `results/m3/fusion_scores.csv`.
- **Consequences:** The rule is wrong when the plate slips, pops up or flips under the hand. Those short events cause most of the large errors and the resets, mainly in failed episodes. All settings are in `configs/fusion.yaml`.

## D-029 · Training checkpoints stay on the server for now
2026-12-24 · Data · Accepted · amends D-008

- **Context:** D-008 backs up checkpoints and the replay buffer to a private Hugging Face repo, because Colab and Kaggle sessions lose their disk. The server (D-020) keeps its files.
- **Decision:** Resume checkpoints and replay buffers stay on the server, inside the project folder. Final policies are small and are copied to the laptop with `scripts/sync_server.sh pull`. Public finals still go to the Hub as in D-008.
- **Consequences:** A disk failure on the server loses the running training, but not the finished policies.

## D-030 · Residual training setup: shared VLA calls, stabilised SAC, drawer progress reward
2026-12-24 · Architecture · Accepted

- **Context:** The brief leaves the training details open. Plain SAC lost the VLA's good starting point as soon as learning began, and one run fell to 0/50 halfway through. All settings are in `configs/residual.yaml`.
- **Decision:**
  - **Environment:** 16 robots replan together, because a VLA call costs almost the same for 1 as for 16. A robot that finishes early waits; its waiting steps are not learned from.
  - **Limits:** the correction is at most 0.3 (position) and 0.15 (rotation) of the action range of -1 to 1.
  - **Changes to SAC:** the policy starts at zero correction and stays frozen for 20,000 steps while the critic learns; 4 of 16 robots keep near-zero corrections throughout; the entropy bonus is left out of the critic's target; the critic uses layer normalisation; an anchor term pulls the policy towards zero.
  - **Update schedule:** 0.25 updates per step with batches of 1024, because an update takes about 24 ms on the server whatever its size.
  - **Reward:** +1 for success and up to +1 for drawer progress. The brief lists progress as an ablation; the runs without it are kept as that ablation.
  - **Observation:** the object's position is given relative to the hand. E2 also sees the episode's true friction and damping. E6 drops the force sensor from the object tracker as well, not only from the policy's inputs.
- **Evidence:** one training run each, 100,000 steps, see PLAN.md M4. The settings were chosen on dev seeds 10000 to 10049.
- **Consequences:** With one run per variant, the gain from the progress reward (42/50 against 39/50 on new episodes) is not established.

## D-031 · 20% normal episodes in training; check seeds 20000–20049
2026-12-24 · Data · Accepted · amends D-007 and D-022

- **Context:** Training used only perturbed drawers (16 to 75 N of friction). On the normal drawer (0 N), the E2 policy solved 23/50, against 47/50 for the VLA alone. Most failures missed the handle.
- **Evidence:** The cause is E2's friction input, which was never 0 in training. Told 20 N or 35 N instead, the same policy solved 50/50 on the same normal drawers. E4 has no such input and solved 49/50.
- **Decision:** 20% of training episodes use the original physics. Every trained policy is also evaluated on normal physics. Seeds 20000 to 20049 are used only for checks, never for choosing settings, because the dev seeds are now used for tuning.
- **Consequences:** The M4 trials were trained without normal episodes. The change has unit tests but no training run yet.

## D-032 · Plate progress reward: distance to the goal square
2026-12-25 · Architecture · Accepted · extends D-030

- **Context:** D-030 defines the progress reward for the drawer only. LIBERO counts the plate as done when its centre is inside a square of 8 cm in front of the stove.
- **Decision:** Plate progress is 1 minus the horizontal distance to the edge of that square, divided by the distance at the start, and limited to 0 to 1. It is worth up to +1 in total, as for the drawer. Overshooting lowers it again, because pushing the plate too far is a common failure at low friction.
- **Evidence:** The square matches the simulator's success label in 29 of 30 recorded episodes. The other is a success about 1 mm outside the edge. The first E2 trial with this reward solved 34/50 new perturbed episodes, against 25/50 for the VLA alone (PLAN.md, pre-M5 trials).
- **Consequences:** Like the drawer's, it uses simulator truth, which only the reward sees. There is no plate run without it, so its own effect is not measured.

## D-033 · M5 runs: 300,000 steps, two at a time; force penalty stays 0.005
2026-12-25 · Architecture · Accepted

- **Context:** In the pre-M5 trial, E4 exceeded 160 N on the drawer more often than the VLA alone. At 0.005 the force penalty costs less than 0.001 per episode, so it has no effect.
- **Evidence:** A penalty of 0.25 was tried with two seeds. The criteria were set beforehand: each run solves at least 32/50 perturbed tuning episodes and exceeds 160 N in at most 10. Seed 0 reached 29/50 with 6 over, seed 1 37/50 with 10 over. One run missed the success criterion, so the trial did not pass.
- **Decision:** The penalty stays at 0.005. M5 runs have 300,000 steps, two at a time on GPU 1. Each task starts with its three E2 runs, and the rest waits for the E2 gate (D-016).
- **Consequences:** Nothing in training discourages hard pushing in practice, so H4 may not be supported. The stronger penalty did lower the force in both runs, and the miss is within the difference between runs, so this is a rule-based choice and not proof that 0.25 hurts. Changing it later means repeating the runs that used 0.005.

## D-034 · Test seeds 30000–30149, one block of 50 per training seed
2026-12-26 · Data · Accepted · completes D-007 and D-022

- **Context:** D-007 asks for 3 × 50 test seeds and D-022 for the 50 official layouts, each used once per trained policy. Neither fixes the numbers.
- **Decision:**
  - A policy trained with seed s is tested on seeds 30000 + 50 s to 30049 + 50 s. Within a block, the n-th seed uses the n-th official layout.
  - Conditions with the same training seed therefore meet identical episodes. The three blocks share the layouts, but each has its own perturbations and noise.
  - The VLA alone meets all 150 episodes, as D-006 asks.
  - Only the last policy is tested. Test seeds without official layouts, or official layouts with other seeds, raise an error.
- **Consequences:** The 150 episodes cover 50 layouts, not 150. The first 10 layouts were seen once under normal physics when the checkpoint was chosen (D-021).

## D-035 · Rules for the noise part of H2 and for H4
2026-12-26 · Data · Accepted · extends D-006

- **Context:** D-006 compares success rates. It does not say when the gap between E4 and E3 "widens with noise" (H2) or when the residual "reduces peak contact force" (H4). The rules were fixed before any test episode was run.
- **Decision:**
  - **H2, noise part:** supported only if E4's lead over E3 is larger at k = 4 than at k = 1 for all three seeds, and the 95% intervals of E4 and E3 at k = 4 do not overlap.
  - **H4:** supported only if E4 exceeds the task's force threshold (160 N on the drawer, D-025) in fewer perturbed test episodes than the VLA alone for all three seeds, each on the same 50 episodes, and the 95% intervals of the two shares do not overlap.
  - Anything else is inconclusive, as in D-006.
  - Results are also reported without the first 10 official layouts, which were seen when the checkpoint was chosen (D-021). This is a check, not the main result.
- **Consequences:** Median peak forces are still reported, but do not decide H4.

## D-036 · Follow-up: does fusion that knows the noise level restore E4?
2026-12-27 · Architecture · Accepted · follows M6a

- **Context:** In M6a, E4 collapses at k = 2 and 4. The fusion settings (`camera_std`, contact thresholds) assume k = 1. On the recorded dev episodes, settings scaled with k remove the false contacts and more than halve the position error at k = 4. They also raise the uncertainty that the policy sees further beyond its training range (outside it 95% of the time at k = 4, against 68% as used).
- **Decision:** test the three trained drawer E4 policies on the perturbed tuning episodes (10000–10049) at k = 2 and 4, in three versions. E3 runs on the same episodes for comparison. Nothing is retrained.
  - A: as used.
  - B: fusion settings scaled with k (`--match-noise`).
  - C: B, and the reported uncertainty capped at the 99.9% quantile of E4's training data (`--match-noise --cap-std`).
- **Rule, fixed before the runs:** B or C works if, at k = 2, E4 solves more episodes than A for all three seeds, and at least as many as E3 in total. The k = 4 results are reported but do not decide.
- **Consequences:**
  - The M6a verdicts stay as they are. This is an exploratory follow-up, prompted by test results, and no test episode is used.
  - At k = 1, B is identical to A, so training is not affected.
  - B and C are told the true k. That is a diagnosis, not a deployable fix. If one works, the next step is to estimate k from the sensor readings; on the recorded episodes, the first second gives about 1.9 for k = 2 and 3.5 to 3.9 for k = 4 (medians).
  - If neither works, it is reported as a limitation.
- **Outcome (2026-12-27):** neither works. At k = 2, A solves 66 of 150, B 65 and C 77, against 108 for E3. Seed 2 gets worse with both. The fusion settings are therefore not the whole reason for the collapse, although B cuts the position error at k = 4 from 58 to 25 mm. Reported as a limitation; numbers in PLAN.md.

## D-037 · The GitHub repo is public now; MIT licence
2026-12-27 · Process · Accepted · supersedes the "private until M8" part of D-019

- **Context:** D-019 kept the GitHub repo private until the write-up. The drawer results are complete, and the README says what is finished and what is not.
- **Decision:** `Prennoy99/forceres-vla` is public from the first push. The code is under the MIT licence.
- **Consequences:** Unfinished work is visible, so the README status has to stay current. CI runs on every push. The Hugging Face names in D-019 stand.

## D-038 · M7: build and measure on the laptop, closed-loop check on the server
2026-12-27 · Deployment · Accepted · amends D-011

- **Context:** D-011 runs the closed-loop check on the laptop. One simulator needs about 2.5 GB there and ran it out of memory on 2026-12-24; the VLA comes on top. The laptop has about 2 GB of RAM and 13 GB of disk free. The server has rootless Podman and the same Ubuntu 24.04 and Python 3.12 as the ROS 2 Jazzy image. Whether the image runs there with the GPU is not tested yet.
- **Decision:**
  - The laptop builds the C++ node in Docker (`ros:jazzy-ros-base`, 306 MB download) and runs the parity tests and the latency benchmark. Neither needs the simulator or the VLA.
  - The closed-loop check runs on GPU 1 of the server in the same image, after the plate runs. Image storage stays inside `~/forceres-vla`.
  - It uses the drawer E4 policy with training seed 0 and its 50 test episodes. The pass rule of D-011 stands. The number of episodes with the same outcome as in Python is reported too, because the interval for 50 episodes is wide.
- **Consequences:** The latency numbers come from the laptop CPU, as the brief asks. If Podman does not work, the fallback is the laptop, overnight, with nothing else open.

## D-039 · ROS message conventions for the lockstep
2026-12-27 · Deployment · Accepted 2026-12-28 · extends D-009

- **Context:** The C++ node has to know when a control step is complete, and which readings are new. The brief's topics leave both open.
- **Proposal:**
  - Every step, the bridge sends `/joint_states`, `/ft_sensor/raw`, `/object_observation` and `/vla_action` once. The node answers when it has all four, and the bridge waits for the answer.
  - Stamps are measurement times. If a force reading is lost, the last one is sent again with its old stamp, so a reading is new exactly when its stamp is newer. If the first reading of an episode is lost, the held value is stamped one step earlier than usual.
  - `episode_step` 0 resets the node. Simulated time never goes back between episodes.
  - `/residual_action` holds the correction before scaling, and the time the node needed. Scaling and clipping stay in the bridge, where the Python environment already does them.
  - The C++ code supports only the settings that E4 uses (first-order filter, velocity contact update). It stops with an error for anything else.
- **Consequences:** A real robot would need a timer instead of the lockstep. That is outside this project. The test data includes the drawer E4 policy of seed 0 (326 KB), so it becomes public with the next push.

## D-040 · Closed-loop check on check seeds, with a comparison at every step
2026-12-28 · Deployment · Accepted · amends D-011 and D-038

- **Context:** D-011 and D-038 run the ROS 2 closed loop on 50 test episodes. A fault in the bridge would mean running them again, but test episodes are used once (D-007). The pass rule is also wide: a small fault could go unnoticed.
- **Decision:**
  - The check uses the drawer E4 policy of seed 0 on the perturbed check episodes 20000–20049. In Python it solved 36 of 50 there, so 30 to 41 pass (Wilson 95% interval).
  - At every step, the Python fusion layer and policy get the same sensor readings as the C++ node. The largest difference between the two corrections must stay within 1e-4, the limit of D-010. The C++ correction is the one that moves the robot.
  - The number of episodes that end as in the Python run is reported too.
  - The simulator, the VLA and the sensor models run in the project's Python environment, not in the container. They send each step's readings to the `sim_bridge` node through a Unix socket in the repository folder. `sim_bridge` and the C++ node run in the container. This narrows D-009, which has the simulator inside `sim_bridge`, and D-038 ("in the same image"): the container needs neither the GPU nor the simulator. The topics and their content stay as in D-009 and D-039.
- **Consequences:** The check is no longer a second result on the test episodes. It shows that the deployed controller behaves like the Python one.

## D-041 · Knob task dropped
2026-12-29 · Scope · Accepted · closes the open point of D-024, amends D-016

- **Context:** D-024 put the knob task on hold because it fails the headroom gate: the VLA alone solves 49 of 50 normal and 48 of 50 perturbed tuning episodes. Drawer and plate are now finished.
- **Decision:** No training and no final test on the knob task. The study covers two tasks, the drawer and the plate.
- **Why:** At 96% there is almost nothing left for a correction to improve, so none of H1 to H4 could be tested there. Making the task hard enough needed unrealistic friction (D-024). The runs would take about 10 hours.
- **Consequences:** The knob baseline is still reported, as a task without headroom. The claims are limited to two tasks. M5c is dropped, and M6 combines drawer and plate.

## D-042 · The final policies are part of the repository
2026-12-29 · Data · Accepted · amends D-008, D-019 and D-029

- **Context:** D-008 publishes the final policies and results on the Hugging Face Hub. All 24 final policies together are only 7.5 MB, and the results are already in the repository.
- **Decision:** The last policy of each of the 24 runs, with its training configuration, is in `trained/<run>/`. The scripts use it when `outputs/train/<run>/` does not exist. Intermediate snapshots, resume checkpoints and replay buffers stay on the server.
- **Why:** A clone is enough to repeat the evaluations without training. No account and no second place to keep up to date.
- **Consequences:** The files stay in the git history for good, so only final policies go there. Publishing on the Hub is still possible later.
