# Plan

**Current milestone:** M0 to M7 are done. M8 (write-up) is next and waits for confirmation. The study covers the drawer and the plate; the knob task is dropped (D-041) · **Last updated:** 2026-12-29

Milestone status and acceptance results. Scope comes from the [technical brief](ForceRes-VLA%20Technical%20Brief.md) as amended by [DECISIONS.md](DECISIONS.md). Updated at the end of every milestone.

## Execution order

```
M0 → M1 (gate) → M2 → M3 → M4 → M5a drawer → M6a drawer ─┬→ M5b plate → M6b plate → M6 full ─┬→ M8
                                                          └→ M7 ROS2 + C++ (laptop) ───────────┘
```

M7 runs on the laptop in parallel with training on the GPU server (D-016, D-020).

## Status

| ID | Milestone | Status | Runs on |
| --- | --- | --- | --- |
| M0 | Scaffold and environment | Done | Laptop, server |
| M1 | Baseline and feasibility (gate) | Done | Server |
| M2 | Sensor models | Done | Laptop |
| M3 | Fusion layer | Done | Laptop |
| M4 | Residual RL infrastructure | Done | Server |
| M5a | Training: drawer | Done | Server |
| M6a | Evaluation: drawer | Done | Server |
| M5b | Training: plate (the knob, M5c, is dropped: D-041) | Done | Server |
| M6 | Full evaluation and analysis | Done | Server, laptop |
| M7 | ROS2 + C++ deployment | Done | Laptop, server |
| M8 | Write-up | In progress: final check and push left | Laptop, server |

## Milestones

### M0 · Scaffold and environment
- Run `git init`, create the repo skeleton from the brief, set up CI (lint plus an empty test), and pin every version.
- Install LeRobot + LIBERO and get headless rendering working on the GPU server (D-020) and the laptop.
- Create `results/gpu_hours.csv` for the GPU-hours log.
- **Accept:** one LIBERO episode runs and saves a video on both machines; CI is green.

| Check | Result |
| --- | --- |
| Repo skeleton, `uv.lock`, pinned versions (D-018) | Done |
| `results/gpu_hours.csv` created | Done |
| Laptop: headless episode + video | **Pass.** EGL (Mesa), `libero_goal` task 0, 100 steps, 41.8 ms/step mean (p95 51.3 ms), 256×256 frames verified visually |
| GPU server: headless episode + video | **Pass.** RTX A6000 (GPU 1, compute and rendering), same task and seed, 100 steps, 17.9 ms/step mean (p95 18.3 ms), video copied to the laptop and verified visually |
| CI green | **Pass** (2026-12-27, first push, `3c372a6`): ruff and 109 CPU tests |

### M1 · Baseline and feasibility (gate)
Use **dev seeds** for all of it (D-007).
- [x] Find and record the name of a SmolVLA checkpoint that covers LIBERO-Goal (D-001): `lerobot/smolvla_libero`, 30/30 nominal episodes (D-021)
- [x] Confirm the exact LIBERO-Goal names for the three tasks. Found in M0 (`libero_goal` task IDs): 0 `open_the_middle_drawer_of_the_cabinet`, 5 `push_the_plate_to_the_front_of_the_stove`, 7 `turn_on_the_stove`
- [x] Confirm the F/T sensor attribute name, and that its values change on contact: `robot.ee_force` and `robot.ee_torque`; about 5 N in free space, 147–335 N mean when pressed down (`forceres-probe-force`)
- [x] Confirm ground-truth contact force can be read at substep resolution (D-002): 25 substeps per step. Reading only the last one missed up to 431 N of a peak
- [x] Find the episode step limit for LIBERO-Goal (D-013): 300 steps. LeRobot never reports truncation, so `PerturbedLiberoEnv` applies the limit
- [x] Implement the perturbations, using the train and eval ranges from D-007. Three had to be redefined (D-024)
- [x] Run the nominal and perturbed baselines (50 dev episodes per task) and pass the headroom gate: drawer and plate pass, the knob does not (D-024)
- [x] Choose N from {5, 10} and freeze it (D-003): N = 10 (D-023)
- [x] Set each task's force threshold to the p95 of E1's successful nominal peak force (D-013): 160 N drawer, 122 N plate with the 50 ms average (D-025)
- [x] Measure the time per VLA call and per env step, and write the M5 GPU-hour estimate (replaces the rough one in D-015)
- **Accept:** baseline table with CIs; headroom gate passed; estimate written. Stop and report the estimate before M5, and decide then whether to add GPU 0 (D-020).

**Baseline (E1, dev seeds, N = 10, 50 episodes per cell, Wilson 95% CI)**, from `results/m1/gate_summary.csv`:

| Task | Nominal | Perturbed | Gate (10–90% perturbed) |
| --- | --- | --- | --- |
| Drawer | 47/50 (0.84–0.98) | 26/50 (0.39–0.65) | Pass |
| Plate | 46/50 (0.81–0.97) | 24/50 (0.35–0.61) | Pass |
| Knob | 49/50 (0.90–1.00) | 48/50 (0.86–0.99) | Fail: too easy |

**Speed on one RTX A6000:** a VLA call takes 198 ms for one environment and 262 ms for a batch of 8. An environment step takes about 21 ms and a reset 1.3 s.

**M5 estimate:** 1–2 hours per 300k-step run with 8 environments, so 24–48 run-hours for 24 runs (two tasks), or about 1–2 days on GPU 1 with some runs in parallel. The SAC update time is assumed, not measured; M4 replaces this figure.

### M2 · Sensor models
- Noise, bias drift, delay, dropout and occlusion at 20 Hz (D-002), all scaled by the global multiplier k.
- **Accept:** statistical unit tests for each effect; plots of clean vs modelled signals for one episode.

| Check | Result |
| --- | --- |
| Noise, bias, drift, delay, dropout, occlusion, scaling with k | **Pass.** Statistical tests, each standard deviation within 10% |
| Arm kinematics and camera model against MuJoCo | **Pass.** Hand pose within 1e-6; projected point falls on the object in rendered images |
| Clean vs modelled plots | Done: `results/figures/sensors_drawer_10000.png`, `sensors_plate_10001.png` |
| Raw camera error (k = 1) | 12.9 mm RMSE drawer, 11.9 mm plate |


### M3 · Fusion layer
- F/T pipeline with offline gravity calibration (D-014), and contact detection.
- EKF with per-task models (D-004), initialisation and lockout reset (D-012), and delay handling from timestamps.
- Rollout logs (HDF5) in `outputs/rollouts/` on the server and laptop (D-027).
- **Accept:** EKF RMSE clearly below raw vision error; NIS inside its 95% band most of the time; reset count reported; contact-detection precision and recall reported; CPU-only tests pass.

Tuned on dev episodes 10000–10009, scored on 10010–10029 with the settings fixed (30 perturbed episodes recorded per task).

| Check | Drawer | Plate |
| --- | --- | --- |
| Position RMSE, fused | **6.6 mm** | **12.0 mm** |
| Position RMSE, raw camera, fresh images only | 12.8 mm | 13.3 mm |
| Position RMSE, raw camera, last image held at every step | 13.6 mm | 19.1 mm |
| Position RMSE, EKF without the contact update | 7.3 mm | 21.0 mm |
| Median error, fused | 5.6 mm | 7.8 mm |
| NIS inside its 95% band | 96.6% (mean 2.75, ideal 3) | 93.4% (mean 3.13) |
| EKF resets in 20 episodes | 0 | 6 |
| Contact detection against the present moment, precision / recall | 0.96 / 0.98 | 0.94 / 0.97 |
| Same, allowing for the sensor's one-step delay | 0.97 / 1.00 | 0.97 / 1.00 |

- **Acceptance:** pass for the drawer. The plate is clearly below the held camera value, but only slightly below a single fresh image. Its large errors are short events where the plate pops up or flips, mostly in failed episodes. It was not re-tuned on the held-out episodes.
- **Gravity calibration** (`configs/ft_calibration.yaml`): 0.491 kg against 0.520 kg in the simulator, centre of mass 150 mm against 142 mm. The 0.3 N error is below the contact threshold.
- **Figures:** `results/figures/fusion_drawer_10011.png`, `fusion_plate_10011.png`.

### M4 · Residual RL infrastructure
- `VecResidualVLA` with batched VLA calls and the chunk-phase input (D-003). Clip after the sum (D-013).
- E2, E3 (D-005) and E4 observation builders, plus the ground-truth leakage test.
- Truncation unit test (D-013); checkpoint and resume on the server's disk (D-029).
- **Accept:** with the residual forced to zero, success matches E1 within its CI; a killed run resumes correctly; a short E2 run on the drawer shows learning progress.

| Check | Result |
| --- | --- |
| Zero residual against E1 | **Pass.** Drawer 24/50 (E1: 26/50), plate 24/50 (24/50); 94 of 100 episodes end the same way |
| Killed run resumes | **Pass.** Continued from the last checkpoint at 40,000 steps, no seed used twice, no workers left behind |
| Ground-truth leakage | **Pass.** Tests fail if E3, E4 or E6 receive ground truth, or change without a new sensor reading |
| Learning progress on the drawer | **Pass**, see below |

**Drawer trials**, one training run each, 100,000 steps, last policy. "Tuning" episodes are dev seeds used to choose settings, "new" ones are seeds 20000 to 20049:

| Policy | Perturbed, tuning | Perturbed, new | Normal, tuning | Normal, new |
| --- | --- | --- | --- | --- |
| VLA alone | 24/50 | 23/50 | 47/50 | 47/50 |
| E4, realistic sensors | 36/50 | 32/50 | 49/50 | 50/50 |
| E2, simulator knowledge | 46/50 | 42/50 | 23/50 | 33/50 |
| E2 without progress reward | 37/50 | 39/50 | 39/50 | 44/50 |

- On the new perturbed episodes, E4 fixes 11 of the VLA's failures and breaks 2 of its successes (exact sign test p = 0.02).
- E2 fails on the normal drawer because of its friction input (D-031). E4 is not affected.
- Above 50 N of friction E4 solves 5/18 new episodes, the VLA alone 0/18.
- **Speed:** 72 steps per second for each of two runs in parallel, so about 1.2 h per 300,000-step run and 14 to 15 h for 24 runs. Each run needs about 40 GB of the server's 125 GB of memory.

**Before M5: short trials** (100,000 steps, seed 0, GPU 1, at most two at a time; done 2026-12-25)
- [x] Repeat E2 and E4 on the drawer with the 20% normal episodes (D-031): E2 no longer fails on the normal drawer.
- [x] Write a progress measure for the plate, with a unit test (D-032). Its goal square matches the success label in 29 of the 30 recorded plate episodes; the other is a success about 1 mm outside the edge.
- [x] First plate trial with E2: a small correction does help there.
- [x] Decide on M5: 300,000 steps per run, two runs at a time. M5a starts with the three E2 runs; look at their learning curves and the E2 gate before the rest.
- [x] Try a stronger force penalty with E4 on the drawer: 0.25 instead of 0.005, seeds 0 and 1, 100,000 steps. At 0.005 the penalty costs E4 less than 0.001 per episode, against about 1.95 for a success, so it has no effect. **Criteria, set before the runs:** on the tuning seeds, each run solves at least 32/50 perturbed episodes and exceeds 160 N in at most 10 of 50 (E4 now: 32/50 and 20; VLA alone: 24/50 and 5). If both pass, use it for every condition. If not, keep 0.005 and accept that H4 may not be supported. **Result: not passed**, because seed 0 solves only 29/50. The penalty stays at 0.005 (D-033).

Last policy of one training run each, 50 episodes per cell, from `results/pre5/`. "M4" rows are the runs without normal episodes. "Tuning" and "new" episodes as in the M4 table:

| Policy | Perturbed, tuning | Perturbed, new | Normal, tuning | Normal, new |
| --- | --- | --- | --- | --- |
| Drawer, VLA alone | 24/50 | 23/50 | 47/50 | 47/50 |
| Drawer, E4 (M4) | 36/50 | 32/50 | 49/50 | 50/50 |
| Drawer, E4 | 32/50 | 32/50 | 50/50 | 50/50 |
| Drawer, E2 (M4) | 46/50 | 42/50 | 23/50 | 33/50 |
| Drawer, E2 | 48/50 | 48/50 | 50/50 | 50/50 |
| Plate, VLA alone | 24/50 | 25/50 | 47/50 | 46/50 |
| Plate, E2 | 43/50 | 34/50 | 49/50 | 48/50 |

- **Against the VLA alone, new perturbed episodes** (exact sign test): drawer E2 fixes 25 and breaks 0 (p < 0.001), drawer E4 fixes 9 and breaks 0 (p = 0.004), plate E2 fixes 12 and breaks 3 (p = 0.04).
- **Drawer E4 is about the same as in M4.** Above 50 N of friction it solves 3/18 new episodes, E2 16/18 and the VLA alone 0/18.
- **Drawer E4 pushes harder.** Its median peak force on new perturbed episodes is 150 N, against 111 N for the VLA alone and 119 N for the M4 run. It exceeds the 160 N threshold in 18 of 50 episodes, the VLA alone in 3. The same holds on the normal drawer (22 against 3). This goes against H4. With one run each, the cause is not known.
- **Plate E2** gains least on high-friction tables: above x1.2 friction it solves 7/21 new episodes, the VLA alone 1/21. The gap between tuning (43/50) and new (34/50) episodes is large.
- **Training is unsteady.** On the drawer, success on perturbed training episodes fell to about 10% between 40,000 and 60,000 steps in both runs and then recovered. The plate run had no such dip.
- **Stronger force penalty (0.25), E4 on the drawer**, solved episodes, and episodes above 160 N in brackets:

  | Run | Perturbed, tuning | Perturbed, new | Normal, tuning | Normal, new |
  | --- | --- | --- | --- | --- |
  | VLA alone | 24 (5) | 23 (3) | 47 (4) | 47 (3) |
  | Penalty 0.005, seed 0 | 32 (20) | 32 (18) | 50 (19) | 50 (22) |
  | Penalty 0.25, seed 0 | 29 (6) | 30 (6) | 50 (8) | 50 (3) |
  | Penalty 0.25, seed 1 | 37 (10) | 35 (12) | 50 (13) | 50 (13) |

  Both runs push less hard than the run with 0.005, but still harder than the VLA alone in the median (130 and 139 N against 111 N, new perturbed episodes). The three E4 runs differ by up to 8 of 50 episodes, so the loss of 3 at seed 0 may be chance.
- **Speed:** 0.39 h for each of two runs in parallel, so about 1.2 h per 300,000-step run, as estimated.

### M5 · Training (task by task, D-016)
- For each task: E2 → E4 → E3 → E6, 3 seeds each. After the E2 runs, apply the E2 gate on dev seeds.
- Order: M5a drawer → M5b plate. M5c knob is dropped (D-041).
- **Accept (per task):** checkpoints on the server (D-029), training curves logged, GPU-hours recorded.

**M5a, E2 on the drawer** (300,000 steps, last policy, 50 episodes per cell, from `results/m5/`):

| Policy | Perturbed, tuning | Perturbed, new | Normal, tuning | Normal, new |
| --- | --- | --- | --- | --- |
| VLA alone | 24/50 | 23/50 | 47/50 | 47/50 |
| E2, seed 0 | 50/50 | 50/50 | 50/50 | 50/50 |
| E2, seed 1 | 50/50 | 50/50 | 50/50 | 50/50 |
| E2, seed 2 | 50/50 | 50/50 | 44/50 | 46/50 |

- **E2 gate (D-016): pass.** On the perturbed tuning episodes every seed solves all 50 and breaks none of the VLA's successes.
- **Learning:** 34, 48 and 43 of 50 perturbed tuning episodes at 100,000 steps, 50, 50 and 48 at 200,000, and 50 for all three at 300,000.
- **Seed 2 is slightly worse on the normal drawer** than the VLA alone: it breaks 6 and 4 of its successes and fixes 3 and 3.
- **Peak force** (median, new perturbed episodes): 100, 127 and 126 N, against 111 N for the VLA alone.
- **Runs do not repeat exactly.** The pre-M5 trial with the same seed and settings as seed 0 solved 48/50 at 100,000 steps, this run 34/50. Single 100,000-step trials, including the one behind D-033, are weak evidence.
- **Memory:** the first two runs left only 15.9 GB free on the server. Workers kept the previous simulator in memory. After the fix, one worker levels off at about 2.1 GB instead of 2.7 GB, and seed 2's 50 tuning episodes come out identical in every logged value.

**M5a, E4 on the drawer** (same setup; solved out of 50, episodes above 160 N in brackets):

| Policy | Perturbed, tuning | Perturbed, new | Normal, tuning | Normal, new |
| --- | --- | --- | --- | --- |
| VLA alone | 24 (5) | 23 (3) | 47 (4) | 47 (3) |
| E4, seed 0 | 38 (20) | 36 (15) | 50 (19) | 50 (15) |
| E4, seed 1 | 40 (11) | 41 (4) | 50 (5) | 50 (2) |
| E4, seed 2 | 43 (2) | 45 (0) | 49 (2) | 48 (0) |

- **Success:** 122/150 on the new perturbed episodes (Wilson 95% CI 0.74–0.87), against 23/50 (0.33–0.60) for the VLA alone and 150/150 for E2. No seed breaks any of the VLA's successes there. The final answer to H1 comes from the test seeds in M6.
- **Stiffest drawers** (50 N and more, new episodes): 6, 11 and 15 of 18, the VLA alone 0.
- **Force:** hard pushing is a difference between runs, not a property of E4. Median peak force on new perturbed episodes is 142, 123 and 103 N, against 111 N for the VLA alone. H4 will probably be inconclusive on the drawer, because the seeds disagree.
- **Training is unsteady:** seed 2 solved only 22/50 perturbed tuning episodes at 200,000 steps, less than the VLA alone, and 43/50 at 300,000. The last policy is always the one that counts, so that no snapshot is picked by its result.
- **Memory:** at least 43 GB stayed free on the server with two runs, against 16 GB before the fix.

**M5a, E3 and E6 on the drawer: how they will be judged** (agreed 2026-12-26, before the runs)
- Same settings as E2 and E4: seeds 0 to 2, 300,000 steps, force penalty 0.005. The last policy stays the main result.
- **Second measure:** success on the perturbed tuning episodes, averaged over the snapshots at 250,000, 275,000 and 300,000 steps, for E3, E4 and E6. It shows whether a difference depends on the last snapshot. It does not replace the main result and is not used to pick a snapshot.
- **What counts as a difference:** D-006. With E4 at 122/150 on the new perturbed episodes, E3 or E6 has to solve 101/150 or fewer, with all three seeds pointing the same way. A smaller gap is inconclusive.
- E3 against E4 tests the whole fusion layer, including the object position (D-005), not noise filtering alone. H3 also needs the plate.

**M5a, E3 and E6 on the drawer** (300,000 steps, last policy; solved out of 50, episodes above 160 N in brackets, from `results/m5/`):

| Policy | Perturbed, tuning | Perturbed, new | Normal, tuning | Normal, new |
| --- | --- | --- | --- | --- |
| E3, seed 0 | 34 (21) | 36 (22) | 48 (23) | 49 (20) |
| E3, seed 1 | 31 (12) | 35 (6) | 49 (8) | 48 (8) |
| E3, seed 2 | 40 (17) | 35 (16) | 50 (16) | 50 (17) |
| E6, seed 0 | 45 (9) | 44 (6) | 50 (8) | 50 (6) |
| E6, seed 1 | 28 (2) | 22 (3) | 50 (0) | 49 (1) |
| E6, seed 2 | 35 (7) | 30 (7) | 50 (4) | 50 (1) |

Main measure (new perturbed episodes) and second measure (tuning episodes, average of the last three snapshots, seeds 0 to 2):

| Policy | New perturbed, pooled | Wilson 95% CI | Per seed | Second measure, mean of 50 | Per seed |
| --- | --- | --- | --- | --- | --- |
| E4 | 122/150 | 0.74–0.87 | 36, 41, 45 | 37.8 | 35.3, 38.7, 39.3 |
| E3 | 106/150 | 0.63–0.77 | 36, 35, 35 | 35.4 | 35.3, 36.7, 34.3 |
| E6 | 96/150 | 0.56–0.71 | 44, 22, 30 | 36.6 | 40.7, 36.3, 32.7 |

- **E4 against E3 (H2): inconclusive so far.** The intervals overlap and seed 0 is a tie. E4 is ahead on both measures, but by little on the second.
- **E4 against E6 (H3, drawer part): inconclusive so far.** The intervals do not overlap, but the seeds disagree: E6 is better at seed 0 (44 against 36) and worse at seeds 1 and 2. On the second measure they are almost equal.
- **The last snapshot matters a lot.** E6 seed 1 solved 43, 40 and 41 tuning episodes at 200,000, 250,000 and 275,000 steps, and 28 at the end. Much of E6's gap on the main measure comes from this drop.
- **Runs differ more than conditions do.** Three seeds are enough to separate E4 from the VLA alone, not to separate E3, E4 and E6 from each other.
- **Stiffest drawers** (50 N and more, new episodes, of 54): E4 32, E3 22, E6 22, E2 54.
- **Force:** above 160 N in 44 of 150 new perturbed episodes for E3, 19 for E4 and 16 for E6. E3 exceeds it more often than E4 at every seed. This comparison was not planned beforehand.
- **Memory:** at least 43 GB stayed free.

### M6 · Evaluation and analysis
- M6a: drawer only, as soon as M5a finishes. Then M6 covers all tasks.
- [x] Write the test-seed option `forceres-evaluate --test` (D-034, proposed). CPU tests pass.
- [x] Run its simulator test on the server: passes. All 11 simulator tests pass.
- [x] Confirm D-034, and fix the rules for noise and force beforehand (D-035).
- [x] M6a runs: all 12 drawer policies and the VLA alone on test episodes, perturbed and normal, then the E5 noise sweep (E3 and E4, k = 0.5, 2 and 4).
- [x] M6b, plate (agreed 2026-12-28, before the runs): the same as M6a, once. All 12 plate policies and the VLA alone on test episodes, perturbed and normal, then the noise sweep (E3 and E4, k = 0.5, 2 and 4). Rules D-006, D-034 and D-035, threshold 122 N. If H3 is supported, E6 is retrained with a tracker tuned for use without the force sensor before the claim is made.
- Test seeds are used only here (D-007). E1 is re-run on test seeds. Statistics follow D-006. Run the E5 noise sweep, the force analysis (ground-truth substep peaks, D-002), figures and GIFs.
- **Accept:** one CSV with all results; every figure generated by one script; each hypothesis marked supported, not supported or inconclusive, with the evidence.

**M6a, final drawer results** (150 test episodes per row, from `results/m6/drawer_results.csv`, by `forceres-report`):

| Policy | Perturbed, solved | 95% CI | Per seed (of 50) | Normal, solved | Above 160 N, perturbed (per seed) |
| --- | --- | --- | --- | --- | --- |
| E1, VLA alone | 78 | 0.44–0.60 | 20, 29, 29 | 148 | 20 (9, 5, 6) |
| E3, raw sensors | 106 | 0.63–0.77 | 30, 34, 42 | 146 | 50 (29, 8, 13) |
| E6, fusion without force | 109 | 0.65–0.79 | 44, 34, 31 | 148 | 27 (8, 4, 15) |
| E4, fusion | 127 | 0.78–0.90 | 39, 45, 43 | 149 | 32 (21, 10, 1) |
| E2, simulator truth | 150 | 0.98–1.00 | 50, 50, 50 | 146 | 13 (0, 8, 5) |

Noise sweep (E5), perturbed, solved of 150 and per seed:

| Policy | k = 0.5 | k = 1 | k = 2 | k = 4 |
| --- | --- | --- | --- | --- |
| E4 | 120 (32, 42, 46) | 127 (39, 45, 43) | 58 (18, 27, 13) | 16 (5, 11, 0) |
| E3 | 101 (30, 29, 42) | 106 (30, 34, 42) | 109 (27, 41, 41) | 102 (23, 43, 36) |

| Hypothesis (drawer) | Verdict by D-006 and D-035 | Without the 10 seen layouts |
| --- | --- | --- |
| H1: E4 beats the VLA alone | **Supported** | Supported |
| H2: E4 beats E3 at normal noise | **Supported, narrowly** | Inconclusive |
| H2: the lead grows with noise | **Inconclusive by the rule; the data show the opposite** | Same |
| H3, drawer part: E4 beats E6 | **Inconclusive** (E6 is better at seed 0) | Same |
| H4: E4 exceeds 160 N less often than the VLA alone | **Inconclusive** (32 against 20 episodes, the wrong way) | Same |

- **H1:** the perturbations cost the VLA 70 episodes (148 to 78). E4 recovers 49 of them. It fixes 50 of the VLA's failures and breaks 1 of its successes.
- **H2 at normal noise is a close call:** the intervals miss each other by less than one point (0.780 against 0.774). Without the seen layouts they overlap (100/120 against 85/120). On the check episodes of M5a the same comparison was inconclusive.
- **H2 with more noise fails clearly:** at k = 4, E3 solves 88 episodes that E4 does not, and E4 solves 2 that E3 does not. At k = 2 and 4, E4 is worse than the VLA alone.
- **A suspected cause:** the fusion layer assumes the k = 1 noise (`camera_std`, contact thresholds). Replaying the 30 recorded dev episodes with more noise:

  | Fusion settings | Position error, k = 1 / 2 / 4 | Contact reported in free space, k = 1 / 2 / 4 |
  | --- | --- | --- |
  | As used | 7 / 22 / 83 mm | 4 / 22 / 93% |
  | Scaled with k | 7 / 15 / 32 mm | 4 / 2 / 1% |

  Scaled settings do not restore E4's success (follow-up below), so this is not the whole cause. E3 has no such settings, and noise hardly affects it; how much it uses the camera and force readings at all is not known.
- **Stiffest drawers** (50 N and more, of 39): E1 0, E6 15, E3 17, E4 22, E2 39.

**M6b, final plate results** (150 test episodes per row, from `results/m6/plate_results.csv`, by `forceres-report --task plate`; run once on 2026-12-28, 33 minutes, no errors):

| Policy | Perturbed, solved | 95% CI | Per seed (of 50) | Normal, solved | Above 122 N, perturbed (per seed) |
| --- | --- | --- | --- | --- | --- |
| E1, VLA alone | 76 | 0.43–0.59 | 27, 25, 24 | 139 | 18 (7, 6, 5) |
| E3, raw sensors | 98 | 0.57–0.73 | 32, 33, 33 | 127 | 30 (10, 7, 13) |
| E6, fusion without force | 101 | 0.60–0.74 | 32, 33, 36 | 133 | 91 (30, 32, 29) |
| E4, fusion | 120 | 0.73–0.86 | 40, 39, 41 | 141 | 30 (11, 15, 4) |
| E2, simulator truth | 136 | 0.85–0.94 | 50, 46, 40 | 144 | 17 (2, 6, 9) |

Noise sweep (E5), perturbed, solved of 150 and per seed:

| Policy | k = 0.5 | k = 1 | k = 2 | k = 4 |
| --- | --- | --- | --- | --- |
| E4 | 126 (42, 42, 42) | 120 (40, 39, 41) | 104 (26, 40, 38) | 38 (4, 21, 13) |
| E3 | 104 (37, 31, 36) | 98 (32, 33, 33) | 88 (31, 33, 24) | 90 (33, 36, 21) |

| Hypothesis (plate) | Verdict by D-006 and D-035 | Without the 10 seen layouts |
| --- | --- | --- |
| H1: E4 beats the VLA alone | **Supported** | Supported |
| H2: E4 beats E3 at normal noise | **Supported, narrowly** | Supported, narrowly |
| H2: the lead grows with noise | **Inconclusive by the rule; at k = 4 the data show the opposite** | Same |
| H3, plate part: E4 beats E6 | **Inconclusive, narrowly** | Same |
| H4: E4 exceeds 122 N less often than the VLA alone | **Inconclusive** (30 against 18 episodes, the wrong way) | Same |

- **H1:** the perturbations cost the VLA 63 episodes (139 to 76). E4 recovers 44 of them. It fixes 48 of the VLA's failures and breaks 4 of its successes.
- **H2 at normal noise is as close as on the drawer:** the intervals miss each other by 0.4 points (0.729 against 0.725). All three seeds agree. Both tasks now support it, each narrowly.
- **H2 with more noise:** E4 keeps its lead at k = 2 (104 against 88, intervals overlap) and falls below E3 and the VLA alone at k = 4. The drawer already failed at k = 2.
- **H3 misses the rule narrowly:** E4 is ahead at every seed, but the intervals overlap by 1.4 points (0.729 against 0.743). On the drawer one seed disagrees. So H3 is inconclusive on both tasks. E6's weak tracker on the plate (M5b) would also have limited the claim. E6 is not retrained, because that was agreed only for a supported H3.
- **Not planned beforehand:** without the force sensor (E6), the policy exceeds 122 N in 61% of the episodes, with it (E4) in 20%, at every seed. On the drawer there is no such difference (27 against 32 episodes).
- **High friction** (x1.2 and more, of 63): E1 2, E6 26, E3 25, E4 39, E2 51.
- **Figures:** `results/figures/results_plate.png`, `noise_plate.png`.

**Follow-up on the noise result** (D-036, agreed 2026-12-27, before the runs): E4 on the perturbed tuning episodes at k = 2 and 4, as used (A), with fusion settings scaled with k (B), and with the reported uncertainty also capped at its training range (C). E3 for comparison. It does not change the verdicts above.
- [x] Run it and report. **Neither B nor C passes the rule.**
- [x] M5b, starting with the three plate E2 runs and the E2 gate.

**M5b, plate** (agreed 2026-12-27, before the runs):
- [x] E2, seeds 0, 1 and 2, 300,000 steps each, two at a time, with the same evaluations as the drawer.
- [x] E2 gate (D-016), **pass**, against the VLA alone: 24/50 perturbed tuning and 25/50 new perturbed episodes. If E2 does not beat it, the other nine plate runs are skipped.
- [x] Stop and report before E4, E3 and E6.
- [x] Meanwhile: write the M7 plan and check whether ROS 2 fits on the laptop's disk (it does). Nothing is built before the plan is agreed.
- [x] E4, E3 and E6, seeds 0, 1 and 2 each (agreed 2026-12-27), judged as on the drawer: last policy as the main result, the average over 250,000, 275,000 and 300,000 steps on the tuning episodes as the second measure. Then stop before the final plate test.

E2 on the plate, solved of 50 (last policy, from `results/m5/`; VLA alone from `results/pre5/`):

| Policy | Perturbed, tuning | Perturbed, new | Normal, tuning | Normal, new |
| --- | --- | --- | --- | --- |
| VLA alone | 24 | 25 | 47 | 46 |
| E2, seed 0 | 49 | 47 | 50 | 50 |
| E2, seed 1 | 48 | 46 | 47 | 47 |
| E2, seed 2 | 45 | 43 | 48 | 47 |

- **New perturbed episodes:** 136 of 150 (95% interval 85–94%), VLA alone 25 of 50 (37–63%). Each seed fixes 20 to 24 of the VLA's failures and breaks 2 or 3 successes.
- **High friction** (above x1.2, new episodes): 20, 20 and 15 of 21, VLA alone 1 of 21. The pre-M5 trial solved 7.
- **Learning:** 39, 39 and 40 of 50 perturbed tuning episodes at 100,000 steps, 49, 43 and 43 at 200,000, and 49, 48 and 45 at 300,000.
- **Force:** the median peak falls from 97 N to 54–58 N (new perturbed episodes), but the share above the 122 N threshold does not: 12 of 150 against 3 of 50. H4 is decided by that share (D-035).
- **Memory:** at least 43 GB stayed free.

**M5b, E4, E3 and E6 on the plate** (300,000 steps, last policy; solved out of 50, episodes above 122 N in brackets, from `results/m5/`; VLA alone from `results/pre5/`):

| Policy | Perturbed, tuning | Perturbed, new | Normal, tuning | Normal, new |
| --- | --- | --- | --- | --- |
| VLA alone | 24 (3) | 25 (3) | 47 (2) | 46 (3) |
| E3, seed 0 | 38 (7) | 37 (4) | 43 (5) | 43 (3) |
| E3, seed 1 | 31 (3) | 32 (3) | 40 (0) | 43 (1) |
| E3, seed 2 | 38 (12) | 37 (16) | 45 (11) | 43 (12) |
| E4, seed 0 | 44 (10) | 39 (11) | 47 (2) | 49 (1) |
| E4, seed 1 | 40 (11) | 40 (11) | 45 (9) | 45 (9) |
| E4, seed 2 | 46 (4) | 40 (5) | 49 (5) | 48 (5) |
| E6, seed 0 | 40 (21) | 33 (33) | 43 (14) | 47 (30) |
| E6, seed 1 | 38 (40) | 37 (42) | 41 (41) | 49 (38) |
| E6, seed 2 | 38 (19) | 38 (15) | 47 (24) | 41 (19) |

Main measure (new perturbed episodes) and second measure (tuning episodes, average of the last three snapshots, seeds 0 to 2):

| Policy | New perturbed, pooled | Wilson 95% CI | Per seed | Second measure, mean of 50 | Per seed |
| --- | --- | --- | --- | --- | --- |
| E2 | 136/150 | 0.85–0.94 | 47, 46, 43 | not run | |
| E4 | 119/150 | 0.72–0.85 | 39, 40, 40 | 42.9 | 44.0, 40.7, 44.0 |
| E6 | 108/150 | 0.64–0.79 | 33, 37, 38 | 36.9 | 35.3, 38.0, 37.3 |
| E3 | 106/150 | 0.63–0.77 | 37, 32, 37 | 36.9 | 35.7, 37.0, 38.0 |
| VLA alone | 25/50 | 0.37–0.63 | | | |

- **E4 against the VLA alone (H1):** clear. Each seed fixes 16 failures and breaks 1 or 2 successes. The seeds agree closely.
- **E4 against E3 (H2) and E6 (H3): inconclusive so far.** E4 is ahead at every seed and on both measures, but the intervals on the new episodes overlap. On the tuning episodes, E4 against E3 would pass the rule (130 against 107).
- **High friction** (above x1.2, 21 new episodes): VLA alone 1, E3 12, 5 and 9, E6 7, 9 and 12, E4 13, 13 and 12, E2 20, 20 and 15.
- **Force (H4):** above 122 N in 27 of 150 new perturbed episodes for E4, 12 for E2, 23 for E3 and 90 for E6, against 3 of 50 for the VLA alone. E4 pushes hard more often than the VLA, so H4 will not be supported on the plate. E6 does so far more often than E4 at every seed; this comparison was not planned beforehand.
- **E6's object tracker is weak on the plate, by design and not by a fault.** Its median tracking error is 42 to 55 mm, against about 10 mm for the others. Without the contact flag the tracker keeps the settings for a resting plate, lags behind and rejects good images. On the 30 recorded VLA episodes: 10.4 mm with force, 24.4 mm without, 15.3 mm without force but with the settings for a moving plate; the held camera value has 17.3 mm. On the drawer the difference is small (6.6 and 7.2 mm). So on the plate, E4 against E6 measures the force sensor in the policy and in the tracker together, and a retuned tracker might make E6 better.
- **Memory:** at least 42 GB stayed free. No errors.

Noise follow-up (D-036): perturbed tuning episodes, solved of 150 (seeds 0, 1, 2), from `results/noise_followup/`:

| Version | k = 2 | k = 4 | Tracking error, k = 2 / 4 | Above 160 N, k = 2 / 4 |
| --- | --- | --- | --- | --- |
| E4, A: as used | 66 (22, 27, 17) | 15 (7, 8, 0) | 23 / 58 mm | 38 / 43 |
| E4, B: scaled settings | 65 (30, 23, 12) | 22 (3, 19, 0) | 15 / 25 mm | 72 / 68 |
| E4, C: scaled, uncertainty capped | 77 (35, 30, 12) | 21 (8, 13, 0) | 15 / 25 mm | 62 / 54 |
| E3 | 108 (31, 40, 37) | 108 (27, 40, 41) | not used by the policy | 43 / 37 |

- The object estimate gets much better, success does not. At k = 2, C helps seeds 0 and 1 (22 to 35, 27 to 30) and hurts seed 2 (17 to 12). Both versions push hard more often than A.
- The remaining cause is not known. The policies were trained at k = 1 only; training with varying noise would be the next test, but needs new runs.
- The estimate of k from the sensor readings is not built, because it only made sense if B or C worked.

**M6 summary, both tasks** (2026-12-29, `forceres-report` without `--task`; all results in `results/m6/results.csv`, verdicts in `results/m6/verdicts.json`):

| Hypothesis | Drawer | Plate | Conclusion |
| --- | --- | --- | --- |
| H1: the residual recovers what the VLA loses | Supported, 49 of 70 | Supported, 44 of 63 | Holds on both tasks |
| H2: fused beats raw at normal noise | Supported, 127 against 106 | Supported, 120 against 98 | Holds on both, narrowly. On the drawer it does not hold without the ten seen layouts |
| H2: the lead grows with noise | Inconclusive | Inconclusive | At k = 4 the data show the opposite on both |
| H3: force input matters, most on the drawer | Inconclusive, 18 more with force | Inconclusive, 19 more with force | Not shown. The loss without force is also no larger on the drawer |
| H4: fewer episodes above the force threshold | Inconclusive, 32 against 20 | Inconclusive, 30 against 18 | Not shown. The data point the other way on both |

Counts are perturbed test episodes, of 150 per condition. The knob is not part of M6 (D-041).

### M7 · ROS2 + C++ deployment
- Messages, `sim_bridge` and `residual_controller` with the responsibility split from D-009; Docker image.
- Parity tests per D-010; closed-loop check per D-011; latency benchmark (p50/p95/p99).
- Steps (agreed 2026-12-27, D-038):
  - [x] Docker image and empty workspace build. Image 1.4 GB; about 11 GB of disk stay free.
  - [x] Export the E4 policy to ONNX with normalisation inside; compare it with the NumPy policy.
  - [x] Write reference logs from Python: sensor readings, fusion states, observations and residuals of recorded drawer episodes.
  - [x] C++ force pipeline, EKF and observation, with a parity test per stage. All stages were written before the first test run, not one after the other as planned.
  - [x] `residual_controller` node, messages (D-039) and the chained parity test. The CI job is written but runs only after the next push.
  - [x] Latency benchmark on the laptop.
  - [x] `sim_bridge` and `forceres-closed-loop`, written on the laptop. Recorded episodes through the socket, the bridge and the C++ node give the Python corrections (20 ROS tests, 115 Python tests).
  - [x] Closed-loop check on the server (D-040), after the final plate test.

**M7 results** (drawer E4, seed 0, laptop i5-8350U):

| Check | Result | Limit (D-010, brief) |
| --- | --- | --- |
| Parity tests, 4 logs: drawer, plate, one at 4x noise with resets and lost readings | **Pass**, 17 tests | 1e-6 fusion, 1e-4 policy |
| All 30 recorded drawer episodes and the noisy one, through the running node | **Pass**, largest correction difference 1.1e-6 | 1e-4 |
| Contact flag | Identical at every step | Identical |
| Compute time per step, p99, at 20 Hz | **0.41 ms** | 2 ms |

The tests were checked with wrong settings: a gripper mass off by 0.002% makes 4 of 16 fail.

| Latency at 20 Hz, 1,000 steps | p50 | p95 | p99 |
| --- | --- | --- | --- |
| C++, fusion and policy | 0.28 ms | 0.36 ms | 0.41 ms |
| C++, policy only | 0.24 ms | 0.32 ms | 0.36 ms |
| Python, fusion and policy | 1.95 ms | 3.05 ms | 3.58 ms |
| Python, policy only | 0.28 ms | 0.41 ms | 0.49 ms |
| ROS round trip, with a Python client | 2.44 ms | 3.20 ms | 3.84 ms |

Without pacing, the medians are 4 to 6 times lower (C++ p99 0.13 ms), probably because the CPU does not slow down between steps. The 20 Hz numbers are the realistic ones. Data: `results/m7/`.

**Closed-loop check** (2026-12-29, server, drawer E4 seed 0, perturbed check episodes 20000–20049, D-040):

| Check | Result | Limit |
| --- | --- | --- |
| Solved with the C++ node moving the robot | **Pass**, 37/50 (Python: 36/50) | 30–41 |
| Largest correction difference to Python, 9,576 steps | **Pass**, 1.0e-6 | 1e-4 |
| Contact flag | Identical at every step | Identical |
| Same outcome as in the Python run | 45 of 50 | Reported only |

The physics of all 50 episodes are the same as in the Python run. Of the five episodes that end differently, C++ solves three and Python two. As the corrections agree at every step, the C++ node does not explain them. See the follow-up below. One trial episode (seed 20000) ran before the full check, to test the setup. All 11 simulator tests and the ROS tests pass on the server.

**Why do single episodes end differently?** (follow-up, 2026-12-29, the same check episodes, `results/m7/closed_loop/`)

| Run, one robot at a time | Episodes | Result |
| --- | --- | --- |
| Python | 50 | 36 solved; 41 end as with the C++ node, 44 as in the Python run with 16 robots |
| Python again, twice | 12 | Identical to the first run, including the forces |
| `forceres-closed-loop --without-bridge 0` | 12 | Identical to Python: the simulator side of the bridge changes nothing |
| `forceres-closed-loop --without-bridge 1e-6` | 12 | Every episode takes a different course, 2 end differently |

The first guess, rounding in the VLA because it plans for a different number of robots, does not explain it: with one robot, Python agrees with the C++ run less often (41 against 45). Differences as small as those of the C++ node (1e-6) are enough, because contact magnifies them. Single episodes are not comparable between two versions of the controller, success rates are.

- **Accept:** parity within tolerance; closed-loop success inside that seed's Python E4 CI; latency table reported.

### M8 · Write-up
- README with the pitch, architecture diagram, results table, figures, GIFs, limitations and reproduction commands; CI green.
- Steps (agreed 2026-12-29):
  - [x] Side-by-side video (`forceres-compare-video`), check episode 20016, plate E4 seed 0. Chosen by a rule: the first check episode with high friction where the VLA alone fails and all three E4 seeds finish well before the time limit.
  - [x] The 24 final policies in `trained/` (D-042).
  - [x] Short report, `docs/report.md`.
  - [x] Follow-up on the closed-loop differences (M7).
  - [ ] Final check in a fresh clone, then the push, after confirmation.

## Open items
- None.

## Change log
- 2026-10-14: Plan created from the brief and a design review (D-001 to D-017).
- 2026-10-14: M0 started. Toolchain (D-018) and repo hosting (D-019) decided; laptop smoke test passes.
- 2026-12-24: GPU work moved from Colab/Kaggle to the university A6000 server (D-020). Server smoke test passes.
- 2026-12-24: M1 started. Base checkpoint chosen (D-021); force sensor and substep contact force confirmed.
- 2026-12-24: M1 measurements finished. N = 10 frozen (D-023). Perturbation ranges, knob on hold (D-024) and the force measure (D-025) are proposed.
- 2026-12-24: D-024 and D-025 accepted, M1 done. M2 sensor models finished; details proposed in D-026.
- 2026-12-24: D-026 and D-027 accepted, M2 done. M3 started.
- 2026-12-24: M3 fusion layer finished. The contact update is changed from the plan (D-028, proposed).
- 2026-12-24: D-028 and D-029 accepted, M3 done. M4 started.
- 2026-12-24: M4 finished. Training setup (D-030) and normal episodes in training (D-031) are proposed.
- 2026-12-24: D-030 and D-031 accepted, M4 done. Short trials planned before M5.
- 2026-12-25: Pre-M5 trials finished. The plate progress reward is proposed (D-032). M5 waits for a decision.
- 2026-12-25: D-032 accepted. M5 plan agreed; one more trial with a stronger force penalty first.
- 2026-12-25: Stronger force penalty did not pass its criteria; 0.005 stays (D-033). M5a started with E2.
- 2026-12-25: M5a E2 runs finished, gate passed. Worker memory fixed before the next runs.
- 2026-12-25: M5a E4 runs finished on the drawer.
- 2026-12-26: E3 and E6 agreed and started on the drawer, with a second measure over three snapshots.
- 2026-12-26: M5a finished. E3 and E6 are not clearly separated from E4 on the drawer.
- 2026-12-26: D-034 and D-035 accepted; M6a started on the test seeds.
- 2026-12-26: M6a done. H1 supported on the drawer, H2 only at normal noise and narrowly. E4 fails when the noise grows.
- 2026-12-27: Follow-up on the fusion settings at higher noise agreed (D-036), on tuning episodes only.
- 2026-12-27: Noise follow-up done: better fusion settings improve the tracking but not E4's success (D-036).
- 2026-12-27: README written. A fresh clone showed two faults that would have failed CI: a test needed the simulator without being marked, and matplotlib was not declared. Both fixed.
- 2026-12-27: Repo pushed to GitHub, public, MIT licence (D-037). CI is green, M0 done.
- 2026-12-27: M5b agreed and started with the three plate E2 runs.
- 2026-12-27: Plate E2 runs finished, gate passed.
- 2026-12-27: D-038 accepted. The nine other plate runs and M7 started.
- 2026-12-27: M7: C++ node matches Python on all recorded drawer episodes; p99 0.41 ms per step. The closed-loop check is left. Message conventions proposed (D-039).
- 2026-12-28: M5b finished. E4 clearly beats the VLA alone on the plate; E3 and E6 are not clearly separated from E4.
- 2026-12-28: D-039 and D-040 accepted. Final plate test (M6b) and the simulator bridge started.
- 2026-12-28: M6b done. On the plate, H1 is supported and H2 narrowly, at normal noise. H3 misses the rule narrowly. Simulator bridge written.
- 2026-12-29: Knob task dropped (D-041). Closed-loop check on the server started.
- 2026-12-29: Closed-loop check passed: 37/50 with the C++ node, 36/50 in Python. M7 done. README updated with the plate and the C++ controller.
- 2026-12-29: Pushed to GitHub (`4ee02f7`). Both CI jobs pass, the ROS job for the first time.
- 2026-12-29: M6 done: one table and one set of verdicts for both tasks.
- 2026-12-29: M8: video, report and policies added (D-042). Follow-up on the closed-loop differences: contact magnifies differences of 1e-6.
