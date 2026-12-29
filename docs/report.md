# Correcting a vision-language-action policy with force and a tracked object

*A short report on ForceRes-VLA, December 2026. Code, data and trained policies are in [this repository](../README.md).*

## Summary

Vision-language-action models (VLAs) control robots from camera images and an instruction. They have no sense of touch, so they can fail when an object is heavier or a drawer is stiffer than in their training data. We leave a pretrained VLA unchanged and train a small policy that corrects its actions at every step, using simulated force, joint and object-position sensors.

- **The correction works.** With changed physics, success rises from 52% to 85% when opening a drawer and from 51% to 80% when pushing a plate. Nothing is lost with normal physics.
- **Fusing the sensors helps, narrowly,** at the noise level used in training. At four times that noise it hurts.
- **Two expectations were not confirmed.** We could not show that the force sensor is needed, or that the correction makes the robot push less hard.

Everything was done in simulation, on two tasks.

## The problem

The base policy is [SmolVLA](https://arxiv.org/abs/2506.01844), fine-tuned on the [LIBERO](https://arxiv.org/abs/2306.03310) benchmark. We use two LIBERO-Goal tasks: opening a drawer, and pushing a plate to the front of a stove. The physics are drawn anew for every episode:

| Task | What changes | VLA alone, normal | VLA alone, changed |
| --- | --- | --- | --- |
| Drawer | 20 to 60 N of dry friction, 0.5 to 4 times the damping | 99% | 52% |
| Plate | 0.5 to 3 times the weight, 0.5 to 2 times the friction | 93% | 51% |

A third task, turning a stove knob, was dropped before any training. The VLA alone solved 48 of 50 episodes with changed physics, which left almost nothing to correct.

## The method

**Residual policy.** The idea of learning a correction on top of an existing controller comes from [residual policy learning](https://arxiv.org/abs/1812.06298) and [residual reinforcement learning](https://arxiv.org/abs/1812.03201), and has been used on top of imitation-learned policies for [precise assembly](https://arxiv.org/abs/2407.16677). Here the VLA plans 10 steps at a time. At each step, 20 times per second, a small neural network adds a correction of at most 0.3 for movement and 0.15 for rotation, in an action range of -1 to 1. The gripper is left to the VLA. The network is trained with [Soft Actor-Critic](https://arxiv.org/abs/1801.01290) for 300,000 steps. It starts at zero correction, so training begins from the VLA's own behaviour.

**Realistic sensors.** The network never sees an image or the simulator's true state. It gets modelled sensors with noise, drift, delay and dropouts: a force/torque sensor at the wrist, joint encoders and a 10 Hz object camera with a delay of 100 ms.

**Fusion.** A force pipeline removes gravity and drift and detects contact. An extended Kalman filter tracks the object. It combines late, noisy images with one extra piece of knowledge: while the hand touches the object, both move together. On held-out recordings this halves the position error for the drawer (6.6 mm, against 12.8 mm for a fresh camera image). For the plate the gain is small (12.0 against 13.3 mm).

**Comparison.** Each version was trained three times per task:

| Version | What the correction sees |
| --- | --- |
| VLA alone | No correction |
| Raw sensors | Noisy sensor readings |
| Fusion without force | Fused estimates, no force sensor |
| **Fusion with force** | Everything the fusion layer provides: the main version |
| Simulator truth | The true state, as an upper bound |

**Rules fixed beforehand.** A claim counts as supported only if the 95% intervals of the pooled results don't overlap and all three training seeds agree. Anything else is inconclusive. Tuning, checks and the final test used separate episodes, and the 150 test episodes per task were run once.

## Results

| Version | Drawer, changed | Drawer, normal | Plate, changed | Plate, normal |
| --- | --- | --- | --- | --- |
| VLA alone | 52% (44–60) | 99% | 51% (43–59) | 93% |
| Raw sensors | 71% (63–77) | 97% | 65% (57–73) | 85% |
| Fusion without force | 73% (65–79) | 99% | 67% (60–74) | 89% |
| **Fusion with force** | **85% (78–90)** | **99%** | **80% (73–86)** | **94%** |
| Simulator truth | 100% (98–100) | 97% | 91% (85–94) | 96% |

*Share of 150 test episodes solved, with 95% Wilson intervals.*

**The correction recovers most of what the VLA loses.** The changed physics cost the VLA 70 episodes on the drawer and 63 on the plate. The main version wins back 49 and 44 of them. This is the clearest result, and it holds on both tasks.

**Fusion beats raw sensors on both tasks, but only just.** The intervals miss each other by less than one percentage point. The 50 layouts in the test include ten that were seen once, when the VLA checkpoint was chosen. Without those ten, the result no longer holds on the drawer; on the plate it does.

**Better sensing could still help.** With the simulator's true state, the same small correction solves every drawer episode and 91% of the plate episodes. So most of the remaining gap comes from what the policy can sense, not from the limit on its corrections.

## What didn't work

**Fusion breaks down when the sensors get noisier.** We expected its lead to grow with the noise. The opposite happened:

| Sensor noise | Drawer: fusion / raw | Plate: fusion / raw |
| --- | --- | --- |
| As in training | 85% / 71% | 80% / 65% |
| 2 times | 39% / 73% | 69% / 59% |
| 4 times | 11% / 68% | 25% / 60% |

The obvious suspect was the Kalman filter, which is set for the training noise. We told it the true noise level in a follow-up on separate drawer episodes. At four times the noise, its position error fell from 58 to 25 mm, but success did not recover. The policy itself has only ever seen inputs at one noise level, and that is the most likely remaining cause. We have not tested it.

**The value of the force sensor is not proven.** The main version solves 18 more drawer episodes and 19 more plate episodes than the version without force. But on the drawer one of three seeds disagrees, and on the plate the intervals overlap slightly. The comparison on the plate is also not quite fair: without contact information, the filter loses the moving plate, so part of the gap may come from the tracker. We expected force to matter most on the drawer and saw no sign of that.

**The correction does not push more gently.** It exceeds the force limit in 21% of the drawer episodes and 20% of the plate episodes, the VLA alone in 13% and 12%. The training reward punishes high force only weakly. A penalty 50 times stronger lowered the forces in a short trial, but one of its two runs missed the success rate we had set beforehand, so we kept the weak one.

**One thing we did not look for.** On the plate, the version without force exceeds the limit in 61% of the episodes, the main version in 20%, and all three seeds agree. The drawer shows no such difference. This was not a planned comparison, so it is a hint for a future experiment, not a result.

## Running it as a robot controller

The fusion layer and the policy also exist as a C++ node for ROS 2. A step takes 0.41 ms or less in 99% of cases on a laptop CPU, against 3.58 ms in Python.

In the simulator, the C++ node solved 37 of 50 drawer episodes with changed physics, and the Python version 36 of the same 50. We compared the two at every step: their corrections never differed by more than 0.000001. Even so, 5 of the 50 episodes ended differently, and 9 when Python ran one robot at a time as the C++ test does.

That looked like a fault, so we checked. With the ROS 2 part removed, the test program repeated twelve Python episodes exactly. With random errors of 0.000001 added to Python's own corrections, all twelve took a different course and two ended differently. Contact magnifies the smallest differences. Success rates over many episodes can therefore be compared between two versions of a controller, single episodes can't.

## Limitations

- **Simulation only.** Nothing has run on a real robot, and the object camera is a noise model, not a vision system.
- **Two tasks, three training runs per version.** The runs differ a lot from each other, so gaps between the corrected versions are uncertain.
- **One noise level in training,** with the consequences described above.

## What we would try next

1. **Train with varying sensor noise.** This tests the most likely cause of the breakdown and could make fusion useful where it should matter most.
2. **A fairer test of the force sensor,** with a tracker tuned to work without contact information, and more training seeds.
3. **A force limit in the controller,** instead of a penalty in the reward.

Every number here comes from the files in [results/](../results). The design decisions, including the ones that turned out wrong, are in [DECISIONS.md](../DECISIONS.md), and the full measurements in [PLAN.md](../PLAN.md).
