# M3 results: GraspMeanFlow-SG, first run

One training run of `graspgen.gmf` without tuning, evaluated on 14 December 2026. The files in this folder
are the raw outputs the tables are built from.

![EMD and MuJoCo success against the number of sampling steps](m3_comparison.png)

## Run

- Code: branch `gsfatakhov/M3`, config [`train/graspmeanflow_full.yml`](train/graspmeanflow_full.yml), log
  [`train/logging.log`](train/logging.log).
- Initialised from the released EquiGraspFlow full-point-cloud checkpoint, 100,000 iterations, Adam 1e-4,
  batch of 4 objects, EMA 0.999, guidance 2.0 folded into the training target. 0.28 s per iteration, about
  9 hours on an RTX 5070.
- Evaluated checkpoint: `model_best_emd.pkl`, the lowest validation EMD at one step (iteration 90,000).
  Checkpoints are not in git; they are in `results/train/graspmeanflow_full/sg/` on the training machine
  and on Georgii's laptop.
- W&B run: <https://forge.coreweave.com/wandb/gsfatakhov_-technical-university-of-munich/se3-grasp-flow/runs/2b30cf1b>

## EMD on the test split

83 unseen objects in 3 rotations (249 cases), `scripts/eval_egf.py`, Euler steps. Lower is better.
EquiGraspFlow is the released checkpoint with its guidance 2.0, which runs the network twice per step; GMF-SG
runs it once.

| | NFE 1 | NFE 2 | NFE 5 | NFE 10 | NFE 20 |
|---|---|---|---|---|---|
| GMF-SG, ours | 0.352 | 0.368 | 0.377 | 0.372 | 0.368 |
| EquiGraspFlow, Euler | 0.781 | 0.421 | 0.419 | 0.389 | 0.377 |
| GMF-SG, paper | 0.418 |  |  |  |  |
| EquiGraspFlow, paper | 0.734 | 0.420 | 0.416 |  |  |

Per category at one step:

| | Laptop | Mug | Bowl | Pencil |
|---|---|---|---|---|
| GMF-SG, ours | 0.315 | 0.474 | 0.311 | 0.291 |
| EquiGraspFlow, Euler | 0.862 | 0.685 | 0.462 | 0.936 |

## MuJoCo lift-and-hold

Full test split, 100 grasps per case, `scripts/eval_mujoco.py`, in % of all grasps. The EquiGraspFlow columns
are those of the M2 report. The two models were evaluated in separate runs with different sampled point
clouds, so the comparison is not paired.

Friction 0.3 (calibrated); ground-truth grasps succeed at 94.1 %, random grasps at 0.1 %:

| NFE | Success, ours | Success, EGF | Collision, ours | Collision, EGF | Contact, ours | Contact, EGF |
|---|---|---|---|---|---|---|
| 1 | 41.3 | 0.3 | 43.3 | 56.8 | 88.1 | 20.0 |
| 2 | 66.2 | 9.5 | 22.3 | 63.4 | 96.4 | 52.1 |
| 5 | 86.3 | 57.1 | 7.6 | 27.7 | 99.7 | 91.3 |
| 10 | 92.0 | 90.5 | 3.9 | 4.8 | 99.9 | 99.6 |
| 20 | 93.4 | 93.0 | 2.9 | 2.9 | 99.8 | 99.6 |

Friction 1 (uncalibrated); ground-truth grasps succeed at 98.9 %:

| NFE | Success, ours | Success, EGF | Collision, ours | Contact, ours |
|---|---|---|---|---|
| 1 | 45.8 | 0.5 | 42.7 | 88.0 |
| 2 | 72.0 | 10.9 | 21.8 | 96.3 |
| 5 | 91.7 | 62.8 | 6.6 | 99.7 |
| 10 | 95.8 | 93.8 | 3.1 | 99.9 |
| 20 | 96.8 | 96.2 | 2.3 | 100.0 |

Median time to sample one grasp, in ms (ours on an RTX 5070, EquiGraspFlow in M2 on an RTX 5070 Ti):

| | NFE 1 | NFE 2 | NFE 5 | NFE 10 | NFE 20 |
|---|---|---|---|---|---|
| GMF-SG, ours | 40 | 38 | 40 | 43 | 50 |
| EquiGraspFlow (M2) | 38 | 48 | 54 | 73 | 116 |

[`gmf_one_step_grasps.mp4`](gmf_one_step_grasps.mp4) replays eight successful one-step grasps, two per
category.

## Validation during training

EMD on the validation split, from the training log. The first row is the initial model after 200 iterations
(a separate smoke run): EquiGraspFlow sampled with Euler steps and without guidance.

| Iteration | 1 step | 5 steps |
|---|---|---|
| 200 | 0.641 | 0.298 |
| 10,000 | 0.364 | 0.376 |
| 20,000 | 0.360 | 0.371 |
| 30,000 | 0.359 | 0.369 |
| 40,000 | 0.358 | 0.369 |
| 50,000 | 0.355 | 0.369 |
| 60,000 | 0.356 | 0.370 |
| 70,000 | 0.354 | 0.365 |
| 80,000 | 0.356 | 0.369 |
| 90,000 | 0.352 | 0.369 |
| 100,000 | 0.354 | 0.368 |

Validation loss at iteration 5,000 and 100,000: flow matching 5.39 and 5.38, semigroup 0.0107 and 0.0056.

## What the numbers say

- One step of GMF-SG has a lower EMD than any number of Euler steps of EquiGraspFlow, and the baseline
  reproduces the paper at two and five steps (0.421 and 0.419 against 0.420 and 0.416).
- Our one-step EMD is below the paper's (0.352 against 0.418). The run starts from a trained EquiGraspFlow
  instead of from scratch, so this is not a like-for-like reproduction.
- EMD is lowest at one step, but success in MuJoCo rises with the number of steps (41 % at one step, 86 % at
  five): one-step samples cover the distribution and collide with the object in 43 % of the cases.
- From ten steps on the two models are within two points of each other and close to the ground-truth grasps.
- M3 criteria: equivariance holds to 1e-9 in float64 (`tests/test_gmf.py`); success rates are evaluated in
  MuJoCo; the one-step EMD is below EquiGraspFlow's.

Open points are in [`docs/todo.md`](../todo.md).

## Files

```
train/     resolved config and training log
emd/       summary.json of scripts/eval_egf.py per model and step count
mujoco/    summary.json and per_case.csv of scripts/eval_mujoco.py per step count (-friction1: friction 1)
```
