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

## Technical notes (M3 follow-up)

Clarifications verified directly against the codebase and stored evaluation outputs:

### 1. Why GMF-SG inference latency barely grows with NFE

GMF-SG latency does grow linearly with NFE, but with a small per-step slope (~0.65 ms/step) on top of a
~37 ms fixed encoder cost:

- **Encoder dominates at low NFE.** `scripts/eval_mujoco.py` measures `single_grasp_ms` on 1 point cloud
  (1024 points) and 1 grasp. `VNDGCNNEncoder` (`third_party/EquiGraspFlow/models/vn_dgcnn.py`, 193k params)
  runs once outside the NFE loop and builds five full 1024×1024 kNN graphs (`k=40`; at `C=85` the pairwise
  difference tensor is `(1, 255, 1024, 1024)`, ~1.07 GB in float32). Inside the loop, `MeanVectorField`
  (440k params) evaluates a single grasp vector. The stored `batch_ms` (3 rotated point clouds, 300 grasps
  at once) confirms this: `121.9 → 122.7 → 125.6 → 130.0 → 139.2 ms` across NFE 1..20 — scaling the cloud
  count 3× triples the base latency (`3 × 39.6 ≈ 119 ms`), while 300 grasps add only ~0.9 ms/step.
- **Why EquiGraspFlow's slope is steeper (~4.1 ms/step vs. ~0.65 ms/step).**
  1. *Algorithmic (~2× per step):* EquiGraspFlow's `guided_vector_field` calls the vector field **twice** per
     NFE step (conditional + unconditional for CFG `g = 2.0`), whereas GMF-SG folds guidance into training
     and runs **once** per step (`sample_guidance = 1.0`). In addition, the reference `SE3_Euler` solver
     performs two `copy.deepcopy` calls per step plus redundant `einsum` and `bracket_so3` conversions
     compared to `gmf.flow_step`.
  2. *Cross-machine comparison & controlled RTX 5070 benchmark:* The M2 EquiGraspFlow numbers (`38 → 116 ms`)
     came from an RTX 5070 Ti on a different host. Running both models back-to-back on the **same RTX 5070**
     (1 point cloud of 1024 points, 1 grasp, `torch.cuda.synchronize()`, 5 warm-up calls, median of 30 runs)
     gives:
     - `VNDGCNNEncoder` (1 cloud): **`34.4 ms`** (fixed overhead outside the NFE loop).
     - **GMF-SG (`NFE 1 / 2 / 5 / 10 / 20`):** `37.3 / 38.0 / 39.9 / 43.1 / 49.3 ms` (**`~0.63 ms/step`**).
     - **EquiGraspFlow (`NFE 1 / 2 / 5 / 10 / 20`):** `36.0 / 37.2 / 40.8 / 46.8 / 58.5 ms` (**`~1.19 ms/step`**,
       ~1.9× slower per additional step due to 2× CFG passes + `SE3_Euler` overhead).
     - Note on why the earlier M3 `summary.json` read `39.6 → 38.0 → 40.0 → 43.2 → 49.8 ms`: `NFE 2..20` match
       within `0.5 ms`, while the first `NFE = 1` point had only 3 warm-up calls in `eval_mujoco.py`.

### 2. Gravity in MuJoCo

**Gravity is enabled (`-9.81 m/s²` along world `-z`), switched on in two phases** (`src/graspgen/sim/lift.py`,
`src/graspgen/sim/assets/panda_hand/hand.xml`):

1. *Finger closing (`0.8 s`, gravity off):* `gravity = [0, 0, 0]` so the free-floating object does not fall
   before the fingers make contact (matching ACRONYM / Isaac Gym). Both fingers must touch the object at the
   end of closing.
2. *Settle (`0.2 s`), lift (`1.0 s`, 15 cm), hold (`1.0 s`) — gravity on:* `m.opt.gravity[2] = -9.81` is
   enabled before settling and lifting. Because test objects are evaluated in 3 `SO(3)` rotations, the load
   direction relative to the grasp varies as well. Success requires both fingers in contact and the object
   lifted by `> 50 %` of the lift height (`> 7.5 cm`).

### 3. Grasps spawned in collision

**Colliding grasps are filtered out before physics runs, counted as failures (`success = False`), and never
simulated** (`GraspSim.evaluate` in `src/graspgen/sim/lift.py`):

- After placing the open Panda hand (`8 cm` opening) via `mj_forward`, `penetration()` takes the maximum
  contact penetration depth across all hand/finger and object geoms.
- Any grasp with `penetration > 1 mm` (`collision_tol = 0.001 m`) is flagged as `collision = True`.
- `lift_and_hold()` only runs when `contact and not collision` (`simulate_colliding = False` by default),
  avoiding non-physical push-out artifacts from the contact solver. Similarly, grasps whose `closing_region`
  between the fingertip pads does not intersect the object (`contact = False`) are not simulated.

### 4. Collision shapes in MuJoCo

- **Objects:** Each ACRONYM mesh is split into convex parts with **CoACD** (`src/graspgen/sim/decompose.py`,
  `threshold = 0.05`, `seed = 0`, run in an isolated subprocess and cached in `data/cache/coacd/`). Every
  non-degenerate part (`volume >= 1e-12 m³`) becomes a separate `mjGEOM_MESH` convex hull on the single
  `freejoint` object body with uniform density `mass / sum(part_volumes)`. On the 83 test objects this
  preserves concavities: **Mug** median 33 parts (mean 38.6, max 75), **Bowl** median 33 (mean 38.0, max 72),
  **Laptop** median 4 (mean 5.2, max 24), **Pencil** median 1.
- **Gripper:** Collision geometry follows MuJoCo Menagerie's `franka_emika_panda/hand.xml` (`hand.stl`,
  `finger_0.obj`, and 5 `box` pad geoms per finger).

### 5. Architecture vs. EquiGraspFlow checkpoint

- **Encoder (`VNDGCNNEncoder`):** identical (`193,394` parameters).
- **Vector field (`MeanVectorField` vs. `VNVectorFields`):** same VN-MLP architecture with **one extra input
  channel** for the interval length `h` (`t·d` and `h·d`, widening layer 0 from 346 to 347 channels, adding
  **512 weights** — `440,409` vs. `439,897`, `+0.08 %` of total parameters).
- **Initialisation (`gmf.init_from_egf`):** all `633,291` weights are copied from the EquiGraspFlow
  checkpoint into both online and EMA models, and the 512 new `h`-channel weights are zero-initialised. At
  iteration 0, GMF-SG reproduces EquiGraspFlow's instantaneous field for every `h` (using the same time
  direction `t = 0` prior → `t = 1` data).
- **What changes in GMF-SG:** average-velocity parametrisation `u(t, h, T_t)`, the semigroup consistency loss
  on `h > 0` (75 % of samples) alongside boundary flow matching at `h = 0` (25 %), folded CFG (`g = 2.0`) in
  the training target, and EMA weights (`0.999`) for sampling.

### 6. Why EMD worsens at NFE > 1 while MuJoCo success improves

1. **Coverage vs. millimetre accuracy.** EMD measures 1-to-1 distribution coverage and barely penalises a
   3–5 mm penetration into an object, whereas MuJoCo rejects any penetration `> 1 mm` as a collision. At
   NFE 1, broader sample spread lowers EMD (`0.352`) while colliding in `43.3 %` of cases.
2. **Mode sharpening from folded CFG (`g = 2.0`).** In the validation log above, the near-initial model at
   iteration 200 (unguided) reaches **0.298** EMD at 5 steps; once `g = 2.0` is folded into the field by
   iteration 10k, 1-step EMD drops (`0.641 → 0.364`) while 5-step EMD rises (`0.298 → 0.376`). Following the
   guided field over more steps pulls samples into clean, collision-free modes (collisions `43.3 % → 2.9 %`,
   success `41.3 % → 93.4 %`) at the cost of narrower mode coverage (slightly higher EMD).
3. **Checkpoint selection & small `h`.** `model_best_emd.pkl` (iter 90k) is selected strictly on 1-step
   validation EMD; multi-step sampling queries small intervals (`h = 0.2..0.05`) close to the guided `h = 0`
   boundary.

Open points are in [`docs/todo.md`](../todo.md).

## Files

```
train/     resolved config and training log
emd/       summary.json of scripts/eval_egf.py per model and step count
mujoco/    summary.json and per_case.csv of scripts/eval_mujoco.py per step count (-friction1: friction 1)
```
