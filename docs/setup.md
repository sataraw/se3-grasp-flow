# Setup

## 1. Tools

- **uv** ([install](https://docs.astral.sh/uv/getting-started/installation/)). It manages Python 3.10 itself.
- **Git** with submodule support.
- **LaTeX** with `latexmk` (MiKTeX or TeX Live) and Perl (comes with Git for Windows / TeX Live).
- **NVIDIA GPU (optional)**: torch is installed from the CUDA 12.8 index, which supports RTX 50xx (Blackwell)
  and older cards. Without a GPU everything runs on CPU.

> **Windows PATH pitfall.** If `latexmk` or `kpsewhich` fail with
> `MiKTeX cannot retrieve attributes for the directory '...\claude.exe\'`, your PATH contains a *file*
> (`C:\Users\<you>\.local\bin\claude.exe`) instead of the folder. Replace that entry with
> `C:\Users\<you>\.local\bin` in the user environment variables.

## 2. Environment

```bash
git clone --recurse-submodules <repo-url>   # or: git submodule update --init
uv sync                                     # creates .venv with Python 3.10 + all dependencies
uv run pytest                               # data-free smoke tests, ~20 s
```

Pinned on purpose:

| Package | Pin | Why |
|---|---|---|
| Python | 3.10 | open3d 0.16 has no wheels for newer Python |
| open3d | 0.16.0 | EquiGraspFlow's partial point clouds assert exactly 0.16 |
| numpy | 1.26 | matches the reference environment |
| torch | ≥ 2.7, cu128 index | Blackwell support; same wheels on Linux VMs |

Lint/format: `uv run ruff check src tests` and `uv run ruff format src tests`.

## 3. Data (not in git)

EquiGraspFlow publishes the preprocessed ACRONYM subset (Bowl, Laptop, Mug, Pencil: grasps, watertight
meshes, splits) and pretrained checkpoints on Google Drive (links in
`third_party/EquiGraspFlow/README.md`). Download them into:

```
data/
  dataset/       grasps/  meshes/  splits/
  checkpoints/   equigraspflow_full/  equigraspflow_partial/
```

Set `GRASPGEN_DATA=/some/other/path` to keep `data/` elsewhere (e.g. a larger disk).

## 4. Using EquiGraspFlow from our code

The reference code is a pinned git submodule and is **never edited**. It is not a package (its modules are
top-level `utils`, `models`, `loaders`, ...), so `graspgen.egf` puts it on `sys.path`, points its hardcoded
`DATASET_DIR` at `data/dataset`, and re-exports what we use:

```python
from graspgen import egf

cfg = egf.load_config("equigraspflow_full")    # third_party/EquiGraspFlow/configs/*.yml
model = egf.build_model(cfg.model)             # copies cfg; their factories pop keys
model.ode_solver = egf.SE3_Euler(num_steps=5)  # NFE = Euler steps, as in GraspMeanFlow
```

Rules:
- Import EquiGraspFlow only through `graspgen.egf`.
- Never create our own top-level modules named `utils`, `models`, `loaders`, `losses`, `metrics`, `trainers`.
- New methods (GMF-SG, MuJoCo evaluation, ...) are new modules in `graspgen` that build on the re-exports.
  If a reference file ever has to change, copy that one file into `graspgen` and modify the copy.

Known numerical limit: their `log_SO3` regularizes with `EPS = 1e-4` and is accurate to ~1e-4 rad up to
2.5 rad and ~1e-3 rad at 3 rad (see `tests/test_lie.py`). Relevant for anything built on log, such as the
GMF-SG semigroup loss.

## 5. MuJoCo evaluation

`graspgen.sim` evaluates grasps physically; `scripts/eval_mujoco.py` runs it on the test split.

```bash
uv run python scripts/eval_mujoco.py --source gt random                       # calibration
uv run python scripts/eval_mujoco.py --solver SE3_Euler --steps 1 2 5 10 20   # NFE sweep
uv run python scripts/eval_mujoco.py --source gt random --friction 1.0        # uncalibrated friction
```

- **Gripper**: Franka Panda hand with the collision geometry of MuJoCo Menagerie (two small meshes are
  vendored in `src/graspgen/sim/assets/panda_hand/`), rigidly mounted on a vertical lift axis, 40 N per finger.
- **Object**: free body made of the convex parts of a CoACD decomposition (cached in `data/cache/coacd`), with
  the mass stored in the ACRONYM grasp file.
- **Friction**: finger–object sliding friction 0.3 by default (`SimConfig.friction`, written to the gripper and
  the object geoms, since MuJoCo combines the two by their maximum). 0.3 is calibrated against ACRONYM's
  success/failure labels (see the appendix of the M2 report), not a physical pad friction; `--friction 1.0` is
  the uncalibrated setting (the value ACRONYM stores, and what all results before the calibration used).
  A non-default friction is appended to the output directories, e.g. `<dir>-friction1`; directories without the
  suffix hold friction 0.3. `summary.json` records the value; `scripts/view_mujoco.py` replays older results
  without it at 1.0.
- **Per grasp**: collision check of the open hand, contact check (object between the fingers), then close
  without gravity, switch gravity on, lift 15 cm, hold 1 s. Success: both fingers still touch the object and
  it has followed the hand. Colliding grasps count as failures. Optional extension, off by default: `--shake`
  additionally shakes the hand vertically before the hold (5 cycles of 5 cm amplitude at 5 Hz, 49 m/s^2 peak);
  results go to `<dir>-shake`.
- **Frames**: grasp poses are ACRONYM hand poses (z approach, x closing axis) in metres, in the frame of the
  test case (origin at the point-cloud centroid). The reference dataset is scaled by 8; the script converts.

Results go to `results/mujoco/`; the output files and metrics are described in the script's docstring.

## 6. GraspMeanFlow-SG

`graspgen.gmf` reimplements the semigroup variant of GraspMeanFlow from the paper; the module docstring
states the model and the loss. Training starts from the released EquiGraspFlow checkpoint by default:

```bash
uv run python scripts/train_gmf.py --run sg              # results/train/graspmeanflow_full/sg/
uv run python scripts/train_gmf.py --run sg --resume     # continue from the latest model_iter_<n>.pkl
tensorboard --logdir results/train/graspmeanflow_full
```

Evaluation uses the same scripts as EquiGraspFlow; they build the model named in the run config. Steps are
network evaluations (no second pass for guidance, it is part of the trained field):

```bash
RUN=results/train/graspmeanflow_full/sg
uv run python scripts/eval_egf.py --run-dir $RUN --checkpoint model_best_emd.pkl --steps 1
uv run python scripts/eval_mujoco.py --run-dir $RUN --checkpoint model_best_emd.pkl --steps 1 2 5 10 20
```

Logging. Tensorboard scalars and `logging.log` are always written. Per `print_interval`: the loss and its
two terms, gradient norm, step time, iterations per second (includes data loading), learning rate. Per
`val_interval`: the validation loss. Per `eval_interval`: the validation EMD at the model's step count
(`metrics/emd`, selects `model_best_emd.pkl`) and at `trainer.extra_eval_steps` (`metrics/emd_nfe<n>`). Per
`vis_interval`: `vis/grasps_iter_<n>.html`, generated and ground-truth grasps on the same validation objects.

`--wandb online` or `--wandb offline` mirrors all of this to Weights & Biases (project `--wandb-project`),
which adds GPU and system load. Records go to `<run dir>/wandb/` first and are uploaded by a separate
process, so training does not depend on the connection; if W&B cannot be reached at start, the run is
recorded offline. Upload offline records with `wandb sync <run dir>/wandb/offline-run-*`. Log in once with
`wandb login`; a proxy is set with `WANDB_HTTPS_PROXY=http://host:port`. `--resume` continues the same W&B
run (id in `<run dir>/wandb_id.txt`).

What differs from the paper:

- **Time direction.** Ours is EquiGraspFlow's (t = 0 prior, t = 1 data), the paper's is reversed. The network
  takes the state at the start of an interval, its time t and the length h.
- **Initialisation.** The paper trains from scratch with an alpha-Flow warm-up (18k steps) followed by 102k
  steps. We skip the warm-up and start from EquiGraspFlow, which is exact at h = 0: the weights of the new h
  channel start at zero, so the initial model is EquiGraspFlow sampled with Euler steps (`--init-from none`
  trains from scratch, without a warm-up).
- **Batch composition.** A sample has h = 0 with probability 0.25 and then contributes the flow-matching term
  only; all other samples contribute the semigroup term only. The paper states the probability, not whether
  the flow-matching term is also evaluated on the other samples.
- **Guidance.** The flow-matching target of conditional samples is the guided velocity
  `g u_t + (1 - g) u(null)` with stop-gradient, following MeanFlow; the paper's corresponding equation was
  only available to us in summary.
- **Loss weights.** Sums of squares, rotation and translation unweighted, semigroup weight 1 (the paper's
  algorithm); its hyperparameter table also lists weights (0.5, 0.5), which we do not apply.
- **Log map.** `gmf.log_so3` replaces the reference `log_SO3` in the loss, which autograd cannot
  differentiate and which is regularised to 1e-4.

## 7. LaTeX

```bash
cd latex
latexmk          # builds proposal/build/proposal.pdf
latexmk -pvc     # rebuild on every save
latexmk -c       # remove build files
```

`IEEEtran.cls`, `IEEEtran.bst` and the shared bibliography `adlr.bib` live in `latex/` so both of us
build with identical versions. New documents go in their own folder (e.g. `latex/report/report.tex`) and are
added to `@default_files` in `latex/latexmkrc`. Submission names follow the course: `proposal-<id>.pdf`.
