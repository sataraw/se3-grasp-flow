# Generative Networks for Robot Grasping

ADLR WS 2026/27 project (idea 4) by Georgii Fatakhov and Awar Satar.

Few-step, SE(3)-equivariant grasp generation on ACRONYM: from EquiGraspFlow (flow matching)
to a reimplementation of GraspMeanFlow-SG, evaluated by EMD, geometric checks, and a MuJoCo
lift-and-hold test across sampling budgets (NFE). See [docs/proposal.md](docs/proposal.md).

## Quick start

```bash
git clone --recurse-submodules <repo-url>
uv sync
uv run pytest
```

Details (installation, data, LaTeX build, conventions): [docs/setup.md](docs/setup.md).

## Layout

```
src/graspgen/            our package
  paths.py               data / checkpoint / results locations (GRASPGEN_DATA overrides data/)
  egf.py                 adapter that makes the EquiGraspFlow reference code importable
  gmf.py                 GraspMeanFlow-SG: two-time vector field, semigroup loss, few-step sampler
  gmf_trainer.py         iteration-based, resumable training loop for it
  sim/                   MuJoCo evaluation: Panda hand, convex decomposition, lift-and-hold test
third_party/EquiGraspFlow/  reference implementation, git submodule, never edited
configs/                 configs of our own models (graspmeanflow_full.yml)
scripts/                 training (train_egf.py, train_gmf.py) and evaluation of both models
                         (EMD: eval_egf.py, MuJoCo: eval_mujoco.py)
notebooks/               m2_colab.ipynb: MuJoCo evaluation on Google Colab
tests/                   data-free smoke tests (env, adapter, equivariance, Lie, MuJoCo)
latex/                   IEEEtran documents built with latexmk (proposal/, later report/)
docs/                    proposal, project documentation, results (docs/m3_results), milestone
                         presentation (docs/milestone), open points (todo.md)
data/                    datasets and checkpoints (not in git)
```

To download the data: 
- [EquiGraspFlow Model](https://drive.google.com/drive/folders/1H-MXRVcTekdEfzXU_suSw7Afi-7o8I39)
- [ACRONYM Dataset](https://drive.google.com/drive/folders/1H1PeUbyxvNtzoWc6Le2pKqOqp2WLSnau)