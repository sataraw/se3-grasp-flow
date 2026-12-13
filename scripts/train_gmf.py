"""Train GraspMeanFlow-SG (graspgen.gmf), by default starting from the released EquiGraspFlow checkpoint.

    uv run python scripts/train_gmf.py --run sg
    uv run python scripts/train_gmf.py --run sg --resume                  # continue after an interruption
    uv run python scripts/train_gmf.py --run scratch --init-from none     # random initialisation
    uv run python scripts/train_gmf.py --run sg --wandb online            # proxy: WANDB_HTTPS_PROXY=...
    uv run python scripts/train_gmf.py --run smoke --set trainer.num_iters=200 trainer.val_interval=100 \
        trainer.eval_interval=null trainer.save_interval=100

The config is one of configs/ (by name) or a path to a .yml, optionally changed with OmegaConf
dotlist overrides (--set). The resolved config is written to the run directory, which is all
scripts/eval_egf.py and scripts/eval_mujoco.py need (--run-dir).

Outputs: results/train/<config name>/<run>/

    <config name>.yml      resolved config
    logging.log, events.*  log and tensorboard scalars (losses, gradient norm, speed, metrics/emd*)
    vis/grasps_iter_<n>.html   generated vs. ground-truth grasps on fixed validation objects
    wandb/                 Weights & Biases records (--wandb online|offline), incl. GPU and system load
    model_iter_<n>.pkl     every trainer.save_interval iterations, complete state for --resume
    model_best_emd.pkl     lowest validation EMD at the NFE of model.ode_solver.num_steps (EMA weights)
    model_best_val_loss.pkl
"""

import argparse
import copy
import logging
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from tensorboardX import SummaryWriter

from graspgen import egf, gmf
from graspgen.gmf_trainer import GraspMeanFlowTrainer, latest_checkpoint
from graspgen.paths import CHECKPOINT_DIR, CONFIG_DIR, RESULTS_DIR
from graspgen.tracking import TrackingLogger, init_wandb


def resolve_config(config: str) -> Path:
    path = Path(config)
    return path if path.suffix in (".yml", ".yaml") else CONFIG_DIR / f"{config}.yml"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config", default="graspmeanflow_full", help="config name or path to a .yml")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="OmegaConf dotlist")
    parser.add_argument("--device", default="0", help="GPU index, 'cpu' or 'mps'")
    parser.add_argument("--run", default=datetime.now().strftime("%Y%m%d-%H%M"))
    parser.add_argument("--logdir", type=Path, default=RESULTS_DIR / "train")
    parser.add_argument(
        "--init-from",
        default=str(CHECKPOINT_DIR / "equigraspflow_full" / "model_best_val_loss.pkl"),
        help="EquiGraspFlow checkpoint to start from, or 'none' (default: the released full model)",
    )
    parser.add_argument("--resume", action="store_true", help="continue the run from its latest checkpoint")
    parser.add_argument(
        "--wandb",
        choices=["off", "online", "offline"],
        default="off",
        help="also log to Weights & Biases; offline: record locally, upload with `wandb sync`",
    )
    parser.add_argument("--wandb-project", default="se3-grasp-flow")
    args = parser.parse_args()

    config_path = resolve_config(args.config)
    logdir = args.logdir / config_path.stem / args.run
    checkpoint = latest_checkpoint(logdir) if args.resume else None
    if args.resume and checkpoint is None:
        parser.error(f"--resume: no model_iter_*.pkl in {logdir}")
    if not args.resume and logdir.exists() and any(logdir.glob("*.pkl")):
        parser.error(f"{logdir} already holds checkpoints; use --resume or another --run")

    # See scripts/train_egf.py: the dataset cannot be pickled for Windows' worker processes
    platform_defaults = (
        ["data.train.num_workers=0", "data.val.num_workers=0"] if sys.platform == "win32" else []
    )
    cfg = OmegaConf.merge(
        OmegaConf.load(config_path), OmegaConf.from_dotlist([*platform_defaults, *args.set])
    )
    device = args.device if args.device in ("cpu", "mps") else f"cuda:{args.device}"

    logdir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, logdir / config_path.name)
    writer = SummaryWriter(str(logdir))
    logging.basicConfig(
        filename=logdir / "logging.log",
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y/%m/%d %I:%M:%S %p",
        level=logging.INFO,
    )
    print(OmegaConf.to_yaml(cfg))
    print(f"Result directory: {logdir}")

    # Same seeding as the reference train.py
    seed = cfg.get("seed", 1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.set_num_threads(8)
    torch.backends.cudnn.deterministic = True

    dataloaders = {
        split: egf.get_dataloader(split, copy.deepcopy(cfg.data[split])) for split in ("train", "val")
    }

    model = gmf.build_model(cfg.model)
    if checkpoint is None and args.init_from.lower() != "none":
        gmf.init_from_egf(model, torch.load(args.init_from, map_location="cpu")["model_state"])
        message = f"Initialised from {args.init_from}"
    else:
        message = f"Resuming from {checkpoint}" if checkpoint else "Random initialisation"
    print(message)
    logging.info(message)
    model = model.to(device)

    run = None
    if args.wandb != "off":
        config = OmegaConf.to_container(cfg, resolve=True) | {"init": message, "device": device}
        run = init_wandb(args.wandb, logdir, f"{config_path.stem}/{args.run}", config, args.wandb_project)

    optimizer = egf.get_optimizer(copy.deepcopy(cfg.optimizer), model.trainable_parameters())
    trainer = GraspMeanFlowTrainer(
        copy.deepcopy(cfg.trainer),
        device,
        dataloaders,
        model,
        {},
        optimizer,
        egf.build_metrics(cfg.metrics),
        TrackingLogger(writer, run),
    )
    if checkpoint is not None:
        trainer.resume(checkpoint)
    trainer.run()
    if run is not None:
        run.finish()


if __name__ == "__main__":
    main()
