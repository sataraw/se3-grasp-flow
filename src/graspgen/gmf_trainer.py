"""Training loop for GraspMeanFlow: the reference trainer, counted in iterations and resumable.

Printing, validation, EMD evaluation and checkpoint format are those of EquiGraspFlow's
`GraspPoseGeneratorTrainer`. Added: a fixed number of iterations instead of epochs, periodic
checkpoints that hold everything needed to continue (`model_iter_<n>.pkl`), and `resume`.
"""

import math
from pathlib import Path

import torch

from graspgen import egf


def latest_checkpoint(run_dir: Path) -> Path | None:
    checkpoints = sorted(run_dir.glob("model_iter_*.pkl"), key=lambda path: int(path.stem.split("_")[-1]))
    return checkpoints[-1] if checkpoints else None


class GraspMeanFlowTrainer(egf.GraspPoseGeneratorTrainer):
    """Config keys: num_iters, print/val/eval/vis/save_interval (null disables one), criteria."""

    def __init__(self, cfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        # The reference log messages print the epoch count
        self.cfg.num_epochs = math.ceil(self.cfg.num_iters / len(self.train_loader))
        self.start_iter = 0

    def resume(self, checkpoint: Path):
        state = torch.load(checkpoint, map_location=self.device)
        self.model.load_state_dict(state["model_state"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.performances.update(state.get("performances", {}))
        self.start_iter = state["iter"]

    def due(self, name: str, iter: int) -> bool:
        interval = self.cfg.get(name)
        return bool(interval) and iter % interval == 0

    def run(self):
        iter = self.start_iter
        while iter < self.cfg.num_iters:
            for data in self.train_loader:
                iter += 1
                epoch = (iter - 1) // len(self.train_loader) + 1

                results_train = self.train(data)

                if self.due("print_interval", iter):
                    self.print(results_train, epoch, iter)
                if self.due("val_interval", iter):
                    self.validate(epoch, iter)
                if self.due("eval_interval", iter):
                    self.evaluate(epoch, iter)
                if self.due("vis_interval", iter):
                    self.visualize(epoch, iter)
                if self.due("save_interval", iter) or iter == self.cfg.num_iters:
                    self.save(epoch, iter, data={"performances": dict(self.performances)})

                if iter >= self.cfg.num_iters:
                    break
