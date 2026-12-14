"""Training loop for GraspMeanFlow: the reference trainer, counted in iterations and resumable.

Printing, validation, EMD evaluation and checkpoint format are those of EquiGraspFlow's
`GraspPoseGeneratorTrainer`. Added: a fixed number of iterations instead of epochs, periodic
checkpoints that hold everything needed to continue (`model_iter_<n>.pkl`), `resume`, speed and
learning-rate logging, the EMD at further step counts, and a figure of generated grasps.
"""

import logging
import math
import time
from pathlib import Path

import numpy as np
import torch

from graspgen import egf, tracking


def latest_checkpoint(run_dir: Path) -> Path | None:
    checkpoints = sorted(run_dir.glob("model_iter_*.pkl"), key=lambda path: int(path.stem.split("_")[-1]))
    return checkpoints[-1] if checkpoints else None


class GraspMeanFlowTrainer(egf.GraspPoseGeneratorTrainer):
    """Config keys: num_iters, print/val/eval/vis/save_interval (null disables one), criteria,
    extra_eval_steps (further step counts for the EMD), vis_steps, vis_num_objects, vis_num_grasps."""

    def __init__(self, cfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        # The reference log messages print the epoch count
        self.cfg.num_epochs = math.ceil(self.cfg.num_iters / len(self.train_loader))
        self.start_iter = 0
        self.last_print = None

    def resume(self, checkpoint: Path):
        state = torch.load(checkpoint, map_location=self.device, weights_only=False)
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

    def print(self, results, epoch, iter):
        # Step time (forward, backward, update) and wall-clock rate, which includes data loading
        results["scalar/train/step_time_s"] = self.time_meter.avg
        now = time.perf_counter()
        if self.last_print is not None:
            results["scalar/train/iters_per_s"] = self.cfg.print_interval / (now - self.last_print)
        self.last_print = now
        results["scalar/train/lr"] = self.optimizer.param_groups[0]["lr"]
        super().print(results, epoch, iter)

    def evaluate(self, epoch, iter):
        """EMD on the validation set: first at the extra step counts (logged as emd_nfe<n>), then at
        the model's own, which selects model_best_emd.pkl."""
        steps_main, logger, criteria = self.model.num_steps, self.logger, self.cfg.criteria
        try:
            self.cfg.criteria = []
            for steps in self.cfg.get("extra_eval_steps") or []:
                self.model.num_steps = steps
                self.logger = tracking.RenamedLogger(logger, f"_nfe{steps}")
                message = f"[  Evaluation ] {steps} steps:"
                print(message)
                logging.info(message)
                super().evaluate(epoch, iter)
        finally:
            self.model.num_steps, self.logger, self.cfg.criteria = steps_main, logger, criteria
        super().evaluate(epoch, iter)

    def visualize(self, epoch, iter):
        """Ground-truth and generated grasps on the same few validation objects every time.

        Logged as 'figure/grasps' and written to <run dir>/vis/grasps_iter_<n>.html.
        """
        self.model.eval()
        dataset = self.val_loader.dataset
        num_objects = min(self.cfg.get("vis_num_objects", 4), dataset.num_scenes)
        num_grasps = self.cfg.get("vis_num_grasps", 20)
        rng = np.random.default_rng(0)

        pcs, titles, rows = [], [], {"ground truth": []}
        for scene in np.linspace(0, dataset.num_scenes - 1, num_objects).round().astype(int):
            idx_type, idx_obj, idx_rot = (idx.item() for idx in np.where(dataset.scene_idxs == scene))
            pcs.append(np.asarray(dataset.pc_list_types[idx_type][idx_obj][idx_rot], dtype=np.float32))
            Ts = np.asarray(dataset.Ts_grasp_list_types[idx_type][idx_obj][idx_rot])
            rows["ground truth"].append(Ts[rng.choice(len(Ts), size=min(num_grasps, len(Ts)), replace=False)])
            titles.append(dataset.obj_types[idx_type])

        pc = torch.from_numpy(np.stack(pcs)).to(self.device)
        nums_grasps = torch.full((len(pcs),), num_grasps, device=self.device)
        steps_main = self.model.num_steps
        try:
            for steps in self.cfg.get("vis_steps") or [steps_main]:
                self.model.num_steps = steps
                rows[f"{steps} steps"] = [Ts.cpu().numpy() for Ts in self.model.sample(pc, nums_grasps)]
        finally:
            self.model.num_steps = steps_main

        # Back to metres
        scale = getattr(dataset, "scale", 1)
        for grasps in rows.values():
            for i, Ts in enumerate(grasps):
                grasps[i] = Ts.astype(float)
                grasps[i][:, :3, 3] /= scale
        figure = tracking.grasp_figure([pc / scale for pc in pcs], rows, titles)

        path = Path(self.logdir) / "vis" / f"grasps_iter_{iter}.html"
        path.parent.mkdir(exist_ok=True)
        figure.write_html(path, include_plotlyjs="cdn")
        self.logger.log({"figure/grasps": figure}, iter)

        message = f"[Visualization] epoch: {epoch}/{self.cfg.num_epochs}, iter: {iter}, saved {path.name}"
        print(message)
        logging.info(message)
