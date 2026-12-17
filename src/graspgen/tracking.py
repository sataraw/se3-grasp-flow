"""Experiment tracking: Weights & Biases next to the reference tensorboard logger, and grasp figures.

W&B is optional. It writes every record to `<run dir>/wandb/` first and uploads from a separate
process, so a lost connection does not stop training; `wandb sync <run dir>/wandb/<offline-run>`
uploads what was recorded offline. A proxy is set with the WANDB_HTTPS_PROXY environment variable
(W&B's `https_proxy` setting).
System metrics (GPU load, memory, temperature, power, CPU, RAM) are recorded by W&B itself.
"""

import secrets
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from graspgen import egf

# Panda hand of ACRONYM as a wireframe in the grasp frame [m]: z approach, x closing axis.
# NaN rows separate line segments.
_NAN = [np.nan] * 3
GRIPPER_LINES = np.array(
    [
        [0, 0, 0],
        [0, 0, 0.0659],
        _NAN,
        [0.041, 0, 0.1123],
        [0.041, 0, 0.0659],
        [-0.041, 0, 0.0659],
        [-0.041, 0, 0.1123],
        _NAN,
    ]
)


def init_wandb(mode: str, logdir: Path, name: str, config: dict, project: str):
    """Start (or continue) the W&B run of a run directory; `mode` is 'online' or 'offline'.

    The run id is kept in `<logdir>/wandb_id.txt`, so a resumed training continues the same run.
    If W&B cannot be reached at start, the run is recorded offline instead of failing.
    """
    import wandb

    id_file = logdir / "wandb_id.txt"
    run_id = id_file.read_text().strip() if id_file.exists() else secrets.token_hex(4)
    id_file.write_text(run_id)

    kwargs = dict(project=project, name=name, id=run_id, resume="allow", dir=str(logdir), config=config)
    try:
        run = wandb.init(mode=mode, **kwargs)
    except Exception as error:
        if mode != "online":
            raise
        print(f"W&B not reachable ({error!r}); recording offline, upload later with `wandb sync`.")
        run = wandb.init(mode="offline", **kwargs)

    # Everything is plotted over the training iteration, which stays valid across resumed runs
    run.define_metric("iter")
    run.define_metric("*", step_metric="iter")
    return run


class TrackingLogger(egf.Logger):
    """The reference tensorboard logger, mirrored to a W&B run if one is given.

    Keys: 'scalar/<name>' (tensorboard and W&B) and 'figure/<name>' with a plotly figure (W&B only).
    """

    def __init__(self, writer, run=None):
        super().__init__(writer)
        self.run = run

    def log(self, results, iter):
        super().log({key: val for key, val in results.items() if not key.startswith("figure/")}, iter)
        if self.run is None:
            return
        record = {
            key.split("/", 1)[1]: val
            for key, val in results.items()
            if key.startswith(("scalar/", "figure/"))
        }
        if record:
            self.run.log({"iter": iter, **record})


class RenamedLogger:
    """Appends a suffix to every key, to log one quantity under several settings."""

    def __init__(self, logger, suffix: str):
        self.logger = logger
        self.suffix = suffix

    def log(self, results, iter):
        self.logger.log({f"{key}{self.suffix}": val for key, val in results.items()}, iter)


def gripper_wireframes(Ts: np.ndarray) -> np.ndarray:
    """Line coordinates (len(Ts) * 8, 3) of the hand at poses Ts (N, 4, 4) [m], NaN-separated."""
    lines = np.einsum("nij,kj->nki", Ts[:, :3, :3], np.nan_to_num(GRIPPER_LINES)) + Ts[:, None, :3, 3]
    lines[:, np.isnan(GRIPPER_LINES[:, 0])] = np.nan
    return lines.reshape(-1, 3)


def grasp_figure(pcs: list, grasp_rows: dict, col_titles: list | None = None) -> go.Figure:
    """Grid of 3D views: one column per object, one row per grasp set.

    pcs: point clouds (3, P) [m]; grasp_rows: {row title: [poses (N, 4, 4) [m] per object]}.
    """
    rows, cols = len(grasp_rows), len(pcs)
    fig = make_subplots(
        rows=rows,
        cols=cols,
        specs=[[{"type": "scene"}] * cols for _ in range(rows)],
        column_titles=col_titles,
        row_titles=list(grasp_rows),
        horizontal_spacing=0.01,
        vertical_spacing=0.02,
    )
    for row, grasps in enumerate(grasp_rows.values(), start=1):
        for col, (pc, Ts) in enumerate(zip(pcs, grasps, strict=True), start=1):
            x, y, z = pc
            fig.add_trace(
                go.Scatter3d(x=x, y=y, z=z, mode="markers", marker={"size": 1.5, "color": "gray"}),
                row=row,
                col=col,
            )
            x, y, z = gripper_wireframes(np.asarray(Ts, dtype=float)).T
            fig.add_trace(
                go.Scatter3d(x=x, y=y, z=z, mode="lines", line={"width": 3, "color": "crimson"}),
                row=row,
                col=col,
            )
    fig.update_scenes(aspectmode="data", xaxis_visible=False, yaxis_visible=False, zaxis_visible=False)
    fig.update_layout(showlegend=False, height=320 * rows, margin={"l": 0, "r": 20, "t": 30, "b": 0})
    return fig
