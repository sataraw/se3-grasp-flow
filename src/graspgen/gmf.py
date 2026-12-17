"""GraspMeanFlow-SG: few-step grasp generation with an average velocity field (Kwon et al., 2026).

Reimplemented from the paper on top of the EquiGraspFlow networks. The model predicts the average
spatial velocity u = (omega, v) over a time interval instead of the instantaneous one, so one
network evaluation moves a sample across the whole interval:

    R_{t+h} = exp(h [omega(t, h, T_t)]) R_t        x_{t+h} = x_t + h v(t, h, T_t)

Conventions. We keep EquiGraspFlow's time direction (t = 0 prior, t = 1 data), the reverse of the
paper's, so that an EquiGraspFlow checkpoint is a valid initialisation. The network sees the state
at the start of the interval, its time t and the interval length h. At h = 0 the average velocity
is the instantaneous one, which is exactly what EquiGraspFlow learns.

Network. `MeanVectorField` is EquiGraspFlow's VN vector field with one more input channel: the
equivariant lifting direction d = L(V) is appended twice, as t d and as h d (EquiGraspFlow: t d
only). This keeps SO(3)-equivariance and adds 512 weights.

Loss, per sample (paper: Alg. 3, Eq. 58):

    h = 0   (probability p_boundary)   |u(t, 0, T_t) - target|^2            flow matching
    h > 0                              |log(R_d R_c^T)|^2 + |x_d - x_c|^2   semigroup consistency

with (R_d, x_d) the direct step over [t, t+h] and (R_c, x_c) the stop-gradient composition of two
steps through a uniformly drawn intermediate time. Classifier-free guidance is folded into the
flow-matching target as in MeanFlow, target = g u_t + (1 - g) u(null, t, 0, T_t), so sampling
needs one network evaluation per step.

Deviations from the paper, see docs/setup.md: initialisation from EquiGraspFlow instead of the
alpha-Flow warm-up, and our reading of how the two loss terms share a batch.
"""

import copy
import itertools

import torch
from omegaconf import DictConfig

from graspgen import egf

MODEL_NAME = "graspmeanflow"


class MeanVectorField(torch.nn.Module):
    """EquiGraspFlow's `VNVectorFields` with the interval length h as a second scalar input."""

    def __init__(self, dims, use_bn):
        super().__init__()
        self.lifting_layer = egf.VNLinear(dims[0] - 2, 1)
        layers = [
            egf.VNLinearLeakyReLU(dim_in, dim_out, dim=4, use_bn=use_bn)
            for dim_in, dim_out in itertools.pairwise(dims[:-1])
        ]
        self.layers = torch.nn.Sequential(*layers, egf.VNLinear(dims[-2], dims[-1]))

    def forward(self, z, t, h, x_t):
        """z: (N, C, 3) object features, t and h: (N, 1), x_t: (N, 4, 4). Returns (N, 6) = (omega, v)."""
        v = torch.cat((z, x_t[:, :3].transpose(1, 2)), dim=1)
        direction = self.lifting_layer(v)  # (N, 1, 3), rotates with the input
        # The channel order matches EquiGraspFlow's input, with the h channel appended
        v = torch.cat((v, t.unsqueeze(1) * direction, h.unsqueeze(1) * direction), dim=1)
        return self.layers(v).contiguous().view(-1, 6)


def flow_step(x, u, h):
    """Move poses x (N, 4, 4) along the average spatial velocity u (N, 6) for a time h (N, 1)."""
    out = x.clone()
    out[:, :3, :3] = egf.exp_so3(h * u[:, :3]) @ x[:, :3, :3]
    out[:, :3, 3] = x[:, :3, 3] + h * u[:, 3:]
    return out


def log_so3(R):
    """Rotation vectors (N, 3) of rotation matrices (N, 3, 3), differentiable.

    The reference `log_SO3` writes into intermediate results in place, which autograd rejects, and
    is regularised to an accuracy of 1e-4. Here the loss needs the log of a relative rotation that
    goes to the identity as training converges, so small angles are handled by a series. Close to
    pi the direction is kept and the angle underestimated, as sin(theta) is floored at 1e-4.
    """
    a = 0.5 * torch.stack((R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]), dim=1)
    sin = (a.square().sum(dim=1, keepdim=True) + 1e-24).sqrt()  # a = sin(theta) axis
    cos = 0.5 * (torch.diagonal(R, dim1=1, dim2=2).sum(dim=1, keepdim=True) - 1)
    theta = torch.atan2(sin, cos)
    small = (sin < 1e-4) & (cos > 0)
    return torch.where(small, 1 + theta**2 / 6, theta / sin.clamp_min(1e-4)) * a


def semigroup_residual(field, t, m, r, x_t, u_direct=None):
    """Squared distance between one step over [t, r] and two steps through m, per sample.

    `field(t, h, x)` returns the average velocity. The two-step result is the regression target and
    carries no gradient. `u_direct` can pass an already computed field(t, r - t, x_t).
    """
    if u_direct is None:
        u_direct = field(t, r - t, x_t)
    x_d = flow_step(x_t, u_direct, r - t)
    with torch.no_grad():
        x_m = flow_step(x_t, field(t, m - t, x_t), m - t)
        x_c = flow_step(x_m, field(m, r - m, x_m), r - m)
    rot = log_so3(x_d[:, :3, :3] @ x_c[:, :3, :3].transpose(1, 2))
    return (rot**2).sum(dim=1) + ((x_d[:, :3, 3] - x_c[:, :3, 3]) ** 2).sum(dim=1)


class GraspMeanFlow(torch.nn.Module):
    """Same interface as `EquiGraspFlow` (`step`, `sample`), so the reference trainer and our
    evaluation scripts work unchanged."""

    def __init__(
        self,
        encoder,
        vector_field,
        init_dist,
        p_uncond=0.2,
        guidance=2.0,
        p_boundary=0.25,
        lambda_sg=1.0,
        ema_decay=0.999,
        num_steps=1,
        sample_guidance=1.0,
        use_ema=True,
    ):
        super().__init__()
        self.encoder = encoder
        self.vector_field = vector_field
        self.init_dist = init_dist
        self.p_uncond = p_uncond
        self.guidance = guidance
        self.p_boundary = p_boundary
        self.lambda_sg = lambda_sg
        self.ema_decay = ema_decay
        self.num_steps = num_steps
        # Sampling: guidance is already part of the trained field. sample_guidance != 1 adds
        # classifier-free guidance on top (two evaluations per step), e.g. to reproduce
        # EquiGraspFlow right after initialising from it.
        self.sample_guidance = sample_guidance
        self.use_ema = use_ema

        # Exponential moving average of the weights, used for sampling
        self.ema = torch.nn.ModuleDict(
            {"encoder": copy.deepcopy(encoder), "vector_field": copy.deepcopy(vector_field)}
        ).requires_grad_(False)

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    @torch.no_grad()
    def sync_ema(self):
        self.ema["encoder"].load_state_dict(self.encoder.state_dict())
        self.ema["vector_field"].load_state_dict(self.vector_field.state_dict())

    @torch.no_grad()
    def update_ema(self):
        for name in ("encoder", "vector_field"):
            online = getattr(self, name).parameters()
            for p_ema, p in zip(self.ema[name].parameters(), online, strict=True):
                p_ema.lerp_(p, 1 - self.ema_decay)

    def step(self, data, losses, split, optimizer=None):
        """One loss evaluation; with an optimizer also the update. `losses` is unused (interface)."""
        pc = data["pc"]
        x_1 = data["Ts_grasp"]
        nums_grasps = torch.tensor([len(Ts) for Ts in x_1], device=pc.device)
        x_1 = torch.cat(x_1, dim=0)
        num, device = len(x_1), x_1.device

        # State time t, interval [t, r] and intermediate time m; h = r - t = 0 for boundary samples
        t = torch.rand(num, 1, device=device)
        boundary = torch.rand(num, device=device) < self.p_boundary
        h = torch.rand(num, 1, device=device) * (1 - t)
        h[boundary] = 0
        m = t + torch.rand(num, 1, device=device) * h

        x_0 = self.init_dist(num, device)
        x_t, u_t = egf.get_traj(x_0, x_1, t)

        # Object feature, dropped for the unconditional part of the batch
        z = self.encoder(pc).repeat_interleave(nums_grasps, dim=0)
        uncond = torch.rand(num, device=device) < self.p_uncond
        z = z.masked_fill(uncond[:, None, None], 0)

        u = self.vector_field(z, t, h, x_t)

        # Flow matching at h = 0, with the guided velocity as target for conditional samples
        target = u_t
        if self.guidance != 1:
            with torch.no_grad():
                u_null = self.vector_field(torch.zeros_like(z), t, torch.zeros_like(h), x_t)
            guided = self.guidance * u_t + (1 - self.guidance) * u_null
            target = torch.where(uncond[:, None], u_t, guided)
        loss_fm = ((u - target) ** 2).sum(dim=1)[boundary].sum() / num

        # Semigroup consistency for h > 0
        inner = ~boundary
        if inner.any():
            z_inner = z[inner]
            residual = semigroup_residual(
                lambda t_, h_, x_: self.vector_field(z_inner, t_, h_, x_),
                t[inner],
                m[inner],
                (t + h)[inner],
                x_t[inner],
                u_direct=u[inner],
            )
            loss_sg = residual.sum() / num
        else:
            loss_sg = loss_fm.new_zeros(())

        loss = loss_fm + self.lambda_sg * loss_sg

        results = {
            f"scalar/{split}/loss": loss.item(),
            f"scalar/{split}/loss_fm": loss_fm.item(),
            f"scalar/{split}/loss_sg": loss_sg.item(),
        }

        if optimizer is not None:
            loss.backward()
            grads = [p.grad for p in self.trainable_parameters() if p.grad is not None]
            results[f"scalar/{split}/grad_norm"] = torch.stack([g.norm() for g in grads]).norm().item()
            optimizer.step()
            self.update_ema()
        elif split == "train":
            results[f"scalar/{split}/grad_norm"] = 0.0  # the trainer derives its meters from such a call

        return results

    @torch.no_grad()
    def sample(self, pc, nums_grasps):
        """`num_steps` equal steps from the prior (t = 0) to the data (t = 1)."""
        encoder = self.ema["encoder"] if self.use_ema else self.encoder
        vector_field = self.ema["vector_field"] if self.use_ema else self.vector_field

        num = int(sum(nums_grasps))
        x = self.init_dist(num, pc.device)
        z = encoder(pc).repeat_interleave(nums_grasps, dim=0)

        times = torch.linspace(0, 1, self.num_steps + 1, device=pc.device)
        for t_n, t_next in itertools.pairwise(times):
            t = t_n.repeat(num, 1)
            h = (t_next - t_n).repeat(num, 1)
            u = vector_field(z, t, h, x)
            if self.sample_guidance != 1:
                u_null = vector_field(torch.zeros_like(z), t, h, x)
                u = (1 - self.sample_guidance) * u_null + self.sample_guidance * u
            x = flow_step(x, u, h)

        return x.split(nums_grasps.tolist())


def _widen(weight, like):
    """Copy an EquiGraspFlow first-layer weight (out, 346) into ours (out, 347), new column zero."""
    out = torch.zeros_like(like)
    out[:, : weight.shape[1]] = weight
    return out


def init_from_egf(model: GraspMeanFlow, egf_state: dict):
    """Initialise from an EquiGraspFlow state dict.

    All weights are copied. The first vector-field layer has one more input column (the h channel),
    which starts at zero: the model then predicts EquiGraspFlow's instantaneous velocity for every
    h, and at h = 0 it stays identical to EquiGraspFlow whatever that column becomes.
    """
    own = model.state_dict()
    state = {}
    for key, value in egf_state.items():
        if value.shape != own[key].shape:
            if not key.startswith("vector_field.layers.0."):
                raise ValueError(f"{key}: shape {tuple(value.shape)} does not fit {tuple(own[key].shape)}")
            value = _widen(value, own[key])
        state[key] = value
        state[f"ema.{key}"] = value.clone()
    model.load_state_dict(state)


def build_model(cfg_model: DictConfig):
    """Build a GraspMeanFlow or, for any other model name, an EquiGraspFlow from a model config.

    As in the reference `get_model`, `cfg_model.checkpoint` (if set) is loaded into the model.
    """
    if cfg_model.name != MODEL_NAME:
        return egf.build_model(cfg_model)

    cfg = copy.deepcopy(cfg_model)
    cfg.pop("name")
    checkpoint = cfg.pop("checkpoint", None)

    solver = cfg.pop("ode_solver")
    if solver.name != "SE3_Euler":
        raise ValueError(f"GraspMeanFlow samples with SE3_Euler steps only, not {solver.name}.")

    cfg_encoder, cfg_vf = cfg.pop("encoder"), cfg.pop("vector_field")
    if cfg_encoder.pop("name") != "vn_dgcnn_enc" or cfg_vf.pop("name") != "vn_mean_vf":
        raise ValueError("GraspMeanFlow expects encoder vn_dgcnn_enc and vector field vn_mean_vf.")

    model = GraspMeanFlow(
        encoder=egf.VNDGCNNEncoder(**cfg_encoder),
        vector_field=MeanVectorField(**cfg_vf),
        init_dist=egf.get_dist(cfg.pop("init_dist")),
        num_steps=solver.num_steps,
        **cfg,
    )
    model.sync_ema()

    if checkpoint is not None:
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["model_state"])

    return model
