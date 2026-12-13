"""GraspMeanFlow-SG on random data: equivariance, relation to EquiGraspFlow, loss, sampling, training."""

import pytest
import torch
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation
from tensorboardX import SummaryWriter

from graspgen import egf, gmf
from graspgen.gmf_trainer import GraspMeanFlowTrainer, latest_checkpoint
from graspgen.paths import CONFIG_DIR

ATOL = 1e-9  # equivariance tolerance in float64, as for EquiGraspFlow (tests/test_equivariance.py)


@pytest.fixture(scope="module")
def cfg():
    return OmegaConf.load(CONFIG_DIR / "graspmeanflow_full.yml")


@pytest.fixture
def model(cfg):
    torch.manual_seed(0)
    return gmf.build_model(cfg.model)


@pytest.fixture
def egf_model():
    torch.manual_seed(1)
    return egf.build_model(egf.load_config("equigraspflow_full").model)


def random_batch(num_objs=2, num_pts=256, num_grasps=8):
    pc = torch.randn(num_objs, 3, num_pts)
    pc -= pc.mean(dim=2, keepdim=True)
    return {"pc": pc, "Ts_grasp": [egf.SO3_uniform_R3_normal(num_grasps, "cpu") for _ in range(num_objs)]}


def random_inputs(model, num=16, dtype=torch.float64):
    z = torch.randn(num, model.encoder.dims[-1], 3, dtype=dtype)
    t = torch.rand(num, 1, dtype=dtype)
    h = torch.rand(num, 1, dtype=dtype) * (1 - t)
    return z, t, h, egf.SO3_uniform_R3_normal(num, "cpu").to(dtype)


def test_parameter_count(model, egf_model):
    def count(net):
        return sum(p.numel() for p in net.parameters())

    added = count(model.vector_field) + count(model.encoder) - count(egf_model)
    assert added == 512  # one more input column in the two weights of the first layer, 256 each


def test_vector_field_equivariant(model):
    model = model.double()
    R = torch.from_numpy(Rotation.random(random_state=0).as_matrix())
    T_rot = torch.eye(4, dtype=torch.float64)
    T_rot[:3, :3] = R
    torch.manual_seed(1)
    z, t, h, x_t = random_inputs(model)

    u = model.vector_field(z, t, h, x_t).view(-1, 2, 3)
    u_rot = model.vector_field(z @ R.T, t, h, T_rot @ x_t).view(-1, 2, 3)

    torch.testing.assert_close(u_rot, u @ R.T, atol=ATOL, rtol=0)


def test_flow_step_equivariant(model):
    """Rotating the input of a step rotates its output: the sampler inherits the equivariance."""
    model = model.double()
    R = torch.from_numpy(Rotation.random(random_state=2).as_matrix())
    T_rot = torch.eye(4, dtype=torch.float64)
    T_rot[:3, :3] = R
    torch.manual_seed(3)
    z, t, h, x_t = random_inputs(model)

    x = gmf.flow_step(x_t, model.vector_field(z, t, h, x_t), h)
    x_rot = gmf.flow_step(T_rot @ x_t, model.vector_field(z @ R.T, t, h, T_rot @ x_t), h)

    assert egf.is_SE3(x)
    torch.testing.assert_close(x_rot, T_rot @ x, atol=1e-8, rtol=0)


def test_init_from_egf_reproduces_vector_field(model, egf_model):
    gmf.init_from_egf(model, egf_model.state_dict())
    torch.manual_seed(4)
    z, t, h, x_t = random_inputs(model, dtype=torch.float32)
    expected = egf_model.vector_field(z, t, x_t)

    for nets in (model, model.ema):  # online and EMA weights
        vector_field = nets["vector_field"] if nets is model.ema else nets.vector_field
        torch.testing.assert_close(vector_field(z, t, h, x_t), expected)

    # At h = 0 this holds whatever the weights of the h channel are
    for name in ("map_to_feat", "map_to_dir"):
        torch.nn.init.normal_(getattr(model.vector_field.layers[0], name).weight[:, -1:])
    torch.testing.assert_close(model.vector_field(z, t, torch.zeros_like(h), x_t), expected)


@pytest.mark.parametrize("steps", [1, 5])
def test_init_from_egf_reproduces_euler_sampling(model, egf_model, steps):
    """Right after initialisation, sampling with guidance on top equals EquiGraspFlow's Euler sampler."""
    gmf.init_from_egf(model, egf_model.state_dict())
    model.num_steps, model.sample_guidance = steps, egf_model.guidance
    egf_model.ode_solver = egf.SE3_Euler(num_steps=steps)
    pc, nums_grasps = random_batch()["pc"], torch.tensor([8, 8])

    torch.manual_seed(5)
    ours = model.eval().sample(pc, nums_grasps)
    torch.manual_seed(5)
    theirs = egf_model.eval().sample(pc, nums_grasps)

    for T, T_egf in zip(ours, theirs, strict=True):
        torch.testing.assert_close(T, T_egf, atol=1e-4, rtol=0)


def test_log_so3():
    rotvecs = Rotation.random(200, random_state=0).as_rotvec()
    angles = (rotvecs**2).sum(axis=1, keepdims=True) ** 0.5
    scales = torch.tensor([1.0, 1e-3, 1e-6, 0.0], dtype=torch.float64)
    for max_angle in (3.0, 1.0):
        w = torch.from_numpy(rotvecs / angles * angles.clip(max=max_angle))
        for scale in scales:
            R = torch.from_numpy(Rotation.from_rotvec((scale * w).numpy()).as_matrix()).requires_grad_()
            w_back = gmf.log_so3(R)
            torch.testing.assert_close(w_back, scale * w, atol=1e-9, rtol=1e-9)
            (grad,) = torch.autograd.grad(w_back.square().sum(), R)
            assert torch.isfinite(grad).all()


def test_semigroup_residual():
    torch.manual_seed(6)
    num = 32
    x_t = egf.SO3_uniform_R3_normal(num, "cpu").double()
    t = torch.rand(num, 1, dtype=torch.float64) * 0.5
    r = t + 0.4
    m = t + 0.1
    u_const = torch.randn(num, 6, dtype=torch.float64)

    # A constant velocity is its own average: one step equals two
    residual = gmf.semigroup_residual(lambda t_, h_, x_: u_const, t, m, r, x_t)
    assert residual.max() < 1e-6

    # A field that depends on the interval length is not consistent
    residual = gmf.semigroup_residual(lambda t_, h_, x_: u_const * (1 + h_), t, m, r, x_t)
    assert residual.min() > 1e-4


def test_train_step(model, cfg):
    optimizer = torch.optim.Adam(model.trainable_parameters(), lr=cfg.optimizer.lr)
    assert all(not p.requires_grad for p in model.ema.parameters())
    before = {key: value.clone() for key, value in model.state_dict().items()}

    torch.manual_seed(7)
    model.train()
    optimizer.zero_grad()
    results = model.step(random_batch(num_grasps=32), {}, "train", optimizer)

    assert set(results) == {"scalar/train/loss", "scalar/train/loss_fm", "scalar/train/loss_sg"}
    assert all(torch.isfinite(torch.tensor(value)) for value in results.values())
    assert results["scalar/train/loss_fm"] > 0 and results["scalar/train/loss_sg"] > 0
    for p in model.trainable_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
    # The h channel gets a gradient from the semigroup term
    assert model.vector_field.layers[0].map_to_feat.weight.grad[:, -1].abs().sum() > 0

    after = model.state_dict()
    key = "vector_field.layers.0.map_to_feat.weight"
    assert not torch.equal(after[key], before[key])
    # EMA: moved by (1 - decay) of the online update
    torch.testing.assert_close(
        after[f"ema.{key}"], before[key] + (1 - model.ema_decay) * (after[key] - before[key])
    )


@pytest.mark.parametrize("guidance", [1.0, 2.0])
def test_step_without_optimizer(model, guidance):
    model.guidance = guidance
    with torch.no_grad():
        results = model.step(random_batch(), {}, "val")
    assert torch.isfinite(torch.tensor(results["scalar/val/loss"]))


@pytest.mark.parametrize("steps", [1, 5])
def test_sample(model, steps):
    model.num_steps = steps
    grasps = model.eval().sample(random_batch()["pc"], torch.tensor([16, 16]))

    assert len(grasps) == 2
    for T in grasps:
        assert T.shape == (16, 4, 4)
        assert egf.is_SE3(T)


def test_build_model_dispatch_and_checkpoint(model, cfg, tmp_path):
    assert isinstance(gmf.build_model(egf.load_config("equigraspflow_full").model), egf.EquiGraspFlow)
    assert cfg.model.name == gmf.MODEL_NAME  # config left intact

    torch.save({"model_state": model.state_dict()}, tmp_path / "model.pkl")
    cfg_model = OmegaConf.merge(cfg.model, {"checkpoint": str(tmp_path / "model.pkl")})
    cfg_model.ode_solver.num_steps = 5
    loaded = gmf.build_model(cfg_model)

    assert loaded.num_steps == 5
    for key, value in model.state_dict().items():
        assert torch.equal(loaded.state_dict()[key], value)


def make_trainer(cfg, logdir, num_iters):
    torch.manual_seed(8)
    model = gmf.build_model(cfg.model)
    loader = [random_batch() for _ in range(3)]
    cfg_trainer = OmegaConf.merge(
        cfg.trainer,
        {"num_iters": num_iters, "print_interval": 2, "val_interval": 2, "eval_interval": None},
        {"save_interval": 2},
    )
    return GraspMeanFlowTrainer(
        cfg_trainer,
        "cpu",
        {"train": loader, "val": loader[:1]},
        model,
        {},
        torch.optim.Adam(model.trainable_parameters(), lr=1e-4),
        egf.build_metrics(cfg.metrics),
        egf.Logger(SummaryWriter(str(logdir))),
    )


def test_trainer_runs_and_resumes(cfg, tmp_path):
    trainer = make_trainer(cfg, tmp_path, num_iters=4)
    trainer.run()
    assert latest_checkpoint(tmp_path).name == "model_iter_4.pkl"
    assert (tmp_path / "model_best_val_loss.pkl").exists()

    resumed = make_trainer(cfg, tmp_path, num_iters=7)
    resumed.resume(latest_checkpoint(tmp_path))
    assert resumed.start_iter == 4
    assert resumed.performances["val_loss"] == trainer.performances["val_loss"]
    for key, value in trainer.model.state_dict().items():
        assert torch.equal(resumed.model.state_dict()[key], value)

    resumed.run()
    assert latest_checkpoint(tmp_path).name == "model_iter_7.pkl"  # the last iteration is always saved
