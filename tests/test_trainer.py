from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from gvls.engine.schedule import advance_scale, scale_spec, upsample_sdf_parameter
from gvls.engine.trainer import SingleScaleTrainer
from gvls.errors import ContractError, NumericalError
from gvls.loss.variational import VariationalEnergy
from gvls.render.contracts import TorchRayBundle
from gvls.render.neus import NeuSSilhouetteRenderer


def _sphere_parameter(resolution: int = 32) -> tuple[torch.nn.Parameter, torch.Tensor]:
    axis = torch.linspace(-1.0, 1.0, resolution, dtype=torch.float32)
    z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    phi = torch.nn.Parameter((torch.sqrt(x * x + y * y + z * z) - 0.6)[None, None])
    bounds = torch.tensor([[-1.0] * 3, [1.0] * 3], dtype=torch.float32)
    return phi, bounds


def _training_rays() -> TorchRayBundle:
    return TorchRayBundle(
        origin=torch.tensor(
            [[0.0, 0.0, 2.0], [0.6, 0.0, 2.0], [0.9, 0.0, 2.0]],
            dtype=torch.float32,
        ),
        direction=torch.tensor(
            [[0.0, 0.0, -1.0]] * 3,
            dtype=torch.float32,
        ),
        pixels=torch.zeros((3, 2), dtype=torch.int64),
        view_id=torch.zeros(3, dtype=torch.int64),
    )


def _scene_boundary_mask(phi: torch.Tensor) -> torch.Tensor:
    boundary = torch.zeros_like(phi, dtype=torch.bool)
    boundary[:, :, [0, -1], :, :] = True
    boundary[:, :, :, [0, -1], :] = True
    boundary[:, :, :, :, [0, -1]] = True
    return boundary


def test_single_scale_step_updates_once_and_rolls_back_invalid_loss() -> None:
    phi, bounds = _sphere_parameter()
    trainer = SingleScaleTrainer(
        phi,
        bounds,
        NeuSSilhouetteRenderer(inverse_scale=16.0).eval(),
        VariationalEnergy(),
        learning_rate=0.002,
    )
    rays = _training_rays()
    target = torch.tensor([[1.0], [1.0], [0.0]], dtype=torch.float32)
    distance = torch.tensor([[-10.0], [-1.0], [10.0]], dtype=torch.float32)
    before = phi.detach().clone()
    metrics = trainer.step(rays, target, distance)
    assert metrics.iteration == 1
    assert metrics.gradient_norm > 0.0
    assert metrics.boundary_minimum >= trainer.scene_boundary_margin
    assert torch.max(torch.abs(phi.detach() - before)).item() > 0.0

    committed = phi.detach().clone()
    optimizer_step = trainer.optimizer.state[phi]["step"].detach().clone()
    bad_target = target.clone()
    bad_target[0, 0] = float("nan")
    with pytest.raises(NumericalError, match="targets"):
        trainer.step(rays, bad_target, distance)
    assert trainer.iteration == 1
    assert torch.equal(phi.detach(), committed)
    assert torch.equal(trainer.optimizer.state[phi]["step"], optimizer_step)


def test_boundary_projection_clamps_faces_and_clears_adam_moments() -> None:
    phi, bounds = _sphere_parameter()
    trainer = SingleScaleTrainer(
        phi,
        bounds,
        NeuSSilhouetteRenderer(inverse_scale=16.0).eval(),
        VariationalEnergy(),
        learning_rate=0.002,
    )
    trainer.optimizer.zero_grad(set_to_none=True)
    phi.sum().backward()
    trainer.optimizer.step()
    state = trainer.optimizer.state[phi]
    boundary = _scene_boundary_mask(phi)
    with torch.no_grad():
        phi[boundary] = -0.01
        state["exp_avg"][boundary] = 1.0
        state["exp_avg_sq"][boundary] = 1.0
    report = trainer.enforce_scene_boundary_constraint()
    assert report.projected_voxels == int(torch.count_nonzero(boundary))
    assert report.minimum_before == pytest.approx(-0.01)
    assert report.minimum_after == pytest.approx(
        trainer.scene_boundary_margin
    )
    assert torch.count_nonzero(state["exp_avg"][boundary]) == 0
    assert torch.count_nonzero(state["exp_avg_sq"][boundary]) == 0


def test_scheduled_upsample_creates_new_leaf_without_optimizer_state() -> None:
    phi = torch.nn.Parameter(torch.randn((1, 1, 64, 64, 64), dtype=torch.float32))
    old_trainer = SingleScaleTrainer(
        phi,
        torch.tensor([[-1.0] * 3, [1.0] * 3], dtype=torch.float32),
        NeuSSilhouetteRenderer(inverse_scale=scale_spec(64).inverse_scale),
        VariationalEnergy(),
        learning_rate=scale_spec(64).learning_rate,
    )
    old_trainer.optimizer.zero_grad(set_to_none=True)
    phi.sum().backward()
    old_trainer.optimizer.step()
    assert old_trainer.optimizer.state[phi]

    upsampled = upsample_sdf_parameter(phi, 128)
    new_trainer = SingleScaleTrainer(
        upsampled,
        old_trainer.bounds,
        NeuSSilhouetteRenderer(inverse_scale=scale_spec(128).inverse_scale),
        VariationalEnergy(),
        learning_rate=scale_spec(128).learning_rate,
    )
    assert upsampled.is_leaf
    assert upsampled.shape == (1, 1, 128, 128, 128)
    assert not new_trainer.optimizer.state
    assert upsampled is not phi


def test_scale_advance_requires_exact_budget_and_rebuilds_optimizer() -> None:
    phi = torch.nn.Parameter(torch.zeros((1, 1, 64, 64, 64), dtype=torch.float32))
    trainer = SingleScaleTrainer(
        phi,
        torch.tensor([[-1.0] * 3, [1.0] * 3], dtype=torch.float32),
        NeuSSilhouetteRenderer(inverse_scale=scale_spec(64).inverse_scale).eval(),
        VariationalEnergy(),
        learning_rate=scale_spec(64).learning_rate,
    )
    with pytest.raises(ContractError, match="exactly 2000"):
        advance_scale(trainer)
    trainer.iteration = scale_spec(64).iterations
    next_trainer = advance_scale(trainer)
    assert next_trainer.phi.shape == (1, 1, 128, 128, 128)
    assert next_trainer.iteration == 0
    assert not next_trainer.optimizer.state
    assert next_trainer.optimizer.param_groups[0]["lr"] == pytest.approx(0.001)
    assert next_trainer.renderer.inverse_scale == 64.0
    assert not next_trainer.renderer.training
