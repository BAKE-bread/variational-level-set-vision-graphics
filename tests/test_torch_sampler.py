from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from gvls.geometry.finite_difference import central_gradient
from gvls.render.sampler import sample_sdf


def test_trilinear_sampler_is_exact_for_linear_field_and_differentiable() -> None:
    axis = torch.linspace(-1.0, 1.0, 17, dtype=torch.float32)
    z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    phi = (x + 2.0 * y + 3.0 * z)[None, None].clone().requires_grad_(True)
    bounds = torch.tensor([[-1.0] * 3, [1.0] * 3], dtype=torch.float32)
    points = torch.tensor(
        [[[-0.73, 0.21, 0.42], [0.13, -0.67, -0.31]]],
        dtype=torch.float32,
    )
    sampled = sample_sdf(phi, bounds, points)
    expected = points[..., 0] + 2.0 * points[..., 1] + 3.0 * points[..., 2]
    assert torch.max(torch.abs(sampled - expected)).item() < 2e-6
    sampled.sum().backward()
    assert phi.grad is not None
    assert torch.isfinite(phi.grad).all()
    assert torch.count_nonzero(phi.grad) > 0


def test_central_gradient_recovers_linear_world_gradient() -> None:
    axis = torch.linspace(-1.0, 1.0, 17, dtype=torch.float32)
    z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    phi = (x + 2.0 * y + 3.0 * z)[None, None]
    spacing = torch.full((3,), 2.0 / 16.0, dtype=torch.float32)
    gradient = central_gradient(phi, spacing)
    expected = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    error = torch.max(torch.abs(gradient[0, :, 1:-1, 1:-1, 1:-1] - expected[:, None, None, None]))
    assert error.item() < 2e-6

