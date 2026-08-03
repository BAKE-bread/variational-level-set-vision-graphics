from __future__ import annotations

# ruff: noqa: E402

import pytest

torch = pytest.importorskip("torch")

from gvls.render.contracts import TorchRayBundle
from gvls.render.neus import NeuSSilhouetteRenderer
from gvls.errors import ContractError


def _sphere_phi(resolution: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    axis = torch.linspace(-1.0, 1.0, resolution, dtype=torch.float32)
    z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    phi = (torch.sqrt(x * x + y * y + z * z) - 0.6)[None, None]
    bounds = torch.tensor([[-1.0] * 3, [1.0] * 3], dtype=torch.float32)
    return phi, bounds


def _rays() -> TorchRayBundle:
    direction = torch.tensor(
        [
            [0.0, 0.0, -1.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, -1.0],
            [1.0, 1.0, 0.0],
        ],
        dtype=torch.float32,
    )
    direction = torch.nn.functional.normalize(direction, dim=1)
    return TorchRayBundle(
        origin=torch.tensor(
            [
                [0.0, 0.0, 2.0],
                [0.9, 0.0, 2.0],
                [0.6, 0.0, 2.0],
                [-2.0, 0.0, -1.0],
            ],
            dtype=torch.float32,
        ),
        direction=direction,
        pixels=torch.zeros((4, 2), dtype=torch.int64),
        view_id=torch.zeros(4, dtype=torch.int64),
    )


def test_neus_sphere_hit_miss_tangent_and_gradient() -> None:
    phi, bounds = _sphere_phi()
    phi = phi.clone().requires_grad_(True)
    renderer = NeuSSilhouetteRenderer(inverse_scale=128.0).eval()
    result = renderer(phi, bounds, _rays())
    assert result.valid.tolist() == [True, True, True, False]
    assert result.silhouette[0, 0].item() > 0.99
    assert result.silhouette[1, 0].item() < 0.01
    assert 0.05 < result.silhouette[2, 0].item() < 0.95
    assert abs(result.depth[0, 0].item() - 1.4) < 0.06
    assert result.normal[0, 2].item() > 0.98
    assert torch.count_nonzero(result.silhouette[3]) == 0
    assert torch.isfinite(result.silhouette).all()
    result.silhouette[2, 0].backward()
    assert phi.grad is not None
    assert torch.isfinite(phi.grad).all()
    assert torch.count_nonzero(phi.grad) > 0


def test_neus_sample_count_contract_is_explicit() -> None:
    renderer = NeuSSilhouetteRenderer(
        inverse_scale=128.0,
        coarse_samples=384,
        importance_samples=64,
    )
    assert renderer.coarse_samples == 384
    assert renderer.importance_samples == 64
    with pytest.raises(ContractError, match="coarse_samples"):
        NeuSSilhouetteRenderer(inverse_scale=128.0, coarse_samples=7)
    with pytest.raises(ContractError, match="importance_samples"):
        NeuSSilhouetteRenderer(inverse_scale=128.0, importance_samples=0)
