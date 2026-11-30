from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("yaml")

from gvls.errors import ContractError
from gvls.render.contracts import RenderBatch, TorchRayBundle
from gvls.render.ggx import (
    linear_rgb_to_srgb,
    load_ggx_style,
    shade_ggx,
    shade_render_batch,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _rays() -> TorchRayBundle:
    return TorchRayBundle(
        origin=torch.zeros((2, 3), dtype=torch.float32),
        direction=torch.tensor(
            [[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]],
            dtype=torch.float32,
        ),
        pixels=torch.zeros((2, 2), dtype=torch.int64),
        view_id=torch.zeros(2, dtype=torch.int64),
    )


def test_material_config_and_ggx_gradient_are_finite() -> None:
    style = load_ggx_style(PROJECT_ROOT / "configs" / "material.yaml")
    assert style.light.intensity == 2.4
    assert style.light.gltf_intensity_lux == 1639.2
    assert style.light.export_intensity_lux == 1639.2
    normal = torch.tensor(
        [[0.1, 0.0, 0.9949874]],
        dtype=torch.float32,
        requires_grad=True,
    )
    view = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32)
    rgb = shade_ggx(normal, view, style.material, style.light)
    assert rgb.shape == (1, 3)
    assert torch.all((rgb >= 0.0) & (rgb <= 1.0))
    rgb.sum().backward()
    assert normal.grad is not None
    assert torch.isfinite(normal.grad).all()
    assert torch.count_nonzero(normal.grad) > 0


def test_legacy_material_schema_retains_unitless_export_behavior(
    tmp_path: Path,
) -> None:
    path = tmp_path / "legacy_material.yaml"
    path.write_text(
        """schema_version: 1
material:
  base_color: [0.72, 0.28, 0.045]
  roughness: 0.62
  metallic: 0.0
light:
  direction_to_light: [0.4, 0.7, 1.0]
  color: [1.0, 1.0, 1.0]
  intensity: 2.4
  ambient_intensity: 0.08
background_color: [0.025, 0.032, 0.045]
""",
        encoding="utf-8",
    )
    style = load_ggx_style(path)
    assert style.light.gltf_intensity_lux is None
    assert style.light.export_intensity_lux == 2.4


def test_soft_silhouette_composites_surface_and_background() -> None:
    style = load_ggx_style(PROJECT_ROOT / "configs" / "material.yaml")
    render = RenderBatch(
        silhouette=torch.tensor([[1.0], [0.0]], dtype=torch.float32),
        depth=torch.tensor([[1.0], [0.0]], dtype=torch.float32),
        normal=torch.tensor(
            [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]],
            dtype=torch.float32,
        ),
        valid=torch.tensor([True, False]),
    )
    shaded = shade_render_batch(render, _rays(), style)
    assert shaded.surface_rgba[:, 3].tolist() == [1.0, 0.0]
    assert torch.count_nonzero(shaded.surface_rgba[1, :3]) == 0
    assert torch.allclose(
        shaded.composited_rgb[1],
        torch.tensor(style.background_color, dtype=torch.float32),
    )


def test_linear_rgb_to_srgb_known_values() -> None:
    linear = torch.tensor(
        [[0.0, 0.0031308, 1.0], [0.18, 0.5, 0.75]],
        dtype=torch.float32,
    )
    encoded = linear_rgb_to_srgb(linear)
    assert encoded[0].tolist() == pytest.approx([0.0, 0.0404499, 1.0], abs=1e-6)
    assert encoded[1].tolist() == pytest.approx(
        [0.4613561, 0.7353569, 0.8808250],
        abs=1e-6,
    )


def test_ggx_rejects_zero_direction() -> None:
    style = load_ggx_style(PROJECT_ROOT / "configs" / "material.yaml")
    with pytest.raises(ContractError, match="non-zero"):
        shade_ggx(
            torch.zeros((1, 3), dtype=torch.float32),
            torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32),
            style.material,
            style.light,
        )
