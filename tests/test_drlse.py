from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from gvls.errors import ContractError
from gvls.geometry.csg import EditCommand, SpherePrimitive, apply_exact_csg
from gvls.geometry.drlse import REPAIR_ITERATIONS, repair_narrow_band


def test_narrow_band_repair_is_finite_and_keeps_sign_changes_local() -> None:
    resolution = 48
    axis = torch.linspace(-1.0, 1.0, resolution, dtype=torch.float32)
    z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    phi = (torch.sqrt(x * x + y * y + z * z) - 0.55)[None, None]
    bounds = torch.tensor([[-1.0] * 3, [1.0] * 3], dtype=torch.float32)
    exact, _ = apply_exact_csg(
        phi,
        bounds,
        (EditCommand("union", SpherePrimitive((0.65, 0.0, 0.0), 0.3)),),
    )
    repaired = repair_narrow_band(exact, bounds)
    assert REPAIR_ITERATIONS == 16
    assert torch.isfinite(repaired).all()
    changed_sign = (exact < 0.0) != (repaired < 0.0)
    if torch.any(changed_sign):
        h = 2.0 / (resolution - 1)
        assert torch.max(torch.abs(exact[changed_sign])).item() <= 0.75 * h
    far_field = torch.abs(exact) > 6.0 * (2.0 / (resolution - 1))
    assert torch.equal(repaired[far_field], exact[far_field])


def test_narrow_band_repair_preserves_all_scene_box_faces() -> None:
    resolution = 48
    axis = torch.linspace(-1.0, 1.0, resolution, dtype=torch.float32)
    z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    phi = (
        torch.sqrt(x * x + (y - 0.45) ** 2 + z * z) - 0.53
    )[None, None]
    bounds = torch.tensor([[-1.0] * 3, [1.0] * 3], dtype=torch.float32)
    repaired = repair_narrow_band(phi, bounds)
    assert torch.equal(repaired[:, :, [0, -1]], phi[:, :, [0, -1]])
    assert torch.equal(
        repaired[:, :, :, [0, -1]],
        phi[:, :, :, [0, -1]],
    )
    assert torch.equal(
        repaired[:, :, :, :, [0, -1]],
        phi[:, :, :, :, [0, -1]],
    )


def test_active_repair_mask_preserves_every_voxel_outside_the_mask() -> None:
    resolution = 32
    axis = torch.linspace(-1.0, 1.0, resolution, dtype=torch.float32)
    z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    phi = (1.4 * (torch.sqrt(x * x + y * y + z * z) - 0.55))[None, None]
    bounds = torch.tensor([[-1.0] * 3, [1.0] * 3], dtype=torch.float32)
    active = torch.zeros_like(phi, dtype=torch.bool)
    active[:, :, 8:24, 8:24, 16:28] = True
    repaired = repair_narrow_band(phi, bounds, active_mask=active)
    assert torch.equal(repaired[~active], phi[~active])
    assert torch.count_nonzero(repaired[active] != phi[active]) > 0
    with pytest.raises(ContractError, match="active_mask"):
        repair_narrow_band(
            phi,
            bounds,
            active_mask=torch.zeros_like(phi),
        )
    with pytest.raises(ContractError, match="at least one"):
        repair_narrow_band(
            phi,
            bounds,
            active_mask=torch.zeros_like(phi, dtype=torch.bool),
        )
