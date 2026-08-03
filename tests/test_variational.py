from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from gvls.errors import ContractError, NumericalError
from gvls.geometry.finite_difference import (
    backward_divergence_neumann,
    forward_gradient_neumann,
)
from gvls.loss.variational import (
    LossWeights,
    VariationalEnergy,
    double_well_density,
)
from gvls.render.contracts import RenderBatch


def _sphere_phi(resolution: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    axis = torch.linspace(-1.0, 1.0, resolution, dtype=torch.float32)
    z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    phi = (torch.sqrt(x * x + y * y + z * z) - 0.6)[None, None]
    bounds = torch.tensor([[-1.0] * 3, [1.0] * 3], dtype=torch.float32)
    return phi, bounds


def test_forward_gradient_and_divergence_are_negative_adjoint() -> None:
    generator = torch.Generator().manual_seed(3407)
    phi = torch.randn((1, 1, 7, 8, 9), generator=generator)
    vector = torch.randn((1, 3, 7, 8, 9), generator=generator)
    spacing = torch.tensor([0.2, 0.3, 0.4], dtype=torch.float32)
    gradient = forward_gradient_neumann(phi, spacing)
    divergence = backward_divergence_neumann(vector, spacing)
    left = torch.sum(gradient * vector)
    right = -torch.sum(phi * divergence)
    relative_error = torch.abs(left - right) / torch.maximum(
        torch.tensor(1.0),
        torch.abs(right),
    )
    assert relative_error.item() < 1e-5


def test_double_well_has_required_minima() -> None:
    values = torch.tensor([0.0, 0.5, 1.0, 1.5], dtype=torch.float32)
    density = double_well_density(values)
    assert density[0].item() == pytest.approx(0.0, abs=1e-7)
    assert density[2].item() == pytest.approx(0.0, abs=1e-7)
    assert density[1].item() > 0.0
    assert density[3].item() > 0.0


def test_variational_energy_is_scalar_finite_and_differentiable() -> None:
    phi, bounds = _sphere_phi()
    phi = phi.clone().requires_grad_(True)
    render = RenderBatch(
        silhouette=torch.tensor([[0.25], [0.75]], dtype=torch.float32),
        depth=torch.ones((2, 1), dtype=torch.float32),
        normal=torch.zeros((2, 3), dtype=torch.float32),
        valid=torch.ones(2, dtype=torch.bool),
    )
    target = torch.tensor([[0.0], [1.0]], dtype=torch.float32)
    distance = torch.tensor([[10.0], [-5.0]], dtype=torch.float32)
    terms = VariationalEnergy(LossWeights())(
        render,
        target,
        distance,
        phi,
        bounds,
    )
    expected_total = (
        terms.silhouette_bce
        + 0.2 * terms.boundary_distance
        + 0.0005 * terms.surface_area
        + 0.05 * (terms.drlse + terms.eikonal)
        + 10.0 * terms.box_boundary
    )
    assert torch.allclose(terms.total, expected_total, atol=1e-6, rtol=0.0)
    assert terms.eikonal.item() < 0.001
    assert terms.boundary_distance.item() == pytest.approx(0.09375)

    scaled_terms = VariationalEnergy(LossWeights())(
        render,
        target,
        distance,
        2.0 * phi,
        bounds,
    )
    assert scaled_terms.eikonal.item() > 0.9

    terms.total.backward()
    assert phi.grad is not None
    assert torch.isfinite(phi.grad).all()
    assert torch.count_nonzero(phi.grad) > 0


def test_boundary_exponential_policy_reverses_legacy_far_field_emphasis() -> None:
    phi, bounds = _sphere_phi()
    target = torch.zeros((2, 1), dtype=torch.float32)
    distance = torch.tensor([[1.0], [20.0]], dtype=torch.float32)

    def boundary_term(prediction: list[list[float]], policy: str) -> float:
        render = RenderBatch(
            silhouette=torch.tensor(prediction, dtype=torch.float32),
            depth=torch.ones((2, 1), dtype=torch.float32),
            normal=torch.zeros((2, 3), dtype=torch.float32),
            valid=torch.ones(2, dtype=torch.bool),
        )
        return VariationalEnergy(boundary_policy=policy)(
            render,
            target,
            distance,
            phi,
            bounds,
        ).boundary_distance.item()

    legacy_near = boundary_term([[0.5], [0.0]], "legacy_distance_v1")
    legacy_far = boundary_term([[0.0], [0.5]], "legacy_distance_v1")
    narrow_near = boundary_term([[0.5], [0.0]], "boundary_exponential_v2")
    narrow_far = boundary_term([[0.0], [0.5]], "boundary_exponential_v2")
    assert legacy_far > 10.0 * legacy_near
    assert narrow_near > 1_000.0 * narrow_far


def test_variational_energy_rejects_unknown_boundary_policy() -> None:
    with pytest.raises(ContractError, match="boundary_policy"):
        VariationalEnergy(boundary_policy="unknown")  # type: ignore[arg-type]


def test_importance_weights_apply_to_both_data_terms() -> None:
    phi, bounds = _sphere_phi()
    render = RenderBatch(
        silhouette=torch.tensor([[0.2], [0.8]], dtype=torch.float32),
        depth=torch.ones((2, 1), dtype=torch.float32),
        normal=torch.zeros((2, 3), dtype=torch.float32),
        valid=torch.ones(2, dtype=torch.bool),
    )
    target = torch.zeros((2, 1), dtype=torch.float32)
    distance = torch.tensor([[2.0], [10.0]], dtype=torch.float32)
    sample_weight = torch.tensor([[3.0], [1.0]], dtype=torch.float32)
    terms = VariationalEnergy()(
        render,
        target,
        distance,
        phi,
        bounds,
        sample_weight=sample_weight,
    )
    pointwise = torch.nn.functional.binary_cross_entropy(
        render.silhouette,
        target,
        reduction="none",
    )
    assert terms.silhouette_bce.item() == pytest.approx(
        float(torch.sum(pointwise * sample_weight) / torch.sum(sample_weight))
    )
    contribution = torch.abs(render.silhouette - target) * torch.abs(distance) / 20.0
    assert terms.boundary_distance.item() == pytest.approx(
        float(torch.sum(contribution * sample_weight) / torch.sum(sample_weight))
    )


def test_variational_energy_rejects_empty_valid_batch() -> None:
    phi, bounds = _sphere_phi()
    render = RenderBatch(
        silhouette=torch.zeros((1, 1), dtype=torch.float32),
        depth=torch.zeros((1, 1), dtype=torch.float32),
        normal=torch.zeros((1, 3), dtype=torch.float32),
        valid=torch.zeros(1, dtype=torch.bool),
    )
    with pytest.raises(ContractError, match="at least one valid ray"):
        VariationalEnergy()(
            render,
            torch.zeros((1, 1), dtype=torch.float32),
            torch.zeros((1, 1), dtype=torch.float32),
            phi,
            bounds,
        )


def test_variational_energy_rejects_nonfinite_target() -> None:
    phi, bounds = _sphere_phi()
    render = RenderBatch(
        silhouette=torch.zeros((1, 1), dtype=torch.float32),
        depth=torch.zeros((1, 1), dtype=torch.float32),
        normal=torch.zeros((1, 3), dtype=torch.float32),
        valid=torch.ones(1, dtype=torch.bool),
    )
    with pytest.raises(NumericalError, match="targets"):
        VariationalEnergy()(
            render,
            torch.tensor([[float("nan")]], dtype=torch.float32),
            torch.zeros((1, 1), dtype=torch.float32),
            phi,
            bounds,
        )
