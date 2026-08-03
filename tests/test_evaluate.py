from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from gvls.engine.evaluate import binary_silhouette_iou


def test_binary_silhouette_iou_uses_fixed_half_threshold() -> None:
    predicted = torch.tensor([[0.9], [0.6], [0.4], [0.1]], dtype=torch.float32)
    target = torch.tensor([[1.0], [0.0], [1.0], [0.0]], dtype=torch.float32)
    # Intersection=1, union=3.
    assert binary_silhouette_iou(predicted, target).item() == pytest.approx(1.0 / 3.0)


def test_binary_silhouette_iou_empty_union_is_one() -> None:
    predicted = torch.zeros((3, 1), dtype=torch.float32)
    target = torch.zeros((3, 1), dtype=torch.float32)
    assert binary_silhouette_iou(predicted, target).item() == 1.0

