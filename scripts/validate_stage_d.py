"""Validate the differentiable renderer on CPU and the configured CUDA GPU."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

try:
    import torch
except ImportError as exc:
    raise SystemExit(
        "PyTorch is missing. Install requirements-torch-cu124.txt before phase D validation."
    ) from exc

from gvls.render.contracts import TorchRayBundle
from gvls.render.neus import NeuSSilhouetteRenderer


def _validate_device(device: torch.device) -> dict[str, object]:
    resolution = 64
    axis = torch.linspace(-1.0, 1.0, resolution, dtype=torch.float32, device=device)
    z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    phi = (torch.sqrt(x * x + y * y + z * z) - 0.6)[None, None]
    phi = phi.clone().requires_grad_(True)
    bounds = torch.tensor(
        [[-1.0] * 3, [1.0] * 3],
        dtype=torch.float32,
        device=device,
    )
    directions = torch.tensor(
        [
            [0.0, 0.0, -1.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=torch.float32,
        device=device,
    )
    rays = TorchRayBundle(
        origin=torch.tensor(
            [
                [0.0, 0.0, 2.0],
                [0.9, 0.0, 2.0],
                [0.6, 0.0, 2.0],
            ],
            dtype=torch.float32,
            device=device,
        ),
        direction=directions,
        pixels=torch.zeros((3, 2), dtype=torch.int64, device=device),
        view_id=torch.zeros(3, dtype=torch.int64, device=device),
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    renderer = NeuSSilhouetteRenderer(inverse_scale=128.0).to(device).eval()
    result = renderer(phi, bounds, rays)
    result.silhouette[2, 0].backward()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_memory = int(torch.cuda.max_memory_allocated())
    else:
        peak_memory = 0
    gradient_nonzero_count = int(torch.count_nonzero(phi.grad).detach().cpu())
    if gradient_nonzero_count == 0:
        raise RuntimeError(f"NeuS boundary gradient vanished on {device}")
    return {
        "center_depth": float(result.depth[0, 0].detach().cpu()),
        "center_normal_z": float(result.normal[0, 2].detach().cpu()),
        "center_silhouette": float(result.silhouette[0, 0].detach().cpu()),
        "device": str(device),
        "gradient_finite": bool(torch.isfinite(phi.grad).all().detach().cpu()),
        "gradient_nonzero_count": gradient_nonzero_count,
        "grazing_silhouette": float(result.silhouette[2, 0].detach().cpu()),
        "miss_silhouette": float(result.silhouette[1, 0].detach().cpu()),
        "peak_memory_bytes": peak_memory,
    }


def main() -> int:
    if torch.__version__.split("+", maxsplit=1)[0] != "2.5.1":
        raise SystemExit(f"expected torch 2.5.1, got {torch.__version__}")
    reports = [_validate_device(torch.device("cpu"))]
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable; phase D requires the RTX 4080 SUPER validation")
    reports.append(_validate_device(torch.device("cuda:0")))
    payload = {
        "cuda_device": torch.cuda.get_device_name(0),
        "reports": reports,
        "torch_version": torch.__version__,
    }
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
