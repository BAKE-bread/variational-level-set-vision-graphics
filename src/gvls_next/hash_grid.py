"""Pure-PyTorch vectorized multi-resolution hash-grid encoder with progressive masking."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from gvls.errors import ContractError

_PRIME_Y = 2654435761
_PRIME_Z = 805459861


@dataclass(frozen=True, slots=True)
class HashGridConfig:
    """Configuration for the multi-resolution spatial hash grid."""

    num_levels: int = 16
    min_resolution: int = 16
    max_resolution: int = 1024
    features_per_level: int = 2
    log2_hashmap_size: int = 19
    init_scale: float = 1e-4

    def __post_init__(self) -> None:
        if not 2 <= self.num_levels <= 24:
            raise ContractError("num_levels must lie in [2, 24]")
        if self.min_resolution < 4 or self.max_resolution < self.min_resolution:
            raise ContractError("invalid min/max resolution for hash grid")
        if not 1 <= self.features_per_level <= 8:
            raise ContractError("features_per_level must lie in [1, 8]")
        if not 10 <= self.log2_hashmap_size <= 22:
            raise ContractError("log2_hashmap_size must lie in [10, 22]")
        if not math.isfinite(self.init_scale) or self.init_scale <= 0.0:
            raise ContractError("init_scale must be finite and positive")

    @property
    def output_dim(self) -> int:
        return self.num_levels * self.features_per_level


class HashGridEncoder(nn.Module):
    """Vectorized multi-resolution 3D hash grid with progressive frequency masking."""

    resolutions: Tensor
    offsets: Tensor
    strides: Tensor
    strides_sq: Tensor
    dense_count: int

    def __init__(self, config: HashGridConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else HashGridConfig()
        max_table = 1 << self.config.log2_hashmap_size
        growth = math.exp(
            (math.log(self.config.max_resolution) - math.log(self.config.min_resolution))
            / max(self.config.num_levels - 1, 1)
        )
        resolutions: list[int] = []
        offsets: list[int] = []
        strides: list[int] = []
        dense_count = 0
        cursor = 0
        for level in range(self.config.num_levels):
            res = int(round(self.config.min_resolution * (growth**level)))
            resolutions.append(res)
            strides.append(res + 1)
            grid_vertices = (res + 1) ** 3
            if grid_vertices <= max_table and dense_count == level:
                size = grid_vertices
                dense_count += 1
            else:
                size = max_table
            offsets.append(cursor)
            cursor += size

        self.total_entries = cursor
        self.dense_count = dense_count
        self.table = nn.Parameter(
            torch.empty(
                self.total_entries,
                self.config.features_per_level,
                dtype=torch.float32,
            ).uniform_(-self.config.init_scale, self.config.init_scale)
        )
        self.register_buffer(
            "resolutions",
            torch.tensor(resolutions, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "offsets",
            torch.tensor(offsets, dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "strides",
            torch.tensor(strides, dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "strides_sq",
            torch.tensor([s * s for s in strides], dtype=torch.int64),
            persistent=False,
        )
        self._hash_mask = max_table - 1
        self._active_levels = float(self.config.num_levels)

    @property
    def output_dim(self) -> int:
        return self.config.output_dim

    @property
    def active_levels(self) -> float:
        return self._active_levels

    def set_active_levels(self, levels: float) -> None:
        """Set progressive coarse-to-fine level activation (Neuralangelo-style)."""

        clamped = max(1.0, min(float(self.config.num_levels), float(levels)))
        self._active_levels = clamped

    def level_weights(self, device: torch.device, dtype: torch.dtype) -> Tensor:
        """Smooth [0, 1] weights per level for progressive frequency annealing."""

        idx = torch.arange(self.config.num_levels, device=device, dtype=dtype)
        return (self._active_levels - idx).clamp(0.0, 1.0)

    def _gather_dense(self, x: Tensor, stop: int) -> Tensor:
        res = self.resolutions[:stop]
        off = self.offsets[:stop][None, :]
        st = self.strides[:stop][None, :]
        st2 = self.strides_sq[:stop][None, :]

        scaled = x[:, None, :] * res[None, :, None]
        base = torch.floor(scaled).to(torch.int64)
        max_b = (st - 2)[..., None]
        base = torch.minimum(torch.clamp_min(base, 0), max_b)
        frac = (scaled - base.to(x.dtype)).clamp(0.0, 1.0)

        bx, by, bz = base[..., 0], base[..., 1], base[..., 2]
        fx1, fy1, fz1 = frac[..., 0], frac[..., 1], frac[..., 2]
        fx0, fy0, fz0 = 1.0 - fx1, 1.0 - fy1, 1.0 - fz1

        bx1 = bx + 1
        by0s = by * st
        by1s = (by + 1) * st
        bz0s = bz * st2
        bz1s = (bz + 1) * st2

        t = self.table
        return (
            t[off + bx + by0s + bz0s] * (fx0 * fy0 * fz0).unsqueeze(-1)
            + t[off + bx1 + by0s + bz0s] * (fx1 * fy0 * fz0).unsqueeze(-1)
            + t[off + bx + by1s + bz0s] * (fx0 * fy1 * fz0).unsqueeze(-1)
            + t[off + bx1 + by1s + bz0s] * (fx1 * fy1 * fz0).unsqueeze(-1)
            + t[off + bx + by0s + bz1s] * (fx0 * fy0 * fz1).unsqueeze(-1)
            + t[off + bx1 + by0s + bz1s] * (fx1 * fy0 * fz1).unsqueeze(-1)
            + t[off + bx + by1s + bz1s] * (fx0 * fy1 * fz1).unsqueeze(-1)
            + t[off + bx1 + by1s + bz1s] * (fx1 * fy1 * fz1).unsqueeze(-1)
        )

    def _gather_hashed(self, x: Tensor, start: int, stop: int) -> Tensor:
        res = self.resolutions[start:stop]
        off = self.offsets[start:stop][None, :]
        st = self.strides[start:stop][None, :]

        scaled = x[:, None, :] * res[None, :, None]
        base = torch.floor(scaled).to(torch.int64)
        max_b = (st - 2)[..., None]
        base = torch.minimum(torch.clamp_min(base, 0), max_b)
        frac = (scaled - base.to(x.dtype)).clamp(0.0, 1.0)

        bx, by, bz = base[..., 0], base[..., 1], base[..., 2]
        fx1, fy1, fz1 = frac[..., 0], frac[..., 1], frac[..., 2]
        fx0, fy0, fz0 = 1.0 - fx1, 1.0 - fy1, 1.0 - fz1

        bx1 = bx + 1
        by0p = by * _PRIME_Y
        by1p = (by + 1) * _PRIME_Y
        bz0p = bz * _PRIME_Z
        bz1p = (bz + 1) * _PRIME_Z
        mask = self._hash_mask

        t = self.table
        return (
            t[off + ((bx ^ by0p ^ bz0p) & mask)] * (fx0 * fy0 * fz0).unsqueeze(-1)
            + t[off + ((bx1 ^ by0p ^ bz0p) & mask)] * (fx1 * fy0 * fz0).unsqueeze(-1)
            + t[off + ((bx ^ by1p ^ bz0p) & mask)] * (fx0 * fy1 * fz0).unsqueeze(-1)
            + t[off + ((bx1 ^ by1p ^ bz0p) & mask)] * (fx1 * fy1 * fz0).unsqueeze(-1)
            + t[off + ((bx ^ by0p ^ bz1p) & mask)] * (fx0 * fy0 * fz1).unsqueeze(-1)
            + t[off + ((bx1 ^ by0p ^ bz1p) & mask)] * (fx1 * fy0 * fz1).unsqueeze(-1)
            + t[off + ((bx ^ by1p ^ bz1p) & mask)] * (fx0 * fy1 * fz1).unsqueeze(-1)
            + t[off + ((bx1 ^ by1p ^ bz1p) & mask)] * (fx1 * fy1 * fz1).unsqueeze(-1)
        )

    def forward(self, coords_01: Tensor) -> Tensor:
        """Encode coordinates in [0, 1]^3 into float32[N, num_levels * F]."""

        if coords_01.ndim != 2 or coords_01.shape[1] != 3:
            raise ContractError("coords_01 must have shape [N, 3]")
        n_points = coords_01.shape[0]
        if n_points == 0:
            return torch.empty(
                (0, self.output_dim),
                dtype=coords_01.dtype,
                device=coords_01.device,
            )

        x = coords_01.clamp(0.0, 1.0)
        max_active = int(math.ceil(self._active_levels))
        parts: list[Tensor] = []

        dense_stop = min(self.dense_count, max_active)
        if dense_stop > 0:
            parts.append(self._gather_dense(x, dense_stop))
        if max_active > self.dense_count:
            parts.append(self._gather_hashed(x, self.dense_count, max_active))

        active_feat = torch.cat(parts, dim=1)  # [N, max_active, F]
        weights = self.level_weights(x.device, x.dtype)[:max_active]
        active_feat = active_feat * weights[None, :, None]

        if max_active < self.config.num_levels:
            pad = torch.zeros(
                (
                    n_points,
                    self.config.num_levels - max_active,
                    self.config.features_per_level,
                ),
                dtype=x.dtype,
                device=x.device,
            )
            full_feat = torch.cat((active_feat, pad), dim=1)
        else:
            full_feat = active_feat
        return full_feat.reshape(n_points, self.output_dim)
