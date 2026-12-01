"""View-aware natural-prior ray targets for silhouette optimization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, cast

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage  # type: ignore[import-untyped]

from gvls.data.contracts import RayBundle, SceneSplit, SilhouetteBatch
from gvls.data.rays import make_rays
from gvls.errors import ContractError, NumericalError

SamplingPolicy = Literal[
    "view_natural_stratified_v2",
    "view_natural_boundary_stratified_v3",
    "view_natural_boundary_importance_v4",
]
NATURAL_SAMPLING_POLICY: SamplingPolicy = "view_natural_stratified_v2"
BOUNDARY_SAMPLING_POLICY: SamplingPolicy = (
    "view_natural_boundary_stratified_v3"
)
IMPORTANCE_SAMPLING_POLICY: SamplingPolicy = (
    "view_natural_boundary_importance_v4"
)
SAMPLING_POLICY = NATURAL_SAMPLING_POLICY
SAMPLING_POLICIES = frozenset(
    {
        NATURAL_SAMPLING_POLICY,
        BOUNDARY_SAMPLING_POLICY,
        IMPORTANCE_SAMPLING_POLICY,
    }
)
BOUNDARY_FOCUS_FRACTION = 0.75
BOUNDARY_FOCUS_DISTANCE_PIXELS = 2.0


@dataclass(frozen=True, slots=True)
class TrainingRayBatch:
    rays: RayBundle
    target: NDArray[np.float32]
    boundary_distance: NDArray[np.float32]
    sample_weight: NDArray[np.float32]

    def __post_init__(self) -> None:
        count = self.rays.origin.shape[0]
        for value, name in (
            (self.target, "target"),
            (self.boundary_distance, "boundary_distance"),
            (self.sample_weight, "sample_weight"),
        ):
            if (
                not isinstance(value, np.ndarray)
                or value.dtype != np.float32
                or value.shape != (count, 1)
            ):
                raise ContractError(f"{name} must be float32[N,1]")
            if not np.isfinite(value).all():
                raise NumericalError(f"{name} contains NaN or Inf")
            value.flags.writeable = False
        if np.any((self.target < 0.0) | (self.target > 1.0)):
            raise ContractError("target must lie in [0,1]")
        if np.any(np.abs(self.boundary_distance) > 20.0):
            raise ContractError("boundary_distance must be clipped to [-20,20]")
        if np.any(self.sample_weight <= 0.0):
            raise ContractError("sample_weight must be positive")


def build_boundary_distance_maps(
    silhouettes: SilhouetteBatch,
) -> NDArray[np.float32]:
    """Build signed EDT maps in pixels, negative inside and clipped to 20."""

    distances = np.empty(silhouettes.mask.shape, dtype=np.float32)
    for view_index, mask in enumerate(silhouettes.mask):
        outside = ndimage.distance_transform_edt(~mask)
        inside = ndimage.distance_transform_edt(mask)
        signed = np.clip(outside - inside, -20.0, 20.0)
        distances[view_index] = signed.astype(np.float32, copy=False)
    if not np.isfinite(distances).all():
        raise NumericalError("boundary EDT produced NaN or Inf")
    distances.flags.writeable = False
    return distances


class NaturalStratifiedRaySampler:
    """Stratify every view by its measured natural class prior."""

    def __init__(
        self,
        scene: SceneSplit,
        *,
        seed: int = 3407,
        policy: SamplingPolicy = NATURAL_SAMPLING_POLICY,
    ) -> None:
        if scene.split != "train":
            raise ContractError(
                "view-stratified training rays require the training split"
            )
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise ContractError("seed must be a non-negative integer")
        if policy not in SAMPLING_POLICIES:
            raise ContractError("unsupported training sampling policy")
        self.scene = scene
        self.seed = seed
        self.policy_name = cast(SamplingPolicy, policy)
        flattened = scene.silhouettes.mask.reshape(
            scene.cameras.view_count,
            -1,
        )
        self.view_foreground_fraction = np.ascontiguousarray(
            flattened.mean(axis=1, dtype=np.float64),
            dtype=np.float64,
        )
        self.view_foreground_fraction.flags.writeable = False
        self.foreground_fraction = float(
            self.view_foreground_fraction.mean(dtype=np.float64)
        )
        if not 0.0 < self.foreground_fraction < 1.0:
            raise ContractError("training foreground fraction must lie in (0,1)")
        self.boundary_distance = build_boundary_distance_maps(scene.silhouettes)
        self._rng = np.random.default_rng(seed)
        self._foreground = tuple(
            np.flatnonzero(flattened[index]).astype(np.int64, copy=False)
            for index in range(scene.cameras.view_count)
        )
        self._background = tuple(
            np.flatnonzero(~flattened[index]).astype(np.int64, copy=False)
            for index in range(scene.cameras.view_count)
        )
        flattened_distance = self.boundary_distance.reshape(
            scene.cameras.view_count,
            -1,
        )
        self._boundary_foreground = tuple(
            np.flatnonzero(
                flattened[index]
                & (
                    np.abs(flattened_distance[index])
                    <= BOUNDARY_FOCUS_DISTANCE_PIXELS
                )
            ).astype(np.int64, copy=False)
            for index in range(scene.cameras.view_count)
        )
        self._boundary_background = tuple(
            np.flatnonzero(
                ~flattened[index]
                & (
                    np.abs(flattened_distance[index])
                    <= BOUNDARY_FOCUS_DISTANCE_PIXELS
                )
            ).astype(np.int64, copy=False)
            for index in range(scene.cameras.view_count)
        )
        self._nonboundary_foreground = tuple(
            np.flatnonzero(
                flattened[index]
                & (
                    np.abs(flattened_distance[index])
                    > BOUNDARY_FOCUS_DISTANCE_PIXELS
                )
            ).astype(np.int64, copy=False)
            for index in range(scene.cameras.view_count)
        )
        self._nonboundary_background = tuple(
            np.flatnonzero(
                ~flattened[index]
                & (
                    np.abs(flattened_distance[index])
                    > BOUNDARY_FOCUS_DISTANCE_PIXELS
                )
            ).astype(np.int64, copy=False)
            for index in range(scene.cameras.view_count)
        )
        if any(pool.size == 0 for pool in self._foreground + self._background):
            raise ContractError("every training view must contain both classes")
        if self.policy_name == BOUNDARY_SAMPLING_POLICY and any(
            pool.size == 0
            for pool in self._boundary_foreground + self._boundary_background
        ):
            raise ContractError("every training view must contain both boundary classes")
        if self.policy_name == IMPORTANCE_SAMPLING_POLICY and any(
            pool.size == 0
            for pool in (
                self._boundary_foreground
                + self._boundary_background
                + self._nonboundary_foreground
                + self._nonboundary_background
            )
        ):
            raise ContractError(
                "importance sampling requires boundary and nonboundary classes"
            )

    def _sample_class(
        self,
        rng: np.random.Generator,
        pool: NDArray[np.int64],
        boundary_pool: NDArray[np.int64],
        nonboundary_pool: NDArray[np.int64],
        count: int,
    ) -> tuple[NDArray[np.int64], NDArray[np.float32]]:
        if self.policy_name == NATURAL_SAMPLING_POLICY:
            choices = rng.integers(0, pool.size, size=count)
            return pool[choices], np.ones(count, dtype=np.float32)
        if self.policy_name == IMPORTANCE_SAMPLING_POLICY and count == 1:
            choice = rng.integers(0, pool.size, size=1)
            return pool[choice], np.ones(1, dtype=np.float32)
        boundary_count = min(
            count - 1 if self.policy_name == IMPORTANCE_SAMPLING_POLICY else count,
            max(1, round(count * BOUNDARY_FOCUS_FRACTION)),
        )
        uniform_count = count - boundary_count
        boundary_choices = rng.integers(
            0,
            boundary_pool.size,
            size=boundary_count,
        )
        parts = [boundary_pool[boundary_choices]]
        weights: list[NDArray[np.float32]] = [
            np.ones(boundary_count, dtype=np.float32)
        ]
        if uniform_count:
            uniform_pool = (
                nonboundary_pool
                if self.policy_name == IMPORTANCE_SAMPLING_POLICY
                else pool
            )
            uniform_choices = rng.integers(0, uniform_pool.size, size=uniform_count)
            parts.append(uniform_pool[uniform_choices])
            weights.append(np.ones(uniform_count, dtype=np.float32))
        if self.policy_name == IMPORTANCE_SAMPLING_POLICY:
            boundary_weight = (
                count * boundary_pool.size / (pool.size * boundary_count)
            )
            nonboundary_weight = (
                count
                * nonboundary_pool.size
                / (pool.size * uniform_count)
            )
            weights[0].fill(boundary_weight)
            weights[1].fill(nonboundary_weight)
        return np.concatenate(parts), np.concatenate(weights)

    def _allocate_counts(
        self,
        rng: np.random.Generator,
        ray_count: int,
    ) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """Apportion rays and foreground labels with bounded per-view error."""

        view_count = self.scene.cameras.view_count
        rays_per_view = np.full(
            view_count,
            ray_count // view_count,
            dtype=np.int64,
        )
        remainder = ray_count % view_count
        if remainder:
            extra_views = rng.permutation(view_count)[:remainder]
            rays_per_view[extra_views] += 1

        quota = rays_per_view * self.view_foreground_fraction
        foreground_per_view = np.floor(quota).astype(np.int64)
        foreground_target = min(
            ray_count - 1,
            max(1, round(ray_count * self.foreground_fraction)),
        )
        tie_breaker = rng.random(view_count)
        while int(foreground_per_view.sum()) < foreground_target:
            candidates = np.flatnonzero(
                foreground_per_view < rays_per_view
            )
            scores = (
                quota[candidates]
                - foreground_per_view[candidates]
                + tie_breaker[candidates] * 1e-12
            )
            foreground_per_view[candidates[int(np.argmax(scores))]] += 1
        while int(foreground_per_view.sum()) > foreground_target:
            candidates = np.flatnonzero(foreground_per_view > 0)
            scores = (
                foreground_per_view[candidates]
                - quota[candidates]
                + tie_breaker[candidates] * 1e-12
            )
            foreground_per_view[candidates[int(np.argmax(scores))]] -= 1
        return rays_per_view, foreground_per_view

    def _sample_with_rng(
        self,
        rng: np.random.Generator,
        ray_count: int,
    ) -> TrainingRayBatch:
        if (
            not isinstance(ray_count, int)
            or isinstance(ray_count, bool)
            or ray_count < 2
            or ray_count > 8192
        ):
            raise ContractError("ray_count must be an integer in [2,8192]")
        rays_per_view, foreground_per_view = self._allocate_counts(
            rng,
            ray_count,
        )
        view_parts: list[NDArray[np.int64]] = []
        flat_parts: list[NDArray[np.int64]] = []
        target_parts: list[NDArray[np.float32]] = []
        weight_parts: list[NDArray[np.float32]] = []
        for view_index, view_ray_count in enumerate(
            rays_per_view.tolist()
        ):
            if view_ray_count == 0:
                continue
            foreground_count = int(foreground_per_view[view_index])
            background_count = view_ray_count - foreground_count
            if foreground_count:
                foreground_pool = self._foreground[view_index]
                foreground_pixels, foreground_weights = self._sample_class(
                    rng,
                    foreground_pool,
                    self._boundary_foreground[view_index],
                    self._nonboundary_foreground[view_index],
                    foreground_count,
                )
                flat_parts.append(foreground_pixels)
                weight_parts.append(foreground_weights)
                view_parts.append(
                    np.full(
                        foreground_count,
                        view_index,
                        dtype=np.int64,
                    )
                )
                target_parts.append(
                    np.ones(foreground_count, dtype=np.float32)
                )
            if background_count:
                background_pool = self._background[view_index]
                background_pixels, background_weights = self._sample_class(
                    rng,
                    background_pool,
                    self._boundary_background[view_index],
                    self._nonboundary_background[view_index],
                    background_count,
                )
                flat_parts.append(background_pixels)
                weight_parts.append(background_weights)
                view_parts.append(
                    np.full(
                        background_count,
                        view_index,
                        dtype=np.int64,
                    )
                )
                target_parts.append(
                    np.zeros(background_count, dtype=np.float32)
                )
        view_indices = np.concatenate(view_parts)
        flat_pixels = np.concatenate(flat_parts)
        targets = np.concatenate(target_parts)
        sample_weights = np.concatenate(weight_parts)
        permutation = rng.permutation(ray_count)
        view_indices = np.ascontiguousarray(view_indices[permutation], dtype=np.int64)
        flat_pixels = flat_pixels[permutation]
        targets = targets[permutation]
        sample_weights = sample_weights[permutation]
        width = self.scene.cameras.width
        pixels = np.ascontiguousarray(
            np.stack((flat_pixels % width, flat_pixels // width), axis=1),
            dtype=np.int64,
        )
        rays = make_rays(self.scene.cameras, view_indices, pixels)
        distance = self.boundary_distance[
            view_indices,
            pixels[:, 1],
            pixels[:, 0],
        ]
        return TrainingRayBatch(
            rays=rays,
            target=np.ascontiguousarray(targets[:, None], dtype=np.float32),
            boundary_distance=np.ascontiguousarray(distance[:, None], dtype=np.float32),
            sample_weight=np.ascontiguousarray(
                sample_weights[:, None],
                dtype=np.float32,
            ),
        )

    def sample(self, ray_count: int = 8192) -> TrainingRayBatch:
        """Draw from the sampler's sequential diagnostic RNG."""

        return self._sample_with_rng(self._rng, ray_count)

    def sample_for_iteration(
        self,
        global_iteration: int,
        ray_count: int = 8192,
    ) -> TrainingRayBatch:
        """Draw a batch determined only by the base seed and global iteration."""

        if (
            not isinstance(global_iteration, int)
            or isinstance(global_iteration, bool)
            or global_iteration <= 0
        ):
            raise ContractError("global_iteration must be a positive integer")
        seed_sequence = np.random.SeedSequence([self.seed, global_iteration])
        return self._sample_with_rng(np.random.default_rng(seed_sequence), ray_count)


# Compatibility import for callers written against the stage-E sampler name.
BalancedRaySampler = NaturalStratifiedRaySampler
