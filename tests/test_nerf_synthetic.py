from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from gvls.data.nerf_synthetic import (
    EXPECTED_SCENES,
    EXPECTED_SPLIT_COUNTS,
    load_scene_frames,
)
from gvls.errors import ContractError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "data" / "raw" / "nerf_synthetic"


@pytest.mark.skipif(not DATASET_ROOT.is_dir(), reason="NeRF Synthetic is not installed")
def test_dataset_inventory_has_only_the_eight_selected_scenes() -> None:
    actual = tuple(sorted(path.name for path in DATASET_ROOT.iterdir() if path.is_dir()))
    assert actual == EXPECTED_SCENES
    for scene in EXPECTED_SCENES:
        for split, expected_count in EXPECTED_SPLIT_COUNTS.items():
            metadata = json.loads(
                (DATASET_ROOT / scene / f"transforms_{split}.json").read_text(
                    encoding="utf-8"
                )
            )
            assert len(metadata["frames"]) == expected_count


@pytest.mark.skipif(not DATASET_ROOT.is_dir(), reason="NeRF Synthetic is not installed")
def test_loader_uses_json_paths_and_preserves_opengl_camera() -> None:
    scene = load_scene_frames(
        DATASET_ROOT / "lego",
        "test",
        [0, 137],
        image_size=200,
    )
    assert scene.cameras.c2w.shape == (2, 4, 4)
    assert scene.silhouettes.mask.shape == (2, 200, 200)
    assert scene.silhouettes.mask.dtype == np.bool_
    assert [path.name for path in scene.image_paths] == ["r_0.png", "r_137.png"]
    assert all("_depth_" not in path.name for path in scene.image_paths)
    assert np.allclose(scene.cameras.c2w[:, 3, :], [0.0, 0.0, 0.0, 1.0])


def test_loader_rejects_frame_path_escape(tmp_path: Path) -> None:
    scene_dir = tmp_path / "scene"
    scene_dir.mkdir()
    pixels = np.zeros((20, 20, 4), dtype=np.uint8)
    pixels[5:15, 5:15, 3] = 255
    Image.fromarray(pixels, mode="RGBA").save(tmp_path / "outside.png")
    metadata = {
        "camera_angle_x": 0.7,
        "frames": [
            {
                "file_path": "../outside",
                "transform_matrix": np.eye(4).tolist(),
            }
        ],
    }
    (scene_dir / "transforms_train.json").write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )
    with pytest.raises(ContractError, match="escapes"):
        load_scene_frames(scene_dir, "train", [0], image_size=20)

