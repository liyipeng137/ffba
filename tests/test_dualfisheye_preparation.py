"""Prepared views record projection time without loading a person model."""

import cv2
import numpy as np

from ffba.dualfisheye import preparation
from ffba.dualfisheye.geometry import build_projection_maps


def source_dataset(tmp_path, captures=3):
    source = tmp_path / "source"
    for lens in (1, 2):
        directory = source / f"camera{lens}"
        directory.mkdir(parents=True)
        for capture in range(captures):
            image = np.full((64, 64, 3), 50 + 30 * capture + lens, np.uint8)
            assert cv2.imwrite(str(directory / f"frame_{capture:06d}.png"), image)
    return source


def test_preparation_time_includes_projection_map_setup(tmp_path, monkeypatch):
    source = source_dataset(tmp_path, captures=1)
    clock = [100.0]

    def timed_maps(*args):
        clock[0] += 7.5
        return build_projection_maps(*args)

    monkeypatch.setattr(preparation, "build_projection_maps", timed_maps)
    monkeypatch.setattr(preparation.time, "time", lambda: clock[0])
    manifest = preparation.prepare_dataset(source, tmp_path / "prepared", size=32)
    assert manifest["preparation_seconds"] == 15.0
    assert manifest["person_masks_enabled"] is False
