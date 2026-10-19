"""Selection logs describe actual sources without changing C++ selection."""

import logging
from types import SimpleNamespace

import numpy as np
import pytest

from ffba.reconstruction.tracks import run_select_tracks
from ffba.runtime import _ensure_gluemap_imports


class _Reconstruction:
    def __init__(self):
        self.images = {image_id: None for image_id in (1, 2, 3)}
        # Two SIFT-only tracks, one prior-only track, and one mixed track.
        indices = {10: (0, 0, 0), 20: (1, 1, 1), 30: (2, 2, 2), 40: (0, 2, 2)}
        self.points3D = {
            point_id: SimpleNamespace(track=SimpleNamespace(elements=[
                SimpleNamespace(image_id=image_id, point2D_idx=point2d_idx)
                for image_id, point2d_idx in zip(self.images, values, strict=True)
            ]))
            for point_id, values in indices.items()
        }

    def delete_point3D(self, point_id):
        del self.points3D[point_id]


def test_selection_logging_preserves_native_retained_ids_and_pair_count(capfd, caplog):
    pytest.importorskip("pygluemap")
    _ensure_gluemap_imports()
    from gluemap.controllers.global_refinement import select_tracks_from_merged

    original = _Reconstruction()
    expected_pairs = select_tracks_from_merged(original, {}, min_num_support_abs=0)
    assert "Track classification: 0 SIFT, 4 non-SIFT" in capfd.readouterr().out

    quiet = _Reconstruction()
    with caplog.at_level(logging.INFO, logger="gluemap.controllers.global_refinement"):
        quiet_pairs = select_tracks_from_merged(
            quiet, {}, min_num_support_abs=0, log_native_classification=False,
        )
    assert "Track classification:" not in capfd.readouterr().out
    assert "[RefineDebug] SelectTrack:" in caplog.text
    assert set(quiet.points3D) == set(original.points3D)
    assert quiet_pairs == expected_pairs

    actual = _Reconstruction()
    features = [{"keypoints": np.zeros((2, 2))} for _ in actual.images]
    stats, actual_pairs = run_select_tracks(
        actual, features, min_num_support_abs=0, return_pair_count=True,
    )
    output = capfd.readouterr().out
    assert "Track classification:" not in output
    assert "0 SIFT" not in output
    assert "[SelectTrack] scope=all_sources:" in output
    assert "SIFT-only=2 ->" in output
    assert "prior-only=1 ->" in output
    assert "mixed=1 ->" in output
    assert "total=4 -> 1, removed=3" in output
    assert stats["before"] == {"total": 4, "s": 2, "non_s": 1, "mixed": 1}
    assert stats["selection_scope"] == "all_sources"
    assert set(actual.points3D) == set(original.points3D)
    assert actual_pairs == expected_pairs
