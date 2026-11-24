"""Regression tests for LayerV2 on completed work-grid depth maps."""

import json

import numpy as np
import pytest

from ffba.depth.colmap import depth_key
from ffba.depth.layering import detect_layering


def _scene(depth_dir, groups, *, n_frames=10, scene_scale=1.0, empty=False):
    width, height, focal = 128, 96, 40.
    cameras = {17: {"model": "SIMPLE_PINHOLE", "width": width, "height": height,
                    "params": np.array([focal, width / 2, height / 2])}}
    image_ids = [3_000_000_007, *range(7, 7 + n_frames - 1)]
    images, centers, depths = {}, {}, {}
    for index, image_id in enumerate(image_ids):
        centers[index] = scene_scale * np.array([.02 * index, -.005 * index, .02 * index])
        images[image_id] = {"name": f"cam{index}/frame.png", "camera_id": 17,
                            "qvec": np.array([1., 0., 0., 0.]), "tvec": -centers[index],
                            "xys": [], "point3D_ids": []}
        depths[index] = np.zeros((height, width), np.float32)

    points = {}
    for count, views, outlier_views in groups:
        for _ in range(count):
            index = len(points)
            point_id = 9_007_199_254_741_001 + index
            world = scene_scale * np.array([.25 * ((index % 25) - 12),
                                            .25 * ((index // 25) - 5), 4.])
            track_ids, track_indices = [], []
            for view in views:
                image_id = image_ids[view]
                image = images[image_id]
                xyz = world - centers[view]
                xy = xyz[:2] * focal / xyz[2] + [width / 2, height / 2]
                u, v = np.floor(xy).astype(int)
                if not empty:
                    depths[view][v, u] = xyz[2] * (1.4 if view in outlier_views else 1.)
                track_ids.append(image_id)
                track_indices.append(len(image["xys"]))
                image["xys"].append(xy)
                image["point3D_ids"].append(point_id)
            points[point_id] = {"xyz": world, "track_image_ids": np.array(track_ids),
                                "track_p2d_idx": np.array(track_indices)}

    for index, (image_id, image) in enumerate(images.items()):
        image["xys"] = np.asarray(image["xys"], dtype=np.float64).reshape(-1, 2)
        image["point3D_ids"] = np.asarray(image["point3D_ids"], dtype=np.int64)
        path = depth_dir / (depth_key(image["name"]) + ".npy")
        path.parent.mkdir(parents=True)
        np.save(path, depths[index], allow_pickle=False)
    return cameras, images, points, image_ids


@pytest.mark.parametrize("scene_scale", [.25, 1., 3.])
def test_layering_finds_one_bad_frame_from_world_points_without_modifying_maps(tmp_path, scene_scale):
    cameras, images, points, image_ids = _scene(
        tmp_path, [(60, range(10), (0,))], scene_scale=scene_scale
    )
    path = tmp_path / "cam0/frame.npy"
    original = path.read_bytes()
    report = detect_layering(cameras, images, points, tmp_path)
    assert report["flagged_frames"] == ["cam0/frame"]
    assert report["num_flagged"] == report["max_allowed"] == 1
    assert report["stop_reason"] == "converged_no_new"
    assert report["rounds"][0]["newly"] == [{
        "stem": "cam0/frame", "image_id": image_ids[0], "outlier_fraction": 1.,
        "outlier_count": 60, "observed": 60,
    }]
    assert report["rounds"][0]["threshold"] == .07
    assert report["rounds"][1]["scored_frames"] == 9
    assert path.read_bytes() == original
    assert len(list(tmp_path.rglob("*.npy"))) == 10
    json.dumps(report, allow_nan=False)


def test_layering_recomputes_track_consensus_after_removing_a_frame(tmp_path):
    groups = [(82, (0, 1, 2, 13), (13,)), (60, (0, 1, 2, 13, 14), (13, 14))]
    cameras, images, points, _ = _scene(tmp_path, groups, n_frames=15)
    report = detect_layering(cameras, images, points, tmp_path)
    assert report["flagged_frames"] == ["cam13/frame", "cam14/frame"]
    assert [[frame["stem"] for frame in round_info["newly"]] for round_info in report["rounds"]] == [
        ["cam13/frame"], ["cam14/frame"], [],
    ]
    assert report["rounds"][0]["newly"][0]["outlier_count"] == 82
    assert report["rounds"][1]["newly"][0]["outlier_count"] == 60


@pytest.mark.parametrize(("track_count", "empty", "expected_observations"),
                         [(49, False, 49), (60, True, 0)])
def test_layering_reports_no_scored_frames_if_evidence_is_insufficient(tmp_path, track_count,
                                                              empty, expected_observations):
    cameras, images, points, _ = _scene(tmp_path, [(track_count, range(10), (0,))], empty=empty)
    report = detect_layering(cameras, images, points, tmp_path)
    assert report["flagged_frames"] == []
    assert report["stop_reason"] == "no_scored_frames"
    assert report["points_used"] == expected_observations
    assert report["rounds"][0]["scored_frames"] == 0
    assert report["rounds"][0]["threshold"] is None


def test_layering_respects_historical_safety_cap(tmp_path):
    cameras, images, points, _ = _scene(tmp_path, [(60, range(6), (0,))], n_frames=6)
    report = detect_layering(cameras, images, points, tmp_path)
    assert report["max_allowed"] == 0
    assert report["flagged_frames"] == []
    assert report["rounds"][0]["newly"] == []
    assert report["rounds"][0]["scored_frames"] == 6
    assert report["stop_reason"] == "safety_cap_max_frac"
