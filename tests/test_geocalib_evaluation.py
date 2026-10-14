"""Center A/B excludes calibration observations and keeps one shared graph."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ffba.dualfisheye.center_rectification import (
    CenterRadialCalibration,
    rectified_to_original_pixels,
)
from ffba.dualfisheye.geocalib_evaluation import (
    build_center_training_scene,
    evaluate_center_cross_view,
    export_center_dataset,
    freeze_center_tracks,
    restrict_center_common_domain,
    split_calibration_holdout,
)
from ffba.dualfisheye.geometry import VIEW_NAMES, FisheyeCalibration, pinhole_intrinsics
from ffba.dualfisheye.scene import build_rig_reconstruction


def center_scene(tmp_path, k1=0.):
    pycolmap = pytest.importorskip("pycolmap")
    K = pinhole_intrinsics(64, 110.)
    radial = CenterRadialCalibration(64, 64, K[0, 0], K[1, 1], 31.5, 31.5, k1)
    poses = np.repeat(np.eye(4)[None], 4, axis=0)
    poses[:, 0, 3] = [0., -.3, -.6, -.9]
    back = np.diag([-1., 1., -1., 1.])
    records = [
        {"capture_index": capture, "image_id": 10 * capture + 5 * lens + view + 1,
         "sensor_id": 5 * lens + view + 1, "lens_index": lens,
         "image_name": f"camera{lens + 1}/{name}/capture_{capture:06d}.jpg",
         "path": f"images/{capture}_{lens}_{name}.jpg",
         "mask_path": f"masks/{capture}_{lens}_{name}.png"}
        for capture in range(4) for lens in (0, 1) for view, name in enumerate(VIEW_NAMES)
    ]
    scene = build_rig_reconstruction(records, np.arange(4), poses, back, K, 64)
    for lens in (0, 1):
        for xyz in ([.8, .5, 3.], [-.7, -.4, 4.]):
            xyz = np.asarray(xyz) * [1., 1., 1. if lens == 0 else -1.]
            track = pycolmap.Track()
            for capture in range(4):
                image = scene.images[capture * 10 + lens * 5 + 1]
                local = image.cam_from_world().matrix() @ np.r_[xyz, 1.]
                ideal = local[:2] / local[2] * K[0, 0] + K[:2, 2]
                original, valid = rectified_to_original_pixels(ideal, radial, 64, 110.)
                assert valid
                index = len(image.points2D)
                image.points2D.append(pycolmap.Point2D(original))
                track.add_element(image.image_id, index)
            scene.add_point3D(xyz, track)
    for record in records:
        if record["sensor_id"] not in (1, 6):
            continue
        image = tmp_path / record["path"]
        mask = tmp_path / record["mask_path"]
        image.parent.mkdir(exist_ok=True)
        mask.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(image), np.full((64, 64, 3), 120, np.uint8))
        cv2.imwrite(str(mask), np.full((64, 64), 255, np.uint8))
    (tmp_path / "prepared_manifest.json").write_text(json.dumps({
        "images": records, "work_size": 64, "work_intrinsics": K.tolist(),
    }))
    fish = FisheyeCalibration(1920, 1920, 959.5, 959.5, 1000.)
    return scene, [fish, fish], [radial, radial], K


def test_entire_heldout_track_is_removed_when_any_capture_was_calibration_input():
    tracks = [{"reference_point_id": i, "observations": [
        {"frame_id": i + 1}, {"frame_id": i + 2}, {"frame_id": i + 3},
    ]} for i in range(50)]
    train, heldout, report = split_calibration_holdout(tracks, [0, 12, 25])
    assert len(train) == 40
    assert all(not {1, 13, 26} & {r["frame_id"] for r in t["observations"]} for t in heldout)
    assert not {t["reference_point_id"] for t in train} & {t["reference_point_id"] for t in heldout}
    assert report["heldout_before_calibration_exclusion"] == 10


def test_source_prediction_uses_exact_inverse_and_training_has_no_heldout_links(tmp_path):
    scene, fish, radial, K = center_scene(tmp_path, k1=.12)
    tracks, selection = freeze_center_tracks(scene, fish)
    assert selection["frozen_tracks"] == 4
    common, domain = restrict_center_common_domain(
        tracks, tmp_path, {"free": radial, "fixed": radial}, 64, 110.,
    )
    assert domain["retained_observations"] == 16
    assert domain["baseline_invalid_total"] == 0
    assert domain["candidate_losses_before_common_intersection"]["free"]["invalid_total"] == 0
    for point in scene.points3D.values():
        point.xyz = [999., 999., 999.]
    train = build_center_training_scene(scene, common[:2], "free", K, 64)
    assert len(train.points3D) == 2
    for reference in common[2:]:
        assert all(not train.images[r["image_id"]].points2D[r["point2D_idx"]].has_point3D()
                   for r in reference["observations"])
    result = evaluate_center_cross_view(train, common[2:], "free", fish, K, radial, 64, 110.)
    assert result["source_pixels"]["num_observations"] == 4
    assert result["source_pixels"]["p90_all"] < 1e-7
    assert not result["factory_calibration_used"]


def test_domain_intersection_counts_lost_observations_for_all_variants(tmp_path):
    scene, fish, radial, K = center_scene(tmp_path)
    tracks, _ = freeze_center_tracks(scene, fish)
    clipped = [CenterRadialCalibration(64, 64, K[0, 0] * .1, K[1, 1] * .1,
                                      31.5, 31.5, 0.)] * 2
    common, report = restrict_center_common_domain(
        tracks, tmp_path, {"identity": radial, "clipped": clipped}, 64, 110.,
    )
    assert report["candidate_losses_before_common_intersection"]["identity"]["invalid_total"] == 0
    assert report["candidate_losses_before_common_intersection"]["clipped"]["invalid_total"] > 0
    assert report["retained_observations"] < report["original_observations"]
    assert all("identity_work_xy" in row and "clipped_work_xy" in row
               for track in common for row in track["observations"])


def test_center_export_has_two_sensors_and_every_referenced_file(tmp_path):
    scene, fish, radial, K = center_scene(tmp_path)
    tracks, _ = freeze_center_tracks(scene, fish)
    common, _ = restrict_center_common_domain(tracks, tmp_path, {"free": radial}, 64, 110.)
    training = build_center_training_scene(scene, common, "free", K, 64)
    output = tmp_path / "export"
    result = export_center_dataset(training, tmp_path, output, radial, 64, 110.)
    assert result["num_images"] == result["num_masks"] == 8
    assert result["num_frames"] == 4 and result["num_cameras"] == 2
    manifest = json.loads((output / "pose_manifest.json").read_text())
    assert all((output / r["path"]).is_file() and (output / r["mask_path"]).is_file()
               for r in manifest["images"])
    pycolmap = pytest.importorskip("pycolmap")
    exported = pycolmap.Reconstruction(str(output / "sparse"))
    assert len(exported.images) == 8 and len(exported.points3D) == 4
