"""Dual rig diagnostics use real feature boundaries and leave geometry intact."""

import json
from copy import deepcopy
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from ffba.dualfisheye.geometry import VIEW_NAMES
from ffba.dualfisheye.scene import build_rig_reconstruction, write_database_identities
from ffba.reporting.tracks import (
    classify_tracks_by_s_keypoints,
    log_angular_errors_by_track_source,
    summarize_angular_errors_by_track_source,
)
from ffba.runtime import _ensure_gluemap_imports


def _rig_data(tmp_path):
    pycolmap = pytest.importorskip("pycolmap")
    _ensure_gluemap_imports()
    prepared, matching = tmp_path / "prepared", tmp_path / "matching"
    matching.mkdir()
    records = []
    for capture in (0, 1):
        for lens in (0, 1):
            for index, view in enumerate(VIEW_NAMES):
                name = f"camera{lens + 1}/{view}/capture_{capture:06d}.png"
                record = {
                    "image_id": len(records) + 1,
                    "capture_index": capture,
                    "lens_index": lens,
                    "view_name": view,
                    "sensor_id": lens * 5 + index + 1,
                    "image_name": name,
                    "mask_path": f"masks/{name}.png",
                }
                records.append(record)
                for path, pixels in (
                    (prepared / "images" / name, np.full((128, 128, 3), 128, np.uint8)),
                    (prepared / record["mask_path"], np.full((128, 128), 255, np.uint8)),
                ):
                    path.parent.mkdir(parents=True, exist_ok=True)
                    assert cv2.imwrite(str(path), pixels)
    poses = np.repeat(np.eye(4)[None], 2, axis=0)
    poses[1, 0, 3] = 0.5
    extrinsic = np.diag([-1.0, 1.0, -1.0, 1.0])
    extrinsic[2, 3] = 0.05
    K = np.array([[50.0, 0, 64.0], [0, 50.0, 64.0], [0, 0, 1]])
    # Every image stores SIFT first. Image 1 has 40 SIFT + 20 prior points;
    # image 11 has 20 SIFT + 40 prior points. Other rig slots stay present.
    keypoints = [np.empty((0, 2), np.float32) for _ in records]
    keypoints[0] = np.zeros((60, 2), np.float32)
    keypoints[10] = np.zeros((60, 2), np.float32)
    tracks = []
    for source in ("s_only", "p_only", "mixed"):
        for index in range(20):
            indices = {
                "s_only": (index, index),
                "p_only": (40 + index, 20 + index),
                "mixed": (20 + index, 40 + index),
            }[source]
            xyz = np.array([0.01 * index, 0.0, 5.0])
            for capture, point_index in enumerate(indices):
                local = poses[capture, :3, :3] @ xyz + poses[capture, :3, 3]
                xy = local[:2] / local[2] * 50 + [64, 64]
                sift = point_index < (40 if capture == 0 else 20)
                # Sub-threshold SIFT and above-threshold prior bearings.
                xy[1] += 0.1 if sift else 3.0
                keypoints[capture * 10][point_index] = xy
            tracks.append((xyz, indices))
    scene = build_rig_reconstruction(records, [0, 1], poses, extrinsic, K, 128, keypoints)
    for xyz, indices in tracks:
        track = pycolmap.Track()
        track.add_element(1, indices[0])
        track.add_element(11, indices[1])
        scene.add_point3D(xyz, track)
    sift_counts = {r["image_id"]: 0 for r in records}
    sift_counts.update({1: 40, 11: 20})
    features = [{"keypoints": points[:sift_counts[r["image_id"]]]}
                for r, points in zip(records, keypoints, strict=True)]
    manifest = {"images": records, "fingerprint": "diagnostics-fixture", "work_size": 128}
    (prepared / "prepared_manifest.json").write_text(json.dumps(manifest))
    (matching / "active_images.json").write_text(json.dumps(records))
    np.savez(matching / "active_initialization.npz", capture_indices=[0, 1],
             rig_from_world=poses, back_from_rig=extrinsic, intrinsics=K)
    for filename, points in (("database_sift.db", features), ("database_merged.db", keypoints)):
        database = pycolmap.Database.open(str(matching / filename))
        write_database_identities(database, scene)
        for record, value in zip(records, points, strict=True):
            xy = value["keypoints"] if isinstance(value, dict) else value
            database.write_keypoints(record["image_id"], np.asarray(xy, np.float32))
        database.close()
    return prepared, matching, scene, features


def _geometry(scene):
    return {
        "points": {key: point.xyz.tolist() for key, point in scene.points3D.items()},
        "tracks": {key: [(e.image_id, e.point2D_idx) for e in point.track.elements]
                   for key, point in scene.points3D.items()},
        "poses": {key: image.cam_from_world().matrix().tolist() for key, image in scene.images.items()},
        "keypoints": {key: [p.xy.tolist() for p in image.points2D] for key, image in scene.images.items()},
        "intrinsics": {key: camera.params.tolist() for key, camera in scene.cameras.items()},
    }


def _assert_buckets(stats):
    for source, ratio in (("s_only", 1.0), ("p_only", 0.0), ("mixed", 0.5)):
        bucket = stats["buckets"][source]
        assert bucket["track_count"] == 20
        assert bucket["track_observation_count"] == bucket["finite_error_count"] == 40
        assert bucket["nonfinite_error_count"] == 0
        assert bucket["lt_threshold_ratio"] == ratio


def test_real_rig_source_diagnostics_and_legacy_logger(tmp_path, capsys):
    _, _, scene, features = _rig_data(tmp_path)
    before = _geometry(scene)
    stats = summarize_angular_errors_by_track_source(scene, features, 1.0)
    _assert_buckets(stats)
    assert _geometry(scene) == before
    args = SimpleNamespace(debug_print=True)
    log_angular_errors_by_track_source(args, 2, stats)
    legacy = capsys.readouterr().out
    assert legacy.startswith("[MERG3R-REFINE] Angular errors by track source iter=2, bucket=S-only:")
    assert "bucket=P-only:" in legacy
    assert "stage=" not in legacy
    log_angular_errors_by_track_source(
        args, 2, stats, prefix="[DUALFISH]", stage="after_select_before_ba",
        labels={"s_only": "SIFT-only", "p_only": "LoMa-only"},
    )
    output = capsys.readouterr().out
    assert output.startswith("[DUALFISH] Angular errors by track source iter=2, stage=after_select_before_ba,")
    assert "bucket=SIFT-only:" in output and "<1deg=100.0%" in output
    assert "bucket=LoMa-only:" in output and "<1deg=0.0%" in output
    assert "bucket=mixed:" in output and "<1deg=50.0%" in output
    args.debug_print = False
    log_angular_errors_by_track_source(args, 2, stats, prefix="[DUALFISH]")
    assert not capsys.readouterr().out


@pytest.mark.parametrize("debug_print", [False, True])
def test_pipeline_forwards_public_debug_switch(tmp_path, monkeypatch, debug_print):
    from ffba.config import parse_args
    from ffba.dualfisheye import pipeline

    config = tmp_path / "test.yaml"
    config.write_text("input:\n  format: dualfisheye\nprior:\n  provider: loma\n"
                      "bae:\n  optimize_intrinsics: false\n")
    args = parse_args(["--config", str(config), "--dataset", str(tmp_path / "input"),
                       "--output_dir", str(tmp_path / "output")])
    args.debug_print = debug_print
    args.device = "cpu"  # Neural inference and GPU BAE are replaced below.
    records = [{"capture_index": 0, "image_name": f"view_{i}.png", "mask_path": f"mask_{i}.png"}
               for i in range(10)]
    manifest = {"captures": [0], "images": records, "fingerprint": "routing-fixture"}
    monkeypatch.setattr(pipeline, "resolve_input", lambda *a: (tmp_path / "input", None, {}, {}))
    monkeypatch.setattr(pipeline, "prepare_dataset", lambda *a, **k: manifest)
    monkeypatch.setattr(pipeline, "initialize_dataset", lambda *a, **k: (None, {}))
    monkeypatch.setattr(pipeline, "combine_feature_masks", lambda *a, **k: {"mask_paths": [], "fingerprint": "fixture"})
    monkeypatch.setattr(pipeline, "match_sift_dataset", lambda *a, **k: (None, {}))
    monkeypatch.setattr(pipeline, "run_loma_and_merge", lambda *a, **k: ("db", {}))
    seen = []

    def refine(*args, **options):
        seen.append(options["debug_print"])
        return None, {"output": "model"}

    monkeypatch.setattr(pipeline, "refine_rig_database", refine)
    pipeline.run_pipeline(args)
    assert seen == [debug_print]


@pytest.mark.parametrize("debug_print", [False, True])
@pytest.mark.parametrize("filter_error_type", ["angular", "pixel", "normalized"])
def test_refiner_reports_before_ba_without_changing_geometry_or_config_identity(
    tmp_path, monkeypatch, capsys, debug_print, filter_error_type,
):
    import pycolmap
    from ffba.dualfisheye import reconstruction as refinement
    from ffba.reconstruction import tracks as selection
    from ffba.reporting import tracks as reporting

    prepared, matching, scene, features = _rig_data(tmp_path)
    before = _geometry(scene)
    events = []
    monkeypatch.setattr(pycolmap, "triangulate_points", lambda *a, **k: deepcopy(scene))
    monkeypatch.setattr(refinement, "repair_outlying_capture_poses", lambda *a: {})
    monkeypatch.setattr(refinement, "prune_duplicate_observations", lambda *a: {})

    def select(model, actual_features, **options):
        events.append("select")
        assert [len(f["keypoints"]) for f in actual_features] == [len(f["keypoints"]) for f in features]
        return {"before": classify_tracks_by_s_keypoints(model, {1: 40, 11: 20})}

    summarize = reporting.summarize_angular_errors_by_track_source

    def diagnostic(model, actual_features, threshold):
        events.append("diagnostic")
        assert filter_error_type == "angular"
        assert events[-2] == "select" and threshold == 1.0
        assert _geometry(model) == before
        return summarize(model, actual_features, threshold)

    def bae(model, **options):
        events.append("bae")
        assert events[-2] == ("diagnostic" if filter_error_type == "angular" else "select")
        assert _geometry(model) == before
        return model, {"diagnostic_fixture": True}

    monkeypatch.setattr(selection, "run_select_tracks", select)
    monkeypatch.setattr(reporting, "summarize_angular_errors_by_track_source", diagnostic)
    monkeypatch.setattr(refinement, "bundle_adjust_rig", bae)
    monkeypatch.setattr(selection, "run_reprojection_filter_with_stats", lambda *a: {})
    output = tmp_path / "result"
    threshold = 1.0 if filter_error_type == "angular" else 4.0
    result, report = refinement.refine_rig_database(
        matching, prepared, output, database_path=matching / "database_merged.db",
        outer_iterations=2, export_downstream=False, device="cpu", debug_print=debug_print,
        filter_error_type=filter_error_type, filter_error_threshold=threshold,
    )
    expected_events = (["select", "diagnostic", "bae"] if filter_error_type == "angular" else ["select", "bae"]) * 2
    assert events == expected_events
    assert _geometry(result) == before
    for iteration in report["iterations"]:
        stats = iteration["angular_errors_by_track_source"]
        assert stats["stage"] == "after_select_before_ba"
        if filter_error_type == "angular":
            assert stats["error_threshold"] == 1.0
            _assert_buckets(stats)
        else:
            assert stats["enabled"] is False
            assert "filter_reproj_error_type=angular" in stats["reason"]
            assert "error_threshold" not in stats and "buckets" not in stats
    output_text = capsys.readouterr().out
    assert output_text.count("[DUALFISH] Angular errors by track source iter=") == (
        6 if debug_print and filter_error_type == "angular" else 0
    )
    assert output_text.count("[DUALFISH] Angular errors by track source skipped:") == (
        2 if debug_print and filter_error_type != "angular" else 0
    )
    configuration = json.loads((output / "refinement_configuration.json").read_text())
    assert "debug_print" not in configuration
