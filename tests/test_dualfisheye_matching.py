"""Mask and capture identity contracts that prevent false rig support."""

import json
import sys
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import pytest

from ffba.dualfisheye.geometry import VIEW_NAMES, expand_rig_poses, pinhole_intrinsics
from ffba.dualfisheye.matching import (
    build_candidate_pairs,
    match_sift_dataset,
    resolve_feature_masks,
    run_loma_and_merge,
)
from ffba.dualfisheye.scene import active_records, audit_rig, build_rig_reconstruction
from ffba.matching.loma import filter_feature_by_mask, select_loma_pairs


def test_candidates_skip_pure_rotation_and_retain_cross_lens_seam_overlap():
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    poses[:, 0, 3] = [0, -0.1, -0.2]
    E = np.diag([-1.0, 1.0, -1.0, 1.0])
    E[2, 3] = -0.03
    records = [
        {"capture_index": t, "lens_index": lens, "view_name": view}
        for t in range(3)
        for lens in (0, 1)
        for view in VIEW_NAMES
    ]
    pairs, _ = build_candidate_pairs(
        records, expand_rig_poses(poses, E).reshape(-1, 4, 4)
    )
    assert len(pairs)
    assert all(
        not (
            records[a]["capture_index"] == records[b]["capture_index"]
            and records[a]["lens_index"] == records[b]["lens_index"]
        )
        for a, b in pairs
    )
    # front-left and rear-right face overlapping seam regions; center-center do not.
    assert (1, 7) in set(map(tuple, pairs))
    assert (0, 5) not in set(map(tuple, pairs))


def test_subpixel_mask_filter_preserves_descriptor_indices_and_handles_empty_mask():
    torch = pytest.importorskip("torch")
    feature = {
        "keypoints": np.array([[0.5, 0.5], [1.99, 1.99], [2.0, 0.0], [-0.1, 1.0]]),
        "normalized": torch.arange(8).reshape(1, 4, 2),
        "descriptors": torch.arange(12).reshape(1, 4, 3),
    }
    mask = np.array([[False, True], [True, True]])
    filtered = filter_feature_by_mask(feature, mask)
    np.testing.assert_allclose(filtered["keypoints"], [[1.99, 1.99]])
    assert filtered["normalized"].tolist() == [[[2, 3]]]
    assert filtered["descriptors"].tolist() == [[[3, 4, 5]]]
    filtered = filter_feature_by_mask(filtered, np.zeros((2, 2), bool))
    assert filtered["descriptors"].shape == (1, 0, 3)


def test_detector_masks_before_topk_so_people_do_not_spend_the_feature_budget():
    torch = pytest.importorskip("torch")
    sys.path.insert(
        0, str(Path(__file__).resolve().parents[1] / "third_party/LoMa/src")
    )
    from loma.detector.dad import DaD

    # Use the real sampler with supplied logits; no model weights/download.
    detector = DaD.__new__(DaD)
    torch.nn.Module.__init__(detector)
    detector.forward_impl = lambda image: torch.arange(36.0).reshape(1, 1, 6, 6)
    for name, value in {
        "nms_size": 1,
        "increase_coverage": False,
        "coverage_from_sparse": False,
        "remove_borders": False,
        "coverage_pow": None,
        "coverage_size": None,
        "subpixel": False,
        "subpixel_temp": 0.5,
    }.items():
        setattr(detector, name, value)
    valid = torch.zeros(1, 6, 6, dtype=torch.bool)
    valid[:, :2, :2] = True
    result = detector.forward(
        torch.zeros(1, 3, 6, 6), 4, valid_mask=valid, return_dense_probs=True
    )
    pixels = torch.floor((result["keypoints"] + 1) * 3).long()
    assert (pixels < 2).all()
    assert (result["dense_probs"][~valid] == 0).all()


def test_loma_diversity_uses_capture_identity_instead_of_flat_virtual_view_index():
    records = [
        {"pair": [0, j], "sources": [], "sift_support": "untried", "sift": None}
        for j in (1, 3, 4)
    ]
    similarity = np.eye(5)
    similarity[0, [1, 3, 4]] = [0.9, 0.8, 0.7]
    result, _ = select_loma_pairs(
        records,
        similarity,
        untried_neighbors=2,
        sufficient_neighbors=0,
        insufficient_neighbors=0,
        temporal_window=1,
        capture_indices=[0, 1, 0, 1, 5],
    )
    directed = [
        choice["target"]
        for record in result
        for choice in record["selection"]
        if choice.get("source") == 0
    ]
    assert directed == [1, 4]


def real_sift_fixture(tmp_path, all_empty=False):
    pytest.importorskip("pycolmap")
    prepared, initial, output = (tmp_path / name for name in ("prepared", "initial", "matching"))
    initial.mkdir()
    rng = np.random.default_rng(12)
    size = 160
    texture = cv2.GaussianBlur(rng.integers(0, 256, (size, size, 3), dtype=np.uint8), (3, 3), .5)
    records, paths = [], []
    for capture in range(3):
        for lens in (0, 1):
            for view_index, view in enumerate(VIEW_NAMES):
                name = f"camera{lens + 1}/{view}/capture_{capture:06d}.jpg"
                index = len(records)
                record = {"image_id": index + 1, "capture_index": capture, "lens_index": lens,
                          "view_name": view, "sensor_id": lens * 5 + view_index + 1,
                          "image_name": name, "path": f"images/{name}", "mask_path": f"masks/{name}.png"}
                records.append(record)
                for key, data in (("path", texture if index != 3 else np.full_like(texture, 120)),
                                  ("mask_path", np.full((size, size), 255, np.uint8))):
                    target = prepared / record[key]
                    target.parent.mkdir(parents=True, exist_ok=True)
                    assert cv2.imwrite(str(target), data)
                mask = np.full((size, size), 255, np.uint8)
                if index == 0:
                    mask[:size // 2] = 0
                if all_empty or index == 20:
                    mask[:] = 0
                target = tmp_path / "feature_masks" / (name + ".png")
                target.parent.mkdir(parents=True, exist_ok=True)
                assert cv2.imwrite(str(target), mask)
                paths.append(target)
    K = pinhole_intrinsics(size)
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    poses[:, 0, 3] = [0, -.1, -.2]
    E = np.diag([-1., 1., -1., 1.])
    E[2, 3] = -.03
    manifest = {"images": records, "fingerprint": "prepared-real-sift", "work_size": size,
                "work_intrinsics": K.tolist(), "work_fov_degrees": 110, "source_calibrations": [],
                "captures": [{"capture_index": i, "source_identity": str(i)} for i in range(3)]}
    (prepared / "prepared_manifest.json").write_text(json.dumps(manifest))
    np.savez_compressed(initial / "rig_initialization.npz", capture_indices=np.arange(3),
                        rig_from_world=poses, back_from_rig=E, extrinsics=expand_rig_poses(poses, E).reshape(-1, 4, 4),
                        intrinsics=K)
    return prepared, initial, output, paths, manifest


def test_real_cpu_sift_skips_sky_and_blank_views_but_retains_all_rig_slots(tmp_path, monkeypatch):
    import pycolmap

    prepared, initial, output, masks, manifest = real_sift_fixture(tmp_path)
    extract = pycolmap.extract_features
    calls = []

    def extract_spy(*args, **kwargs):
        calls.append(list(args[2]))
        assert manifest["images"][20]["image_name"] not in args[2]
        return extract(*args, **kwargs)

    monkeypatch.setattr(pycolmap, "extract_features", extract_spy)
    database_path, report = match_sift_dataset(prepared, initial, output, capture_stride=2,
        centre_budget=128, side_budget=64, device="cpu", feature_masks=masks, feature_mask_fingerprint="sky-initial-rig")
    records = json.loads((output / "active_images.json").read_text())
    assert records[10]["source_image_id"] == 21 and records[10]["image_id"] == 11
    assert report["empty_mask_image_ids"] == [11]
    assert {4, 11} <= set(report["zero_keypoint_image_ids"])
    assert report["keypoint_counts"][0] > 0
    assert all(report["keypoint_counts"][a] and report["keypoint_counts"][b] for a, b in report["executed_pairs"])
    db = pycolmap.Database.open(str(database_path))
    try:
        assert len(db.read_all_images()) == 20
        assert len(db.read_all_frames()) == 2 and len(db.read_all_rigs()) == 1
        points = np.asarray(db.read_keypoints(1))
        assert (np.floor(points[:, 1]) >= manifest["work_size"] // 2).all()
        assert np.asarray(db.read_keypoints(11)).shape[0] == 0
        keypoints = [np.asarray(db.read_keypoints(record["image_id"]))[:, :2] for record in records]
    finally:
        db.close()
    raw = pycolmap.Database.open(str(output / "database_sift_raw.db"))
    try:
        assert not raw.exists_keypoints(11)
    finally:
        raw.close()
    active = np.load(output / "active_initialization.npz")
    seed = build_rig_reconstruction(records, active["capture_indices"], active["rig_from_world"],
                                   active["back_from_rig"], active["intrinsics"], manifest["work_size"], keypoints)
    options = pycolmap.IncrementalPipelineOptions(num_threads=2, extract_colors=False, ba_global_max_refinements=0)
    options.triangulation.ignore_two_view_tracks = False
    triangulated = tmp_path / "triangulated"
    triangulated.mkdir()
    scene = pycolmap.triangulate_points(deepcopy(seed), database_path, prepared / "images", triangulated,
                                       clear_points=True, refine_intrinsics=False, options=options)
    assert audit_rig(scene)["num_images"] == 20 and scene.images[11].num_points2D() == 0
    _, cached = match_sift_dataset(prepared, initial, output, capture_stride=2,
        centre_budget=128, side_budget=64, device="cpu", feature_masks=masks, feature_mask_fingerprint="sky-initial-rig")
    assert cached == report and len(calls) == 1
    # Same paths/fingerprint with changed mask bytes must not reuse either DB.
    mask = cv2.imread(str(masks[0]), 0)
    mask[0, 0] = 255
    assert cv2.imwrite(str(masks[0]), mask)
    with pytest.raises(ValueError, match="SIFT configuration differs"):
        match_sift_dataset(prepared, initial, output, capture_stride=2, centre_budget=128,
                          side_budget=64, device="cpu", feature_masks=masks, feature_mask_fingerprint="sky-initial-rig")
    assert len(calls) == 1


def test_all_empty_masks_skip_extract_and_match_keep_database_identities(tmp_path, monkeypatch):
    import pycolmap

    prepared, initial, output, masks, _ = real_sift_fixture(tmp_path, all_empty=True)
    for name in ("extract_features", "match_image_pairs"):
        monkeypatch.setattr(pycolmap, name, lambda *a, **k: pytest.fail("Fully masked images must not enter feature/match workers"))
    path, report = match_sift_dataset(prepared, initial, output, feature_masks=masks,
                                    feature_mask_fingerprint="all-sky", device="cpu")
    assert report["num_images"] == 30 and report["num_keypoints"] == report["num_executed_pairs"] == 0
    db = pycolmap.Database.open(str(path))
    try:
        assert len(db.read_all_images()) == 30 and len(db.read_all_frames()) == 3
        assert all(np.asarray(db.read_keypoints(i)).shape == (0, 6) for i in range(1, 31))
    finally:
        db.close()
    # A partial raw cache without its mask identity must never be accepted.
    (output / "sift_report.json").unlink()
    (output / "sift_raw_configuration.json").unlink()
    with pytest.raises(ValueError, match="Raw SIFT feature-mask identity"):
        match_sift_dataset(prepared, initial, output, feature_masks=masks,
                          feature_mask_fingerprint="all-sky", device="cpu")


def test_feature_mask_list_must_cover_full_prepared_order(tmp_path):
    prepared, _initial, _output, masks, manifest = real_sift_fixture(tmp_path)
    records = active_records(manifest, [2])
    paths, nonempty, identity = resolve_feature_masks(prepared, manifest, records, masks, "sky")
    assert paths[0] == masks[20] and not nonempty[0]
    assert identity["image_masks_sha256"][0][0] == 21
    with pytest.raises(ValueError, match="complete prepared manifest"):
        resolve_feature_masks(prepared, manifest, records, masks[:10], "sky")


@pytest.mark.parametrize("all_empty", [False, True])
def test_loma_mask_dispatch_retrieval_and_real_database_merge_keep_ten_slots(tmp_path, monkeypatch, all_empty):
    import pycolmap
    import torch

    from ffba.matching.loma import LoMaPriorResult

    prepared, initial, output, masks, _manifest = real_sift_fixture(tmp_path, all_empty=all_empty)
    match_sift_dataset(prepared, initial, output, capture_stride=2, centre_budget=128,
                      side_budget=64, device="cpu", feature_masks=masks, feature_mask_fingerprint="sky")
    retrieval_counts, calls = [], []

    def retrieval(images, **_kwargs):
        retrieval_counts.append(len(images))
        return torch.eye(len(images))

    def prior(images, image_size, _intrinsics, pairs, **kwargs):
        calls.append(kwargs)
        assert len(images) == len(kwargs["feature_masks"]) == 20
        assert list(kwargs["feature_masks"]) == masks[:10] + masks[20:]
        assert all(10 not in pair["pair"] for pair in pairs)
        assert bool(pairs) is not all_empty
        return LoMaPriorResult([np.empty((0, 2), np.float32) for _ in images], {}, pairs, {})

    monkeypatch.setattr("ffba.initialization.retrieval.get_sim_matrix", retrieval)
    monkeypatch.setattr("ffba.matching.loma.run_loma_prior", prior)
    path, report = run_loma_and_merge(prepared, output, device="cpu", feature_cache="cpu",
        feature_masks=masks, feature_mask_fingerprint="sky", dino_candidates=2)
    assert retrieval_counts == ([] if all_empty else [19])
    assert len(calls) == 1
    db = pycolmap.Database.open(str(path))
    try:
        assert len(db.read_all_images()) == 20 and len(db.read_all_frames()) == 2
        assert len(db.read_all_cameras()) == 10
        assert np.asarray(db.read_keypoints(11)).shape[0] == 0
    finally:
        db.close()
    _, cached = run_loma_and_merge(prepared, output, device="cpu", feature_cache="cpu",
        feature_masks=masks, feature_mask_fingerprint="sky", dino_candidates=2)
    assert cached == report and len(calls) == 1
    (output / "loma_report.json").unlink()
    (output / "retrieval_configuration.json").write_text("{}")
    with pytest.raises(ValueError, match="Retrieval feature-mask identity"):
        run_loma_and_merge(prepared, output, device="cpu", feature_cache="cpu",
            feature_masks=masks, feature_mask_fingerprint="sky", dino_candidates=2)


def test_final_observation_audit_uses_supplied_feature_masks_not_training_validity(tmp_path):
    import pycolmap

    from ffba.dualfisheye.reconstruction import observation_mask_violations

    prepared, initial, _output, masks, manifest = real_sift_fixture(tmp_path)
    active = np.load(initial / "rig_initialization.npz")
    records = active_records(manifest, [0, 2])
    keypoints = [np.array([[20., 20.]]) for _ in records]
    keypoints[10] = np.empty((0, 2))
    scene = build_rig_reconstruction(records, [0, 2], active["rig_from_world"][[0, 2]], active["back_from_rig"],
                                    active["intrinsics"], manifest["work_size"], keypoints)
    track = pycolmap.Track()
    track.add_element(1, 0)
    track.add_element(12, 0)
    scene.add_point3D(np.array([0., 0., 5.]), track)
    feature_paths, _, _ = resolve_feature_masks(prepared, manifest, records, masks, "sky")
    training_paths, _, _ = resolve_feature_masks(prepared, manifest, records)
    assert observation_mask_violations(scene, records, training_paths) == 0
    assert observation_mask_violations(scene, records, feature_paths) == 1
    assert audit_rig(scene)["num_images"] == 20 and scene.images[11].num_points2D() == 0
