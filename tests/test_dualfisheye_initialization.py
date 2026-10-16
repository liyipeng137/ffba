import hashlib
import json
import sys
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ffba.dualfisheye import initialization
from ffba.dualfisheye.geometry import (
    VIEW_NAMES,
    expand_rig_poses,
    pinhole_intrinsics,
    view_rotations,
)
from ffba.dualfisheye.initialization import (
    _load_initial_rig,
    initialize_dataset,
    temporal_schedule,
)


@pytest.mark.parametrize("count", [3, 120, 121, 130, 200, 240, 301])
def test_temporal_blocks_preserve_capture_order_and_alignment_overlap(count):
    groups = temporal_schedule(count, 120, 5)
    assert sorted(set(np.concatenate(groups))) == list(range(count))
    for group in groups:
        assert len(group) <= 120
        np.testing.assert_array_equal(np.diff(group), np.ones(len(group) - 1))
    for previous, current in pairwise(groups):
        np.testing.assert_array_equal(previous[-5:], current[:5])
    if len(groups) > 1:
        assert len(groups[-1]) >= 60


def test_temporal_schedule_for_the_full_dualfisheye_sequence():
    groups = temporal_schedule(200, 120, 5)
    np.testing.assert_array_equal(groups[0], np.arange(120))
    np.testing.assert_array_equal(groups[1], np.arange(115, 200))


def test_temporal_schedule_rejects_unalignable_blocks():
    with pytest.raises(ValueError, match="overlap"):
        temporal_schedule(200, 120, 1)


def front_only_fixture(tmp_path, cache=True):
    prepared, output = tmp_path / "prepared", tmp_path / "initialization"
    prepared.mkdir()
    records = []
    for capture in range(3):
        for lens in (0, 1):
            for view in VIEW_NAMES:
                transform = np.eye(4)
                transform[:3, :3] = view_rotations()[view].T
                records.append({"capture_index": capture, "lens_index": lens, "view_name": view,
                                "image_id": len(records) + 1, "view_from_lens": transform.tolist()})
    manifest = {"fingerprint": "unchanged-prepared", "person_masks_enabled": True,
                "captures": [{"capture_index": i} for i in range(3)], "images": records,
                "work_intrinsics": pinhole_intrinsics(56).tolist(), "work_size": 56}
    (prepared / "prepared_manifest.json").write_text(json.dumps(manifest))
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    poses[:, 0, 3] = [0, 1, 2]
    poses[1, :3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    front = {"extrinsic": poses[:, :3], "intrinsic": np.repeat(pinhole_intrinsics(28)[None], 3, axis=0),
             "depth": np.ones((3, 28, 28)), "depth_conf": np.ones((3, 28, 28))}
    front_report = {"view": "center", "num_images": 3, "alignments": [], "sequence_order": "temporal"}
    if cache:
        (output / "front").mkdir(parents=True)
        np.savez_compressed(output / "front/merged.npz", **front)
        (output / "front/alignment.json").write_text(json.dumps(front_report))
    rig = np.eye(4)
    rig[:3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
    rig_path = tmp_path / "initial_rig.json"
    rig_path.write_text(json.dumps({"back_from_rig": rig.tolist(), "evidence": {"rotation": "synthetic calibrated rotation", "translation": "zero approximation"}}))
    return prepared, output, manifest, front, front_report, poses, rig, rig_path


def test_front_only_cached_sequence_skips_models_rear_bridges_and_recovers_ten_views(tmp_path, monkeypatch):
    prepared, output, manifest, _front, _front_report, poses, rig, rig_path = front_only_fixture(tmp_path)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("Cached front-only initialization must not infer, load images/models, or align rear/bridge predictions")

    monkeypatch.setitem(sys.modules, "ffba.initialization.feedforward", SimpleNamespace(load_model=forbidden))
    for name in ("_infer", "load_work_views", "align_shared_images", "robust_relative_extrinsic", "recover_front_pose_fragments"):
        monkeypatch.setattr(initialization, name, forbidden)
    monkeypatch.setattr(initialization.torch.cuda, "empty_cache", lambda: None)
    result, report = initialize_dataset(prepared, output, low_size=28, initialization_strategy="front_only", initial_rig_path=rig_path)
    np.testing.assert_array_equal(result["rig_from_world"], poses)
    np.testing.assert_array_equal(result["back_from_rig"], rig)
    np.testing.assert_array_equal(result["back_unconstrained"], rig[None] @ poses)
    np.testing.assert_array_equal(result["extrinsics"], expand_rig_poses(poses, rig).reshape(-1, 4, 4))
    np.testing.assert_array_equal(result["image_ids"], [r["image_id"] for r in manifest["images"]])
    assert result["extrinsics"].shape == (30, 4, 4)
    assert not result["back_independently_predicted"]
    assert report["num_formal_images"] == 30 and report["num_rig_frames"] == 3
    assert report["front_sequence_cache_reused"]
    assert report["back"]["status"] == "skipped"
    assert report["bridges"] == [] and report["selected_bridge"] is None
    assert report["rig_quality"]["status"] == "not_estimated_from_synchronized_poses"
    assert report["rig_quality"]["initial_baseline_is_zero"]
    assert "num_synchronized_poses" not in report["rig_quality"]
    assert not (output / "back").exists() and not list(output.glob("bridge_*.npz"))
    assert report["configuration"]["initial_rig_source"]["sha256"] == hashlib.sha256(rig_path.read_bytes()).hexdigest()
    cached, cached_report = initialize_dataset(prepared, output, low_size=28, initialization_strategy="front_only", initial_rig_path=rig_path)
    np.testing.assert_array_equal(cached["extrinsics"], result["extrinsics"])
    assert cached_report == report
    content = json.loads(rig_path.read_text())
    content["evidence"]["rotation"] = "changed evidence at the same path"
    rig_path.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="cache differs"):
        initialize_dataset(prepared, output, low_size=28, initialization_strategy="front_only", initial_rig_path=rig_path)


def test_fresh_front_only_loads_model_once_and_uses_only_front_center_records(tmp_path, monkeypatch):
    prepared, output, _manifest, front, front_report, _poses, _rig, rig_path = front_only_fixture(tmp_path, cache=False)
    loads, sequences = [], []

    def load_model(**kwargs):
        loads.append(kwargs)
        return object(), "cpu"

    def sequence(_prepared, records, *args):
        sequences.append(records)
        return front, front_report

    monkeypatch.setitem(sys.modules, "ffba.initialization.feedforward", SimpleNamespace(load_model=load_model))
    monkeypatch.setattr(initialization, "_lens_sequence", sequence)
    monkeypatch.setattr(initialization.torch.cuda, "empty_cache", lambda: None)
    _, report = initialize_dataset(prepared, output, low_size=28, initialization_strategy="front_only", initial_rig_path=rig_path)
    assert len(loads) == len(sequences) == 1
    assert {(r["lens_index"], r["view_name"]) for r in sequences[0]} == {(0, "center")}
    assert not report["front_sequence_cache_reused"]


@pytest.mark.parametrize("matrix,evidence,message", [
    (np.eye(3).tolist(), "test", "4x4"),
    ((np.eye(4) * 2).tolist(), "test", "proper rotation"),
    (np.diag([-1, 1, 1, 1]).tolist(), "test", "proper rotation"),
    ([[1, 0, 0, float("nan")], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], "test", "finite"),
    (np.eye(4).tolist(), "", "nonempty evidence"),
    (np.eye(4).tolist(), {}, "nonempty evidence"),
])
def test_initial_rig_rejects_invalid_geometry_and_missing_evidence(tmp_path, matrix, evidence, message):
    path = tmp_path / "rig.json"
    path.write_text(json.dumps({"back_from_rig": matrix, "evidence": evidence}))
    with pytest.raises(ValueError, match=message):
        _load_initial_rig(path)


def test_dual_sequence_reuses_exact_legacy_initialization_protocol(tmp_path):
    prepared, output, manifest, *_ = front_only_fixture(tmp_path)
    legacy_config = {"prepared_fingerprint": manifest["fingerprint"], "low_size": 28, "subset_size": 120,
                     "overlap": 5, "splitting_type": "interleave", "sequence_order": "temporal", "back_view": "center",
                     "captures": [0, 1, 2], "bridge_batches": 3, "bridge_captures": 8,
                     "pixel_convention": "colmap_half_pi3_integer", "version": 3, "bridge_pose_conditioning": False}
    fingerprint = hashlib.sha256(json.dumps(legacy_config, sort_keys=True).encode()).hexdigest()
    (output / "initialization_configuration.json").write_text(json.dumps({"fingerprint": fingerprint, "configuration": legacy_config}))
    np.savez_compressed(output / "rig_initialization.npz", legacy_marker=np.asarray(1))
    (output / "initialization_report.json").write_text(json.dumps({"legacy_cache": True}))
    result, report = initialize_dataset(prepared, output, low_size=28)
    assert result["legacy_marker"] == 1 and report == {"legacy_cache": True}
    assert json.loads((output / "initialization_configuration.json").read_text())["configuration"] == legacy_config


@pytest.mark.parametrize("strategy,path", [("front_only", ""), ("dual_sequence", "rig.json"), ("unknown", "")])
def test_initialization_rejects_ambiguous_strategy_and_rig_arguments(tmp_path, strategy, path):
    with pytest.raises(ValueError, match="initialization_strategy|requires initial_rig_path"):
        initialize_dataset(tmp_path, tmp_path, initialization_strategy=strategy, initial_rig_path=path)
