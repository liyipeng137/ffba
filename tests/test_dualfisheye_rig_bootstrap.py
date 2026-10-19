import json
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ffba.dualfisheye import rig_bootstrap
from ffba.dualfisheye.rig_bootstrap import (
    BootstrapOptions,
    bootstrap_initial_rig,
    estimate_shared_rotation,
    rotation_delta_degrees,
)


def bearing_fixture(outliers=15, captures=8, points=40):
    rng = np.random.default_rng(51)
    rotation = Rotation.from_euler("xyz", [12, 171, -7], degrees=True).as_matrix()
    first = rng.normal(size=(captures * (points + outliers), 3))
    first /= np.linalg.norm(first, axis=1, keepdims=True)
    second = first @ rotation.T + rng.normal(scale=0.0005, size=first.shape)
    ids = np.repeat(np.arange(captures), points + outliers)
    for capture in range(captures):
        start = capture * (points + outliers) + points
        second[start:start + outliers] = rng.normal(size=(outliers, 3))
    second /= np.linalg.norm(second, axis=1, keepdims=True)
    return first, second, ids, rotation


def fast_options(**kwargs):
    return replace(BootstrapOptions(), ransac_iterations=120, **kwargs)


def test_rotation_recovers_proper_nontrivial_transform_with_outliers_at_multiple_times():
    first, second, ids, expected = bearing_fixture()
    rotation, inliers, errors, report = estimate_shared_rotation(first, second, ids, range(8), fast_options())
    assert report["status"] == "accepted" and report["supported_captures"] == 8
    assert inliers.sum() >= 320 and np.linalg.det(rotation) == pytest.approx(1)
    assert rotation_delta_degrees(rotation, expected) < 0.02
    assert np.median(errors[inliers]) < 0.1


def test_rotation_rejects_a_single_direction_even_with_many_consistent_matches():
    first, second, ids, expected = bearing_fixture(outliers=0)
    first[:] = [0, 0, 1]
    second[:] = first @ expected.T
    rotation, _, _, report = estimate_shared_rotation(first, second, ids, range(8), fast_options())
    assert rotation is None and report["status"] == "insufficient_support"
    assert "nondegenerate" in report["failures"][0]


def test_rotation_rejects_support_confined_to_a_narrow_bearing_cluster():
    rng = np.random.default_rng(7)
    first = rng.normal(scale=0.05, size=(320, 3)) + [0, 0, 1]
    first /= np.linalg.norm(first, axis=1, keepdims=True)
    expected = Rotation.from_euler("xyz", [12, 171, -7], degrees=True).as_matrix()
    second = first @ expected.T
    _, _, _, report = estimate_shared_rotation(first, second, np.repeat(range(8), 40), range(8), fast_options())
    assert report["status"] == "insufficient_support"
    assert "inliers concentrated in one bearing direction" in report["failures"]


def test_competing_rotations_across_half_the_times_cannot_pass_global_consensus():
    first, second, ids, expected = bearing_fixture(outliers=0)
    different = Rotation.from_euler("x", 12, degrees=True).as_matrix() @ expected
    second[ids >= 4] = first[ids >= 4] @ different.T
    _, _, _, report = estimate_shared_rotation(first, second, ids, range(8), fast_options())
    assert report["status"] == "insufficient_support"
    assert report["supported_captures"] <= 4
    assert "insufficient consistent support across synchronized times" in report["failures"]


def test_rotation_rejects_large_angular_residual_even_with_enough_ransac_inliers():
    first, second, ids, _ = bearing_fixture(outliers=0)
    rng = np.random.default_rng(6)
    second += rng.normal(scale=0.014, size=second.shape)
    second /= np.linalg.norm(second, axis=1, keepdims=True)
    _, _, _, report = estimate_shared_rotation(first, second, ids, range(8), fast_options())
    assert report["status"] == "insufficient_support"
    assert any("angular residual" in failure for failure in report["failures"])


def test_bootstrap_caches_rotation_and_binds_preparation_capture_schedule_and_protocol(tmp_path, monkeypatch):
    prepared, output = tmp_path / "prepared", tmp_path / "bootstrap"
    prepared.mkdir()
    manifest_path = prepared / "prepared_manifest.json"
    manifest_path.write_text(json.dumps({"fingerprint": "prepared-a"}))
    first, second, ids, expected = bearing_fixture()
    calls = []

    def collect(_prepared, _manifest, captures, _options):
        calls.append(captures)
        return {"camera1_bearings": first, "camera2_bearings": second, "capture_indices": ids}, {"raw_matches": len(ids)}

    monkeypatch.setattr(rig_bootstrap, "_collect_bearings", collect)
    options = fast_options()
    matrix, source = bootstrap_initial_rig(prepared, output, range(8), options)
    assert len(calls) == 1 and source["method"] == "sift_shared_rotation_zero_translation"
    assert rotation_delta_degrees(matrix[:3, :3], expected) < 0.02
    np.testing.assert_array_equal(matrix[:3, 3], np.zeros(3))
    cached, cached_source = bootstrap_initial_rig(prepared, output, range(8), options)
    np.testing.assert_array_equal(cached, matrix)
    assert cached_source == source and len(calls) == 1
    for captures, new_options in [(range(7), options), (range(8), replace(options, nfeatures=2048))]:
        with pytest.raises(ValueError, match="cache differs"):
            bootstrap_initial_rig(prepared, output, captures, new_options)
    manifest_path.write_text(json.dumps({"fingerprint": "prepared-b"}))
    with pytest.raises(ValueError, match="cache differs"):
        bootstrap_initial_rig(prepared, output, range(8), options)
    assert len(calls) == 1


def test_failed_bootstrap_persists_diagnostics_and_never_guesses_nominal_rotation(tmp_path, monkeypatch):
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    (prepared / "prepared_manifest.json").write_text(json.dumps({"fingerprint": "empty-scene"}))
    calls = []

    def collect(*args):
        calls.append(1)
        return {"camera1_bearings": np.empty((0, 3)), "camera2_bearings": np.empty((0, 3)),
                "capture_indices": np.empty(0, dtype=int)}, {}

    monkeypatch.setattr(rig_bootstrap, "_collect_bearings", collect)
    output = tmp_path / "bootstrap"
    for _ in range(2):
        with pytest.raises(ValueError, match="insufficient support.*provide dualfisheye.initial_rig_path"):
            bootstrap_initial_rig(prepared, output, range(3), fast_options())
    report = json.loads((output / "rig_bootstrap.json").read_text())
    assert report["quality"]["status"] == "insufficient_support"
    assert len(calls) == 1 and (output / "matched_bearings.npz").is_file()


@pytest.mark.parametrize("first,second", [(np.zeros((4, 3)), np.ones((4, 3))),
                                         (np.full((4, 3), np.nan), np.ones((4, 3)))])
def test_rotation_rejects_invalid_bearings(first, second):
    with pytest.raises(ValueError, match="finite|nonzero"):
        estimate_shared_rotation(first, second, np.arange(4), range(4), fast_options())
