"""Mask and capture identity contracts that prevent false rig support."""

import sys
from pathlib import Path

import numpy as np
import pytest

from ffba.dualfisheye.geometry import VIEW_NAMES, expand_rig_poses
from ffba.dualfisheye.matching import build_candidate_pairs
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
