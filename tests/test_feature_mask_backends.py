"""CPU contracts for ordered feature masks and empty-image identities."""

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import ClassVar

import cv2
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ffba.matching import loma, vggsfm


def mask_files(tmp_path, masks):
    paths = []
    for index, mask in enumerate(masks):
        path = tmp_path / f"mask_{index}.png"
        assert cv2.imwrite(str(path), np.asarray(mask, np.uint8))
        paths.append(path)
    return paths


class MaskLoMaBackend:
    metadata: ClassVar[dict] = {"architecture": "CPU fake"}

    def __init__(self):
        self.extracted, self.matched = [], []

    def synchronize(self):
        pass

    def extract(self, path):
        index = int(Path(path).stem)
        self.extracted.append(index)
        points = np.empty((0, 2), np.float32) if index == 2 else np.array([[.5, .5], [2.5, 1.5]], np.float32)
        return {"keypoints": points, "normalized": torch.zeros((1, len(points), 2)),
                "descriptors": torch.ones((1, len(points), 4)), "image_size_hw": (4, 4)}

    def extract_batched(self, paths, *_args):
        for local in reversed(range(len(paths))):
            yield local, self.extract(paths[local])

    def match(self, first, second):
        assert len(first["keypoints"]) and len(second["keypoints"])
        self.matched.append((len(first["keypoints"]), len(second["keypoints"])))
        indices = np.arange(min(len(first["keypoints"]), len(second["keypoints"])), dtype=np.uint32)
        return np.column_stack((indices, indices)), np.ones(len(indices))


def prior(backend, **kwargs):
    return loma.run_loma_prior([f"{i}.png" for i in range(4)], (4, 4), [np.eye(3)] * 4,
                               [{"pair": [i, j], "sift_support": "untried"} for i, j in ((0, 1), (1, 2), (1, 3))],
                               device="cpu", backend=backend, **kwargs)


def test_loma_masks_keep_empty_slots_and_skip_only_backend_empty_pairs(tmp_path, monkeypatch):
    valid = np.full((4, 4), 255, np.uint8)
    blocked = valid.copy()
    blocked[0, 0] = 0
    paths = mask_files(tmp_path, [np.zeros((4, 4)), blocked, valid, valid])
    backend = MaskLoMaBackend()

    def geometry(_pair, _first, _second, matches, *_args):
        import pycolmap
        output = pycolmap.TwoViewGeometry()
        output.inlier_matches = matches
        return output, 0.

    monkeypatch.setattr(loma, "_verify_pair", geometry)
    result = prior(backend, feature_masks=paths)
    assert sorted(backend.extracted) == [1, 2, 3]
    assert backend.matched == [(1, 2)]
    assert [len(points) for points in result.keypoints] == [0, 1, 0, 2]
    assert result.pair_records[0]["skip_reason"] == "empty_valid_region"
    assert result.pair_records[1]["skip_reason"] == "no_detected_features"
    assert result.pair_records[2]["executed"]
    assert result.stats["feature_masks"]["image_statuses"] == ["empty_valid_region", "matched", "no_detected_features", "matched"]
    assert result.stats["observations_per_image"] == [0, 1, 0, 1]
    # The zero-feature SIFT/LoMa image is not deleted from the shared identity space.
    assert len(result.keypoints) == 4


def test_loma_full_empty_masks_need_no_model_or_extraction(tmp_path, monkeypatch):
    paths = mask_files(tmp_path, [np.zeros((4, 4))] * 4)
    monkeypatch.setattr(loma, "LoMaBackend", lambda *a, **k: pytest.fail("must not load LoMa"))
    result = prior(None, feature_masks=paths)
    assert len(result.keypoints) == 4 and not any(map(len, result.keypoints))
    assert result.stats["model"]["loaded"] is False
    assert result.stats["feature_masks"]["skipped_pair_count"] == 3
    assert not result.geometries


def test_loma_alias_conflict_and_no_mask_regression(tmp_path):
    with pytest.raises(ValueError, match="not both"):
        prior(MaskLoMaBackend(), feature_masks=[], mask_paths=[])
    backend = MaskLoMaBackend()
    result = prior(backend)
    assert backend.extracted == [0, 1, 2, 3]
    assert [len(points) for points in result.keypoints] == [2, 2, 0, 2]
    assert result.stats["feature_masks"]["enabled"] is False
    paths = mask_files(tmp_path, [np.zeros((4, 4))] * 4)
    assert not any(map(len, prior(MaskLoMaBackend(), mask_paths=paths).keypoints))


def test_loma_distinguishes_detected_but_unverified_observations():
    backend = MaskLoMaBackend()
    backend.match = lambda *_args: (np.empty((0, 2), np.uint32), np.empty(0))
    result = prior(backend)
    assert result.stats["feature_masks"]["image_statuses"] == [
        "no_verified_observations", "no_verified_observations", "no_detected_features", "no_verified_observations"]


class FakeALIKED:
    instances: ClassVar[list] = []

    def __init__(self, max_num_keypoints, **_kwargs):
        self.limit, self.calls = max_num_keypoints, 0
        self.instances.append(self)

    def eval(self):
        return self

    def to(self, *_args):
        return self

    def extract_dense_map(self, image):
        scores = torch.zeros((1, 1, *image.shape[-2:]))
        scores[0, 0, 1, 1] = .99
        scores[0, 0, 3, 3] = .8
        return torch.zeros_like(scores), scores

    def extract(self, image):
        self.calls += 1
        _, scores = self.extract_dense_map(image)
        flat = scores.flatten()
        selected = torch.topk(flat, self.limit).indices
        selected = selected[flat[selected] > 0]
        w = image.shape[-1]
        points = torch.stack((selected % w, selected // w), dim=-1).float()
        return {"keypoints": points[None]}


def test_vggsfm_masks_aliked_before_budget_and_handles_tracker_coordinate_change(tmp_path, monkeypatch):
    import ffba.runtime
    monkeypatch.setattr(ffba.runtime, "_ensure_gluemap_imports", lambda: None)
    monkeypatch.setitem(sys.modules, "lightglue", SimpleNamespace(ALIKED=FakeALIKED))
    valid = np.zeros((4, 4), np.uint8)
    valid[1:, 1:] = 255
    paths = mask_files(tmp_path, [valid, np.zeros((4, 4))])
    args = SimpleNamespace(device="cpu", vggsfm_query_points=1, aliked_detection_threshold=.2)
    images = torch.zeros((2, 3, 8, 8))
    changes = np.tile([2, 2, 1, 1], (2, 1))
    points, stats = vggsfm.build_vggsfm_query_points(args, images, tracker_image_changes=changes,
                                                   feature_masks=paths, work_image_size_hw=(4, 4))
    np.testing.assert_array_equal(points[0], [[3, 3]])
    assert len(points[1]) == 0 and FakeALIKED.instances[-1].calls == 1
    assert stats["empty_valid_region_indices"] == [1]
    baseline, _ = vggsfm.build_vggsfm_query_points(args, images)
    np.testing.assert_array_equal(baseline[0], [[1, 1]])


def test_vggsfm_all_empty_masks_skip_both_models_and_return_complete_reporting(tmp_path, monkeypatch):
    import ffba.runtime
    monkeypatch.setattr(ffba.runtime, "_ensure_gluemap_imports", lambda: pytest.fail("must not import tracker"))
    masks = mask_files(tmp_path, [np.zeros((4, 4))] * 2)
    args = SimpleNamespace(path_tracker="unused", device="cpu", vggsfm_group_batch_size=1,
                           neighbors_per_center=1, group_strategy="pose", vggsfm_query_points=12)
    tracks, stats = vggsfm.run_vggsfm_prior_tracks(args, torch.zeros((2, 3, 4, 4)), None, [], {},
                                                np.repeat(np.eye(4)[None], 2, 0), ["0.png", "1.png"],
                                                groups=[[0, 1]], group_stats={}, feature_masks=masks)
    assert tracks == [] and stats["batching"]["num_forward_calls"] == 0
    assert stats["precompute_fmaps"]["storage_dtype"] == "none"
    assert stats["precompute_fmaps"]["resident_on_tracker_device"] is False


@pytest.mark.parametrize("all_empty", [False, True])
@pytest.mark.parametrize("direct", [False, True])
def test_sift_masks_preserve_database_ids_and_skip_empty_features(tmp_path, monkeypatch, all_empty, direct):
    import pycolmap

    from ffba.runtime import _ensure_gluemap_imports
    _ensure_gluemap_imports()
    from gluemap.utils import colmap

    from ffba.reconstruction.database import prepare_sift_database_for_refine

    images = tmp_path / "images"
    images.mkdir()
    names = [f"frame_{i:06d}.png" for i in range(4)]
    for name in names:
        assert cv2.imwrite(str(images / name), np.zeros((16, 16, 3), np.uint8))
    paths = mask_files(tmp_path, [np.zeros((16, 16)) if all_empty or i == 0 else np.full((16, 16), 255)
                                  for i in range(4)])
    direct_root = tmp_path / "feature_masks"
    if direct:
        direct_root.mkdir()
        for name, path in zip(names, paths, strict=True):
            path.rename(direct_root / (name + ".png"))
        paths = [direct_root / (name + ".png") for name in names]
    extracted, matched = [], []

    def extract(database_path, image_path, image_names, camera_mode, reader, **_kwargs):
        extracted.extend(image_names)
        if direct:
            assert Path(reader.mask_path) == direct_root
        database = pycolmap.Database.open(str(database_path))
        try:
            for name in image_names:
                mask = cv2.imread(str(Path(reader.mask_path) / (name + ".png")), 0)
                assert mask.shape == (16, 16) and mask.any()
                image_id = database.read_image_with_name(name).image_id
                count = 0 if name == names[2] else 2
                database.write_keypoints(image_id, np.full((count, 6), 1.5, np.float32))
                database.write_descriptors(image_id, pycolmap.FeatureDescriptors(
                    type=pycolmap.FeatureExtractorType.SIFT, data=np.ones((count, 128), np.uint8)))
        finally:
            database.close()

    def match(**kwargs):
        pairs = Path(kwargs["pairing_options"].match_list_path).read_text().splitlines()
        matched.extend(pairs)

    monkeypatch.setattr(colmap.pycolmap, "extract_features", extract)
    monkeypatch.setattr(colmap.pycolmap, "match_image_pairs", match)
    pairs = np.asarray([[0, 1], [1, 2], [1, 3], [2, 3]])
    features, stats = prepare_sift_database_for_refine(SimpleNamespace(device="cpu"), tmp_path, tmp_path,
                                                       names, pairs, "SIMPLE_PINHOLE", {i: 0 for i in range(4)},
                                                       feature_masks=paths)
    expected = [0, 0, 0, 0] if all_empty else [0, 2, 0, 2]
    assert [len(feature["keypoints"]) for feature in features] == expected
    assert stats["zero_feature_indices"] == [i for i, count in enumerate(expected) if count == 0]
    assert extracted == ([] if all_empty else names[1:])
    assert matched == ([] if all_empty else [f"{names[1]} {names[3]}"])
    database = pycolmap.Database.open(str(tmp_path / "database_sift.db"))
    try:
        assert [database.read_image_with_name(name).image_id for name in names] == [1, 2, 3, 4]
        assert database.num_images() == 4
    finally:
        database.close()


class FakeTracker(torch.nn.Module):
    instances: ClassVar[list] = []

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.fmap_images, self.calls = [], []
        self.instances.append(self)

    def load_state_dict(self, *_args, **_kwargs):
        pass

    def process_images_to_fmaps(self, images):
        self.fmap_images.extend(images[:, 0, 0, 0].int().tolist())
        return images[:, :1]

    def forward(self, images, query, fmaps, **_kwargs):
        identities = fmaps[:, :, 0, 0, 0].int().tolist()
        self.calls.extend(identities)
        batch, views = fmaps.shape[:2]
        tracks = query[:, None].repeat(1, views, 1, 1)
        # Query/track coordinates are on an 8-square tracker; work coordinates
        # use x=(tracker_x-1)/2, so the first point drifts into blocked (0,0).
        for group in range(batch):
            for view in range(1, views):
                if identities[group][view] == 2:
                    tracks[group, view, 0] = torch.tensor([1., 1.])
        visible = torch.ones((batch, views, query.shape[1]))
        return tracks, None, visible, visible


def test_vggsfm_filters_tracked_neighbors_keeps_zero_query_neighbors_and_compacts_fmaps(tmp_path, monkeypatch):
    import ffba.runtime
    monkeypatch.setattr(ffba.runtime, "_ensure_gluemap_imports", lambda: None)
    monkeypatch.setattr(vggsfm.torch, "load", lambda *_a, **_k: {})
    module = ModuleType("vggsfm.vggsfm_tracker")
    module.TrackerPredictor = FakeTracker
    monkeypatch.setitem(sys.modules, "vggsfm.vggsfm_tracker", module)
    valid = np.full((4, 4), 255, np.uint8)
    restricted = valid.copy()
    restricted[0, 0] = 0
    masks = mask_files(tmp_path, [restricted, np.zeros((4, 4)), restricted, valid])
    images = torch.stack([torch.full((3, 4, 4), float(i)) for i in range(4)])
    tracker_images = torch.stack([torch.full((3, 8, 8), float(i)) for i in range(4)])
    changes = np.tile([2, 2, 1, 1], (4, 1))
    monkeypatch.setattr(vggsfm, "prepare_vggsfm_tracker_images", lambda *_a: (tracker_images, changes, {}))

    def queries(*_args, **kwargs):
        assert kwargs["feature_masks"] == masks
        # The first image's second query is deliberately invalid, exercising
        # the final center gate independently of detector-side query filtering.
        return [np.array([[3., 3.], [1., 1.]]), np.empty((0, 2)), np.array([[3., 3.]]), np.empty((0, 2))], {}

    monkeypatch.setattr(vggsfm, "build_vggsfm_query_points", queries)
    args = SimpleNamespace(path_tracker="unused", device="cpu", vggsfm_group_batch_size=2,
                           neighbors_per_center=3, group_strategy="pose", vggsfm_query_points=4,
                           vggsfm_fine_tracking=False, vggsfm_vis_threshold=.5, vggsfm_score_threshold=.5,
                           pair_pose_rotation_threshold=None, debug_print=False)
    groups = [[0, 1, 2, 3], [1, 0, 2], [2, 0, 3], [3, 0, 2]]
    tracks, stats = vggsfm.run_vggsfm_prior_tracks(args, images, None, [], {"image_size_hw": (4, 4)}, np.repeat(np.eye(4)[None], 4, 0),
                                                [f"{i}.png" for i in range(4)], groups=groups, group_stats={},
                                                feature_masks=masks)
    tracker = FakeTracker.instances[-1]
    assert tracker.fmap_images == [0, 2, 3] and not any(1 in group for group in tracker.calls)
    assert stats["precompute_fmaps"]["image_indices"] == [0, 2, 3]
    assert 3 in stats["batching"]["zero_query_centers"]
    assert any(any(image == 3 for image, _xy in track) for track in tracks)
    assert stats["feature_masks"]["image_statuses"][1] == "empty_valid_region"
    assert stats["feature_masks"]["image_statuses"][3] == "matched"  # no own query, valid neighbor observations
    for track in tracks:
        assert len(track) >= 2 and all(image != 1 for image, _xy in track)
        for image, xy in track:
            if image in (0, 2):
                assert not np.array_equal(xy, [0, 0])
