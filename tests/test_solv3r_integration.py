"""Pose-only SOLV3R states must keep the existing matching and shared-camera contracts."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.parametrize("provider", ["vggsfm", "loma"], ids=["standard", "lite"])
def test_diagnostic_depth_does_not_enable_depth_matching(tmp_path, monkeypatch, provider):
    """Run real candidate/group scheduling, stopping at the learned matcher boundary."""
    torch = pytest.importorskip("torch")
    from ffba import refinement
    from ffba.matching import loma
    from ffba.refinement_config import GluemapSpvRefineConfig

    diagnostic = tmp_path / "solv3r_diagnostics" / "depth_npy"
    diagnostic.mkdir(parents=True)
    # A consumer accidentally loading the diagnostics instead of raw_depth must fail.
    (diagnostic / "frame_000000.npy").write_text("Diagnostic output is not a reconstruction input")
    source_names = ["room_a/same.jpg", "room_b/same.jpg", "tail/frame_00459.jpg"]
    intrinsic = np.array([[20., 0., 14.], [0., 20., 14.], [0., 0., 1.]])
    state = SimpleNamespace(
        high_images=torch.zeros(3, 3, 28, 28), high_image_size_hw=(28, 28),
        low_image_size_hw=(14, 14), low_image_names=source_names.copy(), high_image_names=source_names.copy(),
        intrinsic_high=np.repeat(intrinsic[None], 3, 0), intrinsic_low=np.repeat(intrinsic[None], 3, 0),
        extrinsic=np.repeat(np.eye(4)[None, :3], 3, 0), pairs=np.array([[0, 1], [1, 2]]),
        raw_depth=None, raw_depth_conf=None, retrieval_sim_matrix=np.ones((3, 3)), image_pyramid=None,
        initial_geometry_source="feedforward", source_metadata={"model": "solv3r", "diagnostic_depth": str(diagnostic)},
    )
    config = GluemapSpvRefineConfig(
        prior_provider=provider, device="cpu", path_tracker="must-not-load.pt", loma_feature_cache="cpu",
        work_image_workers=1, debug_print=False, person_enabled=False, sky_enabled=False,
        vggsfm_group_strategy="projected_overlap",
    )
    monkeypatch.setattr(refinement.ref, "_ensure_gluemap_imports", lambda: None)
    monkeypatch.setattr(refinement.ref, "_lazy_import_pycolmap", lambda: None)
    monkeypatch.setattr(refinement.ref, "prepare_sift_database_for_refine",
                        lambda *_args, **_kwargs: ([{"keypoints": np.zeros((10, 2))}] * 3,
                                                   {"observations_per_image": [10, 10, 10]}))

    def sift_graph(_path, _names, pairs, _size, **_kwargs):
        return {
            "config": {"min_pair_inliers": 128, "min_grid_coverage": .2},
            "pairs": [dict(pair=list(map(int, pair)), inlier_count=10, source_grid_coverage=.1,
                           target_grid_coverage=.1, valid_schedule_edge=False) for pair in pairs],
            "valid_edges": [], "verified_pair_count": len(pairs), "valid_schedule_pair_count": 0,
        }

    monkeypatch.setattr(refinement.ref, "analyze_sift_schedule_graph", sift_graph)
    monkeypatch.setattr(refinement.ref, "build_projected_overlap_groups",
                        lambda *_a, **_k: pytest.fail("Diagnostic-only depth must not drive projected-overlap grouping"))
    monkeypatch.setattr(refinement, "export_prediction_depth_maps",
                        lambda *_a, **_k: pytest.fail("Diagnostic-only depth must not enter pred_depth export"))
    observed = {}

    class ReachedMatcher(Exception):
        pass

    def vggsfm_matcher(args, _images, _depth, _pairs, _metadata, _poses, names, *, groups, group_stats, **_kwargs):
        observed.update(strategy=args.group_strategy, names=list(names), groups=groups, group_stats=group_stats)
        raise ReachedMatcher

    def loma_matcher(paths, image_size, intrinsics, pairs, **_kwargs):
        observed.update(names=[Path(p).name for p in paths], pairs=pairs, image_size=image_size)
        np.testing.assert_array_equal(intrinsics, state.intrinsic_high)
        raise ReachedMatcher

    monkeypatch.setattr(refinement.ref, "run_vggsfm_prior_tracks", vggsfm_matcher)
    monkeypatch.setattr(loma, "run_loma_prior", loma_matcher)
    with pytest.raises(ReachedMatcher):
        refinement.run_gluemap_spv_refinement(state, tmp_path / "run", config)

    assert observed["names"] == [f"frame_{i:06d}.png" for i in range(3)]
    assert state.low_image_names == state.high_image_names == source_names
    assert state.raw_depth is None and state.raw_depth_conf is None
    if provider == "vggsfm":
        assert observed["strategy"] == "sift_pose_dino"
        assert observed["groups"]
        report = json.loads((tmp_path / "run" / "vggsfm_schedule.json").read_text())
        assert report["group_resolution"] == {
            "requested_strategy": "projected_overlap", "effective_strategy": "sift_pose_dino",
            "fallback_reason": "initial_geometry_has_no_depth",
        }
        assert report["groups"]["sift_pose_dino_base"]["strategy"] == "sift_pose_dino"
    else:
        assert observed["pairs"]
        assert not (tmp_path / "run" / "vggsfm_schedule.json").exists()


def test_pose_seed_keeps_shared_intrinsics_names_and_sparse_ids(tmp_path):
    """The real seed/serialization path keeps even a bad pose and zero initial 3D support."""
    pytest.importorskip("torch")
    pycolmap = pytest.importorskip("pycolmap")
    from ffba.runtime import _ensure_gluemap_imports

    _ensure_gluemap_imports()
    from ffba.reconstruction.bae import build_seed_reconstruction_for_ba
    from ffba.reconstruction.database import average_intrinsics_with_gluemap

    K = np.array([[80., 0., 48.], [0., 80., 32.], [0., 0., 1.]])
    repeated = np.repeat(K[None], 6, 0)
    averaged, global_K, mapping = average_intrinsics_with_gluemap(repeated, "SIMPLE_PINHOLE")
    np.testing.assert_array_equal(averaged, repeated)
    assert set(mapping.values()) == {0}
    names = ["room_a/same.jpg", "unused1.jpg", "room_b/same.jpg", "unused3.jpg", "unused4.jpg", "tail/frame_00459.jpg"]
    kept = [0, 2, 5]
    rotations = {i: np.eye(3) for i in kept}
    rotations[5] = np.diag([-1., 1., -1.])
    centers = {0: np.zeros(3), 2: np.array([.5, 0., 0.]), 5: np.array([2., 1., 0.])}
    keypoints = {i: np.array([[10., 10.], [20., 20.]]) for i in kept}
    seed = build_seed_reconstruction_for_ba(
        rotations, centers, global_K, mapping, keypoints,
        image_sizes=[(64, 96)] * 6, images_list=names, camera_model="SIMPLE_PINHOLE",
    )
    path = tmp_path / "seed"
    path.mkdir()
    seed.write(path)
    reloaded = pycolmap.Reconstruction(path)
    assert reloaded.num_reg_images() == 3 and reloaded.num_cameras() == 1
    assert reloaded.num_points3D() == 0
    assert set(reloaded.images) == {1, 3, 6}
    assert {image.camera_id for image in reloaded.images.values()} == {1}
    np.testing.assert_allclose(reloaded.cameras[1].params, [80., 48., 32.])
    for old in kept:
        image = reloaded.images[old + 1]
        assert image.name == names[old]
        assert image.frame_id == old + 1
        np.testing.assert_allclose(image.cam_from_world().matrix()[:, :3], rotations[old], atol=1e-12)
        np.testing.assert_allclose(image.projection_center(), centers[old], atol=1e-12)
