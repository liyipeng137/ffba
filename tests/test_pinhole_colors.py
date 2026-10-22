"""Final pinhole triangulation reads RGB without changing geometric results."""

from copy import deepcopy
from itertools import combinations
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from ffba.config import flatten, load_config, parse_args
from ffba.reconstruction.tracks import triangulate_from_seed_reconstruction


pycolmap = pytest.importorskip("pycolmap")
RGB = np.array([20, 100, 180], dtype=np.uint8)


@pytest.fixture
def colored_scene(tmp_path, monkeypatch):
    """Four posed views with real native correspondences and nested RGB names."""
    options_type = pycolmap.IncrementalPipelineOptions

    def cpu_options():
        options = options_type()
        options.num_threads = 1
        options.random_seed = 0
        return options

    monkeypatch.setattr(pycolmap, "IncrementalPipelineOptions", cpu_options)
    model = pycolmap.Reconstruction()
    model.add_camera_with_trivial_rig(pycolmap.Camera(
        camera_id=1, model="SIMPLE_PINHOLE", width=640, height=480,
        params=[400., 320., 240.],
    ))
    xyz = np.random.default_rng(3).uniform([-.5, -.5, 4.], [.5, .5, 6.], (40, 3))
    image_dir = tmp_path / "actual_work_images"
    for image_id in range(1, 5):
        name = f"nested set/camera_{image_id}.png"
        model.add_image_with_trivial_frame(
            pycolmap.Image(image_id=image_id, camera_id=1, name=name),
            pycolmap.Rigid3d(pycolmap.Rotation3d(), [-.3 * (image_id - 1), 0., 0.]),
        )
        image = model.images[image_id]
        local = np.c_[xyz, np.ones(len(xyz))] @ image.cam_from_world().matrix().T
        xy = local[:, :2] / local[:, 2:] * 400. + [320., 240.]
        for coordinate in xy:
            image.points2D.append(pycolmap.Point2D(coordinate))
        path = image_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (640, 480), tuple(RGB.tolist())).save(path)
    for point_index, point in enumerate(xyz):
        track = pycolmap.Track()
        for image_id in range(1, 5):
            track.add_element(image_id, point_index)
        model.add_point3D(point, track, np.array([9, 8, 7], dtype=np.uint8))

    database_path = tmp_path / "matched.db"
    database = pycolmap.Database.open(str(database_path))
    try:
        for camera in model.cameras.values():
            database.write_camera(camera, use_camera_id=True)
        for rig in model.rigs.values():
            database.write_rig(rig, use_rig_id=True)
        for frame in model.frames.values():
            database.write_frame(frame, use_frame_id=True)
        for image in model.images.values():
            database.write_image(image, use_image_id=True)
            database.write_keypoints(image.image_id, np.array(
                [point.xy for point in image.points2D], dtype=np.float32,
            ))
        matches = np.c_[np.arange(40), np.arange(40)].astype(np.uint32)
        for left, right in combinations(range(1, 5), 2):
            geometry = pycolmap.TwoViewGeometry()
            geometry.config = pycolmap.TwoViewGeometryConfiguration.CALIBRATED
            geometry.inlier_matches = matches
            database.write_matches(left, right, matches)
            database.write_two_view_geometry(left, right, geometry)
    finally:
        database.close()
    return SimpleNamespace(
        model=model, database_path=database_path, image_dir=image_dir,
        args=SimpleNamespace(tri_min_angle=1., tri_create_max_angle_error=.5),
    )


def _snapshot(model, *, include_colors=False):
    result = {
        "cameras": {key: (value.model, value.width, value.height, value.params.copy())
                    for key, value in model.cameras.items()},
        "images": {key: (value.name, value.camera_id, value.frame_id,
                         value.cam_from_world().params.copy(),
                         np.array([point.xy for point in value.points2D]),
                         np.array([point.point3D_id for point in value.points2D]))
                   for key, value in model.images.items()},
        # Filters may refresh the cached reprojection error while keeping the
        # geometry and observation identity unchanged.
        "points": {key: (value.xyz.copy(),
                         np.array([(element.image_id, element.point2D_idx)
                                   for element in value.track.elements]))
                   for key, value in model.points3D.items()},
    }
    if include_colors:
        result["colors"] = {key: (value.color.copy(),)
                            for key, value in model.points3D.items()}
    return result


def _assert_same_snapshot(actual, expected):
    assert actual.keys() == expected.keys()
    for category in expected:
        assert actual[category].keys() == expected[category].keys()
        for key in expected[category]:
            for value, wanted in zip(actual[category][key], expected[category][key], strict=True):
                np.testing.assert_array_equal(value, wanted)


def _assert_colors(model, expected):
    assert model.num_points3D() > 0
    for point in model.points3D.values():
        np.testing.assert_array_equal(point.color, expected)


def test_native_final_rgb_only_changes_colors_and_survives_exports(colored_scene, tmp_path):
    scene = colored_scene
    initial = _snapshot(scene.model, include_colors=True)
    uncolored = triangulate_from_seed_reconstruction(
        pycolmap, scene.model, scene.database_path, tmp_path / "uncolored", scene.args,
    )
    colored = triangulate_from_seed_reconstruction(
        pycolmap, scene.model, scene.database_path, tmp_path / "colored", scene.args,
        image_path=scene.image_dir,
    )
    assert colored.num_points3D() == uncolored.num_points3D() == 40
    assert colored.compute_num_observations() == 160
    assert colored.is_valid() and uncolored.is_valid()
    _assert_colors(uncolored, np.zeros(3, dtype=np.uint8))
    _assert_colors(colored, RGB)
    _assert_same_snapshot(_snapshot(colored), _snapshot(uncolored))
    _assert_same_snapshot(_snapshot(scene.model, include_colors=True), initial)

    output = tmp_path / "final_model"
    output.mkdir()
    colored.write(str(output))
    loaded = pycolmap.Reconstruction(str(output))
    _assert_same_snapshot(
        _snapshot(loaded, include_colors=True), _snapshot(colored, include_colors=True),
    )
    # Inspect the actual exported point cloud, not just the in-memory model.
    ply_path = tmp_path / "final.ply"
    colored.export_PLY(str(ply_path))
    ply_model = pycolmap.Reconstruction()
    ply_model.import_PLY(str(ply_path))
    assert ply_model.num_points3D() == 40
    _assert_colors(ply_model, RGB)


@pytest.mark.parametrize("problem", ["missing", "wrong_grid", "unsafe_name"])
def test_color_input_preflight_rejects_invalid_work_images_before_triangulation(
    colored_scene, tmp_path, monkeypatch, problem,
):
    scene = colored_scene
    seed = deepcopy(scene.model)
    first = seed.images[1]
    if problem == "missing":
        (scene.image_dir / first.name).unlink()
        expected_error = FileNotFoundError
    elif problem == "wrong_grid":
        Image.new("RGB", (320, 240), tuple(RGB.tolist())).save(scene.image_dir / first.name)
        expected_error = ValueError
    else:
        first.name = "../outside.png"
        expected_error = ValueError

    def forbidden_native_call(*args, **kwargs):
        pytest.fail("Invalid RGB input reached native triangulation")

    monkeypatch.setattr(pycolmap, "triangulate_points", forbidden_native_call)
    with pytest.raises(expected_error):
        triangulate_from_seed_reconstruction(
            pycolmap, seed, scene.database_path, tmp_path / "never_created", scene.args,
            image_path=scene.image_dir,
        )


@pytest.mark.parametrize("enabled", [False, True])
def test_color_config_default_and_override_reach_refinement(tmp_path, enabled):
    from ffba.refinement_config import GluemapSpvRefineConfig, _make_refine_args

    assert flatten(load_config())["final_extract_colors"] is True
    assert GluemapSpvRefineConfig().final_extract_colors is True
    override = tmp_path / "colors.yaml"
    override.write_text(f"refinement:\n  final_extract_colors: {str(enabled).lower()}\n")
    args = parse_args([
        "--dataset", "images", "--output_dir", "out", "--config", str(override),
    ])
    assert args.final_extract_colors is enabled
    config = GluemapSpvRefineConfig.from_namespace(args)
    assert config.final_extract_colors is enabled
    assert _make_refine_args(config).final_extract_colors is enabled


@pytest.mark.parametrize("value", ['"true"', '"false"', "1", "null"])
def test_color_config_requires_real_boolean(tmp_path, value):
    override = tmp_path / "invalid_colors.yaml"
    override.write_text(f"refinement:\n  final_extract_colors: {value}\n")
    with pytest.raises(ValueError):
        load_config(override)


@pytest.mark.parametrize("enabled", [False, True])
def test_refinement_reads_colors_only_in_last_round_and_retains_them(
    colored_scene, tmp_path, monkeypatch, enabled,
):
    """Real triangulation, SelectTrack and filtering surround a CPU identity BA."""
    from ffba.runtime import _ensure_gluemap_imports

    _ensure_gluemap_imports()
    from ffba.reconstruction.refinement import run_merg3r_augmented_refinement_loop
    from ffba.refinement_config import GluemapSpvRefineConfig, _make_refine_args
    import ffba.reconstruction.tracks as tracks
    import gluemap.estimators.bae_solver as solver

    scene = colored_scene
    config = GluemapSpvRefineConfig(device="cpu", final_extract_colors=enabled)
    args = _make_refine_args(config)
    args.num_refinement_iterations = 3
    args.tri_create_max_angle_error = .5
    args.debug_print = False
    paths = []
    original_triangulate = tracks.triangulate_from_seed_reconstruction

    def capture_triangulation(*args, **kwargs):
        paths.append(kwargs.get("image_path"))
        return original_triangulate(*args, **kwargs)

    monkeypatch.setattr(tracks, "triangulate_from_seed_reconstruction", capture_triangulation)
    solved = []

    def identity_ba(reconstruction, virtual, negative, **kwargs):
        expected = RGB if enabled and len(solved) == 2 else np.zeros(3, dtype=np.uint8)
        _assert_colors(reconstruction, expected)
        solved.append(_snapshot(reconstruction, include_colors=True))
        return reconstruction, virtual, {"test_solver": "CPU identity"}

    monkeypatch.setattr(solver, "bundle_adjustment_bae", identity_ba)
    image_names = [scene.model.images[index].name for index in range(1, 5)]
    extrinsic = np.stack([
        scene.model.images[index].cam_from_world().matrix() for index in range(1, 5)
    ])
    features = [{"keypoints": np.array([point.xy for point in scene.model.images[index].points2D])}
                for index in range(1, 5)]
    output_dir = tmp_path / "refinement"
    output_dir.mkdir()
    result, virtual, stats = run_merg3r_augmented_refinement_loop(
        args, pycolmap, output_dir, image_names, (480, 640), "SIMPLE_PINHOLE",
        extrinsic, [scene.model.cameras[1].calibration_matrix()[None]],
        {index: 0 for index in range(4)}, {}, features, scene.database_path,
        image_dir=scene.image_dir,
    )
    assert paths == [None, None, scene.image_dir if enabled else None]
    assert len(solved) == 3 and virtual is None
    assert len(stats["iterations"]) == 3
    assert all(item["select_tracks"]["enabled"] for item in stats["iterations"])
    assert stats["iterations"][-1]["bundle_adjustment"]["post_ba_filter_ran"]
    assert stats["final_point_filter"]["triangulation_angle"]["enabled"]
    _assert_colors(result, RGB if enabled else np.zeros(3, dtype=np.uint8))
    _assert_same_snapshot(_snapshot(result, include_colors=True), solved[-1])
    assert result.is_valid()
