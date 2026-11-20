"""Scene-scale recovery from reciprocal camera-Z anchors and depth export."""

import json
import struct

import numpy as np
import pytest

from ffba.depth.colmap import DepthStore, depth_key, load_ff_depth, read_colmap_model
from ffba.depth.correction import run_scene_scale_correction, save_depth_three_formats


def scene(tmp_path, scales, valid_anchors=None, *, dense=False):
    model, depths = tmp_path / "sparse", tmp_path / "raw_depth" / "depth_npy"
    model.mkdir()
    depths.mkdir(parents=True)
    (model / "cameras.txt").write_text("17 SIMPLE_PINHOLE 64 64 40 32 32\n")
    coordinates = np.arange(8.5, 48.5, 4) if dense else (16.5, 24.5, 32.5, 40.5)
    pixels = np.asarray([(u, v) for v in coordinates for u in coordinates])
    z = np.full(len(pixels), 4.) if dense else np.linspace(3., 8., len(pixels))
    points = np.column_stack(((pixels[:, 0] - 32) * z / 40,
                              (pixels[:, 1] - 32) * z / 40, z))
    ids = [3_000_000_007, 7, 103, 41][:len(scales)]
    pids = [9_007_199_254_741_001 + i for i in range(len(points))]
    names, inputs, pose_lines = [], {}, []
    for index, (image_id, scale) in enumerate(zip(ids, scales, strict=True)):
        name = f"camera{index}/same frame.png"
        names.append(name)
        center = np.array([index * .03, 0., 0. if dense else index * .04])
        camera_points = points - center
        xy = camera_points[:, :2] / camera_points[:, 2, None] * 40 + 32
        depth = np.full((64, 64), 5. / scale, np.float32)
        count = len(points) if valid_anchors is None else valid_anchors[index]
        for j, (u, v) in enumerate(np.floor(xy).astype(int)):
            depth[v, u] = camera_points[j, 2] / scale if j < count else 0.

        key = depth_key(name)
        path = depths / (key + ".npy")
        path.parent.mkdir(parents=True)
        depth[0, :5] = [2048., .0001, np.nan, np.inf, -1.]
        np.save(path, depth)
        inputs[key] = depth
        pose_lines.append(f"{image_id} 1 0 0 0 {-center[0]:.17g} 0 {-center[2]:.17g} 17 {name}\n")
        pose_lines.append(" ".join(f"{u:.17g} {v:.17g} {pid}"
                                   for (u, v), pid in zip(xy, pids, strict=True)) + "\n")
    (model / "images.txt").write_text("".join(pose_lines))

    point_lines = []
    for j, (pid, point) in enumerate(zip(pids, points, strict=True)):
        track = " ".join(f"{image_id} {j}" for image_id in ids)
        x, y, z = point
        point_lines.append(f"{pid} {x:.17g} {y:.17g} {z:.17g} 255 255 255 0 {track}\n")
    (model / "points3D.txt").write_text("".join(point_lines))
    return model, depths, inputs, ids, names


def test_one_scene_scale_uses_equal_frame_weights_and_preserves_all_positive_depth(tmp_path):
    model, depths, inputs, ids, names = scene(tmp_path, [2., 8., 16., 2.], [16, 8, 1, 0])
    cameras, images, points = read_colmap_model(model)
    assert min(points) > 2**53
    output = tmp_path / "out"
    report = run_scene_scale_correction(cameras, images, points, depths, output)
    assert report["global_scale"] == pytest.approx(4.)
    assert report["per_frame_align"] is False
    assert report["scale_fit_frames"] == 2
    assert report["registered_frames"] == 4
    json.dumps(report, allow_nan=False)
    assert [frame["image_name"] for frame in report["frames"]] == names
    assert [frame["image_id"] for frame in report["frames"]] == ids

    for frame, scale, support, used in zip(report["frames"], (2., 8., 16., None),
                                          (16, 8, 1, 0), (True, True, False, False), strict=True):
        key = frame["depth_key"]
        raw = inputs[key]
        valid = np.isfinite(raw) & (raw > 0)
        expected = np.where(valid, raw * 4., 0.)
        np.testing.assert_allclose(np.load(output / "depth_npy" / (key + ".npy")),
                                   expected, rtol=1e-6)
        assert (output / "depth_u16" / (key + ".png")).is_file()
        assert (output / "depth_vis" / (key + ".png")).is_file()
        assert frame["n_candidate_anchors"] == 16
        assert frame["n_anchors"] == support
        assert frame["used_for_scale"] is used
        assert frame["applied_scale"] == report["global_scale"]
        assert frame["scale_status"] == "global"
        assert frame["applied_signed_median_rel"] == frame["signed_median_rel"]
        assert frame["applied_median_rel"] == frame["median_rel"]
        assert frame["applied_p90_rel"] == frame["p90_rel"]
        assert frame["valid_pixels"] == np.count_nonzero(valid)
        if scale is None:
            assert frame["candidate_scale"] is None
            assert frame["signed_median_rel"] is None
            assert frame["median_rel"] is None
            assert frame["p90_rel"] is None
        else:
            relative = 4. / scale - 1.
            assert frame["candidate_scale"] == pytest.approx(scale)
            assert frame["signed_median_rel"] == pytest.approx(relative)
            assert frame["median_rel"] == pytest.approx(abs(relative))
            assert frame["p90_rel"] == pytest.approx(abs(relative))


def test_optional_per_frame_alignment_keeps_global_fallback_and_raw_depth(tmp_path, capsys):
    model, depths, inputs, _, names = scene(tmp_path, [2., 8., 16., 2.], [50, 50, 7, 0], dense=True)
    output = tmp_path / "out"
    report = run_scene_scale_correction(*read_colmap_model(model), depths, output,
                                        per_frame_align=True)

    assert report["per_frame_align"] is True
    assert report["global_scale"] == pytest.approx(4.)
    assert report["scale_fit_frames"] == 2
    assert report["per_frame_policy"]["scale_bounds"] == pytest.approx([2., 8.])
    assert [frame["scale_status"] for frame in report["frames"]] == [
        "per_frame", "per_frame", "fallback_insufficient_anchors", "fallback_insufficient_anchors",
    ]
    assert [frame["candidate_scale"] for frame in report["frames"][:3]] == pytest.approx([2., 8., 16.])
    assert report["frames"][3]["candidate_scale"] is None
    assert [frame["applied_scale"] for frame in report["frames"]] == pytest.approx([2., 8., 4., 4.])
    for frame, expected_scale in zip(report["frames"], (2., 8., 4., 4.), strict=True):
        key = frame["depth_key"]
        raw = inputs[key]
        np.testing.assert_array_equal(np.load(depths / (key + ".npy")), raw)
        expected = np.where(np.isfinite(raw) & (raw > 0), raw * expected_scale, 0.)
        np.testing.assert_allclose(np.load(output / "depth_npy" / (key + ".npy")),
                                   expected, rtol=1e-6)

    first, second, insufficient, unsupported = report["frames"]
    assert first["p90_rel"] == pytest.approx(1.)
    assert second["p90_rel"] == pytest.approx(.5)
    for frame in (first, second):
        assert frame["applied_p90_rel"] == pytest.approx(0., abs=1e-7)
    assert insufficient["n_anchors"] == 7
    assert insufficient["applied_p90_rel"] == insufficient["p90_rel"] == pytest.approx(.75)
    assert unsupported["applied_p90_rel"] is None

    logged = capsys.readouterr().out
    assert "Global scale 4 from 2/4 frames" in logged
    assert f"{names[2]}: anchors=7/100 eligible=False" in logged
    assert f"{names[3]}: anchors=0/100 eligible=False candidate_scale=n/a applied_scale=4" in logged
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize(("min_anchors", "global_scale", "fit_frames", "supported_status"), [
    (8, np.sqrt(24.), 4, "per_frame"),
    (51, 4., 2, "fallback_insufficient_anchors"),
])
def test_per_frame_alignment_falls_back_for_extreme_scales_even_with_100_anchors(
        tmp_path, min_anchors, global_scale, fit_frames, supported_status):
    candidates = [.25, 4., 6., 64.]
    support = [100, 50, 49, 100]
    model, depths, inputs, _, _ = scene(tmp_path, candidates, support, dense=True)
    output = tmp_path / "out"
    report = run_scene_scale_correction(*read_colmap_model(model), depths, output,
                                        min_anchors=min_anchors, per_frame_align=True)

    assert report["global_scale"] == pytest.approx(global_scale)
    assert report["scale_fit_frames"] == fit_frames
    frames = report["frames"]
    assert [frame["n_anchors"] for frame in frames] == support
    assert [frame["candidate_scale"] for frame in frames] == pytest.approx(candidates)
    assert frames[-1]["candidate_scale"] > 10 * report["global_scale"]
    assert frames[0]["candidate_scale"] < report["global_scale"] / 10
    for frame, scale in zip(frames, [global_scale, 4., global_scale, global_scale], strict=True):
        assert frame["applied_scale"] == pytest.approx(scale)
        key = frame["depth_key"]
        raw = inputs[key]
        expected = np.where(np.isfinite(raw) & (raw > 0), raw * scale, 0.)
        np.testing.assert_allclose(np.load(output / "depth_npy" / (key + ".npy")), expected, rtol=1e-6)
    assert report["per_frame_policy"]["min_anchors"] == max(50, min_anchors)
    assert [frame["scale_status"] for frame in frames] == [
        "fallback_scale_out_of_range", supported_status, "fallback_insufficient_anchors",
        "fallback_scale_out_of_range",
    ]


def test_scale_anchors_apply_reciprocal_track_and_reprojection_checks(tmp_path):
    model, depths, _, ids, _ = scene(tmp_path, [2., 2., 2.])
    cameras, images, points = read_colmap_model(model)
    first_point = next(iter(points.values()))
    first_point["track_p2d_idx"][0] = len(images[ids[0]]["xys"])
    images[ids[0]]["xys"][1, 0] += 6.
    report = run_scene_scale_correction(cameras, images, points, depths, tmp_path / "out",
                                       min_track_views=2)
    assert [frame["n_anchors"] for frame in report["frames"]] == [14, 16, 16]
    assert report["global_scale"] == pytest.approx(2.)


def test_refuses_unobservable_scene_scale_before_export(tmp_path):
    model, depths, _, _, _ = scene(tmp_path, [1., 1., 1.], [0, 0, 0])
    output = tmp_path / "out"
    with pytest.raises(ValueError, match="Cannot estimate depth scale"):
        run_scene_scale_correction(*read_colmap_model(model), depths, output)
    assert not output.exists()


@pytest.mark.parametrize("invalid_input", ["missing", "shape", "dtype"])
def test_requires_each_registered_depth_to_be_float32_on_its_work_grid(tmp_path, invalid_input):
    model, depths, _, _, names = scene(tmp_path, [2., 2., 2.])
    depth_path = depths / (depth_key(names[-1]) + ".npy")
    output = tmp_path / "out"
    if invalid_input == "missing":
        depth_path.unlink()
        error, message = FileNotFoundError, "Missing float32 depth NPY"
    elif invalid_input == "shape":
        np.save(depth_path, np.zeros((32, 64), np.float32))
        error, message = ValueError, "Expected float32 camera-Z depth"
    else:
        np.save(depth_path, np.zeros((64, 64), np.float64))
        error, message = ValueError, "Expected float32 camera-Z depth"
    with pytest.raises(error, match=message):
        run_scene_scale_correction(*read_colmap_model(model), depths, output)
    assert not output.exists()


def test_refuses_output_that_aliases_raw_depth(tmp_path):
    model, depths, _, _, names = scene(tmp_path, [2., 2., 2.])
    path = depths / (depth_key(names[0]) + ".npy")
    original = path.read_bytes()
    with pytest.raises(ValueError, match="output must differ"):
        run_scene_scale_correction(*read_colmap_model(model), depths, depths.parent)
    assert path.read_bytes() == original


def test_bounded_map_cache(tmp_path):
    _, depths, _, _, names = scene(tmp_path, [1., 1., 1.])
    store = DepthStore(depths, max_cache=1)
    for name in names:
        assert store(depth_key(name)) is not None
        assert len(store._cache) <= 1


def test_reader_allows_missing_points_but_rejects_colliding_depth_names(tmp_path):
    model,_,_,_,_=scene(tmp_path,[1.,1.,1.])
    (model/'points3D.txt').unlink()
    assert read_colmap_model(model)[2]=={}
    source=(model/'images.txt').read_text()
    source=source.replace('camera1/same frame.png','camera0/same frame.jpg')
    (model/'images.txt').write_text(source)
    with pytest.raises(ValueError,match='Duplicate COLMAP'):
        read_colmap_model(model)


def test_depth_units_paths_and_invalid_pixel_preservation(tmp_path):
    save_depth_three_formats(np.array([[1.,np.nan],[0.,-1.]],np.float32),'cam/frame',tmp_path)
    depth=load_ff_depth(tmp_path,'cam/frame')
    np.testing.assert_array_equal(depth,[[1.,0.],[0.,0.]])
    (tmp_path/'depth_npy/cam/frame.npy').unlink()
    np.testing.assert_allclose(load_ff_depth(tmp_path,'cam/frame'),[[1.,0.],[0.,0.]])
    with pytest.raises(ValueError,match='safe relative'):
        depth_key('../frame.png')


def test_depth_export_keeps_largest_float32_while_png_saturates(tmp_path):
    from PIL import Image

    depth = np.full((2, 2), np.finfo(np.float32).max, np.float32)
    with np.errstate(all="raise"):
        save_depth_three_formats(depth, "cam/frame", tmp_path)
    np.testing.assert_array_equal(np.load(tmp_path / "depth_npy/cam/frame.npy"), depth)
    with Image.open(tmp_path / "depth_u16/cam/frame.png") as png:
        np.testing.assert_array_equal(np.asarray(png), np.iinfo(np.uint16).max)


def test_binary_colmap_keeps_unsigned_ids(tmp_path):
    camera_id, image_id, point_id = 4_000_000_001, 3_000_000_007, 9_007_199_254_741_009
    (tmp_path/'cameras.bin').write_bytes(struct.pack('<QIiQQddd',1,camera_id,0,16,16,10.,8.,8.))
    image = struct.pack('<QIdddddddI',1,image_id,1.,0.,0.,0.,0.,0.,0.,camera_id)
    image += b'camera/frame.png\0'+struct.pack('<Qddq',1,8.,8.,point_id)
    (tmp_path/'images.bin').write_bytes(image)
    point=struct.pack('<QQdddBBBdQII',1,point_id,0.,0.,4.,255,255,255,0.,1,image_id,0)
    (tmp_path/'points3D.bin').write_bytes(point)
    cameras,images,points=read_colmap_model(tmp_path)
    assert set(cameras)=={camera_id} and set(images)=={image_id} and set(points)=={point_id}
    assert points[point_id]['track_image_ids'].tolist()==[image_id]
    np.testing.assert_array_equal(points[point_id]['xyz'], [0., 0., 4.])


def test_flat_depth_formats_prefer_all_npy_candidates_and_preserve_camera_keys(tmp_path):
    from PIL import Image

    key = 'camera1/frame'
    nested_npy = tmp_path / 'depth_npy' / (key + '.npy')
    flat_npy = tmp_path / (key + '.npy')
    nested_png = tmp_path / 'depth_u16' / (key + '.png')
    flat_png = tmp_path / (key + '.png')
    for path in (nested_npy, flat_npy, nested_png, flat_png):
        path.parent.mkdir(parents=True, exist_ok=True)
    np.save(nested_npy, np.full((2, 3), 2., np.float32))
    np.save(flat_npy, np.full((2, 3), 3., np.float32))
    Image.fromarray(np.full((2, 3), 4000, np.uint16)).save(nested_png)
    Image.fromarray(np.full((2, 3), 5000, np.uint16)).save(flat_png)
    np.testing.assert_array_equal(load_ff_depth(tmp_path, key), 2.)
    nested_npy.unlink()
    np.testing.assert_array_equal(load_ff_depth(tmp_path, key), 3.)
    # A direct NPY directory must not require another depth_npy level.
    np.testing.assert_array_equal(load_ff_depth(tmp_path / 'camera1', 'frame'), 3.)
    flat_npy.unlink()
    np.testing.assert_array_equal(load_ff_depth(tmp_path, key), 4.)
    # The legacy TSDF --depth depth_scaled/depth_u16 argument is a flat root.
    np.testing.assert_array_equal(load_ff_depth(tmp_path / 'depth_u16', key), 4.)
    np.testing.assert_array_equal(load_ff_depth(tmp_path / 'depth_u16', key, depth_scale=2000.), 2.)
    nested_png.unlink()
    np.testing.assert_array_equal(load_ff_depth(tmp_path, key), 5.)
    Image.fromarray(np.full((2, 3), 9000, np.uint16)).save(tmp_path / 'frame.png')
    assert load_ff_depth(tmp_path, 'camera2/frame') is None


def test_actual_tsdf_accepts_direct_depth_u16_directory(tmp_path):
    pytest.importorskip('open3d')
    from PIL import Image
    from ffba.depth.fusion import fuse_depths

    model, rgb, depth_u16 = (tmp_path / name for name in ('model', 'rgb', 'depth_scaled/depth_u16'))
    model.mkdir()
    (model / 'cameras.txt').write_text('17 SIMPLE_PINHOLE 64 64 50 32 32\n')
    (model / 'images.txt').write_text('7 1 0 0 0 .05 0 0 17 camera1/frame.png\n\n'
                                     '103 1 0 0 0 -.05 0 0 17 camera2/frame.png\n\n')
    for key in ('camera1/frame', 'camera2/frame'):
        image_path = rgb / (key + '.png')
        depth_path = depth_u16 / (key + '.png')
        image_path.parent.mkdir(parents=True, exist_ok=True)
        depth_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((64, 64, 3), 128, np.uint8)).save(image_path)
        Image.fromarray(np.full((64, 64), 2000, np.uint16)).save(depth_path)
    mesh = tmp_path / 'plane.ply'
    report = fuse_depths(model, depth_u16, rgb, mesh, voxel_length=.04,
                         sdf_trunc=.12, depth_min=.05, depth_max=4.,
                         min_valid_pixels=16, num_points=0)
    assert report['num_integrated'] == 2
    assert report['integrated_frames'] == ['camera1/frame', 'camera2/frame']
    assert report['vertices'] > 100 and report['triangles'] > 100
    assert mesh.is_file()
