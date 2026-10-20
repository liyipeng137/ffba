"""Actual sparse-anchor scale recovery and residual layering with real IDs."""

import csv
import struct
from pathlib import Path

import numpy as np
import pytest

from ffba.depth.colmap import DepthStore, depth_key, load_ff_depth, read_colmap_model
from ffba.depth.correct import run_correction
from ffba.depth.correction import apply_model, collect_frame_anchors, fit_frame_model, save_depth_three_formats
from ffba.depth.layering import build_detector_cache, build_point_obs


def scene(tmp_path, scales, bad_frame=None, empty_anchors=False):
    model, depths = tmp_path / "sparse", tmp_path / "depth"
    model.mkdir(); (depths / "depth_npy").mkdir(parents=True)
    (model / "cameras.txt").write_text("17 SIMPLE_PINHOLE 64 64 40 32 32\n")
    pixels = np.asarray([(u,v) for v in [16,24,32,40] for u in [16,24,32,40]], float)
    z = np.linspace(3., 8., len(pixels))
    points = np.column_stack(((pixels[:,0]-32)*z/40, (pixels[:,1]-32)*z/40, z))
    ids = [3_000_000_007, 7, 103, 41, 99, 15, 211, 66, 31, 120][:len(scales)]
    pids = [9_007_199_254_741_001+i for i in range(len(points))]
    names, expected, pose_lines = [], {}, []
    for index, (image_id, scale) in enumerate(zip(ids, scales, strict=True)):
        name = f"camera{index}/same frame.png"; names.append(name)
        center = np.array([index*.03, 0., 0.])
        xy = (points-center)[:,:2]/z[:,None]*40+32
        truth = np.full((64,64), 5., np.float32)
        # COLMAP coordinates identify continuous pixels with centres at i+0.5.
        for j,(u,v) in enumerate(np.floor(xy).astype(int)):
            truth[v,u] = z[j]
        depth = truth / scale
        if index == bad_frame:
            for j,(u,v) in enumerate(np.floor(xy).astype(int)):
                depth[v,u] *= .7 if j%2 else 1.3
        if empty_anchors:
            for u,v in np.floor(xy).astype(int):depth[v,u] = 0
        key = depth_key(name)
        path = depths / "depth_npy" / (key+".npy"); path.parent.mkdir(parents=True, exist_ok=True);np.save(path,depth)
        expected[key] = truth
        pose_lines.append(f"{image_id} 1 0 0 0 {-center[0]:.17g} 0 0 17 {name}\n")
        pose_lines.append(" ".join(f"{u:.17g} {v:.17g} {pid}" for (u,v),pid in zip(xy,pids,strict=True))+"\n")
    (model / "images.txt").write_text("".join(pose_lines))
    point_lines=[]
    for j,(pid,p) in enumerate(zip(pids,points,strict=True)):
        track=" ".join(f"{i} {j}" for i in ids)
        point_lines.append(f"{pid} {p[0]:.17g} {p[1]:.17g} {p[2]:.17g} 255 255 255 0 {track}\n")
    (model / "points3D.txt").write_text("".join(point_lines))
    return model, depths, expected, ids, names


def test_actual_per_frame_scale_recovery_preserves_real_ids_and_relative_names(tmp_path):
    model,depths,truth,ids,names = scene(tmp_path,[2.,3.,2.5,2.])
    cameras,images,points = read_colmap_model(model)
    assert set(images)==set(ids) and [i['name'] for i in images.values()]==names
    assert min(points) > 2**53  # Text reader must not convert IDs through float64.
    report=run_correction(model,depths,tmp_path/'out')
    assert report['correction']['global_scale']==pytest.approx(2.25)
    assert report['untrusted_frames']==[]
    assert report['frame_names']==names
    assert {f['image_id'] for f in report['frames']}==set(ids)
    for key,expected in truth.items():
        np.testing.assert_allclose(load_ff_depth(report['outputs']['depth_scaled'],key),expected,rtol=2e-7)
        assert (tmp_path/'out/depth_scaled/depth_u16'/(key+'.png')).is_file()
        assert (tmp_path/'out/depth_scaled/depth_vis'/(key+'.png')).is_file()


def test_actual_nonuniform_layering_is_flagged_after_scalar_correction(tmp_path):
    model,depths,_,ids,names=scene(tmp_path,[1.]*10,bad_frame=3)
    report=run_correction(model,depths,tmp_path/'out',min_observed=5,max_frac=.3)
    assert report['untrusted_frames']==[depth_key(names[3])]
    assert report['detection']['flagged_image_ids']==[ids[3]]
    assert (tmp_path/'out/layering_frames.txt').read_text().splitlines()==[depth_key(names[3])]
    rows=list(csv.DictReader((tmp_path/'out/per_frame_outliers.csv').open()))
    assert {int(x['image_id']) for x in rows}==set(ids)


@pytest.mark.parametrize('mode', ['scalar','affine','inv_affine'])
def test_original_fitting_models_recover_known_camera_z_transform(mode):
    depth=np.linspace(1.,10.,40)
    target={'scalar':2*depth,'affine':2*depth+.5,'inv_affine':depth/(.6+.05*depth)}[mode]
    model,_,n,_,_,_=fit_frame_model(depth,target,mode,4.,8,.3)
    assert n==40
    np.testing.assert_allclose(apply_model(depth.astype(np.float32),model),target,rtol=2e-7)


def test_anchor_collection_uses_camera_z_and_skips_invalid_observations():
    image={'qvec':np.array([1.,0,0,0]),'tvec':np.zeros(3),
           'xys':np.array([[0.,0.],[np.nan,0.],[1.,1.],[2.,2.]]),
           'point3D_ids':np.array([81,81,-1,999])}
    points={81:{'xyz':np.array([100.,0.,4.])}}
    d,z=collect_frame_anchors(image,{'width':3,'height':3},np.full((3,3),2.),points,.05,50.)
    np.testing.assert_array_equal(d,[2.]);np.testing.assert_array_equal(z,[4.])


def test_fitting_filters_nonfinite_nonpositive_and_outlier_anchors():
    d=np.r_[np.arange(1.,10.),np.nan,0.,-2.]
    z=np.r_[2*np.arange(1.,9.),10000.,1.,1.,1.]
    model,scale,n,*_=fit_frame_model(d,z,'scalar',4.,8,.3)
    assert model==('scalar',2.) and scale==2. and n==8
    with pytest.raises(ValueError,match='matching one-dimensional'):
        fit_frame_model(np.ones(4),np.ones(3),'scalar',4.,2,.3)


def test_integrated_correction_refuses_unobservable_global_scale(tmp_path):
    model,depths,_,_,_=scene(tmp_path,[1.,1.,1.],empty_anchors=True)
    with pytest.raises(ValueError,match='Cannot estimate depth scale'):
        run_correction(model,depths,tmp_path/'out')


def test_bounded_map_cache_and_invalid_track_indices(tmp_path):
    model,depths,_,_,names=scene(tmp_path,[1.,1.,1.])
    store=DepthStore(depths,max_cache=1)
    for name in names:
        assert store(depth_key(name)) is not None
        assert len(store._cache)<=1
    cameras,images,points=read_colmap_model(model)
    first=next(iter(points.values()))
    first['track_p2d_idx'][0]=1000000
    cache=build_detector_cache(cameras,images,store)
    assert all('depth' not in entry for entry in cache.values())
    observed=build_point_obs(cache,images,points,3,.05,50.)
    assert len(observed)==len(points)-1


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
    np.testing.assert_array_equal(apply_model(np.array([[0.,np.nan,2.]]),('affine',1.,-3.)),[[0.,0.,0.]])
    with pytest.raises(ValueError,match='safe relative'):
        depth_key('../frame.png')


def test_binary_colmap_keeps_unsigned_ids_and_camera_z(tmp_path):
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
    d,z=collect_frame_anchors(images[image_id],cameras[camera_id],np.full((16,16),2.),points,.05,50.)
    np.testing.assert_array_equal(z,2*d)


def test_all_invalid_depth_refused_even_when_coarse_sim3_is_available(tmp_path):
    model,depths,_,_,names=scene(tmp_path,[1.,1.,1.])
    for name in names:
        np.save(depths/'depth_npy'/(depth_key(name)+'.npy'),np.zeros((64,64),np.float32))
    with pytest.raises(ValueError,match='No finite positive depth'):
        run_correction(model,depths,tmp_path/'out',coarse=model)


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
