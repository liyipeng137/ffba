"""Masked SIFT, optional sparse LoMa supplementation and native rig triangulation."""

from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
import pycolmap as pc

from ffba.dualfisheye.scene import write_database_identities
from ffba.erp.pairs import rig_support, select_rescue_pairs, select_sift_pairs
from ffba.erp.track_update import deduplicate
from ffba.masks import PersonSegmenter, points_valid
from ffba.runtime import suppress_native_stdio


def prepare_masks(paths, directory, model_path, device, low_hw):
    """Mask feature detection only. Keep projections and LoopMap input RGB intact."""
    shape = low_hw[::-1]
    masks = []
    if model_path:
        directory.mkdir(parents=True)
        segmenter = PersonSegmenter(model_path, device)
        try:
            for path in paths:
                bgr = cv2.imread(str(path))
                valid = 255 - segmenter.segment(bgr)
                target = directory / (path.name + ".png")
                if not cv2.imwrite(str(target), valid):
                    raise OSError(f"Failed to write {target}")
                masks.append(cv2.resize(valid, shape, interpolation=cv2.INTER_NEAREST) > 0)
        finally:
            segmenter.close()
    else:
        for path in paths:
            mask = cv2.imread(str(directory / (path.name + ".png")), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise FileNotFoundError(f"No feature mask for {path.name}")
            masks.append(cv2.resize(mask, shape, interpolation=cv2.INTER_NEAREST) > 0)
    return np.stack(masks)


def _write_pairs(path, pairs, names):
    path.write_text("".join(f"{names[a]} {names[b]}\n" for a, b in pairs))


def sift(model, paths, out, masks, pairs, device, num_features):
    names = [p.name for p in paths]
    pair_path = out / "pairs.txt"
    _write_pairs(pair_path, pairs, names)
    db_path = out / "sift.db"
    use_gpu = device.startswith("cuda")
    gpu = device.partition(":")[2] or "0"
    options = pc.FeatureExtractionOptions(num_threads=8, use_gpu=use_gpu, gpu_index=gpu)
    options.max_image_size = model.cameras[1].width
    options.sift.max_num_features = max(4096, num_features)
    reader = pc.ImageReaderOptions(camera_model="SIMPLE_PINHOLE", mask_path=str(masks))
    with TemporaryDirectory(dir=out) as tmp:
        raw_path = tmp + "/features.db"
        raw = pc.Database.open(raw_path)
        write_database_identities(raw, model)
        raw.close()
        with suppress_native_stdio():
            pc.extract_features(
                raw_path, paths[0].parent, names, reader_options=reader, extraction_options=options
            )
        # Match the dual-fisheye post-mask scale ranking. COLMAP's GPU detection
        # can exceed the requested feature count by an entire octave.
        raw = pc.Database.open(raw_path)
        db = pc.Database.open(db_path)
        try:
            with pc.DatabaseTransaction(db):
                write_database_identities(db, model)
                for i, name in enumerate(names, 1):
                    pts = raw.read_keypoints(i)
                    desc = raw.read_descriptors(i)
                    mask = cv2.imread(str(masks / (name + ".png")), cv2.IMREAD_GRAYSCALE)
                    keep = np.flatnonzero(points_valid(pts[:, :2], mask))
                    limit = (
                        num_features
                        if model.images[i].camera_id <= 4
                        else max(1, num_features // 4)
                    )
                    if len(keep) > limit:
                        p = pts[keep]
                        area = (
                            np.abs(p[:, 2] * p[:, 5] - p[:, 3] * p[:, 4])
                            if p.shape[1] >= 6
                            else p[:, 2]
                        )
                        keep = np.sort(keep[np.argsort(-area, kind="stable")[:limit]])
                    db.write_keypoints(i, pts[keep])
                    db.write_descriptors(
                        i,
                        pc.FeatureDescriptors(
                            type=desc.type, data=np.ascontiguousarray(desc.data[keep])
                        ),
                    )
        finally:
            raw.close()
            db.close()
    match_options = pc.FeatureMatchingOptions(num_threads=8, use_gpu=use_gpu, gpu_index=gpu)
    pairing = pc.ImportedPairingOptions(match_list_path=pair_path)
    geometry = pc.TwoViewGeometryOptions()
    geometry.ransac.max_error = 4 * options.max_image_size / 1024
    with suppress_native_stdio():
        pc.match_image_pairs(
            database_path=db_path,
            matching_options=match_options,
            pairing_options=pairing,
            verification_options=geometry,
        )
    db = pc.Database.open(db_path)
    try:
        keypoints = [db.read_keypoints(i + 1)[:, :2].copy() for i in range(len(paths))]
        inliers = {}
        for i, j in pairs:
            geometry = db.read_two_view_geometry(i + 1, j + 1)
            if len(geometry.inlier_matches):
                inliers[i, j] = geometry.inlier_matches.copy()
    finally:
        db.close()
    return keypoints, inliers


def _add_loma(seed, paths, K, masks, selected, keypoints, pairs, out, device):
    """Run LoMa on only the participating images. Keep learned IDs disjoint from SIFT."""
    from ffba.matching.loma import run_loma_prior

    ids = sorted({i for edge in selected for i in edge})
    index = {i: k for k, i in enumerate(ids)}
    records = [
        {
            "pair": [index[i], index[j]],
            "sift_support": "insufficient" if (i, j) in pairs else "untried",
        }
        for i, j in selected
    ]
    side = seed.cameras[1].width
    result = run_loma_prior(
        [paths[i] for i in ids],
        (side, side),
        np.repeat(K[None], len(ids), axis=0),
        records,
        device=device,
        keypoint_limits=[1024 if seed.images[i + 1].camera_id <= 4 else 512 for i in ids],
        geometry_max_error=4 * side / 1024,
        feature_cache="cuda" if device.startswith("cuda") else "cpu",
        match_batch_size=2,
        extract_batch_size=4,
        preprocess_workers=4,
        geometry_workers=4,
        feature_masks=[masks / (paths[i].name + ".png") for i in ids],
    )
    offsets = np.array([len(x) for x in keypoints], dtype=np.uint32)
    combined = list(keypoints)
    for i, new in zip(ids, result.keypoints, strict=True):
        combined[i] = np.vstack((keypoints[i], new))
    source = pc.Database.open(out / "sift.db")
    dest = pc.Database.open(out / "joint.db")
    try:
        with pc.DatabaseTransaction(dest):
            write_database_identities(dest, seed)
            for k, pts in enumerate(combined, 1):
                dest.write_keypoints(k, np.ascontiguousarray(pts, dtype=np.float32))
            for i, j in sorted(set(pairs).union(selected)):
                learned = result.geometries.get((index.get(i), index.get(j)))
                geom = source.read_two_view_geometry(i + 1, j + 1)
                if learned is not None:
                    extra = learned.inlier_matches + offsets[[i, j]]
                    if len(geom.inlier_matches):
                        geom.inlier_matches = np.vstack((geom.inlier_matches, extra))
                    else:
                        geom = learned
                        geom.inlier_matches = extra
                if len(geom.inlier_matches):
                    dest.write_two_view_geometry(i + 1, j + 1, geom)
    finally:
        source.close()
        dest.close()
    _write_pairs(out / "pairs.txt", sorted(set(pairs).union(selected)), [p.name for p in paths])
    return combined, len(result.geometries)


def triangulate(seed, points, db_path, images_dir, dest):
    model = pc.Reconstruction(seed)
    # On later rounds clear_points removes old tracks, retaining the original
    # keypoint indices and the updated rig poses and calibration.
    if points is not None:
        for i, xy in enumerate(points, 1):
            model.images[i].points2D = pc.Image(keypoints=np.asarray(xy, dtype=float)).points2D
    opt = pc.IncrementalPipelineOptions()
    opt.num_threads = 8
    opt.extract_colors = False
    opt.ba_global_max_refinements = 0
    opt.ba_refine_sensor_from_rig = False
    opt.ba_refine_focal_length = False
    opt.ba_refine_principal_point = False
    opt.ba_refine_extra_params = False
    opt.triangulation.min_angle = 1.0
    opt.triangulation.create_max_angle_error = 3.0
    opt.triangulation.ignore_two_view_tracks = True
    with suppress_native_stdio():
        model = pc.triangulate_points(
            model,
            db_path,
            images_dir,
            dest,
            clear_points=True,
            refine_intrinsics=False,
            options=opt,
        )
    deduplicate(model)
    manager = pc.ObservationManager(model)
    manager.filter_points3D_with_large_reprojection_error(
        1.0, set(model.points3D), pc.ReprojectionErrorType.ANGULAR
    )
    manager.filter_points3D_with_small_triangulation_angle(1.0, set(model.points3D))
    return model


def build_tracks(seed, images, depths, out, args):
    started = perf_counter()
    paths = [images / seed.images[i].name for i in range(1, seed.num_images() + 1)]
    masks = args.feature_masks or out / "feature_masks"
    low = prepare_masks(
        paths, masks, args.person_model, args.device, next(iter(depths.values())).shape
    )
    masked = perf_counter()
    print(
        f"Matching masks: {low.shape[0]} views, {1 - low.mean():.2%} excluded, {masked - started:.2f}s",
        flush=True,
    )
    poses = np.stack(
        [seed.frames[i].rig_from_world.matrix() for i in range(1, seed.num_frames() + 1)]
    )
    rig = seed.rigs[1]
    rotations = np.stack(
        [
            np.eye(3)
            if i == 1
            else rig.sensor_from_rig(seed.cameras[i].sensor_id).rotation.matrix()
            for i in range(1, seed.num_cameras() + 1)
        ]
    )
    K = seed.cameras[1].calibration_matrix()
    horizontal = np.stack([depths[i] for i in sorted(depths)])
    pairs, ctx = select_sift_pairs(poses, rotations, K, horizontal, low)
    _write_pairs(out / "sift_pairs.txt", pairs, [p.name for p in paths])
    picked = perf_counter()
    print("Candidates", ctx["summary"], flush=True)
    kpts, inliers = sift(seed, paths, out, masks, pairs, args.device, args.sift_features)
    matched = perf_counter()
    print(
        f"SIFT: {len(inliers)}/{len(pairs)} verified, {sum(map(len, inliers.values()))} inliers, {matched - picked:.2f}s",
        flush=True,
    )
    model = triangulate(seed, kpts, out / "sift.db", images, out / "tri_sift")
    support = rig_support(model)
    budget = args.max_loma_pairs
    if budget is None:
        # Gate the cost of loading LoMa on the whole rig, not on individual
        # empty views. Relative weaknesses still rank pairs when it is needed.
        info = support[3]
        counts = np.asarray(info["sift_landmarks_per_rig"])
        strength = np.asarray(info["pose_support_per_rig"])
        sufficient = (
            info["rig_components"] == 1
            and min(info["supported_neighbors_per_rig"]) >= 2
            and counts.min() >= 512
            and np.all(strength >= 0.05 * counts)
        )
        budget = 0 if sufficient else 10 * seed.num_frames()
    preliminary = None
    if args.sift_first and budget and model.num_points3D():
        from ffba.erp.ba import bundle_adjust_rig

        preliminary = bundle_adjust_rig(
            model,
            nominal_focal=seed.cameras[1].focal_length,
            device=args.device,
            iterations=args.iterations,
            focal_prior_sigma=args.focal_prior_sigma,
        )
        # Keep the original verified SIFT edges. Re-evaluate LoMa proposals
        # at the new poses, including links to previously missed captures.
        seed = pc.Reconstruction(seed)
        for i, frame in model.frames.items():
            seed.frames[i].rig_from_world = frame.rig_from_world
            poses[i - 1] = frame.rig_from_world.matrix()
        for cam in seed.cameras.values():
            cam.focal_length = model.cameras[1].focal_length
        K = seed.cameras[1].calibration_matrix()
        _, revised = select_sift_pairs(poses, rotations, K, horizontal, low)
        ctx["grids"].update(revised["grids"])
        ctx["scores"] = revised["scores"]
        support = rig_support(model)
    selected, report = select_rescue_pairs(ctx, pairs, kpts, inliers, support, max_pairs=budget)
    _write_pairs(out / "loma_pairs.txt", selected, [p.name for p in paths])
    scheduled = perf_counter()
    report.update(
        automatic_loma=args.max_loma_pairs is None,
        loma_budget=budget,
        preliminary_ba=preliminary,
        sift_verified=len(inliers),
        sift_points=model.num_points3D(),
        mask_fraction=float(1 - low.mean()),
    )
    print(
        f"SIFT points {model.num_points3D()}, weak rigs {report['weak_rigs']}, LoMa pairs {len(selected)}",
        flush=True,
    )
    if selected:
        kpts, verified = _add_loma(seed, paths, K, masks, selected, kpts, pairs, out, args.device)
        report["loma_verified"] = verified
        print(f"LoMa verified {verified}/{len(selected)}", flush=True)
        model = triangulate(seed, kpts, out / "joint.db", images, out / "tri_joint")
    report["timing"] = {
        "mask": masked - started,
        "pairs": picked - masked,
        "sift": matched - picked,
        "tri_and_rescue_selection": scheduled - matched,
        "rescue_and_retriangulate": perf_counter() - scheduled,
    }
    return model, report
