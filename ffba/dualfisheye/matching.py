"""Capture-aware candidates and fixed-K, masked feature databases."""

import hashlib
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

from ffba.masks import load_feature_mask, points_valid

from .resolution import projection_fov_degrees, projection_pixel_scale
from .scene import active_records, build_rig_reconstruction, write_database_identities


def resolve_feature_masks(prepared_dir, manifest, records, feature_masks=None, feature_mask_fingerprint=None):
    """Map immutable full-manifest masks to active (possibly renumbered) images."""
    if feature_mask_fingerprint is not None and feature_masks is None:
        raise ValueError("feature_mask_fingerprint requires feature_masks")
    sources = manifest["images"]
    if feature_masks is not None and len(feature_masks) != len(sources):
        raise ValueError("feature_masks must follow the complete prepared manifest image order")
    bindings = {
        record["image_id"]: (record["image_name"], Path(path).resolve())
        for record, path in zip(sources, feature_masks if feature_masks is not None else
                                [Path(prepared_dir) / record["mask_path"] for record in sources], strict=True)
    }
    paths, nonempty, identities = [], [], []
    shape = (manifest["work_size"],) * 2
    for record in records:
        source_id = record.get("source_image_id", record["image_id"])
        name, path = bindings[source_id]
        if name != record["image_name"]:
            raise ValueError("Feature mask source identity disagrees with the active image")
        mask = load_feature_mask(path, shape)
        paths.append(path)
        nonempty.append(bool(mask.any()))
        identities.append([source_id, hashlib.sha256(path.read_bytes()).hexdigest()])
    return paths, np.asarray(nonempty), {
        "fingerprint": feature_mask_fingerprint, "image_masks_sha256": identities,
    }


def _colmap_mask_directory(output, records, paths):
    """Use native COLMAP append-.png names even for arbitrary supplied paths."""
    relative = [Path(record["image_name"] + ".png") for record in records]
    if any(name.is_absolute() or ".." in name.parts for name in relative):
        raise ValueError("Feature-mask image names must be safe relative paths")
    roots = [path.parents[len(name.parts) - 1] if len(path.parents) >= len(name.parts) else None
             for name, path in zip(relative, paths, strict=True)]
    if roots and roots[0] is not None and all(root == roots[0] for root in roots) and all(
        root / name == path for root, name, path in zip(roots, relative, paths, strict=True)
    ):
        return roots[0]
    root = output / "sift_masks"
    for name, source in zip(relative, paths, strict=True):
        if name.is_absolute() or ".." in name.parts:
            raise ValueError("Feature-mask image names must be safe relative paths")
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    return root


def match_sift_dataset(
    prepared_dir,
    initialization_dir,
    output_dir,
    capture_stride=1,
    num_captures=-1,
    pose_neighbors=6,
    temporal_window=2,
    centre_budget=4096,
    side_budget=2048,
    device="cuda",
    feature_masks=None,
    feature_mask_fingerprint=None,
):
    if capture_stride <= 0:
        raise ValueError("capture_stride must be positive")
    manifest = json.loads((Path(prepared_dir) / "prepared_manifest.json").read_text())
    initial = np.load(Path(initialization_dir) / "rig_initialization.npz")
    captures = initial["capture_indices"][::capture_stride]
    if num_captures > 0:
        captures = captures[:num_captures]
    selected = [
        int(np.flatnonzero(initial["capture_indices"] == t)[0]) for t in captures
    ]
    poses = initial["rig_from_world"][selected]
    extrinsics = initial["extrinsics"].reshape(-1, 10, 4, 4)[selected].reshape(-1, 4, 4)
    records = active_records(manifest, captures)
    reconstruction = build_rig_reconstruction(
        records,
        captures,
        poses,
        initial["back_from_rig"],
        initial["intrinsics"],
        manifest["work_size"],
    )
    pairs, temporal = build_candidate_pairs(
        records, extrinsics, temporal_window, pose_neighbors,
        projection_fov=projection_fov_degrees(manifest),
    )
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "active_images.json").write_text(json.dumps(records, indent=2))
    np.savez_compressed(
        output / "active_initialization.npz",
        capture_indices=captures,
        rig_from_world=poses,
        back_from_rig=initial["back_from_rig"],
        extrinsics=extrinsics,
        intrinsics=initial["intrinsics"],
        pairs=pairs,
        temporal_pairs=np.asarray(sorted(temporal)).reshape(-1, 2),
    )
    return extract_and_match_sift(
        prepared_dir,
        output,
        records,
        reconstruction,
        pairs,
        centre_budget,
        side_budget,
        device,
        feature_masks=feature_masks,
        feature_mask_fingerprint=feature_mask_fingerprint,
    )


def _overlap_min_dot(projection_fov):
    """Conservative intersection test for square projected camera frusta."""
    if not np.isfinite(projection_fov) or not 0 < projection_fov < 180:
        raise ValueError("Projection FOV must be between 0 and 180 degrees")
    corner_angle = np.arctan(np.sqrt(2) * np.tan(np.deg2rad(projection_fov / 2)))
    return np.cos(min(np.pi, 2 * corner_angle + np.deg2rad(5)))


def build_candidate_pairs(
    records, extrinsics, temporal_window=2, pose_neighbors=6, *, projection_fov=110.0
):
    """Recall by capture motion and overlapping wide frusta, never flat image index."""
    captures = list(dict.fromkeys(r["capture_index"] for r in records))
    by_capture = {
        t: [i for i, r in enumerate(records) if r["capture_index"] == t]
        for t in captures
    }
    centres = -np.einsum("nji,nj->ni", extrinsics[:, :3, :3], extrinsics[:, :3, 3])
    front_centres = np.stack([centres[by_capture[t][0]] for t in captures])
    distances = np.linalg.norm(front_centres[:, None] - front_centres[None], axis=-1)
    axes = extrinsics[:, 2, :3]
    min_dot = _overlap_min_dot(projection_fov)
    capture_pairs = set()
    for i in range(len(captures)):
        neighbours = [j for j in np.argsort(distances[i]) if j != i][:pose_neighbors]
        neighbours += list(
            range(
                max(0, i - temporal_window), min(len(captures), i + temporal_window + 1)
            )
        )
        neighbours += [i]
        capture_pairs.update(tuple(sorted((i, j))) for j in neighbours)
    pairs, temporal = set(), set()
    for a, b in sorted(capture_pairs):
        for i in by_capture[captures[a]]:
            for j in by_capture[captures[b]]:
                if i == j or (
                    a == b and records[i]["lens_index"] == records[j]["lens_index"]
                ):
                    continue
                if np.dot(axes[i], axes[j]) < min_dot:
                    continue
                pair = tuple(sorted((i, j)))
                pairs.add(pair)
                if a != b and abs(a - b) <= temporal_window:
                    temporal.add(pair)
    return np.asarray(sorted(pairs), dtype=np.int64).reshape(-1, 2), temporal


def extract_and_match_sift(
    prepared_dir,
    output,
    records,
    reconstruction,
    pairs,
    centre_budget=4096,
    side_budget=2048,
    device="cuda",
    feature_masks=None,
    feature_mask_fingerprint=None,
):
    import pycolmap

    output, prepared_dir = Path(output), Path(prepared_dir)
    output.mkdir(parents=True, exist_ok=True)
    database_path = output / "database_sift.db"
    report_path = output / "sift_report.json"
    manifest = json.loads((prepared_dir / "prepared_manifest.json").read_text())
    pixel_scale = projection_pixel_scale(manifest)
    mask_paths, nonempty, mask_identity = resolve_feature_masks(
        prepared_dir, manifest, records, feature_masks, feature_mask_fingerprint
    )
    config = {
        "image_ids": [r["source_image_id"] for r in records],
        "centre_budget": centre_budget,
        "side_budget": side_budget,
        "pairs": pairs.tolist(),
        "prepared_dir": str(prepared_dir.resolve()),
        "prepared_fingerprint": manifest["fingerprint"],
        "projection_fov_degrees": projection_fov_degrees(manifest),
        "projection_pixel_scale": pixel_scale,
        "verification_max_error_pixels": 4.0 * pixel_scale,
        "verification_pixel_threshold_policy": "all_work_pixel_tolerances_v2",
        "feature_masks": mask_identity,
        "version": 2,
    }
    config_path = output / "sift_configuration.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("SIFT configuration differs; use another output directory")
    config_path.write_text(json.dumps(config))
    if report_path.exists() and database_path.exists():
        return database_path, json.loads(report_path.read_text())
    started = time.time()
    raw_database_path = output / "database_sift_raw.db"
    raw_config_path = output / "sift_raw_configuration.json"
    if raw_database_path.exists() and (not raw_config_path.exists()
            or json.loads(raw_config_path.read_text()) != config):
        raise ValueError("Raw SIFT feature-mask identity differs or is missing; use another output directory")
    if not raw_database_path.exists():
        database = pycolmap.Database.open(str(raw_database_path))
        write_database_identities(database, reconstruction)
        database.close()
        raw_config_path.write_text(json.dumps(config, indent=2))
    reader = pycolmap.ImageReaderOptions(
        camera_model="SIMPLE_PINHOLE", mask_path=_colmap_mask_directory(output, records, mask_paths)
    )
    options = pycolmap.FeatureExtractionOptions(
        num_threads=16,
        use_gpu=str(device).startswith("cuda"),
        gpu_index=device.split(":")[1] if ":" in device else "0",
    )
    options.max_image_size = reconstruction.cameras[1].width
    # Oversample detection before masking and selecting the smaller working budget.
    options.sift.max_num_features = max(4096, centre_budget, side_budget)
    extraction_names = [record["image_name"] for record, valid in zip(records, nonempty, strict=True) if valid]
    if extraction_names:
        pycolmap.extract_features(
            raw_database_path,
            prepared_dir / "images",
            extraction_names,
            reader_options=reader,
            extraction_options=options,
        )
    extraction_seconds = time.time() - started
    raw = pycolmap.Database.open(str(raw_database_path))
    if database_path.exists():
        database_path.unlink()
    database = pycolmap.Database.open(str(database_path))
    counts, rejected = [], []
    try:
        write_database_identities(database, reconstruction)
        for record, mask_path, has_valid in zip(records, mask_paths, nonempty, strict=True):
            image_id = record["image_id"]
            source = raw.read_image_with_name(record["image_name"])
            points = (np.asarray(raw.read_keypoints(source.image_id)) if has_valid
                      and raw.exists_keypoints(source.image_id) else np.empty((0, 6), np.float32))
            descriptors = (raw.read_descriptors(source.image_id) if has_valid
                           and raw.exists_descriptors(source.image_id) else pycolmap.FeatureDescriptors(
                               type=pycolmap.FeatureExtractorType.SIFT, data=np.empty((0, 128), np.uint8)))
            valid = points_valid(points[:, :2], load_feature_mask(mask_path, (manifest["work_size"],) * 2))
            ids = np.flatnonzero(valid)
            budget = centre_budget if record["view_name"] == "center" else side_budget
            if len(ids) > budget:
                # Preserve COLMAP's preference for larger SIFT scales.
                scales = (
                    np.abs(
                        points[ids, 2] * points[ids, 5]
                        - points[ids, 3] * points[ids, 4]
                    )
                    if points.shape[1] >= 6
                    else np.ones(len(ids))
                )
                ids = ids[np.argsort(-scales, kind="stable")[:budget]]
                ids.sort()
            database.write_keypoints(image_id, points[ids])
            filtered = pycolmap.FeatureDescriptors(
                type=descriptors.type, data=np.ascontiguousarray(descriptors.data[ids])
            )
            database.write_descriptors(image_id, filtered)
            counts.append(len(ids))
            rejected.append(int((~valid).sum()))
    finally:
        raw.close()
        database.close()
    pair_path = output / "sift_pairs.txt"
    executed_pairs = np.asarray([pair for pair in pairs if counts[pair[0]] and counts[pair[1]]], dtype=np.int64).reshape(-1, 2)
    pair_path.write_text(
        "".join(
            f"{records[i]['image_name']} {records[j]['image_name']}\n" for i, j in executed_pairs
        )
    )
    pairing = pycolmap.ImportedPairingOptions(match_list_path=pair_path)
    matching = pycolmap.FeatureMatchingOptions(
        num_threads=16,
        use_gpu=str(device).startswith("cuda"),
        gpu_index=device.split(":")[1] if ":" in device else "0",
    )
    if len(executed_pairs):
        verification = pycolmap.TwoViewGeometryOptions()
        verification.ransac.max_error = 4.0 * pixel_scale
        verification.watermark_detection_max_error *= pixel_scale
        verification.stationary_matches_max_error *= pixel_scale
        pycolmap.match_image_pairs(
            database_path=database_path, matching_options=matching, pairing_options=pairing,
            verification_options=verification,
        )
    report = {
        "num_images": len(records),
        "num_candidate_pairs": len(pairs),
        "num_executed_pairs": len(executed_pairs),
        "executed_pairs": executed_pairs.tolist(),
        "empty_mask_image_ids": [record["image_id"] for record, valid in zip(records, nonempty, strict=True) if not valid],
        "zero_keypoint_image_ids": [record["image_id"] for record, count in zip(records, counts, strict=True) if not count],
        "feature_masks": mask_identity,
        "projection_pixel_scale": pixel_scale,
        "verification_max_error_pixels": 4.0 * pixel_scale,
        "verification_pixel_threshold_policy": "all_work_pixel_tolerances_v2",
        "keypoint_counts": counts,
        "num_keypoints": sum(counts),
        "mask_rejections": sum(rejected),
        "extraction_seconds": extraction_seconds,
        "total_seconds": time.time() - started,
        "database": str(database_path),
    }
    report_path.write_text(json.dumps(report, indent=2))
    return database_path, report


def restore_database_rig(database_path, reconstruction):
    """Generic database merging preserves features but needs explicit rig identity."""
    import pycolmap

    database = pycolmap.Database.open(str(database_path))
    try:
        database.clear_frames()
        database.clear_rigs()
        for camera in reconstruction.cameras.values():
            database.update_camera(camera)
        for rig in reconstruction.rigs.values():
            database.write_rig(rig, use_rig_id=True)
        for frame in reconstruction.frames.values():
            database.write_frame(frame, use_frame_id=True)
        for image in reconstruction.images.values():
            stored = database.read_image_with_name(image.name)
            if stored.image_id != image.image_id:
                raise ValueError("Database merge changed formal image IDs")
            stored.camera_id = image.camera_id
            stored.frame_id = image.frame_id
            database.update_image(stored)
    finally:
        database.close()


def run_loma_and_merge(
    prepared_dir,
    matching_dir,
    feature_cache="cuda",
    dino_candidates=30,
    centre_budget=1024,
    side_budget=512,
    device="cuda",
    temporal_window=2,
    sufficient_neighbors=3,
    insufficient_neighbors=5,
    untried_neighbors=5,
    match_batch_size=2,
    extract_batch_size=4,
    preprocess_workers=4,
    geometry_workers=4,
    grid_size=8,
    min_inliers_per_cell=2,
    min_pair_inliers=128,
    min_grid_coverage=0.2,
    feature_masks=None,
    feature_mask_fingerprint=None,
):
    from ffba.runtime import _ensure_gluemap_imports

    _ensure_gluemap_imports()
    import torch
    from gluemap.utils.colmap import merge_colmap_databases

    from ffba.initialization.retrieval import get_sim_matrix
    from ffba.matching.loma import (
        annotate_loma_pairs_with_sift,
        run_loma_prior,
        select_loma_pairs,
        write_loma_database,
    )
    from ffba.matching.sift import analyze_sift_schedule_graph

    from .scene import build_rig_reconstruction

    prepared_dir, matching_dir = Path(prepared_dir), Path(matching_dir)
    manifest = json.loads((prepared_dir / "prepared_manifest.json").read_text())
    pixel_scale = projection_pixel_scale(manifest)
    records = json.loads((matching_dir / "active_images.json").read_text())
    initial = np.load(matching_dir / "active_initialization.npz")
    mask_paths, nonempty, mask_identity = resolve_feature_masks(
        prepared_dir, manifest, records, feature_masks, feature_mask_fingerprint
    )
    report_path = matching_dir / "loma_report.json"
    merged_path = matching_dir / "database_merged.db"
    config = {
        "version": 2,
        "prepared_fingerprint": manifest["fingerprint"],
        "projection_fov_degrees": projection_fov_degrees(manifest),
        "projection_pixel_scale": pixel_scale,
        "verification_max_error_pixels": 4.0 * pixel_scale,
        "verification_pixel_threshold_policy": "all_work_pixel_tolerances_v2",
        "feature_masks": mask_identity,
        "image_ids": [r["source_image_id"] for r in records],
        "dino_candidates": dino_candidates,
        "centre_budget": centre_budget,
        "side_budget": side_budget,
        "temporal_window": temporal_window,
        "sufficient_neighbors": sufficient_neighbors,
        "insufficient_neighbors": insufficient_neighbors,
        "untried_neighbors": untried_neighbors,
        "grid_size": grid_size,
        "min_inliers_per_cell": min_inliers_per_cell,
        "min_pair_inliers": min_pair_inliers,
        "min_grid_coverage": min_grid_coverage,
        "sift_configuration": json.loads(
            (matching_dir / "sift_configuration.json").read_text()
        ),
    }
    if config["sift_configuration"].get("feature_masks") != mask_identity:
        raise ValueError("LoMa feature masks disagree with the masks used for SIFT")
    config_path = matching_dir / "loma_configuration.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("LoMa configuration differs; use another output directory")
    had_config = config_path.exists()
    config_path.write_text(json.dumps(config, indent=2))
    if had_config and report_path.exists() and merged_path.exists():
        return merged_path, json.loads(report_path.read_text())
    torch.set_num_threads(8)
    started = time.time()
    names = [r["image_name"] for r in records]
    size = manifest["work_size"]
    retrieval_path = matching_dir / "retrieval.npy"
    retrieval_config = {"prepared_fingerprint": manifest["fingerprint"],
                        "image_ids": config["image_ids"], "feature_masks": mask_identity}
    retrieval_config_path = matching_dir / "retrieval_configuration.json"
    if retrieval_path.exists():
        if (not retrieval_config_path.exists()
                or json.loads(retrieval_config_path.read_text()) != retrieval_config):
            raise ValueError("Retrieval feature-mask identity differs or is missing; use another output directory")
        retrieval = np.load(retrieval_path)
    else:
        images = []
        valid_ids = np.flatnonzero(nonempty)
        for index in valid_ids:
            record = records[index]
            image = cv2.imread(str(prepared_dir / record["path"]))
            mask = load_feature_mask(mask_paths[index], (size, size)).astype(np.uint8)
            rgb = (
                cv2.cvtColor(
                    cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA),
                    cv2.COLOR_BGR2RGB,
                ).astype(np.float32)
                / 255
            )
            valid = cv2.resize(mask, (224, 224), interpolation=cv2.INTER_NEAREST) > 0
            rgb[~valid] = [0.485, 0.456, 0.406]
            images.append(rgb)
        retrieval = np.full((len(records), len(records)), -np.inf, np.float32)
        if images:
            tensor = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2)
            retrieval[np.ix_(valid_ids, valid_ids)] = (
                get_sim_matrix(tensor, device=device, subset_size=16, alpha=0.7)
                .detach().cpu().numpy()
            )
            del tensor
        np.save(retrieval_path, retrieval)
        retrieval_config_path.write_text(json.dumps(retrieval_config, indent=2))
        del images
        torch.cuda.empty_cache()
    pairs = np.asarray([pair for pair in initial["pairs"] if nonempty[pair[0]] and nonempty[pair[1]]], dtype=np.int64).reshape(-1, 2)
    temporal = {tuple(map(int, p)) for p in initial["temporal_pairs"]}
    pool = {
        tuple(map(int, pair)): {"pose"}
        | ({"temporal"} if tuple(pair) in temporal else set())
        for pair in pairs
    }
    axes = initial["extrinsics"][:, 2, :3]
    min_dot = _overlap_min_dot(projection_fov_degrees(manifest))
    for i in range(len(records)):
        if not nonempty[i]:
            continue
        count = 0
        for j in np.argsort(-retrieval[i]):
            if not nonempty[j] or i == j or (
                records[i]["capture_index"] == records[j]["capture_index"]
                and records[i]["lens_index"] == records[j]["lens_index"]
            ):
                continue
            if np.dot(axes[i], axes[j]) < min_dot:
                continue
            pair = tuple(sorted((i, int(j))))
            pool.setdefault(pair, set()).add("dino")
            count += 1
            if count >= dino_candidates:
                break
    sift_report = json.loads((matching_dir / "sift_report.json").read_text())
    sift_pairs = np.asarray(sift_report.get("executed_pairs", pairs), dtype=np.int64).reshape(-1, 2)
    schedule = analyze_sift_schedule_graph(
        matching_dir / "database_sift.db",
        names,
        sift_pairs,
        (size, size),
        legacy_pose_pairs=pairs,
        temporal_pairs=np.asarray(sorted(temporal)).reshape(-1, 2),
        grid_size=grid_size,
        min_inliers_per_cell=min_inliers_per_cell,
        min_pair_inliers=min_pair_inliers,
        min_grid_coverage=min_grid_coverage,
    )
    pair_records = [
        {"pair": list(pair), "sources": sorted(sources)}
        for pair, sources in sorted(pool.items())
    ]
    pair_records = annotate_loma_pairs_with_sift(pair_records, sift_pairs, schedule)
    capture_order = {
        t: i for i, t in enumerate(dict.fromkeys(r["capture_index"] for r in records))
    }
    pair_records, selection = select_loma_pairs(
        pair_records,
        retrieval,
        temporal_window=temporal_window,
        sufficient_neighbors=sufficient_neighbors,
        insufficient_neighbors=insufficient_neighbors,
        untried_neighbors=untried_neighbors,
        capture_indices=[capture_order[r["capture_index"]] for r in records],
    )
    selected = [r for r in pair_records if r["selected"]]
    print(
        f"[DUALFISH] LoMa selected {len(selected)}/{len(pair_records)} pairs",
        flush=True,
    )
    K = np.asarray(manifest["work_intrinsics"])
    result = run_loma_prior(
        [prepared_dir / r["path"] for r in records],
        (size, size),
        np.repeat(K[None], len(records), axis=0),
        selected,
        device=device,
        match_batch_size=match_batch_size,
        extract_batch_size=extract_batch_size,
        preprocess_workers=preprocess_workers,
        geometry_workers=geometry_workers,
        feature_cache=feature_cache,
        feature_masks=mask_paths,
        keypoint_limits=[
            centre_budget if r["view_name"] == "center" else side_budget
            for r in records
        ],
        geometry_max_error=4.0 * pixel_scale,
    )
    learned_path = matching_dir / "database_loma.db"
    write_loma_database(learned_path, names, (size, size), K, result)
    merge_colmap_databases(
        str(matching_dir / "database_sift.db"),
        str(learned_path),
        str(merged_path),
        primary_features_first=True,
    )
    seed = build_rig_reconstruction(
        records,
        initial["capture_indices"],
        initial["rig_from_world"],
        initial["back_from_rig"],
        K,
        size,
    )
    restore_database_rig(merged_path, seed)
    report = {
        "selection": selection,
        "runtime": result.stats,
        "seconds": time.time() - started,
        "num_verified_pairs": len(result.geometries),
        "database": str(merged_path),
        "centre_budget": centre_budget,
        "side_budget": side_budget,
        "masks_applied_before_detector_topk": True,
        "feature_masks": mask_identity,
        "projection_pixel_scale": pixel_scale,
        "verification_max_error_pixels": 4.0 * pixel_scale,
        "verification_pixel_threshold_policy": "all_work_pixel_tolerances_v2",
        "empty_mask_image_ids": [record["image_id"] for record, valid in zip(records, nonempty, strict=True) if not valid],
    }
    report_path.write_text(json.dumps(report, indent=2, default=str))
    (matching_dir / "loma_pairs.json").write_text(
        json.dumps(result.pair_records, indent=2, default=str)
    )
    return merged_path, report
