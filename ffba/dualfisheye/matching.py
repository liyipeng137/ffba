"""Capture-aware candidates and fixed-K, masked feature databases."""

import json
import time
from pathlib import Path

import cv2
import numpy as np

from .scene import active_records, build_rig_reconstruction, write_database_identities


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
        records, extrinsics, temporal_window, pose_neighbors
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
    )


def build_candidate_pairs(records, extrinsics, temporal_window=2, pose_neighbors=6):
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
    # Circumscribed cone for a 110x110-degree rectangle; candidates are conservative.
    corner_angle = np.arctan(np.sqrt(2) * np.tan(np.deg2rad(55)))
    min_dot = np.cos(min(np.pi, 2 * corner_angle + np.deg2rad(5)))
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
):
    import pycolmap

    output, prepared_dir = Path(output), Path(prepared_dir)
    output.mkdir(parents=True, exist_ok=True)
    database_path = output / "database_sift.db"
    report_path = output / "sift_report.json"
    config = {
        "image_ids": [r["source_image_id"] for r in records],
        "centre_budget": centre_budget,
        "side_budget": side_budget,
        "pairs": pairs.tolist(),
        "prepared_dir": str(prepared_dir.resolve()),
        "version": 1,
    }
    config_path = output / "sift_configuration.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("SIFT configuration differs; use another output directory")
    config_path.write_text(json.dumps(config))
    if report_path.exists() and database_path.exists():
        return database_path, json.loads(report_path.read_text())
    started = time.time()
    raw_database_path = output / "database_sift_raw.db"
    if not raw_database_path.exists():
        database = pycolmap.Database.open(str(raw_database_path))
        write_database_identities(database, reconstruction)
        database.close()
    reader = pycolmap.ImageReaderOptions(
        camera_model="SIMPLE_PINHOLE", mask_path=prepared_dir / "masks"
    )
    options = pycolmap.FeatureExtractionOptions(
        num_threads=16,
        use_gpu=str(device).startswith("cuda"),
        gpu_index=device.split(":")[1] if ":" in device else "0",
    )
    options.max_image_size = reconstruction.cameras[1].width
    # Oversample detection before masking and selecting the smaller working budget.
    options.sift.max_num_features = max(4096, centre_budget, side_budget)
    pycolmap.extract_features(
        raw_database_path,
        prepared_dir / "images",
        [r["image_name"] for r in records],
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
        for record in records:
            image_id = record["image_id"]
            source = raw.read_image_with_name(record["image_name"])
            points = np.asarray(raw.read_keypoints(source.image_id))
            descriptors = raw.read_descriptors(source.image_id)
            mask = cv2.imread(
                str(prepared_dir / record["mask_path"]), cv2.IMREAD_GRAYSCALE
            )
            if mask is None:
                raise ValueError(f"Missing SIFT mask: {record['image_name']}")
            xy = np.floor(points[:, :2]).astype(int)
            valid = (
                (xy[:, 0] >= 0)
                & (xy[:, 0] < mask.shape[1])
                & (xy[:, 1] >= 0)
                & (xy[:, 1] < mask.shape[0])
            )
            valid_ids = np.flatnonzero(valid)
            valid[valid_ids] &= mask[xy[valid_ids, 1], xy[valid_ids, 0]] > 0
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
    pair_path.write_text(
        "".join(
            f"{records[i]['image_name']} {records[j]['image_name']}\n" for i, j in pairs
        )
    )
    pairing = pycolmap.ImportedPairingOptions(match_list_path=pair_path)
    matching = pycolmap.FeatureMatchingOptions(
        num_threads=16,
        use_gpu=str(device).startswith("cuda"),
        gpu_index=device.split(":")[1] if ":" in device else "0",
    )
    pycolmap.match_image_pairs(
        database_path=database_path, matching_options=matching, pairing_options=pairing
    )
    report = {
        "num_images": len(records),
        "num_candidate_pairs": len(pairs),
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
    records = json.loads((matching_dir / "active_images.json").read_text())
    initial = np.load(matching_dir / "active_initialization.npz")
    report_path = matching_dir / "loma_report.json"
    merged_path = matching_dir / "database_merged.db"
    config = {
        "version": 2,
        "prepared_fingerprint": manifest["fingerprint"],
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
    if retrieval_path.exists():
        retrieval = np.load(retrieval_path)
    else:
        images = []
        for record in records:
            image = cv2.imread(str(prepared_dir / record["path"]))
            mask = cv2.imread(
                str(prepared_dir / record["mask_path"]), cv2.IMREAD_GRAYSCALE
            )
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
        tensor = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2)
        retrieval = (
            get_sim_matrix(tensor, device=device, subset_size=16, alpha=0.7)
            .detach()
            .cpu()
            .numpy()
        )
        np.save(retrieval_path, retrieval)
        del tensor, images
        torch.cuda.empty_cache()
    pairs = initial["pairs"]
    temporal = {tuple(map(int, p)) for p in initial["temporal_pairs"]}
    pool = {
        tuple(map(int, pair)): {"pose"}
        | ({"temporal"} if tuple(pair) in temporal else set())
        for pair in pairs
    }
    axes = initial["extrinsics"][:, 2, :3]
    min_dot = np.cos(2 * np.arctan(np.sqrt(2) * np.tan(np.deg2rad(55))) + np.deg2rad(5))
    for i in range(len(records)):
        count = 0
        for j in np.argsort(-retrieval[i]):
            if i == j or (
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
    schedule = analyze_sift_schedule_graph(
        matching_dir / "database_sift.db",
        names,
        pairs,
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
    pair_records = annotate_loma_pairs_with_sift(pair_records, pairs, schedule)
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
        mask_paths=[prepared_dir / r["mask_path"] for r in records],
        keypoint_limits=[
            centre_budget if r["view_name"] == "center" else side_budget
            for r in records
        ],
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
    }
    report_path.write_text(json.dumps(report, indent=2, default=str))
    (matching_dir / "loma_pairs.json").write_text(
        json.dumps(result.pair_records, indent=2, default=str)
    )
    return merged_path, report
