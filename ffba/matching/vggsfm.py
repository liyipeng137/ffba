"""matching / vggsfm for the formal SIFT + prior + BAE pipeline."""

import time
from collections import defaultdict
from functools import lru_cache

import numpy as np
import torch

from ffba.masks import load_feature_mask, points_valid


def sample_query_points(keypoints, max_points):
    if keypoints.shape[0] <= max_points:
        return keypoints
    indices = np.linspace(0, keypoints.shape[0] - 1, max_points, dtype=np.int64)
    return keypoints[indices]


def apply_image_change(points, image_change):
    points = np.asarray(points, dtype=np.float32).copy()
    points[..., 0] = points[..., 0] * image_change[0] + image_change[2]
    points[..., 1] = points[..., 1] * image_change[1] + image_change[3]
    return points


def invert_image_change(points, image_change):
    points = np.asarray(points, dtype=np.float32).copy()
    points[..., 0] = (points[..., 0] - image_change[2]) / image_change[0]
    points[..., 1] = (points[..., 1] - image_change[3]) / image_change[1]
    return points


def prepare_vggsfm_tracker_images(args, images):
    from ffba.runtime import _ensure_gluemap_imports

    if args.vggsfm_tracker_input == "native":
        return (
            images,
            None,
            {
                "tracker_input": "native",
                "tracker_image_size_hw": [
                    int(images.shape[-2]),
                    int(images.shape[-1]),
                ],
            },
        )

    _ensure_gluemap_imports()
    from gluemap.utils.load_fn import (  # noqa: PLC0415
        load_and_preprocess_images_1024,
    )

    images_cpu = [images[idx].detach().cpu() for idx in range(images.shape[0])]
    images_1024, image_changes_1024 = load_and_preprocess_images_1024(images_cpu)
    image_changes_1024 = np.asarray(image_changes_1024, dtype=np.float32)
    return (
        images_1024,
        image_changes_1024,
        {
            "tracker_input": "1024",
            "tracker_image_size_hw": [
                int(images_1024.shape[-2]),
                int(images_1024.shape[-1]),
            ],
        },
    )


@torch.no_grad()
def _extract_masked_aliked(extractor, image, work_mask, image_change=None):
    """Mask ALIKED's dense scores before its native NMS/top-K selection.

    The instance-local adapter preserves LightGlue's resize and subpixel logic;
    scores are gated in the original working-image pixel domain.
    """
    original = extractor.extract_dense_map
    tracker_h, tracker_w = image.shape[-2:]

    def masked_dense(resized):
        features, scores = original(resized)
        h, w = scores.shape[-2:]
        yy, xx = np.indices((h, w))
        pixels = np.stack(((xx + .5) * tracker_w / w - .5,
                           (yy + .5) * tracker_h / h - .5), axis=-1).reshape(-1, 2)
        if image_change is not None:
            pixels = invert_image_change(pixels, image_change)
        valid = points_valid(pixels, work_mask).reshape(h, w)
        valid = torch.from_numpy(valid).to(device=scores.device)
        return features, scores.masked_fill(~valid[None, None], 0)

    extractor.extract_dense_map = masked_dense
    try:
        return extractor.extract(image)
    finally:
        extractor.extract_dense_map = original


@torch.no_grad()
def build_vggsfm_query_points(
    args, tracker_images, features=None, tracker_image_changes=None, feature_masks=None,
    work_image_size_hw=None,
):
    from ffba.runtime import _ensure_gluemap_imports

    _ensure_gluemap_imports()
    from lightglue import ALIKED  # noqa: PLC0415

    t0 = time.time()
    extractor = (
        ALIKED(
            max_num_keypoints=args.vggsfm_query_points,
            detection_threshold=args.aliked_detection_threshold,
        )
        .eval()
        .to(args.device)
    )
    query_points = []
    empty_indices, mask_rejections = [], []
    if feature_masks is not None and len(feature_masks) != len(tracker_images):
        raise ValueError("VGGSfM feature mask/image count mismatch")
    for idx in range(tracker_images.shape[0]):
        path = feature_masks[idx] if feature_masks is not None else None
        valid = load_feature_mask(path, work_image_size_hw or tracker_images.shape[-2:]) if path is not None else None
        if valid is not None and not valid.any():
            empty_indices.append(idx)
            query_points.append(np.empty((0, 2), np.float32))
            mask_rejections.append(0)
            continue
        image = tracker_images[idx : idx + 1].to(args.device)
        change = tracker_image_changes[idx] if tracker_image_changes is not None else None
        feats = extractor.extract(image) if valid is None else _extract_masked_aliked(extractor, image, valid, change)
        keypoints = feats["keypoints"][0].detach().cpu().numpy().astype(np.float32)
        before = len(keypoints)
        if valid is not None:
            work_points = invert_image_change(keypoints, change) if change is not None else keypoints
            keypoints = keypoints[points_valid(work_points, valid)]
        mask_rejections.append(before - len(keypoints))
        query_points.append(keypoints)

    return query_points, {
        "query_source": "aliked",
        "aliked_detection_threshold": args.aliked_detection_threshold,
        "query_counts": [int(points.shape[0]) for points in query_points],
        "query_extraction_time": time.time() - t0,
        "empty_valid_region_indices": empty_indices,
        "query_mask_rejections": mask_rejections,
    }


@torch.no_grad()
def precompute_vggsfm_tracker_fmaps(tracker, args, tracker_images, chunk_size=32, image_indices=None):
    t0 = time.time()
    chunk_size = int(chunk_size)
    if chunk_size <= 0:
        raise ValueError("chunk_size must be >= 1")

    identities = list(range(len(tracker_images))) if image_indices is None else list(image_indices)
    num_images = len(identities)
    if not num_images:
        return None, {"enabled": False, "image_indices": [], "num_images": 0, "seconds": 0., "cache_bytes": 0,
                      "storage_dtype": "none", "storage_device": "cpu", "resident_on_tracker_device": False}
    tracker_device = torch.device(args.device)
    use_cuda_cache = tracker_device.type == "cuda"
    cache_budget_fraction = 0.5
    tracker_fmaps = None
    storage_dtype = torch.float32
    free_cuda_bytes_before_cache = None
    estimated_cache_bytes = None
    fallback_reason = None

    # Keep the CUDA allocator cache warm across VGGSfM preprocessing chunks.
    # if use_cuda_cache:
    #     torch.cuda.empty_cache()

    for start in range(0, num_images, chunk_size):
        end = min(start + chunk_size, num_images)
        images_chunk = (tracker_images[start:end] if image_indices is None else tracker_images[identities[start:end]])
        images_chunk = images_chunk.to(tracker_device, non_blocking=True)
        fmaps_chunk = tracker.process_images_to_fmaps(images_chunk)

        if tracker_fmaps is None:
            full_shape = (num_images, *fmaps_chunk.shape[1:])
            if use_cuda_cache:
                storage_dtype = (
                    torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                )
                element_size = torch.empty((), dtype=storage_dtype).element_size()
                estimated_cache_bytes = int(np.prod(full_shape)) * element_size
                free_cuda_bytes_before_cache, _ = torch.cuda.mem_get_info(
                    tracker_device
                )
                cache_budget_bytes = int(
                    free_cuda_bytes_before_cache * cache_budget_fraction
                )
                if estimated_cache_bytes > cache_budget_bytes:
                    fallback_reason = (
                        "estimated compressed fmap cache exceeds 50% of "
                        "currently free CUDA memory"
                    )
                else:
                    try:
                        tracker_fmaps = torch.empty(
                            full_shape,
                            dtype=storage_dtype,
                            device=tracker_device,
                        )
                    except torch.OutOfMemoryError:
                        fallback_reason = "CUDA allocation failed"
                        # torch.cuda.empty_cache()

            if tracker_fmaps is None:
                # Preserve the previous FP32 CPU-cache behavior when the
                # compressed resident cache would leave too little workspace
                # for the tracker itself.
                storage_dtype = torch.float32
                tracker_fmaps = torch.empty(
                    full_shape,
                    dtype=storage_dtype,
                    device="cpu",
                )

        tracker_fmaps[start:end].copy_(fmaps_chunk.detach(), non_blocking=True)
        del images_chunk, fmaps_chunk
        # Keep the CUDA allocator cache warm for the next chunk.
        # if use_cuda_cache:
        #     torch.cuda.empty_cache()

    cache_bytes = tracker_fmaps.numel() * tracker_fmaps.element_size()
    resident_on_tracker_device = tracker_fmaps.device.type == tracker_device.type and (
        tracker_device.index is None
        or tracker_fmaps.device.index == tracker_device.index
    )
    return tracker_fmaps, {
        "enabled": True,
        "image_indices": identities,
        "chunk_size": int(chunk_size),
        "seconds": time.time() - t0,
        "shape": [int(v) for v in tracker_fmaps.shape],
        "storage_device": str(tracker_fmaps.device),
        "storage_dtype": str(tracker_fmaps.dtype).removeprefix("torch."),
        "resident_on_tracker_device": resident_on_tracker_device,
        "cache_bytes": int(cache_bytes),
        "estimated_compressed_cache_bytes": estimated_cache_bytes,
        "free_cuda_bytes_before_cache": free_cuda_bytes_before_cache,
        "cuda_cache_budget_fraction": (
            cache_budget_fraction if use_cuda_cache else None
        ),
        "fallback_reason": fallback_reason,
    }


@torch.no_grad()
def run_vggsfm_prior_tracks(
    args,
    images,
    features,
    pairs,
    metadata,
    extrinsic,
    image_names,
    groups=None,
    group_stats=None,
    feature_masks=None,
):
    from ffba.geometry import camera_viewing_axes_from_w2c
    from ffba.reporting.statistics import summarize_distribution
    from ffba.runtime import _ensure_gluemap_imports, debug

    if not args.path_tracker:
        raise ValueError("--path_tracker is required")
    group_batch_size = int(getattr(args, "vggsfm_group_batch_size", 1))
    if group_batch_size <= 0:
        raise ValueError("vggsfm_group_batch_size must be >= 1")
    if feature_masks is not None and len(feature_masks) != len(image_names):
        raise ValueError("VGGSfM feature mask/image count mismatch")

    @lru_cache(maxsize=8)
    def work_mask(index):
        path = feature_masks[index] if feature_masks is not None else None
        return load_feature_mask(path, tuple(images.shape[-2:])) if path is not None else None

    empty_mask_indices = ([i for i in range(len(image_names))
                           if work_mask(i) is not None and not work_mask(i).any()]
                          if feature_masks is not None else [])
    if groups is None or group_stats is None:
        raise ValueError("VGGSfM tracking requires preselected sparse-center groups")
    if feature_masks is not None and len(empty_mask_indices) == len(image_names):
        # No tracker or ALIKED weights are needed when every valid region is empty.
        _, fmap_stats = precompute_vggsfm_tracker_fmaps(None, args, images, image_indices=[])
        return [], {
            "num_groups": len(groups), "num_tracks": 0, "num_observations": 0,
            "neighbors_per_center": args.neighbors_per_center, "group_strategy": args.group_strategy,
            "batching": {"configured_batch_size": group_batch_size, "num_buckets": 0, "num_forward_calls": 0,
                         "zero_query_group_count": len(groups), "zero_query_centers": [int(group[0]) for group in groups],
                         "no_valid_neighbor_centers": [], "effective_batch_size_histogram": {}, "buckets": []},
            "group_stats": group_stats, "feature_masks": {"enabled": True, "empty_valid_region_indices": empty_mask_indices,
                                                           "image_statuses": ["empty_valid_region"] * len(image_names)},
            "query_points": args.vggsfm_query_points, "query_source": "aliked",
            "query_counts": [0] * len(image_names), "query_extraction_time": 0., "query_mask_rejections": [0] * len(image_names),
            "workload": {"total_neighbor_slots": 0, "actual_query_points": 0, "attempted_query_views": 0},
            "neighbor_rank_stats": [], "precompute_fmaps": fmap_stats, "group_tracking_time": 0.,
            "query_track_stats": {"total_queries": 0, "valid_center_queries": 0, "invalid_center_queries": 0,
                                  "queries_forming_tracks": 0, "queries_without_accepted_neighbor": 0,
                                  "forming_track_rate": 0., "forming_track_rate_valid_centers": 0.,
                                  "track_length": summarize_distribution([]), "accepted_neighbor_observations": 0,
                                  "observation_count_consistent": True},
            "skip_reason": "all_valid_regions_empty",
        }

    _ensure_gluemap_imports()
    from vggsfm.vggsfm_tracker import TrackerPredictor  # noqa: PLC0415

    tracker = TrackerPredictor().eval().to(args.device)
    tracker.load_state_dict(
        torch.load(args.path_tracker, map_location="cpu", weights_only=False)
    )

    viewing_axes = camera_viewing_axes_from_w2c(extrinsic)
    if feature_masks is not None:
        # Keep original image identities; a zero-query image may still be an
        # eligible neighbor, whereas an empty valid region never is.
        groups = [[group[0], *(index for index in group[1:] if index not in empty_mask_indices)] for group in groups]
    observations = 0
    tracker_images, tracker_image_changes, tracker_stats = (
        prepare_vggsfm_tracker_images(args, images)
    )
    mask_arguments = ({"feature_masks": feature_masks, "work_image_size_hw": tuple(images.shape[-2:])}
                      if feature_masks is not None else {})
    query_points_per_image, query_stats = build_vggsfm_query_points(
        args,
        tracker_images,
        features,
        tracker_image_changes=tracker_image_changes,
        **mask_arguments,
    )
    tracker_fmaps, fmaps_stats = (precompute_vggsfm_tracker_fmaps(tracker, args, tracker_images)
                                 if feature_masks is None else (None, None))
    tracker_parameter = next(tracker.parameters())
    tracker_device = tracker_parameter.device
    tracker_dtype = tracker_parameter.dtype

    neighbor_rank_stats = [
        {
            "rank": rank,
            "pair_count": 0,
            "rotation_valid_pairs": 0,
            "unfiltered_pairs": 0,
            "unclassified_pairs": 0,
            "pairs_executed": 0,
            "pairs_with_accepted_observations": 0,
            "attempted_queries": 0,
            "visibility_pass": 0,
            "score_pass": 0,
            "in_bounds_pass": 0,
            "accepted_observations": 0,
        }
        for rank in range(1, int(args.neighbors_per_center) + 1)
    ]
    rotation_threshold = getattr(args, "pair_pose_rotation_threshold", None)
    total_neighbor_slots = 0
    for group in groups:
        center = int(group[0])
        total_neighbor_slots += max(len(group) - 1, 0)
        for rank, image_idx in enumerate(group[1:], start=1):
            rank_stats = neighbor_rank_stats[rank - 1]
            rank_stats["pair_count"] += 1
            if rotation_threshold is None:
                rank_stats["unclassified_pairs"] += 1
                continue
            dot = float(np.dot(viewing_axes[center], viewing_axes[int(image_idx)]))
            angle = float(np.rad2deg(np.arccos(np.clip(dot, -1.0, 1.0))))
            if angle < rotation_threshold:
                rank_stats["rotation_valid_pairs"] += 1
            else:
                rank_stats["unfiltered_pairs"] += 1

    total_queries = 0
    valid_center_queries = 0
    attempted_query_views = 0
    tracks_by_group = {}
    track_lengths_by_group = {}
    t_group = time.time()
    tracking_buckets = defaultdict(list)
    zero_query_centers = []
    no_neighbor_centers = []
    for group_order, group in enumerate(groups):
        group = [int(image_idx) for image_idx in group]
        center = int(group[0])
        query_np = sample_query_points(
            query_points_per_image[center], args.vggsfm_query_points
        )
        if query_np.shape[0] == 0:
            zero_query_centers.append(center)
            continue
        if feature_masks is not None and len(group) < 2:
            no_neighbor_centers.append(center)
            continue
        num_queries = int(query_np.shape[0])
        total_queries += num_queries
        attempted_query_views += num_queries * max(len(group) - 1, 0)
        tracking_buckets[(len(group), num_queries)].append(
            (group_order, group, query_np)
        )

    fmap_indices = None
    if feature_masks is not None:
        active = sorted({int(index) for jobs in tracking_buckets.values() for _, group, _ in jobs for index in group})
        tracker_fmaps, fmaps_stats = precompute_vggsfm_tracker_fmaps(
            tracker, args, tracker_images, image_indices=active)
        fmap_indices = {original: compact for compact, original in enumerate(active)}

    bucket_stats = []
    num_forward_calls = 0
    effective_batch_size_histogram = defaultdict(int)
    for bucket_index, ((group_size, query_count), jobs) in enumerate(
        sorted(tracking_buckets.items()),
        start=1,
    ):
        group_count = len(jobs)
        batch_count = (group_count + group_batch_size - 1) // group_batch_size
        tail_batch_size = group_count % group_batch_size or min(
            group_batch_size, group_count
        )
        bucket_stat = {
            "bucket_index": int(bucket_index),
            "group_size": int(group_size),
            "neighbors_per_group": int(group_size - 1),
            "query_points": int(query_count),
            "group_count": int(group_count),
            "batch_count": int(batch_count),
            "tail_batch_size": int(tail_batch_size),
        }
        bucket_stats.append(bucket_stat)
        debug(
            args,
            "VGGSfM batch bucket "
            f"{bucket_index}/{len(tracking_buckets)}: "
            f"group_size={group_size}, query_points={query_count}, "
            f"groups={group_count}, batches={batch_count}, "
            f"tail_batch_size={tail_batch_size}",
        )

    debug(
        args,
        "VGGSfM batch bucketing done: "
        f"buckets={len(bucket_stats)}, batch_size={group_batch_size}, "
        f"runnable_groups={sum(len(jobs) for jobs in tracking_buckets.values())}, "
        f"zero_query_groups={len(zero_query_centers)}, "
        f"query_points_per_bucket="
        f"{[item['query_points'] for item in bucket_stats]}",
    )

    h, w = metadata["image_size_hw"]
    for (group_size, query_count), jobs in sorted(tracking_buckets.items()):
        for batch_start in range(0, len(jobs), group_batch_size):
            batch_jobs = jobs[batch_start : batch_start + group_batch_size]
            actual_batch_size = len(batch_jobs)
            num_forward_calls += 1
            effective_batch_size_histogram[actual_batch_size] += 1

            group_indices_np = np.asarray(
                [group for _group_order, group, _query_np in batch_jobs],
                dtype=np.int64,
            )
            group_tensor = None
            if args.vggsfm_fine_tracking:
                tracker_image_indices = torch.as_tensor(
                    group_indices_np,
                    dtype=torch.long,
                    device=tracker_images.device,
                )
                group_tensor = tracker_images[tracker_image_indices].to(tracker_device)
            tracker_fmap_indices = torch.as_tensor(
                (group_indices_np if fmap_indices is None else
                 np.asarray([[fmap_indices[int(index)] for index in group] for group in group_indices_np])),
                dtype=torch.long,
                device=tracker_fmaps.device,
            )
            group_fmaps = tracker_fmaps[tracker_fmap_indices].to(
                device=tracker_device,
                dtype=tracker_dtype,
                non_blocking=True,
            )
            query = torch.from_numpy(
                np.stack([query_np for _group_order, _group, query_np in batch_jobs])
            ).to(tracker_device, dtype=torch.float32)
            pred_track_batch, _, pred_vis_batch, pred_score_batch = tracker(
                group_tensor,
                query,
                fmaps=group_fmaps,
                fine_tracking=args.vggsfm_fine_tracking,
            )
            del group_fmaps, group_tensor, query
            pred_track_batch = pred_track_batch.detach().cpu().numpy()
            pred_vis_batch = pred_vis_batch.detach().cpu().numpy()
            pred_score_batch = pred_score_batch.detach().cpu().numpy()

            for batch_index, (group_order, group, query_np) in enumerate(batch_jobs):
                center = int(group[0])
                num_queries = int(query_np.shape[0])
                pred_track = pred_track_batch[batch_index]
                pred_vis = pred_vis_batch[batch_index]
                pred_score = pred_score_batch[batch_index]

                center_points = query_np.astype(np.float32, copy=True)
                if tracker_image_changes is not None:
                    center_points = invert_image_change(
                        center_points, tracker_image_changes[center]
                    )
                center_valid = (
                    (center_points[:, 0] >= 0)
                    & (center_points[:, 0] < w)
                    & (center_points[:, 1] >= 0)
                    & (center_points[:, 1] < h)
                )
                if feature_masks is not None and work_mask(center) is not None:
                    center_valid &= points_valid(center_points, work_mask(center))
                valid_center_queries += int(center_valid.sum())

                accepted_neighbor_masks = {}
                mapped_neighbor_tracks = {}
                for local_idx, image_idx in enumerate(group[1:], start=1):
                    rank_stats = neighbor_rank_stats[local_idx - 1]
                    rank_stats["pairs_executed"] += 1
                    rank_stats["attempted_queries"] += num_queries

                    visibility_values = np.asarray(pred_vis[local_idx]).reshape(-1)
                    score_values = np.asarray(pred_score[local_idx]).reshape(-1)
                    if (
                        visibility_values.size != num_queries
                        or score_values.size != num_queries
                    ):
                        raise ValueError(
                            "VGGSfM visibility/score output does not match query "
                            f"count: queries={num_queries}, "
                            f"visibility={visibility_values.shape}, "
                            f"score={score_values.shape}"
                        )
                    visibility_pass = visibility_values >= args.vggsfm_vis_threshold
                    score_pass = visibility_pass & (
                        score_values >= args.vggsfm_score_threshold
                    )
                    neighbor_points = pred_track[local_idx].astype(
                        np.float32, copy=True
                    )
                    if tracker_image_changes is not None:
                        neighbor_points = invert_image_change(
                            neighbor_points,
                            tracker_image_changes[int(image_idx)],
                        )
                    in_bounds_pass = (
                        score_pass
                        & (neighbor_points[:, 0] >= 0)
                        & (neighbor_points[:, 0] < w)
                        & (neighbor_points[:, 1] >= 0)
                        & (neighbor_points[:, 1] < h)
                    )
                    accepted = in_bounds_pass & center_valid
                    if feature_masks is not None and work_mask(int(image_idx)) is not None:
                        accepted &= points_valid(neighbor_points, work_mask(int(image_idx)))

                    rank_stats["visibility_pass"] += int(visibility_pass.sum())
                    rank_stats["score_pass"] += int(score_pass.sum())
                    rank_stats["in_bounds_pass"] += int(in_bounds_pass.sum())
                    rank_stats["accepted_observations"] += int(accepted.sum())
                    if accepted.any():
                        rank_stats["pairs_with_accepted_observations"] += 1
                    accepted_neighbor_masks[local_idx] = accepted
                    mapped_neighbor_tracks[local_idx] = neighbor_points

                group_tracks = []
                group_track_lengths = []
                for point_idx in range(num_queries):
                    if not center_valid[point_idx]:
                        continue
                    obs = [(center, center_points[point_idx])]
                    for local_idx, image_idx in enumerate(group[1:], start=1):
                        if not accepted_neighbor_masks[local_idx][point_idx]:
                            continue
                        obs.append(
                            (
                                int(image_idx),
                                mapped_neighbor_tracks[local_idx][point_idx],
                            )
                        )
                    if len(obs) >= 2:
                        observations += len(obs)
                        group_tracks.append(obs)
                        group_track_lengths.append(len(obs))
                tracks_by_group[group_order] = group_tracks
                track_lengths_by_group[group_order] = group_track_lengths
    tracks = []
    track_lengths = []
    for group_order in range(len(groups)):
        tracks.extend(tracks_by_group.get(group_order, []))
        track_lengths.extend(track_lengths_by_group.get(group_order, []))
    group_tracking_time = time.time() - t_group
    debug(
        args,
        "VGGSfM batch tracking done: "
        f"forward_calls={num_forward_calls}, "
        f"effective_batch_size_histogram="
        f"{dict(sorted(effective_batch_size_histogram.items()))}",
    )

    for rank_stats in neighbor_rank_stats:
        attempted = rank_stats["attempted_queries"]
        for count_key, rate_key in (
            ("visibility_pass", "visibility_pass_rate"),
            ("score_pass", "score_pass_rate"),
            ("in_bounds_pass", "in_bounds_pass_rate"),
            ("accepted_observations", "accepted_observation_rate"),
        ):
            rank_stats[rate_key] = (
                float(rank_stats[count_key] / attempted) if attempted > 0 else 0.0
            )

    accepted_neighbor_observations = int(
        sum(rank["accepted_observations"] for rank in neighbor_rank_stats)
    )
    queries_forming_tracks = len(tracks)
    observation_counts = np.zeros(len(image_names), dtype=int)
    for track in tracks:
        for index in {int(index) for index, _ in track}:
            observation_counts[index] += 1
    image_statuses = [
        "empty_valid_region" if index in empty_mask_indices else "matched" if count else
        "no_detected_features" if len(query_points_per_image[index]) == 0 else "no_verified_observations"
        for index, count in enumerate(observation_counts)]
    return tracks, {
        "num_groups": len(groups),
        "num_tracks": len(tracks),
        "num_observations": observations,
        "neighbors_per_center": args.neighbors_per_center,
        "group_strategy": args.group_strategy,
        "batching": {
            "configured_batch_size": int(group_batch_size),
            "num_buckets": int(len(bucket_stats)),
            "num_forward_calls": int(num_forward_calls),
            "zero_query_group_count": int(len(zero_query_centers)),
            "zero_query_centers": [int(center) for center in zero_query_centers],
            "no_valid_neighbor_centers": [int(center) for center in no_neighbor_centers],
            "effective_batch_size_histogram": {
                str(batch_size): int(count)
                for batch_size, count in sorted(effective_batch_size_histogram.items())
            },
            "buckets": bucket_stats,
        },
        "group_stats": group_stats,
        "feature_masks": {"enabled": feature_masks is not None, "empty_valid_region_indices": empty_mask_indices,
                          "image_statuses": image_statuses},
        "observations_per_image": observation_counts.tolist(),
        "query_points": args.vggsfm_query_points,
        "workload": {
            "total_neighbor_slots": int(total_neighbor_slots),
            "actual_query_points": int(total_queries),
            "attempted_query_views": int(attempted_query_views),
        },
        "neighbor_rank_stats": neighbor_rank_stats,
        "query_track_stats": {
            "total_queries": int(total_queries),
            "valid_center_queries": int(valid_center_queries),
            "invalid_center_queries": int(total_queries - valid_center_queries),
            "queries_forming_tracks": int(queries_forming_tracks),
            "queries_without_accepted_neighbor": int(
                valid_center_queries - queries_forming_tracks
            ),
            "forming_track_rate": (
                float(queries_forming_tracks / total_queries)
                if total_queries > 0
                else 0.0
            ),
            "forming_track_rate_valid_centers": (
                float(queries_forming_tracks / valid_center_queries)
                if valid_center_queries > 0
                else 0.0
            ),
            "track_length": summarize_distribution(track_lengths),
            "accepted_neighbor_observations": accepted_neighbor_observations,
            "observation_count_consistent": bool(
                accepted_neighbor_observations == observations - len(tracks)
            ),
        },
        "precompute_fmaps": fmaps_stats,
        "group_tracking_time": group_tracking_time,
        **tracker_stats,
        **query_stats,
    }
