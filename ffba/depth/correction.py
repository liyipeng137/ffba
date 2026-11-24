"""Align dense camera-Z maps to one final COLMAP scene scale."""

from pathlib import Path

import cv2
import numpy as np

from .colmap import depth_key
from .monocular_alignment import build_sparse_anchor_index


PER_FRAME_MIN_ANCHORS = 50
PER_FRAME_MAX_SCALE_RATIO = 2.0


def save_depth_three_formats(depth, stem, out_dir):
    out_dir = Path(out_dir)
    key = Path(str(stem))
    if key.is_absolute() or ".." in key.parts or str(key) == ".":
        raise ValueError("Depth output key must be a safe relative path")
    stem = key.as_posix()
    u16_dir = out_dir / "depth_u16"
    vis_dir = out_dir / "depth_vis"
    npy_dir = out_dir / "depth_npy"
    for d in (u16_dir, vis_dir, npy_dir):
        d.mkdir(parents=True, exist_ok=True)

    depth = np.asarray(depth)
    if depth.ndim != 2 or not np.issubdtype(depth.dtype, np.number):
        raise ValueError("Depth output must be a numeric HxW camera-Z array")
    depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0).astype(
        np.float32, copy=False
    )
    depth = np.maximum(depth, 0)
    u16_max = np.iinfo(np.uint16).max
    depth_u16 = (np.minimum(depth, u16_max / 1000.0) * 1000.0).astype(np.uint16)
    base_name = stem + ".png"

    for directory in (u16_dir, vis_dir, npy_dir):
        (directory / key).parent.mkdir(parents=True, exist_ok=True)

    if not cv2.imwrite(str(u16_dir / base_name), depth_u16):
        raise OSError(f"Cannot write depth PNG: {u16_dir / base_name}")
    np.save(str(npy_dir / (stem + ".npy")), depth)

    valid_mask = np.isfinite(depth) & (depth > 0)
    if np.any(valid_mask):
        d = depth[valid_mask]
        d_min = np.percentile(d, 2.0)
        d_max = np.percentile(d, 98.0)
        spread = d_max - d_min
        if spread <= 0:
            spread = 1e-6
        depth_norm = np.clip(depth - d_min, 0.0, spread) / spread
        depth_vis_u8 = (depth_norm * 255.0).astype(np.uint8)
        depth_vis_u8[~valid_mask] = 0
        depth_color = cv2.applyColorMap(depth_vis_u8, cv2.COLORMAP_TURBO)
    else:
        h, w = depth.shape[:2]
        depth_color = np.zeros((h, w, 3), dtype=np.uint8)
    if not cv2.imwrite(str(vis_dir / base_name), depth_color):
        raise OSError(f"Cannot write depth visualization: {vis_dir / base_name}")


def _load_work_depth(path, shape):
    depth = np.load(path, mmap_mode="r", allow_pickle=False)
    if depth.shape != shape or depth.dtype.kind != "f" or depth.dtype.itemsize != 4:
        raise ValueError(f"Expected float32 camera-Z depth on the {shape} work grid: {path}")
    return depth


def _relative_residual_stats(log_ratios, log_scale):
    if not log_ratios.size:
        return None, None, None
    with np.errstate(over="ignore", invalid="ignore"):
        signed_rel = np.expm1(log_scale - log_ratios)
        abs_rel = np.abs(signed_rel)
        stats = np.median(signed_rel), np.median(abs_rel), np.percentile(abs_rel, 90)
    return tuple(float(value) if np.isfinite(value) else None for value in stats)


def run_scene_scale_correction(cameras, images, points, depth_dir, output, *, min_anchors=8,
                               max_reprojection_error=4.0, min_track_views=3,
                               per_frame_align: bool = False):
    """Fit one scene scale, then optionally apply credible per-frame scales."""
    if isinstance(min_anchors, bool) or not isinstance(min_anchors, (int, np.integer)) or min_anchors < 1:
        raise ValueError("min_anchors must be a positive integer")
    if (isinstance(min_track_views, bool) or not isinstance(min_track_views, (int, np.integer))
            or min_track_views < 2):
        raise ValueError("min_track_views must be an integer of at least two")
    if not np.isfinite(max_reprojection_error) or max_reprojection_error < 0:
        raise ValueError("max_reprojection_error must be finite and nonnegative")

    depth_dir, output = Path(depth_dir), Path(output)
    if not points:
        raise ValueError("Cannot estimate depth scale: final COLMAP model has no sparse points")
    grid_size = 8
    anchors = build_sparse_anchor_index(cameras, images, points,
                                        min_track_views=min_track_views,
                                        max_reprojection_error=max_reprojection_error,
                                        grid_size=grid_size)

    frames, fit_log_scales = [], []
    for image_id, image in images.items():
        name = image["name"]
        key = depth_key(name)
        path = depth_dir / (key + ".npy")
        if not path.is_file():
            raise FileNotFoundError(f"Missing float32 depth NPY for {name}: {path}")
        destination = output / "depth_npy" / (key + ".npy")
        if destination.resolve() == path.resolve() or (destination.exists() and path.samefile(destination)):
            raise ValueError(f"Corrected output must differ from input depth: {path}")

        anchor = anchors[image_id]
        shape = (anchor["height"], anchor["width"])
        depth = _load_work_depth(path, shape)
        uv = np.floor(anchor["uv"]).astype(np.int64)
        sampled = depth[uv[:, 1], uv[:, 0]].astype(np.float64)
        valid = np.isfinite(sampled) & (sampled > 0)
        log_ratios = np.log(anchor["target_z"][valid]) - np.log(sampled[valid])
        candidate_scale = None
        if log_ratios.size:
            log_scale = float(np.median(log_ratios))
            with np.errstate(over="ignore", under="ignore"):
                scale = float(np.exp(log_scale))
            if np.isfinite(scale) and scale > 0:
                candidate_scale = scale

        used_for_scale = candidate_scale is not None and len(log_ratios) >= min_anchors
        if used_for_scale:
            fit_log_scales.append(log_scale)
        report = {
            "image_id": image_id,
            "image_name": name,
            "depth_key": key,
            "n_candidate_anchors": len(uv),
            "n_anchors": len(log_ratios),
            "anchor_grid_coverage": np.unique(anchor["grid_cells"][valid]).size / grid_size ** 2,
            "candidate_scale": candidate_scale,
            "used_for_scale": used_for_scale,
        }
        frames.append((path, shape, log_ratios, report))

    if not fit_log_scales:
        raise ValueError("Cannot estimate depth scale: no registered frame has sufficient valid sparse anchors")
    global_log_scale = float(np.median(fit_log_scales))
    global_scale = float(np.exp(global_log_scale))
    per_frame_min_anchors = max(int(min_anchors), PER_FRAME_MIN_ANCHORS)
    scale_min = global_scale / PER_FRAME_MAX_SCALE_RATIO
    scale_max = global_scale * PER_FRAME_MAX_SCALE_RATIO
    print(f"[DEPTH] Global scale {global_scale:.8g} from {len(fit_log_scales)}/{len(images)} frames",
          flush=True)

    reports = []
    for path, shape, log_ratios, report in frames:
        candidate = report["candidate_scale"]
        scale_status = "global"
        if per_frame_align:
            if report["n_anchors"] < per_frame_min_anchors:
                scale_status = "fallback_insufficient_anchors"
            elif candidate is None:
                scale_status = "fallback_invalid_scale"
            elif not scale_min <= candidate <= scale_max:
                scale_status = "fallback_scale_out_of_range"
            else:
                scale_status = "per_frame"
        use_candidate = scale_status == "per_frame"
        # Applying candidate/global after global scaling is equivalent to one multiplication.
        applied_scale = candidate if use_candidate else global_scale
        depth = _load_work_depth(path, shape)
        valid = np.isfinite(depth) & (depth > 0)
        scaled = np.zeros(depth.shape, dtype=np.float32)
        with np.errstate(over="ignore", under="ignore"):
            np.multiply(depth, applied_scale, dtype=np.float64, out=scaled, where=valid)
        if np.any(valid & (~np.isfinite(scaled) | (scaled <= 0))):
            raise ValueError(f"Aligned depth cannot be represented as positive finite float32: {path}")

        global_stats = _relative_residual_stats(log_ratios, global_log_scale)
        signed_median_rel, median_rel, p90_rel = global_stats
        applied_stats = (_relative_residual_stats(log_ratios, np.log(applied_scale))
                         if use_candidate else global_stats)
        applied_signed_median_rel, applied_median_rel, applied_p90_rel = applied_stats
        report.update(
            applied_scale=applied_scale,
            scale_status=scale_status,
            signed_median_rel=signed_median_rel,
            median_rel=median_rel,
            p90_rel=p90_rel,
            applied_signed_median_rel=applied_signed_median_rel,
            applied_median_rel=applied_median_rel,
            applied_p90_rel=applied_p90_rel,
            valid_pixels=int(np.count_nonzero(valid)),
        )
        save_depth_three_formats(scaled, report["depth_key"], output)
        candidate_label = f"{candidate:.8g}" if candidate is not None else "n/a"
        print(f"[DEPTH] {report['image_name']}: anchors={report['n_anchors']}/"
              f"{report['n_candidate_anchors']} eligible={report['used_for_scale']} "
              f"candidate_scale={candidate_label} applied_scale={applied_scale:.8g} "
              f"scale_status={scale_status}", flush=True)
        reports.append(report)

    return {"global_scale": global_scale, "per_frame_align": per_frame_align,
            "per_frame_policy": {"min_anchors": per_frame_min_anchors,
                                 "max_scale_ratio": PER_FRAME_MAX_SCALE_RATIO,
                                 "scale_bounds": [scale_min, scale_max]},
            "scale_fit_frames": len(fit_log_scales),
            "registered_frames": len(images), "frames": reports}
