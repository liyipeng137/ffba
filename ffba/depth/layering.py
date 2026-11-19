"""Original iterative shared-anchor depth-layering detector."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from .colmap import DepthStore, depth_key, intrinsics_matrix, load_ff_depth, qvec2rotmat, read_colmap_model

DETECTOR_DEFAULTS = dict(depth_min=.05, depth_max=50., min_obs=3, outlier_rel=.03,
    sep_ratio=2., min_observed=50, k_sigma=3., abs_floor=.07, max_frac=.15,
    per_round_cap=10, max_rounds=20)


def detector_options(options):
    unknown = set(options) - set(DETECTOR_DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown depth detector options: {sorted(unknown)}")
    result = {**DETECTOR_DEFAULTS, **options}
    if not np.isfinite(list(result.values())).all():
        raise ValueError("Depth detector thresholds must be finite")
    if not 0 <= result['depth_min'] < result['depth_max'] or result['min_obs'] < 2 or result['min_observed'] < 1 or result['max_rounds'] < 1 or result['per_round_cap'] < 0:
        raise ValueError("Invalid depth detector count/depth thresholds")
    if result['outlier_rel'] < 0 or result['sep_ratio'] < 1 or result['k_sigma'] < 0 or not 0 <= result['abs_floor'] <= 1 or not 0 <= result['max_frac'] <= 1:
        raise ValueError("Invalid depth detector outlier thresholds")
    return result


def run_layer_detection(refined, depth_dir, output, **options):
    options = detector_options(options)
    cameras, images, points = read_colmap_model(refined)
    if not points:
        raise ValueError("Refined model has no points3D anchors")
    cache = build_detector_cache(cameras, images, DepthStore(depth_dir))
    point_obs = build_point_obs(cache, images, points, options['min_obs'], options['depth_min'], options['depth_max'])
    params = {key:value for key,value in options.items() if key not in {'depth_min','depth_max'}}
    flagged, record, rounds, reason, cap = iterative_detect(point_obs, cache, len(cache), **params)
    summary, flagged_sorted, flagged_keys = write_detection_outputs(output, cache, flagged, record, rounds, reason, cap, params)
    summary.update(inputs={'refined':str(refined),'depth':str(depth_dir)}, points_used=len(point_obs),
                   untrusted_frames=flagged_keys,
                   flagged_image_ids=[int(i) for i in flagged_sorted])
    (Path(output)/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    return summary

def build_detector_cache(cameras, images, depth_for_stem):
    """Cache only geometry/shape; maps are loaded on demand, never per-sequence."""
    cache = {}
    for image_id, image in images.items():
        camera = cameras[image["camera_id"]]
        key = depth_key(image["name"])
        depth = depth_for_stem(key)
        if depth is None:
            continue
        if depth.ndim != 2:
            raise ValueError(f"Depth must be HxW: {key}")
        height, width = depth.shape
        cache[image_id] = dict(stem=key, image_name=image["name"],
            Kinv=np.linalg.inv(intrinsics_matrix(camera)),
            R=qvec2rotmat(image["qvec"]), t=np.asarray(image["tvec"]),
            Hd=height, Wd=width, sx=width/camera["width"], sy=height/camera["height"],
            depth_loader=depth_for_stem)
    return cache


def build_point_obs(cache, images, points, min_obs, depth_min, depth_max):
    """Same camera-Z unprojections, sampled frame-wise to bound map memory.

    Restore each point's original track order before scoring, so tie handling
    and all valid-input detector mathematics match the original script.
    """
    by_image = defaultdict(list)
    for point_id, point in points.items():
        for order, (image_id, point2d) in enumerate(zip(point["track_image_ids"], point["track_p2d_idx"], strict=False)):
            image_id, point2d = int(image_id), int(point2d)
            if image_id in cache:
                by_image[image_id].append((point_id, order, point2d))
    samples = defaultdict(list)
    for image_id, entries in by_image.items():
        c, image = cache[image_id], images[image_id]
        depth = c["depth_loader"](c["stem"])
        if depth is None:
            continue
        for point_id, order, point2d in entries:
            if not 0 <= point2d < len(image["xys"]):
                continue
            if int(image["point3D_ids"][point2d]) != int(point_id):
                continue
            xy = image["xys"][point2d]
            if not np.isfinite(xy).all():
                continue
            # Scale continuous COLMAP coordinates, then select their pixel cell.
            u = int(np.floor(float(xy[0]) * c["sx"]))
            v = int(np.floor(float(xy[1]) * c["sy"]))
            if not (0 <= u < c["Wd"] and 0 <= v < c["Hd"]):
                continue
            d = float(depth[v, u])
            if not depth_min < d < depth_max:
                continue
            ray = c["Kinv"] @ np.array([float(xy[0]), float(xy[1]), 1.])
            world = c["R"].T @ (d*ray-c["t"])
            if np.isfinite(world).all():
                samples[point_id].append((order, image_id, world, d))
    result = []
    for point_id in points:
        obs = sorted(samples.get(point_id, []), key=lambda x:x[0])
        if len(obs) >= min_obs:
            result.append((np.asarray([x[1] for x in obs], np.int64),
                           np.asarray([x[2] for x in obs], np.float64),
                           np.asarray([x[3] for x in obs], np.float64)))
    return result


def _score_round(point_obs, active_flag, min_obs, outlier_rel, sep_ratio):
    """One scoring pass over all points using only currently-active frames."""
    observed = defaultdict(int)
    outlier = defaultdict(int)
    n_points_used = 0
    for ids, world, depths in point_obs:
        mask = (np.asarray([active_flag.get(int(i), False) for i in ids], dtype=bool)
                if isinstance(active_flag, dict) else active_flag[ids])
        if int(mask.sum()) < min_obs:
            continue
        ids_a = ids[mask]
        world_a = world[mask]
        depths_a = depths[mask]
        n_points_used += 1

        consensus = np.median(world_a, axis=0)
        rel = np.linalg.norm(world_a - consensus, axis=1) / max(
            float(depths_a.mean()), 1e-6
        )
        for iid in ids_a.tolist():
            observed[iid] += 1

        order = np.argsort(rel)[::-1]
        worst_rel = float(rel[order[0]])
        second_rel = float(rel[order[1]]) if order.size > 1 else 0.0
        if worst_rel >= outlier_rel and worst_rel >= sep_ratio * max(second_rel, 1e-9):
            outlier[int(ids_a[order[0]])] += 1
    return observed, outlier, n_points_used


def iterative_detect(point_obs, cache, n_frames, *, min_obs, outlier_rel,
                     sep_ratio, min_observed, k_sigma, abs_floor, max_frac,
                     per_round_cap, max_rounds, log_prefix="[LAYERv2]"):
    """Iterative adaptive-threshold outlier-frame flagging.

    Returns (flagged:set, record:dict, rounds_info:list, stop_reason:str, cap:int).
    """
    flagged = set()
    record = {iid: dict(stem=c["stem"], flagged_round="", observed=0,
                        outlier_count=0, outlier_fraction=0.0)
              for iid, c in cache.items()}
    rounds_info = []
    stop_reason = "max_rounds"
    cap = int(max_frac * n_frames)

    for r in range(1, max_rounds + 1):
        active_flag = {iid: iid not in flagged for iid in cache}

        observed, outlier, n_pts = _score_round(
            point_obs, active_flag, min_obs, outlier_rel, sep_ratio
        )

        fracs = {}
        for iid in cache:
            if iid in flagged:
                continue
            obs = observed.get(iid, 0)
            oc = outlier.get(iid, 0)
            frac = (oc / obs) if obs > 0 else 0.0
            record[iid].update(observed=obs, outlier_count=oc,
                               outlier_fraction=round(frac, 5))
            if obs >= min_observed:
                fracs[iid] = frac

        if not fracs:
            stop_reason = "no_scored_frames"
            rounds_info.append(dict(round=r, points_used=n_pts, scored_frames=0,
                                    median_frac=None, robust_sigma=None,
                                    threshold=None, newly=[]))
            break

        vals = np.array(list(fracs.values()))
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        robust_sigma = 1.4826 * mad
        # Too few frames -> distribution stats unreliable; rely on abs_floor.
        thr = (abs_floor if vals.size < 8
               else max(med + k_sigma * robust_sigma, abs_floor))

        newly = sorted((iid for iid, f in fracs.items() if f > thr),
                       key=lambda i: fracs[i], reverse=True)
        if per_round_cap > 0:
            newly = newly[:per_round_cap]

        rounds_info.append(dict(
            round=r, points_used=n_pts, scored_frames=int(vals.size),
            median_frac=round(med, 5), robust_sigma=round(robust_sigma, 5),
            threshold=round(thr, 5),
            newly=[dict(stem=cache[i]["stem"], outlier_fraction=round(fracs[i], 5),
                        outlier_count=record[i]["outlier_count"],
                        observed=record[i]["observed"]) for i in newly],
        ))
        print(f"{log_prefix} round {r}: points={n_pts}, scored={vals.size}, "
              f"median={med:.4f}, sigma={robust_sigma:.4f}, thr={thr:.4f}, "
              f"newly={len(newly)}")

        if not newly:
            stop_reason = "converged_no_new"
            break
        if len(flagged) + len(newly) > cap:
            allowed = cap - len(flagged)
            if allowed <= 0:
                stop_reason = "safety_cap_max_frac"
                break
            newly = newly[:allowed]
            stop_reason = "safety_cap_max_frac"
            for iid in newly:
                record[iid]["flagged_round"] = r
                flagged.add(iid)
            break
        for iid in newly:
            record[iid]["flagged_round"] = r
            flagged.add(iid)

    return flagged, record, rounds_info, stop_reason, cap


def write_detection_outputs(out, cache, flagged, record, rounds_info,
                            stop_reason, cap, params):
    """Write per_frame_outliers.csv, layering_frames.txt, summary.json."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "per_frame_outliers.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["stem", "image_id", "flagged_round",
                                          "observed", "outlier_count",
                                          "outlier_fraction"])
        w.writeheader()
        for iid, rec in record.items():
            w.writerow({"image_id": iid, **{k: rec[k] for k in
                        ["stem", "flagged_round", "observed",
                         "outlier_count", "outlier_fraction"]}})

    flagged_sorted = sorted(
        flagged,
        key=lambda i: (record[i]["flagged_round"], -record[i]["outlier_fraction"]),
    )
    flagged_stems = [cache[i]["stem"] for i in flagged_sorted]
    with open(out / "layering_frames.txt", "w") as f:
        f.write("\n".join(flagged_stems) + ("\n" if flagged_stems else ""))

    summary = dict(
        params=params, n_frames=len(cache),
        num_flagged=len(flagged), max_allowed=cap, stop_reason=stop_reason,
        flagged_frames=[dict(stem=cache[i]["stem"],
                             flagged_round=record[i]["flagged_round"],
                             outlier_fraction=record[i]["outlier_fraction"],
                             outlier_count=record[i]["outlier_count"],
                             observed=record[i]["observed"])
                        for i in flagged_sorted],
        rounds=rounds_info,
    )
    return summary, flagged_sorted, flagged_stems


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def add_detector_args(ap):
    ap.add_argument("--depth_min", type=float, default=0.05)
    ap.add_argument("--depth_max", type=float, default=50.0)
    ap.add_argument("--min_obs", type=int, default=3,
                    help="Min observing (active) frames to attribute an outlier")
    ap.add_argument("--outlier_rel", type=float, default=0.03,
                    help="Outlier if its world offset / depth exceeds this")
    ap.add_argument("--sep_ratio", type=float, default=2.0,
                    help="Outlier must be this much farther than the 2nd-worst frame")
    ap.add_argument("--min_observed", type=int, default=50,
                    help="Min consensus-points for a frame to be scored/ranked")
    ap.add_argument("--k_sigma", type=float, default=3.0,
                    help="Flag if outlier_fraction > median + k_sigma*robust_sigma")
    ap.add_argument("--abs_floor", type=float, default=0.07,
                    help="AND outlier_fraction must exceed this absolute floor")
    ap.add_argument("--max_frac", type=float, default=0.15,
                    help="Safety cap: never flag more than this fraction of frames")
    ap.add_argument("--per_round_cap", type=int, default=10,
                    help="Max frames to flag per round (0 = unlimited)")
    ap.add_argument("--max_rounds", type=int, default=20)


def detector_params(args):
    return {k: getattr(args, k) for k in
            ["min_obs", "outlier_rel", "sep_ratio", "min_observed", "k_sigma",
             "abs_floor", "max_frac", "per_round_cap", "max_rounds"]}


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--refined", required=True, help="Post-BA COLMAP model dir")
    ap.add_argument("--depth", required=True,
                    help="Corrected depth dir to test (e.g. pred_depth_scaled)")
    ap.add_argument("--output", default="layering_frames_v2", help="Output dir")
    add_detector_args(ap)
    args = ap.parse_args(argv)
    options = {key:getattr(args,key) for key in DETECTOR_DEFAULTS}
    summary = run_layer_detection(args.refined, args.depth, args.output, **options)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
