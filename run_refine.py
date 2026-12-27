"""Refine six named ERP faces per capture from horizontal LoopMap poses and depth."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
import pycolmap as pc

from ffba.config import default_values
from ffba.erp.ba import bundle_adjust_rig
from ffba.erp.export import export_scene
from ffba.erp.matching import build_tracks, triangulate
from ffba.erp.scene import FACES, load_scene
from ffba.erp.track_update import load_graph, update_tracks
from ffba.reconstruction.point_filter import filter_final_points


def refine(model, root, focal, args, sift_counts, database):
    rounds = []
    graph = load_graph(database) if args.track_loops > 0 else None
    for outer in range(args.outer_iterations):
        # build_tracks or --from-tracks already supplied the first triangulation.
        retriangulation = 0.0
        if outer:
            started = perf_counter()
            with TemporaryDirectory(dir=root.parent) as tmp:
                model = triangulate(model, None, database, args.images, Path(tmp) / "tri")
            retriangulation = perf_counter() - started
        for inner in range(max(1, args.track_loops)):
            step = bundle_adjust_rig(
                model,
                nominal_focal=focal,
                device=args.device,
                iterations=args.iterations,
                focal_prior_sigma=args.focal_prior_sigma,
                sift_counts=sift_counts,
                loma_weight=args.loma_weight,
            )
            step.update(
                round=outer + 1,
                inner=inner + 1,
                retriangulation_s=retriangulation if inner == 0 else 0,
            )
            rounds.append(step)
            print(
                f"{root.name} round {outer + 1}.{inner + 1}: {step['num_points']} points, "
                f"{step['num_observations']} observations, f={step['initial_focal']:.3f} -> "
                f"{step['focal']:.3f}, BAE {args.iterations} steps in {step['seconds']:.2f}s",
                flush=True,
            )
            if graph is not None:
                step["update"] = update_tracks(model, graph)
                print("Track update", step["update"], flush=True)
                if step["update"]["converged"]:
                    break

    # Shape the output only after the last BA. Each intermediate round gets
    # fresh correspondences from the same verified matching database.
    stats = dict(rounds[-1])
    stats.update(
        rounds=rounds,
        outer_iterations=args.outer_iterations,
        track_update_s=sum(r.get("update", {}).get("seconds", 0) for r in rounds),
        total_iterations=sum(r["iterations"] for r in rounds),
        initial=rounds[0]["initial"],
        initial_focal=rounds[0]["initial_focal"],
        seconds=sum(r["seconds"] for r in rounds),
        retriangulation_s=sum(r["retriangulation_s"] for r in rounds),
    )
    manager = pc.ObservationManager(model)
    manager.filter_points3D_with_large_reprojection_error(
        4.0, set(model.points3D), pc.ReprojectionErrorType.PIXEL
    )
    manager.filter_points3D_with_short_tracks(min_track_length=2)
    filter_final_points(model)
    model.update_point_3d_errors()
    stats.update(
        points=model.num_points3D(),
        observations=model.compute_num_observations(),
        fov=float(np.rad2deg(2 * np.arctan(model.cameras[1].width / (2 * stats["focal"])))),
        support=[
            sum(model.images[i + j].num_points3D for j in range(len(FACES)))
            for i in range(1, model.num_images() + 1, len(FACES))
        ],
    )
    root.mkdir()
    model.extract_colors_for_all_images(str(args.images), num_threads=8)
    model.write_binary(root)
    print(
        f"{root.name}: {stats['fov']:.4f} deg, {stats['points']} points, median {stats['initial']['median_px']:.2f} -> {stats['final']['median_px']:.2f}, {stats['seconds']:.2f}s"
    )
    return model, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scene",
        type=Path,
        help="LoopMap ERP output directory, providing defaults for images, poses and depths",
    )
    parser.add_argument("--images", type=Path, help="Directory of all six faces per ERP")
    parser.add_argument("--poses", type=Path, help="LoopMap NPZ with names and camera_to_world")
    parser.add_argument("--depths", type=Path, help="LoopMap depths.pth keyed by image stem")
    parser.add_argument(
        "--pinhole-fov",
        "--fov",
        type=float,
        required=True,
        help="Square face FOV used for projection, in degrees",
    )
    parser.add_argument("--output", type=Path, required=True)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--person-model", type=Path, help="Local YOLO person segmentation weights")
    src.add_argument(
        "--feature-masks", type=Path, help="Existing masks named <image.ext>.png, white = valid"
    )
    src.add_argument("--from-tracks", type=Path, help="Replay a tracks/ model from this same scene")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--sift-features", type=int, default=4096)
    parser.add_argument(
        "--track-loops",
        type=int,
        default=2,
        help="Maximum BA and track update cycles per round (default: %(default)s). 0 disables updates.",
    )
    parser.add_argument(
        "--max-loma-pairs",
        type=int,
        help="Auto on weak rigs by default. Set a positive cap to request LoMa or 0 to disable it.",
    )
    parser.add_argument(
        "--sift-first",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Refine SIFT once and re-evaluate depth overlap before applying LoMa (default: on)",
    )
    parser.add_argument(
        "--loma-weight",
        type=float,
        default=0.2,
        help="Weight of a learned observation relative to SIFT",
    )
    defaults = default_values()
    parser.add_argument(
        "--outer-iterations",
        type=int,
        default=defaults["num_refinement_iterations"],
        help="Triangulation and BA rounds (default: %(default)s)",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=defaults["bae_max_num_iterations"],
        help="Maximum BAE steps per solve (default: %(default)s)",
    )
    parser.add_argument(
        "--focal-prior-sigma",
        type=float,
        default=0.01,
        help="Log focal prior, 0 for free shared focal",
    )
    parser.add_argument("--sparse-only", action="store_true")
    parser.add_argument("--voxel-size", type=float, default=0.02)
    parser.add_argument("--tsdf-points", type=int, default=200000)
    args = parser.parse_args()
    if args.scene:
        args.images = args.images or args.scene / "images"
        args.poses = args.poses or args.scene / "loopmap.npz"
        args.depths = args.depths or args.scene / "sparse/0/depths.pth"
    if not (args.images and args.poses and args.depths):
        parser.error("Specify --scene or supply --images, --poses and --depths")
    if not 90 <= args.pinhole_fov < 180:
        parser.error("--pinhole-fov must be in [90, 180) degrees")
    if (
        (args.max_loma_pairs is not None and args.max_loma_pairs < 0)
        or not 0 < args.loma_weight <= 1
        or args.sift_features <= 0
        or args.iterations < 1
        or args.track_loops < 0
        or args.outer_iterations < 1
        or args.focal_prior_sigma < 0
    ):
        parser.error("Invalid matching or optimization budget")
    cv2.setNumThreads(1)
    start = perf_counter()
    out = args.output
    try:
        seed, depths = load_scene(args.images, args.poses, args.depths, args.pinhole_fov)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    out.mkdir(parents=True, exist_ok=False)
    nominal = seed.cameras[1].focal_length
    report = dict(
        images=str(args.images),
        poses=str(args.poses),
        depths=str(args.depths),
        pinhole_fov=args.pinhole_fov,
        rig_frames=seed.num_frames(),
        views=seed.num_images(),
    )
    if args.from_tracks:
        model = pc.Reconstruction(args.from_tracks)
        if model.num_rigs() != 1 or model.num_cameras() != len(FACES):
            parser.error("Expected a six-face rig in --from-tracks")
        prev = args.from_tracks.parent / "report.json"
        if prev.is_file():
            previous = json.loads(prev.read_text())
            if "pinhole_fov" in previous and not np.isclose(
                previous["pinhole_fov"], args.pinhole_fov
            ):
                parser.error("The projection FOV differs from the replayed tracks")
        if {i: t.name for i, t in model.images.items()} != {
            i: t.name for i, t in seed.images.items()
        }:
            raise ValueError("Track model images differ from the input rig")
    else:
        model, report["matching"] = build_tracks(seed, args.images, depths, out, args)
        (out / "tracks").mkdir()
        model.write_binary(out / "tracks")
    # The combined database appends learned features after SIFT in every view.
    matching_dir = args.from_tracks.parent if args.from_tracks else out
    db_path = matching_dir / "sift.db"
    database = matching_dir / "joint.db"
    if not database.is_file():
        database = db_path
    sift_counts = None
    if db_path.is_file():
        db = pc.Database.open(db_path)
        sift_counts = {i: db.num_keypoints_for_image(i) for i in model.images}
        db.close()
    elif args.loma_weight != 1 and (matching_dir / "joint.db").exists():
        parser.error("--loma-weight needs the original sift.db beside tracks/")
    if args.from_tracks and (args.outer_iterations > 1 or args.track_loops):
        if not database.is_file():
            parser.error(
                "Re-triangulation and track updates require the matching database beside tracks/. "
                "Use --outer-iterations 1 --track-loops 0 for a standalone track model."
            )
        db = pc.Database.open(database)
        try:
            for i, image in model.images.items():
                if (
                    db.read_image(i).name != image.name
                    or db.num_keypoints_for_image(i) != image.num_points2D()
                ):
                    raise ValueError(
                        f"Expected the original matching database for {image.name}: {database}"
                    )
        finally:
            db.close()
    ready = perf_counter()
    print(
        f"Ready for BA: {model.num_points3D()} tracks, {model.compute_num_observations()} observations, {ready - start:.2f}s"
    )
    (out / "report.json").write_text(json.dumps(report, indent=2))
    refined, report["ba"] = refine(model, out / "refined", nominal, args, sift_counts, database)
    report["sparse_s"] = perf_counter() - start
    (out / "report.json").write_text(json.dumps(report, indent=2))
    if not args.sparse_only:
        report["export"] = export_scene(
            refined,
            args.images,
            depths,
            out / "scene",
            voxel_size=args.voxel_size,
            tsdf_points=args.tsdf_points,
        )
    report["total_s"] = perf_counter() - start
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(f"Completed {out}, {report['total_s']:.2f}s")


if __name__ == "__main__":
    main()
