"""Refine six-face panoramas from horizontal LoopMap poses and depth."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter


def refine(
    model,
    images,
    work,
    nominal_focal,
    device,
    database,
    sift_counts,
    *,
    matrix_free_normal=True,
    face_offsets=None,
):
    """Run Hard Rig BA or release per-face translation and then rotation."""
    import numpy as np
    import pycolmap as pc
    from ffba.erp.ba import bundle_adjust_rig
    from ffba.erp.export import filter_final_points
    from ffba.erp.matching import triangulate
    from ffba.erp.soft import split_rigs
    from ffba.erp.track_update import load_graph, prepare_tracks, update_tracks

    graph = load_graph(database)
    rounds, preparations = [], []
    soft_rig = face_offsets is not None
    offsets = None
    for outer in (1, 2, 3):
        # Matching supplied the first triangulation. Only the second round
        # rebuilds from scratch. The third continues the cleaned landmarks.
        start = perf_counter()
        if outer == 2:
            model = triangulate(model, None, database, images, work / "tri_second")
        preparation = prepare_tracks(model, graph)
        # The last rebuild uses the original database's shared sensor IDs.
        # From here on every capture can move its faces independently.
        if soft_rig and outer == 2:
            offsets = face_offsets
            model = split_rigs(model)
        preparation.update(round=outer, retained=outer == 3, total_s=perf_counter() - start)
        preparations.append(preparation)

        for inner in (1, 2):
            step = bundle_adjust_rig(
                model,
                nominal_focal=nominal_focal,
                device=device,
                sift_counts=sift_counts,
                matrix_free_normal=matrix_free_normal,
                offsets=offsets,
                rotate=soft_rig and outer == 3,
            )
            update = update_tracks(model, graph)
            step.update(round=outer, inner=inner, update=update)
            rounds.append(step)
            print(
                f"BA {outer}.{inner}: {step['num_points']} points, "
                f"f={step['focal']:.3f}, track change {update['changed_fraction']:.2%}",
                flush=True,
            )
            if not soft_rig and update["converged"]:
                break

    manager = pc.ObservationManager(model)
    manager.filter_points3D_with_large_reprojection_error(
        4.0, set(model.points3D), pc.ReprojectionErrorType.PIXEL
    )
    manager.filter_points3D_with_short_tracks(min_track_length=2)
    filter_final_points(model)
    model.update_point_3d_errors()
    model.extract_colors_for_all_images(str(images), num_threads=8)
    focal = model.cameras[1].focal_length
    return model, dict(
        soft_rig=soft_rig,
        median_range=offsets.distance if soft_rig else None,
        preparations=preparations,
        rounds=rounds,
        total_iterations=sum(step["iterations"] for step in rounds),
        nominal_focal=nominal_focal,
        focal=focal,
        fov=float(np.rad2deg(2 * np.arctan(model.cameras[1].width / (2 * focal)))),
        points=model.num_points3D(),
        observations=model.compute_num_observations(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, help="Directory from loopmap.cli.infer_erp")
    parser.add_argument("--images", type=Path, help="All six faces per ERP (default: SCENE/images)")
    parser.add_argument(
        "--poses", type=Path, help="Horizontal poses as a COLMAP model directory or NPZ (default: SCENE/loopmap.npz)"
    )
    parser.add_argument(
        "--depths", type=Path, help="Horizontal Z maps (default: SCENE/sparse/0/depths.pth)"
    )
    parser.add_argument(
        "--pinhole-fov", "--fov", type=float, required=True, help="Projection FOV in degrees"
    )
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    masks = parser.add_mutually_exclusive_group(required=True)
    masks.add_argument("--person-model", type=Path, help="Local YOLO person segmentation weights")
    masks.add_argument(
        "--feature-masks", type=Path, help="Existing <image.ext>.png masks, white = valid"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--soft-rig",
        action="store_true",
        help="Progressive per-face translation, then rotation with weighted pixel BA",
    )
    parser.add_argument(
        "--matrix-free-normal",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use matrix-free BA (default). Disable to form the explicit normal matrix.",
    )
    parser.add_argument(
        "--max-loma-pairs", type=int, help="Automatic on weak rigs by default, 0 for SIFT only"
    )
    export = parser.add_mutually_exclusive_group()
    export.add_argument(
        "--sparse-only", action="store_true", help="Skip depth alignment and training scene export"
    )
    export.add_argument(
        "--backproject", action="store_true",
        help="Use sfm-tools depth backprojection instead of TSDF and normalize the training scene",
    )
    args = parser.parse_args()
    if args.scene:
        args.images = args.images or args.scene / "images"
        args.poses = args.poses or args.scene / "loopmap.npz"
        args.depths = args.depths or args.scene / "sparse/0/depths.pth"
    if not (args.images and args.poses and args.depths):
        parser.error("Specify --scene or supply --images, --poses and --depths")
    if not 90 <= args.pinhole_fov < 180:
        parser.error("--pinhole-fov must be in [90, 180) degrees")
    if args.max_loma_pairs is not None and args.max_loma_pairs < 0:
        parser.error("--max-loma-pairs must be nonnegative")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    import cv2
    import pycolmap as pc
    from ffba.erp.export import export_scene
    from ffba.erp.matching import build_tracks
    from ffba.erp.scene import load_scene
    from ffba.erp.soft import FaceOffsets, median_range, save_rig

    cv2.setNumThreads(1)
    pc.logging.minloglevel = pc.logging.WARNING
    started = perf_counter()
    try:
        seed, depths = load_scene(args.images, args.poses, args.depths, args.pinhole_fov)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    out = args.output
    out.mkdir(parents=True)
    report = dict(
        rig_frames=seed.num_frames(), views=seed.num_images(), pinhole_fov=args.pinhole_fov
    )
    with TemporaryDirectory(dir=out) as workspace:
        work = Path(workspace)
        model, db, counts, report["matching"] = build_tracks(
            seed,
            args.images,
            depths,
            work,
            feature_masks=args.feature_masks,
            person_model=args.person_model,
            device=args.device,
            max_loma_pairs=args.max_loma_pairs,
            matrix_free_normal=args.matrix_free_normal,
        )
        offsets = (
            FaceOffsets.create(model.num_frames(), median_range(model)) if args.soft_rig else None
        )
        model, report["ba"] = refine(
            model,
            args.images,
            work,
            seed.cameras[1].focal_length,
            args.device,
            db,
            counts,
            matrix_free_normal=args.matrix_free_normal,
            face_offsets=offsets,
        )
    if offsets is not None:
        save_rig(out / "rig.npz", model, offsets)
    (out / "refined").mkdir()
    model.write_binary(out / "refined")
    report["sparse_s"] = perf_counter() - started
    if not args.sparse_only:
        report["export"] = export_scene(
            model, args.images, depths, out / "scene", backproject=args.backproject
        )
    report["total_s"] = perf_counter() - started
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Completed {out} in {report['total_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
