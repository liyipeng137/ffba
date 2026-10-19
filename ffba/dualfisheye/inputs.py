"""Resolve image pairs or original INSV video into one reconstruction input."""

from pathlib import Path

from .preparation import collect_pairs


def validate_output_location(args, output_dir):
    """Keep derived images outside directories searched for original lens frames."""
    if args.dualfish_input_type == "images":
        output = Path(output_dir).expanduser().resolve()
        source = Path(args.dataset).expanduser().resolve()
        for name in ("camera1", "camera2"):
            lens = (source / name).resolve()
            if output == lens or lens in output.parents:
                raise ValueError("Dual-fisheye output must be outside the source lens directories")


def resolve_input(args, output_dir):
    """Resolve paired frames and coarse or metadata-bound INSV calibration."""
    source = Path(args.dataset).expanduser()
    validate_output_location(args, output_dir)
    if args.dualfish_input_type == "images":
        if not source.is_dir():
            raise ValueError("Dual-fisheye images input needs a camera1/camera2 directory")
        pairs = collect_pairs(source)
        selected = pairs[::args.subsample]
        if args.num_images > 0:
            selected = selected[:args.num_images]
        if len(selected) < 3:
            raise ValueError("Dual-fisheye reconstruction requires at least three synchronized frame pairs")
        report = {
            "input_type": "images",
            "source": str(source.resolve()),
            "available_frame_pairs": len(pairs),
            "selected_frame_pairs": len(selected),
            "calibration_policy": "coarse equidistant source model",
            "source_fov_degrees": args.dualfish_source_fov,
            "radius_scale": args.dualfish_radius_scale,
        }
        selection = {
            "requested": "images",
            "selected": "estimated",
            "source_fov_degrees": args.dualfish_source_fov,
            "radius_scale": args.dualfish_radius_scale,
        }
        calibrations = None
        if args.dualfish_insv_calibration_path:
            from .calibration_source import select_source_calibration

            calibrations, selection = select_source_calibration(
                source,
                mode="insv",
                insv_path=args.dualfish_insv_calibration_path,
                mapping_json=args.dualfish_insv_mapping_json,
                report_dir=Path(output_dir) / "insv_metadata",
                fov=args.dualfish_source_fov,
                radius_scale=args.dualfish_radius_scale,
            )
            report["calibration_policy"] = (
                "INSV metadata with explicit existing-frame lens/pixel mapping"
                if args.dualfish_insv_mapping_json else
                "INSV metadata; camera folders follow original stream ordinals and full-frame uniform resize"
            )
            report["calibration_mapping"] = selection.get("mapping")
            report["calibration_insv"] = str(Path(args.dualfish_insv_calibration_path).expanduser().resolve())
        return source.resolve(), calibrations, selection, report
    if args.dualfish_input_type == "insv":
        if args.subsample != 1 or args.num_images != -1:
            raise ValueError("INSV frame selection is controlled by max_frame_pairs and sampling_fps")
        from .video import prepare_insv_input

        result = prepare_insv_input(
            source,
            Path(output_dir) / "insv_input",
            max_frame_pairs=args.dualfish_max_frame_pairs,
            sampling_fps=args.dualfish_sampling_fps,
            companion_path=args.dualfish_insv_companion_path,
            mapping_json=args.dualfish_insv_mapping_json,
            fov=args.dualfish_source_fov,
            radius_scale=args.dualfish_radius_scale,
        )
        if result[3]["selected_frame_pairs"] < 3:
            raise ValueError("Dual-fisheye reconstruction requires at least three synchronized frame pairs")
        return result
    raise ValueError("dualfisheye.input_type must be images or insv")
