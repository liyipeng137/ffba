"""Inspect and cache dual-fisheye projections before reconstruction."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ffba.dualfisheye.calibration_source import select_source_calibration
from ffba.dualfisheye.preparation import prepare_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--source_fov", type=float, default=200.0)
    parser.add_argument("--radius_scale", type=float, default=25 / 24)
    parser.add_argument("--calibration_json", default="")
    parser.add_argument(
        "--calibration_source",
        choices=("estimated", "insv", "auto"),
        default="auto",
    )
    parser.add_argument("--insv_path", default="")
    parser.add_argument("--insv_mapping_json", default="")
    parser.add_argument("--source_mask_prepared_dir", default=None)
    parser.add_argument("--subsample", type=int, default=1)
    parser.add_argument("--num_captures", type=int, default=-1)
    parser.add_argument(
        "--without_people_mask", action="store_true", help="Projection diagnostic only"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--detector", default="yolov8n.pt")
    args = parser.parse_args()
    masker, mask_config = None, None
    if not args.without_people_mask and args.source_mask_prepared_dir is None:
        from ffba.dualfisheye.masks import PORTRAIT_REVISION, PortraitMasker

        mask_config = {
            "detector": args.detector,
            "detector_confidence": 0.25,
            "model": "ZhengPeng7/BiRefNet-portrait",
            "revision": PORTRAIT_REVISION,
            "dilation_work_pixels": 10,
            "threshold": 0.5,
        }
        masker = PortraitMasker(device=args.device, detector=args.detector)
    calibrations, selection = select_source_calibration(
        args.dataset,
        mode=args.calibration_source,
        calibration_json=args.calibration_json,
        insv_path=args.insv_path,
        mapping_json=args.insv_mapping_json,
        report_dir=Path(args.output_dir) / "insv_metadata",
        fov=args.source_fov,
        radius_scale=args.radius_scale,
    )
    prepare_dataset(
        args.dataset,
        args.output_dir,
        args.size,
        source_fov=args.source_fov,
        radius_scale=args.radius_scale,
        subsample=args.subsample,
        num_captures=args.num_captures,
        masker=masker,
        mask_config=mask_config,
        calibrations=calibrations,
        source_mask_prepared_dir=args.source_mask_prepared_dir,
    )
    (Path(args.output_dir) / "calibration_source.json").write_text(
        json.dumps(selection, indent=2)
    )


if __name__ == "__main__":
    main()
