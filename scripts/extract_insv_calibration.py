"""Extract vendor lens metadata without decoding video or changing the INSV."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ffba.dualfisheye.insv import InsvFormatError, extract_insv_calibration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Original .insv file")
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument(
        "--working_size",
        type=int,
        help="Optional conditional square resize; does not verify crop/track binding",
    )
    parser.add_argument(
        "--mapping_report",
        type=Path,
        help="Reference an external image stream/rotation validation report",
    )
    args = parser.parse_args()
    try:
        report = extract_insv_calibration(
            args.input, args.output_dir, args.working_size, args.mapping_report
        )
    except (InsvFormatError, OSError, ValueError) as error:
        parser.exit(2, f"INSV calibration extraction failed: {error}\n")
    # No serial, GPS, IMU, or raw diagnostic payload is printed.
    print(
        json.dumps(
            {
                "output": str(args.output_dir.resolve()),
                "camera_type": report["metadata"].get("camera_type"),
                "selected_offset_field": report["selected_offset_field"],
                "required_projection_model": report["required_projection_model"],
                "lens_count": report["offsets"][report["selected_offset_field"]][
                    "lens_count"
                ],
                "baseline_metres_candidate": report.get("baseline_metres_candidate"),
                "media_original_equal": report["media_original_equal"],
                "compatible_with_existing_calibration_json": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
