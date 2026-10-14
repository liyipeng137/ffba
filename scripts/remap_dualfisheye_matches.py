"""Transport fixed feature identities into regenerated pinhole images for A/B."""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ffba.dualfisheye.evaluation import remap_verified_databases
from ffba.dualfisheye.geometry import calibration_from_dict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matching-dir", required=True)
    parser.add_argument("--source-prepared", required=True)
    parser.add_argument("--target-prepared", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--database-path", help="Defaults to matching-dir/database_merged.db"
    )
    args = parser.parse_args()
    matching = Path(args.matching_dir).resolve()
    output = Path(args.output_dir).resolve()
    manifests = [
        json.loads((Path(path) / "prepared_manifest.json").read_text())
        for path in (args.source_prepared, args.target_prepared)
    ]
    records = json.loads((matching / "active_images.json").read_text())
    if manifests[0]["work_size"] != manifests[1]["work_size"] or not np.array_equal(
        manifests[0]["work_intrinsics"], manifests[1]["work_intrinsics"]
    ):
        raise ValueError("Feature transport requires identical working size and K")
    for manifest in manifests:
        identities = {row["image_name"]: row for row in manifest["images"]}
        for record in records:
            row = identities[record["image_name"]]
            if row["image_id"] != record["source_image_id"] or any(
                row[key] != record[key]
                for key in (
                    "capture_index",
                    "lens_index",
                    "view_name",
                    "source_path",
                )
            ):
                raise ValueError(
                    "Regenerated image identity differs from feature database"
                )
    calibrations = [
        [calibration_from_dict(c) for c in manifest["source_calibrations"]]
        for manifest in manifests
    ]
    databases = [output / name / "database_merged.db" for name in ("source", "target")]
    report = remap_verified_databases(
        args.database_path or matching / "database_merged.db",
        *databases,
        records,
        *calibrations,
        np.asarray(manifests[0]["work_intrinsics"]),
        manifests[0]["work_size"],
        args.source_prepared,
        args.target_prepared,
    )
    for path in databases:
        for filename in ("active_images.json", "active_initialization.npz"):
            shutil.copyfile(matching / filename, path.parent / filename)
    (output / "remapping_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
