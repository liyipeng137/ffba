"""Optional source-fisheye self-calibration experiment from existing static tracks.

COLMAP is used only here to propose source intrinsics. Working reconstruction
and final BAE continue to use fixed pinhole projection cameras.
"""

import json
from pathlib import Path

import numpy as np

from .geometry import FisheyeCalibration, project_lens_rays, view_rotations
from .scene import rigid3d, sensor_id


def propose_source_calibration(
    model_dir, prepared_dir, output_dir, max_points=10000, refine_distortion=False
):
    import pycolmap

    if max_points <= 0:
        raise ValueError("max_points must be positive")

    source = pycolmap.Reconstruction(str(model_dir))
    prepared = json.loads((Path(prepared_dir) / "prepared_manifest.json").read_text())
    if any(
        c.get("model", "equidistant_theta_polynomial") != "equidistant_theta_polynomial"
        for c in prepared["source_calibrations"]
    ):
        raise ValueError(
            "OPENCV_FISHEYE self-calibration requires theta-polynomial source cameras; "
            "use refine_dualfisheye_intrinsics.py for shared Mei source focal lengths"
        )
    calibrations = [
        FisheyeCalibration(**{k: v for k, v in c.items() if k != "model"})
        for c in prepared["source_calibrations"]
    ]
    scene = pycolmap.Reconstruction()
    rig = pycolmap.Rig(rig_id=1)
    rig.add_ref_sensor(sensor_id(1))
    rig.add_sensor(sensor_id(2), source.rigs[1].sensor_from_rig(sensor_id(6)))
    for lens, calibration in enumerate(calibrations):
        scene.add_camera(
            pycolmap.Camera(
                camera_id=lens + 1,
                model="OPENCV_FISHEYE",
                width=calibration.width,
                height=calibration.height,
                params=[
                    calibration.focal,
                    calibration.focal_y,
                    calibration.cx + 0.5,
                    calibration.cy + 0.5,
                    *calibration.distortion,
                ],
            )
        )
    scene.add_rig(rig)
    lookup = {}
    for index, frame_id in enumerate(sorted(source.frames)):
        frame = pycolmap.Frame(frame_id=frame_id, rig_id=1)
        for lens in (0, 1):
            image_id = index * 2 + lens + 1
            lookup[frame_id, lens] = image_id
            frame.add_data_id(
                pycolmap.data_t(sensor_id=sensor_id(lens + 1), id=image_id)
            )
        scene.add_frame(frame)
        for lens in (0, 1):
            scene.add_image(
                pycolmap.Image(
                    image_id=lookup[frame_id, lens],
                    camera_id=lens + 1,
                    frame_id=frame_id,
                    name=f"camera{lens + 1}/capture_{frame_id - 1:06d}.jpg",
                )
            )
        scene.frames[frame_id].rig_from_world = rigid3d(
            np.vstack([source.frames[frame_id].rig_from_world.matrix(), [0, 0, 0, 1]])
        )
        scene.register_frame(frame_id)
    rotations = list(view_rotations().values())
    candidates = list(source.points3D.values())
    np.random.default_rng(42).shuffle(candidates)
    for point in candidates:
        observations = []
        for element in point.track.elements:
            image = source.images[element.image_id]
            lens, view = divmod(image.camera_id - 1, 5)
            f, cx, cy = source.cameras[image.camera_id].params
            ray = (
                rotations[view]
                @ np.r_[(image.points2D[element.point2D_idx].xy - [cx, cy]) / f, 1.0]
            )
            # Installed COLMAP fisheye projection rejects the rear hemisphere.
            # Calibrate a well-conditioned interior and validate its rim separately.
            if ray[2] / np.linalg.norm(ray) < np.cos(np.deg2rad(85)):
                continue
            xy, valid = project_lens_rays(ray, calibrations[lens])
            if valid:
                observations.append((lookup[image.frame_id, lens], xy + 0.5))
        if (
            len(observations) < 4
            or len({scene.images[i].frame_id for i, _ in observations}) < 3
        ):
            continue
        track = pycolmap.Track()
        used = set()
        for image_id, xy in observations:
            if image_id in used:
                continue
            used.add(image_id)
            image = scene.images[image_id]
            point2d_index = len(image.points2D)
            image.points2D.append(pycolmap.Point2D(xy))
            track.add_element(image_id, point2d_index)
        scene.add_point3D(point.xyz, track)
        if len(scene.points3D) >= max_points:
            break
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    initial = {str(i): camera.params.tolist() for i, camera in scene.cameras.items()}
    options = pycolmap.BundleAdjustmentOptions()
    options.refine_principal_point = False
    options.refine_extra_params = refine_distortion
    options.print_summary = True
    options.ceres.loss_function_type = pycolmap.LossFunctionType.HUBER
    options.ceres.loss_function_scale = 3.0
    options.ceres.solver_options.max_num_iterations = 50
    options.ceres.solver_options.num_threads = 8
    config = pycolmap.BundleAdjustmentConfig()
    for image_id in scene.images:
        config.add_image(image_id)
    config.fix_gauge(pycolmap.BundleAdjustmentGauge.THREE_POINTS)
    adjuster = pycolmap.create_default_bundle_adjuster(options, config, scene)
    result = adjuster.solve()
    scene.write(str(output))
    report = {
        "initial_params": initial,
        "final_params": {str(i): c.params.tolist() for i, c in scene.cameras.items()},
        "num_points": len(scene.points3D),
        "calibration_theta_limit_degrees": 85,
        "refine_distortion": refine_distortion,
        "status": str(result),
        "accepted_for_rendering": False,
        "next_check": "radial monotonicity through the rim, held-out geometry, and pinhole reconstruction A/B",
    }
    candidate = {}
    for lens, calibration in enumerate(calibrations):
        params = scene.cameras[lens + 1].params
        fields = {k: v for k, v in calibration.to_dict().items() if k != "model"}
        fields.update(
            focal_pixels=float(params[0]),
            focal_y_pixels=float(params[1]),
            cx=float(params[2] - 0.5),
            cy=float(params[3] - 0.5),
            distortion=params[4:].tolist(),
        )
        try:
            FisheyeCalibration(**fields)
            candidate[f"camera{lens + 1}"] = fields
        except ValueError as error:
            report[f"camera{lens + 1}_rejection"] = str(error)
    if len(candidate) == 2:
        (output / "candidate_calibration.json").write_text(
            json.dumps(candidate, indent=2)
        )
    (output / "calibration_report.json").write_text(json.dumps(report, indent=2))
    return report
