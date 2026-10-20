import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ffba.dualfisheye.alignment import (
    align_shared_images,
    recover_front_pose_fragments,
    robust_relative_extrinsic,
    transform_prediction,
    world_point_maps,
)


def test_synchronized_other_lens_recovers_front_jumps_without_importing_rear_drift():
    truth = np.repeat(np.eye(4)[None], 30, axis=0)
    truth[:, 0, 3] = -np.arange(30) * 0.2
    E = np.diag([-1.0, 1.0, -1.0, 1.0])
    E[2, 3] = -0.03
    front = truth.copy()
    front[[5, 12, 13], 1, 3] += 50
    back = E[None] @ truth
    back[19:24, 1, 3] += 30
    recovered, report = recover_front_pose_fragments(front, back, E)
    np.testing.assert_allclose(recovered, truth)
    assert report["recovered_capture_positions"] == [5, 12, 13]
    assert report["rejected_disagreement_positions"] == [19, 20, 21, 22, 23]


def prediction():
    n, h, w = 3, 40, 40
    K = np.array([[20, 0, 19.5], [0, 20, 19.5], [0, 0, 1.0]])
    extrinsic = np.repeat(np.eye(4)[None, :3], n, axis=0)
    extrinsic[:, :3, 3] = [[0, 0, 0], [0.2, 0.1, 0], [0.4, 0, -0.1]]
    yy, xx = np.mgrid[:h, :w]
    depth = np.repeat((2 + xx * 0.01 + yy * 0.002)[None, ..., None], n, axis=0)
    return {
        "extrinsic": extrinsic,
        "intrinsic": np.repeat(K[None], n, axis=0),
        "depth": depth,
        "depth_conf": np.ones((n, h, w)) * 0.8,
    }


def test_masked_shared_image_sim3_excludes_person_depths():
    source = prediction()
    similarity = {
        "scale": 1.7,
        "rotation": Rotation.from_euler("xyz", [20, -10, 35], degrees=True).as_matrix(),
        "translation": np.array([0.3, -0.4, 0.2]),
    }
    target = transform_prediction(source, similarity)
    masks = np.ones((3, 40, 40), dtype=bool)
    masks[:, 8:32, 8:32] = False
    source["depth"][:, 8:32, 8:32] *= 3
    estimated = align_shared_images(target, source, [0, 1, 2], [0, 1, 2], masks)
    np.testing.assert_allclose(estimated["scale"], similarity["scale"], atol=1e-9)
    np.testing.assert_allclose(estimated["rotation"], similarity["rotation"], atol=1e-9)
    np.testing.assert_allclose(
        estimated["translation"], similarity["translation"], atol=1e-9
    )
    assert estimated["quality"]["normalized_median_error"] < 1e-9


def test_sim3_changes_pose_and_depth_consistently():
    source = prediction()
    sim = {
        "scale": 2.3,
        "rotation": Rotation.from_euler("y", 70, degrees=True).as_matrix(),
        "translation": np.array([1, 2, -1]),
    }
    transformed = transform_prediction(source, sim)
    points = world_point_maps(source, [0, 1, 2])
    expected = sim["scale"] * (points @ sim["rotation"].T) + sim["translation"]
    np.testing.assert_allclose(
        world_point_maps(transformed, [0, 1, 2]), expected, atol=1e-10
    )


def test_shared_lens_extrinsic_removes_pose_outliers():
    front = np.repeat(np.eye(4)[None], 30, axis=0)
    front[:, :3, :3] = Rotation.from_euler(
        "y", np.linspace(0, 90, 30)[:, None], degrees=True
    ).as_matrix()
    front[:, :3, 3] = np.stack(
        [np.linspace(0, 3, 30), np.linspace(0, 1, 30), np.zeros(30)], axis=-1
    )
    E = np.eye(4)
    E[:3, :3] = Rotation.from_euler("xyz", [2, 178, 1], degrees=True).as_matrix()
    E[:3, 3] = [0.03, -0.01, 0.02]
    back = E[None] @ front
    back[4] = np.eye(4)
    back[4, :3, 3] = [50, 50, 50]
    estimated, report = robust_relative_extrinsic(front, back)
    np.testing.assert_allclose(estimated, E, atol=1e-10)
    assert report["num_inliers"] == 29
    assert 4 not in report["inlier_indices"]
