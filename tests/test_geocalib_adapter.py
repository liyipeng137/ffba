"""Synthetic fields catch the upstream fixed-focal shared-k1 update error."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ffba.dualfisheye.geocalib_adapter import create_shared_optimizer


@pytest.fixture
def synthetic_fields():
    pytest.importorskip("geocalib")
    from geocalib.camera import SimpleRadial
    from geocalib.gravity import Gravity
    from geocalib.perspective_fields import get_perspective_field

    camera = SimpleRadial.from_dict(
        {
            "width": torch.tensor([16.0, 16.0]),
            "height": torch.tensor([16.0, 16.0]),
            "f": torch.tensor([8.0, 8.0]),
        }
    )
    gravity = Gravity.from_rp(torch.tensor([0.1, -0.1]), torch.tensor([0.1, 0.2]))
    up, latitude = get_perspective_field(camera, gravity)
    fields = {
        "up_field": up,
        "latitude_field": latitude,
        "up_confidence": torch.ones(2, 16, 16),
        "latitude_confidence": torch.ones(2, 16, 16),
    }
    return fields, camera, gravity


def test_fixed_focal_recovers_zero_shared_distortion(synthetic_fields):
    fields, camera, gravity = synthetic_fields
    fields["prior_focal"] = camera.f[:, 1]
    optimizer = create_shared_optimizer()
    out = optimizer(fields)

    torch.testing.assert_close(out["camera"].f, camera.f, atol=1e-6, rtol=0)
    torch.testing.assert_close(out["camera"].k1, torch.zeros(2), atol=1e-6, rtol=0)
    torch.testing.assert_close(
        out["camera"].k1[:1], out["camera"].k1[1:], atol=0, rtol=0
    )
    torch.testing.assert_close(out["gravity"].vec3d, gravity.vec3d, atol=1e-6, rtol=0)
    assert optimizer.dist_delta_dims == (2,)


def test_free_focal_matches_upstream_optimizer(synthetic_fields):
    from geocalib.lm_optimizer import LMOptimizer

    fields, _, _ = synthetic_fields
    adapted = create_shared_optimizer(num_steps=5)
    upstream = LMOptimizer(
        {"camera_model": "simple_radial", "shared_intrinsics": True, "num_steps": 5}
    ).eval()
    result = adapted(fields)
    reference = upstream(fields)

    torch.testing.assert_close(result["camera"]._data, reference["camera"]._data)
    torch.testing.assert_close(result["gravity"].vec3d, reference["gravity"].vec3d)
    assert adapted.dist_delta_dims == (3,)


def test_unsupported_models_are_rejected_before_optional_import():
    with pytest.raises(ValueError, match="only supports simple_radial"):
        create_shared_optimizer(camera_model="pinhole")
    with pytest.raises(ValueError, match="shared_intrinsics=True"):
        create_shared_optimizer(shared_intrinsics=False)


def test_gravity_prior_is_rejected(synthetic_fields):
    fields, _, gravity = synthetic_fields
    with pytest.raises(ValueError, match="free per-image gravity"):
        create_shared_optimizer()(fields | {"prior_gravity": gravity.vec3d})
