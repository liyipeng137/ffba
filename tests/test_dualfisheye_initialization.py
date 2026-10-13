import sys
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ffba.dualfisheye.initialization import temporal_schedule


@pytest.mark.parametrize("count", [3, 120, 121, 130, 200, 240, 301])
def test_temporal_blocks_preserve_capture_order_and_alignment_overlap(count):
    groups = temporal_schedule(count, 120, 5)
    assert sorted(set(np.concatenate(groups))) == list(range(count))
    for group in groups:
        assert len(group) <= 120
        np.testing.assert_array_equal(np.diff(group), np.ones(len(group) - 1))
    for previous, current in pairwise(groups):
        np.testing.assert_array_equal(previous[-5:], current[:5])
    if len(groups) > 1:
        assert len(groups[-1]) >= 60


def test_temporal_schedule_for_the_full_dualfisheye_sequence():
    groups = temporal_schedule(200, 120, 5)
    np.testing.assert_array_equal(groups[0], np.arange(120))
    np.testing.assert_array_equal(groups[1], np.arange(115, 200))


def test_temporal_schedule_rejects_unalignable_blocks():
    with pytest.raises(ValueError, match="overlap"):
        temporal_schedule(200, 120, 1)
