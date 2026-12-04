import numpy as np
import pytest

from eye_mission.scan import target_range


def test_lidar_confirmation_uses_target_bearing_and_filters_invalid_ranges():
    ranges = np.full(360, np.inf)
    ranges[359], ranges[0], ranges[1], ranges[90] = 0.26, np.nan, 3.5, 0.13
    assert target_range(ranges, 0, np.pi / 180, 0.12, 3.5,
                        (0, 0, 0), (1, 0)) == pytest.approx(0.26)
    assert target_range(ranges, 0, np.pi / 180, 0.12, 3.5,
                        (0, 0, 0), (-1, 0)) is None
