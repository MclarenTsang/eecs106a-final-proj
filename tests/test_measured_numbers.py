"""E4: the measured numbers in docs/setup.md and the simulator's numbers agree.

Each row of the "Measured numbers" table names a code value. The test checks
that the "In the code" column matches the code, and that every row with a
number in "Measured" has had that number copied into the code.
"""
import math
import os
import re

import numpy as np
import pytest

import fit_params
from recording import Recording
from eye_control.controllers import Limits
from eye_sim.robot import RobotParams
from eye_sim.sensors import EyeParams, LidarParams
from eye_sim.simulator import SimConfig, Simulator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLASSES = dict(RobotParams=RobotParams, LidarParams=LidarParams, EyeParams=EyeParams,
               SimConfig=SimConfig, Limits=Limits)


def table_rows():
    with open(os.path.join(ROOT, 'docs', 'setup.md'), encoding='utf-8') as f:
        text = f.read()
    section = text.split('## 5. Measured numbers', 1)[1].split('\n## ', 1)[0]
    rows = []
    for line in section.splitlines():
        cells = [c.strip() for c in line.strip().strip('|').split('|')]
        if len(cells) >= 5 and re.fullmatch(r'`\w+\.\w+`', cells[2]):
            rows.append(dict(quantity=cells[0], unit=cells[1], attr=cells[2].strip('`'),
                             code=cells[3], measured=cells[4]))
    return rows


def code_value(attr, unit):
    cls, name = attr.split('.')
    value = getattr(CLASSES[cls](), name)
    return math.degrees(value) if unit in ('deg', 'deg/s') else value


def test_the_table_is_there():
    assert len(table_rows()) >= 15


def test_raw_invalid_beams_do_not_become_measured_ranges():
    rec = Recording()
    for t in (0., .2, .4):
        rec.add('scan', t, ranges=[np.nan, np.inf, -np.inf, .01, .5, 2., 3.5, 10.])
    measured = fit_params.measure(rec)
    assert measured['scan_range_min_seen'] == .5
    assert measured['scan_range_max_seen'] == 2.


@pytest.mark.parametrize('row', table_rows(), ids=lambda r: r['attr'])
def test_table_matches_the_code(row):
    value = code_value(row['attr'], row['unit'])
    assert math.isclose(float(row['code']), value, rel_tol=1e-3, abs_tol=1e-9), \
        f"docs/setup.md says {row['attr']} = {row['code']}, the code has {value}"
    try:
        measured = float(row['measured'])
    except ValueError:
        return                             # not measured yet
    assert math.isclose(measured, value, rel_tol=1e-3, abs_tol=1e-9), \
        f"{row['quantity']} was measured as {measured}; put it in {row['attr']}"


def test_fit_params_recovers_the_simulators_numbers():
    """Calibration drive in the simulator: flat out, stand still, spin. Then measure it."""
    cfg = SimConfig.from_dict(dict(arena=(6.0, 6.0), start=(0.5, 3.0, 0.0),
                                   eye=dict(x=1.5, y=1.0, mode='auto', dropout=0.0)))
    sim = Simulator(cfg, seed=0)
    rec = Recording()
    script = [((0.22, 0.0), 4.0), ((0.0, 0.0), 3.0), ((0.0, 2.84), 3.0), ((0.0, 0.0), 1.0)]
    for cmd, seconds in script:
        for _ in range(int(round(seconds / cfg.dt))):
            out = sim.step(cmd)
            if out.odom is not None:
                rec.add('odom', out.t, pose=out.odom.pose, twist=(out.odom.v, out.odom.w))
            if out.scan is not None:
                rec.add('scan', out.t, ranges=out.scan.ranges)
            for fix in out.fixes:
                rec.add('fix', out.t, stamp=fix.stamp, pose=fix.pose, cov=fix.cov)
    m = fit_params.measure(rec)
    robot, lidar, eye = cfg.robot, cfg.lidar, cfg.eye
    assert m['odom_rate'] == pytest.approx(cfg.odom_rate, rel=0.05)
    assert m['scan_rate'] == pytest.approx(lidar.rate, rel=0.05)
    assert m['n_beams'] == lidar.n_beams
    assert m['v_max'] == pytest.approx(robot.v_max, rel=0.1)
    assert m['w_max'] == pytest.approx(robot.w_max, rel=0.1)
    assert m['a_max'] == pytest.approx(robot.a_max, rel=0.5)
    assert m['scan_noise'] == pytest.approx(lidar.noise, rel=0.2)
    assert m['fix_delay'] == pytest.approx(eye.delay, abs=0.02)
    assert m['fix_rate'] == pytest.approx(eye.rate, rel=0.3)
    assert np.isfinite(list(m.values())).all()
