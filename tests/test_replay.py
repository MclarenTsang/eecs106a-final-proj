"""E1: a recording played back through the stack gives the same estimates and plans as the live run."""
import copy

import numpy as np
import pytest

import replay
import run_sim
from recording import Recording


def test_recording_round_trips_through_a_file(tmp_path):
    live = run_sim.run('realistic', seed=3, record=True)
    path = tmp_path / 'run.npz'
    live['recording'].save(path)
    rec = Recording.load(path)
    for stream in ('odom', 'scan', 'fix', 'grid', 'cmd', 'truth'):
        assert rec.count(stream) == live['recording'].count(stream) > 0, stream
    assert np.array_equal(rec.array('grid', 'data'), live['recording'].array('grid', 'data'))
    assert rec.meta['goal'] == list(live['sim'].cfg.goal)


def test_recording_keeps_where_the_camera_looked_and_old_files_without_it_still_load(tmp_path):
    live = run_sim.run('floor', seed=0, record=True, timeout=10.0)
    rec = live['recording']
    eye = live['sim'].eye
    assert rec.count('camera') > 50
    x, y, yaw = rec.array('camera', 'pose')[0]
    assert (x, y) == pytest.approx(tuple(eye.xy)) and yaw == pytest.approx(eye.axis)
    rec.save(tmp_path / 'new.npz')
    assert Recording.load(tmp_path / 'new.npz').count('camera') == rec.count('camera')

    rec.data['camera'] = {key: [] for key in rec.data['camera']}      # a file from before the stream
    rec.save(tmp_path / 'old.npz')
    with np.load(tmp_path / 'old.npz') as z:
        assert not any(key.startswith('camera.') for key in z.files)
    old = Recording.load(tmp_path / 'old.npz')
    assert old.count('camera') == 0 and old.count('odom') == rec.count('odom')
    assert replay.replay(old)['replans'] >= 1


def test_extra_streams_only_reach_the_observer_and_do_not_change_the_replay():
    rec = copy.deepcopy(run_sim.run('floor', seed=0, record=True, timeout=10.0)['recording'])
    rec.add('camera', float(rec.array('odom', 't')[0]) - 0.05, pose=(1.0, -1.4, 1.5))
    first = next(iter(rec.events(('odom', 'camera'))))
    assert first[1] == 'camera'                                  # a camera event before any odom
    plain = replay.replay(rec)
    seen = []
    extra = replay.replay(rec, extra_streams=('camera',),
                          observer=lambda t, stream, item, stack: seen.append(stream))
    assert seen.count('camera') == rec.count('camera') > 0
    assert plain['log']['t'] == extra['log']['t']
    assert plain['log']['cmd_t'] == extra['log']['cmd_t']
    assert [None if c is None else tuple(c) for c in plain['log']['cmd']] ==         [None if c is None else tuple(c) for c in extra['log']['cmd']]
    assert np.array_equal(plain['log']['est'], extra['log']['est'])
    assert plain['time'] == extra['time']


def test_replay_reproduces_the_live_estimates_and_plan(tmp_path):
    live = run_sim.run('realistic', seed=3, record=True)
    live['recording'].save(tmp_path / 'run.npz')
    again = replay.replay(Recording.load(tmp_path / 'run.npz'))

    assert again['replans'] == live['replans']
    assert again['fixes_used'] == live['fixes_used']
    assert again['fixes_gated'] == live['fixes_gated']
    assert np.allclose(again['path'], live['path'])
    live_est = {round(t, 9): x for t, x in zip(live['log']['t'], live['log']['est'])}
    matched = [(x, live_est[round(t, 9)]) for t, x in zip(again['log']['t'], again['log']['est'])
               if round(t, 9) in live_est]
    assert len(matched) > 500
    assert max(np.abs(a - b).max() for a, b in matched) < 1e-9
    assert again['est_rms'] < 0.05


@pytest.mark.parametrize('scan_matching', [True, False])
def test_replay_does_what_the_recording_was_made_with(scan_matching):
    """run_sim stores the scan_matching switch in the recording, and replay follows it."""
    live = run_sim.run('floor', seed=0, record=True, timeout=10.0, scan_matching=scan_matching)
    rec = live['recording']
    assert rec.meta['scan_matching'] is scan_matching
    same = replay.replay(rec)
    other = replay.replay(rec, scan_matching=not scan_matching)
    live_est = {round(t, 9): x for t, x in zip(live['log']['t'], live['log']['est'])}
    matched = [(x, live_est[round(t, 9)]) for t, x in zip(same['log']['t'], same['log']['est'])
               if round(t, 9) in live_est]
    assert len(matched) > 100
    assert max(np.abs(a - b).max() for a, b in matched) < 1e-9
    assert not np.allclose(other['log']['est'], same['log']['est'], atol=1e-6)


def test_replay_without_fixes_runs_on_odometry_alone():
    rec = run_sim.run('floor', seed=0, record=True)['recording']
    rec.data['fix'] = {key: [] for key in rec.data['fix']}
    rec.data['grid'] = {key: [] for key in rec.data['grid']}
    result = replay.replay(rec)
    assert result['odom_only'] and result['replans'] == 0
    assert len(result['log']['est']) == rec.count('odom')
    # Odometry frame starts at zero, like the real base.
    assert np.allclose(result['log']['est'][0], 0.0, atol=1e-6)


def test_replay_saves_the_run_sim_plot(tmp_path):
    import pytest
    pytest.importorskip('matplotlib')
    rec = run_sim.run('floor', seed=0, record=True)['recording']
    run_sim.save_plot(replay.replay(rec), tmp_path / 'replay.png')
    assert (tmp_path / 'replay.png').stat().st_size > 10_000


def test_replay_command_line(tmp_path, monkeypatch, capsys):
    rec = run_sim.run('floor', seed=0, record=True)['recording']
    rec.save(tmp_path / 'run.npz')
    monkeypatch.setattr('sys.argv', ['replay.py', str(tmp_path / 'run.npz')])
    assert replay.main() == 0
    out = capsys.readouterr().out
    assert 'replans=1' in out and 'replayed vs recorded commands' in out


def test_goals_take_effect_at_recorded_times_and_sensor_gaps_stop_commands():
    rec = Recording(meta={'goal': [.3, .5]})  # last goal carried for legacy consumers
    rec.add('fix', 0., stamp=0., pose=[.5, .5, 0.], cov=np.eye(3) * .0001)
    rec.add('grid', 0., stamp=0., data=np.zeros((60, 80), dtype=np.int8))
    for t in (0., .2, .4, .6, .8, 1., 2.):
        rec.add('odom', t, stamp=t, pose=[0., 0., 0.], twist=[0., 0.])
        rec.add('scan', t, stamp=t, ranges=np.full(30, np.inf))
    rec.add('goal', .4, xy=[1., .5])
    rec.add('goal', 2., xy=[.3, .5])
    result = replay.replay(rec, scan_matching=False)
    times, cmds = np.asarray(result['log']['cmd_t']), np.asarray(result['log']['cmd'])
    assert not cmds[times < .39].any()
    assert cmds[(times > .4) & (times < .9), 0].max() > 0.
    assert not cmds[(times > 1.51) & (times < 1.99)].any()
    np.testing.assert_allclose(result['scene']['goal'], [.3, .5])
    assert result['replans'] == 2


def test_live_comparison_pairs_only_equal_capture_stamps():
    from eye_planning.costmap import LidarMap
    rec = Recording()
    rec.add('fix', 0., stamp=0., pose=[.5, .5, 0.], cov=np.eye(3) * .0001)
    rec.add('odom', .1, stamp=.1, pose=[0., 0., 0.], twist=[0., 0.])
    rec.add('grid', .1, stamp=.1, data=np.zeros((60, 80), dtype=np.int8))
    rays = np.full(30, np.inf)
    rec.add('scan', .12, stamp=.1, ranges=rays)
    rec.add('state', .15, stamp=.1, pose=[.53, .54, 0.])
    rec.add('state', .18, stamp=.17, pose=[99., 99., 0.])
    expected = LidarMap((60, 80), .025)
    expected.update((.5, .5, 0.), rays, 2*np.pi/30, .12, 3.5)
    rec.add('lidar_map', .17, stamp=.1, data=expected.percent())
    result = replay.replay(rec)
    assert result['live_state_count'] == 1
    assert result['live_state_rms'] == pytest.approx(.05)
    assert result['live_maps'] == dict(matched=1, different=0, cells=4800)
    assert replay.compare_commands(rec, result) is None
