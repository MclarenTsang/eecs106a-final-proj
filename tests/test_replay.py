"""E1: a recording played back through the stack gives the same estimates and plans as the live run."""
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
