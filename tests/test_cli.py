"""The tools' command lines run end to end and write what they say they write."""
import pytest

import compare_controllers
import fit_params
import run_sim
import stack

pytest.importorskip('matplotlib')


def test_run_sim_plots_and_records(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(stack, 'LidarMap', lambda *args, **kwargs: None)   # let the box bite
    plot, record = tmp_path / 'run.png', tmp_path / 'run.npz'
    monkeypatch.setattr('sys.argv', ['run_sim.py', '--scenario', 'stuck', '--plot', str(plot),
                                     '--record', str(record)])
    assert run_sim.main() == 0
    out = capsys.readouterr().out
    assert 'recoveries=1' in out
    assert plot.stat().st_size > 10_000 and record.stat().st_size > 10_000


def test_run_sim_exits_nonzero_when_a_run_fails(monkeypatch, capsys):
    monkeypatch.setattr('sys.argv', ['run_sim.py', '--scenario', 'stuck', '--no-recovery'])
    monkeypatch.setattr(run_sim, 'run', lambda *a, **kw: _failed())
    assert run_sim.main() == 1
    assert 'FAIL' in capsys.readouterr().out


def test_run_sim_tracker_flag_reaches_run(monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(run_sim, 'run', lambda *a, **kw: seen.append(kw['tracker']) or _failed())
    for flag in ([], ['--tracker']):
        monkeypatch.setattr('sys.argv', ['run_sim.py'] + flag)
        run_sim.main()
    assert seen == [False, True]


def test_run_sim_scan_matching_flag_reaches_run(monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(run_sim, 'run', lambda *a, **kw: seen.append(kw['scan_matching']) or _failed())
    for flag in ([], ['--no-scan-matching'], ['--scan-matching']):
        monkeypatch.setattr('sys.argv', ['run_sim.py'] + flag)
        run_sim.main()
    assert seen == [stack.SCAN_MATCHING, False, True]


def _failed():
    return dict(success=False, time=120.0, final_error=1.5, est_rms=0.02, min_clearance=0.1,
                replans=1, fixes_used=10, fixes_gated=0, resets=0, recoveries=0, collided=False)


def test_the_summary_line_shows_resets_only_when_there_are_some():
    assert 'resets' not in run_sim.summary_line(_failed())
    assert 'resets=2' in run_sim.summary_line(dict(_failed(), resets=2))


def test_comparison_table_and_figure(tmp_path, capsys):
    rows = [compare_controllers.one(('floor', c, 0)) for c in compare_controllers.CONTROLLERS]
    compare_controllers.print_table(rows, ['floor'])
    out = capsys.readouterr().out
    assert 'pure_pursuit' in out and 'feedback_lin' in out and '1/1' in out
    figure = tmp_path / 'cmp.png'
    compare_controllers.save_figure(rows, ['floor'], figure, example='floor')
    assert figure.stat().st_size > 20_000


def test_fit_params_prints_a_table(tmp_path, monkeypatch, capsys):
    rec = run_sim.run('floor', seed=0, record=True)['recording']
    rec.save(tmp_path / 'run.npz')
    monkeypatch.setattr('sys.argv', ['fit_params.py', str(tmp_path / 'run.npz')])
    fit_params.main()
    out = capsys.readouterr().out
    assert 'RobotParams.v_max' in out and 'LidarParams.rate' in out and 'EyeParams.delay' in out
