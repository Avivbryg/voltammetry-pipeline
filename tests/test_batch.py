"""
Unit checks for the batch runner's helpers (analyzer/cv_batch.py, cv_core).
The full comparison with the program is tests/compare_batch.py.

    python tests/test_batch.py      # or: python -m pytest tests
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'analyzer'))
import cv_batch   # noqa: E402
import cv_core    # noqa: E402


def test_parse_cycle_list():
    assert cv_core.parse_cycle_list('') is None
    assert cv_core.parse_cycle_list('10, 100') == [10, 100]
    assert cv_core.parse_cycle_list('10, 100', plus_minus=2) == [8, 9, 10, 11, 12, 98, 99, 100, 101, 102]
    assert cv_core.parse_cycle_list('1-3; 2', plus_minus=1) == [0, 1, 2, 3, 4]


def test_format_cycle_list():
    assert cv_core.format_cycle_list([3, 1, 2, 7, 9, 10]) == '1-3, 7, 9-10'
    assert cv_core.format_cycle_list([]) == ''


def test_clean_name_field():
    assert cv_batch._clean('UOS - A - 94') == 'UOS-A-94'
    assert cv_batch._clean('UOR_CV') == 'UOR-CV'          # '_' separates the fields
    assert cv_batch._clean('Acetate (23.12.25) (E)') == 'Acetate-23.12.25-E'
    assert cv_batch._clean('') == 'NA'


def test_output_names_are_unique():
    root = os.path.join('data')
    paths = [os.path.join(root, 'Acetate (E)', 'UOS - A - 94', 'UOR_CV.mpt'),
             os.path.join(root, 'Acetate (E)', 'UOS - A - 94', 'UOR_CV_slow.mpt'),
             os.path.join(root, 'Acetate (F)', 'UOS - A - 94', 'UOR_CV.mpt')]
    names = cv_batch.output_names(paths, root)
    got = [names[p][0] for p in paths]
    assert len(set(n.lower() for n in got)) == 3, got
    assert all(n.count('_') == 4 for n in got), got       # CV Explorer's 5 fields
    assert names[paths[0]][1]['anion'] == 'Acetate'


# ---- preflight: finding peaks without windows ----

import numpy as np            # noqa: E402
import tempfile               # noqa: E402
import cv_preflight           # noqa: E402


def _cycle(with_anodic=True, n=4001, s=0.015):
    half = n // 2
    E = np.concatenate([np.linspace(1.0, 1.6, half), np.linspace(1.6, 1.0, n - half)])
    fwd = np.arange(n) < half
    up = 0.5 * np.exp(-((E - 1.42) / s) ** 2) if with_anodic else 0.8 * (E - 1.0)
    I = np.where(fwd, 0.01 + up, -0.01 - 0.4 * np.exp(-((E - 1.33) / s) ** 2))
    return E, I


def test_locate_peak_position_and_width():
    if not cv_preflight.HAS_SCIPY:      # the peak search needs scipy.signal
        print("    (skipped: SciPy is not installed)")
        return
    E, I = _cycle()
    e, w, _ = cv_preflight.locate_peak(E, I, 'fwd')
    assert abs(e - 1.42) < 2e-3
    assert abs(w - 2 * 0.015 * np.sqrt(np.log(2))) < 2e-3      # FWHM of the Gaussian
    e, w, _ = cv_preflight.locate_peak(E, I, 'bwd')
    assert abs(e - 1.33) < 2e-3


def test_locate_peak_none_when_current_only_rises():
    if not cv_preflight.HAS_SCIPY:      # the peak search needs scipy.signal
        print("    (skipped: SciPy is not installed)")
        return
    E, I = _cycle(with_anodic=False)
    assert cv_preflight.locate_peak(E, I, 'fwd') is None
    assert cv_preflight.locate_peak(E, I, 'bwd') is not None


def test_sample_cycles():
    assert cv_preflight.sample_cycles([1, 2]) == [1, 2]
    first, mid, last = cv_preflight.sample_cycles(list(range(1, 1001)))
    assert first == 1 and mid in (500, 501) and last == 1000


# ---- keeping earlier results, combined table ----

def test_archive_previous_keeps_files():
    d = tempfile.mkdtemp()
    csv_p = os.path.join(d, 'A_B_C_D_E.csv')
    open(csv_p, 'w').write('file,cycle\nx,1\n')
    open(csv_p[:-4] + '.settings.json', 'w').write('{"batch_run": "2026-01-02T03:04:05"}')
    rel = cv_batch.archive_previous(csv_p)
    assert rel == os.path.join('_previous', '2026-01-02T03-04-05')
    assert not os.path.exists(csv_p)
    assert sorted(os.listdir(os.path.join(d, rel))) == ['A_B_C_D_E.csv', 'A_B_C_D_E.settings.json']
    assert cv_batch.archive_previous(csv_p) == ''      # nothing left to keep


def test_write_combined_union_of_columns():
    d = tempfile.mkdtemp()
    os.makedirs(os.path.join(d, '_batch'))
    open(os.path.join(d, 'a.csv'), 'w').write('file,cycle,x\nf1,1,0.5\n')
    open(os.path.join(d, 'b.csv'), 'w').write('file,cycle,y\nf2,7,2\n')
    summ = [{'output': 'a.csv', 'status': 'analyzed', 'anion': 'Nitrate'},
            {'output': 'b.csv', 'status': 'analyzed', 'anion': 'Acetate'}]
    p = cv_batch.write_combined(d, summ)
    lines = open(p).read().splitlines()
    assert lines[0] == 'experiment,anion,station,electrode,meas,laborant,file,cycle,x,y'
    assert lines[1] == 'a,Nitrate,,,,,f1,1,0.5,'
    assert lines[2] == 'b,Acetate,,,,,f2,7,,2'


def test_names_already_in_pattern_are_kept():
    root = 'data'
    paths = [os.path.join(root, 'Acetate_C_35684_UAL-ACT-night_Naomi.mpt'),
             os.path.join(root, 'Acetate_D_23294_UOS-night_Naomi.mpt'),
             os.path.join(root, 'Hydroxide_UOS_D_33423_DEINTER.mpt')]
    names = cv_batch.output_names(paths, root)
    assert names[paths[0]][0] == 'Acetate_C_35684_UAL-ACT-night_Naomi'
    assert names[paths[0]][1]['meas'] == 'UAL-ACT-night'
    assert names[paths[0]][1]['named'] == 'kept'
    assert names[paths[1]][0] == 'Acetate_D_23294_UOS-night_Naomi'
    # five fields but in another order: kept too (the pattern cannot tell);
    # experiments.csv shows it for checking
    assert names[paths[2]][0] == 'Hydroxide_UOS_D_33423_DEINTER'


# ---- peak windows from the Metrics panel, skipping files ----

import metric_families as mf   # noqa: E402


def test_metrics_windows_override_program_windows():
    E, I = _cycle()
    t = np.arange(E.size) * 0.1
    st = cv_core.default_settings()                       # cathodic 1.25-1.40
    sel = mf.default_selection()
    ctx = cv_core.cycle_context(E, I, t, False, 'x', 1, st, sel)
    assert ctx.cath_window == (1.25, 1.40)                # empty field: program window
    sel['families']['peaks']['variants']['positions']['params']['cath_window'] = [1.20, 1.40]
    ctx = cv_core.cycle_context(E, I, t, False, 'x', 1, st, sel)
    assert ctx.cath_window == (1.20, 1.40) and ctx.an_window == (1.35, 1.50)
    assert mf.effective_windows(sel, st) == ((1.35, 1.50), (1.20, 1.40))


def test_skip_patterns():
    d = tempfile.mkdtemp()
    for fn in ('A_B_1_UOS-night_X.mpt', 'Hydroxide_UOS_D_33423_DEINTER.mpt'):
        open(os.path.join(d, fn), 'w').write('x')
    found = cv_batch.find_data_files([d], skip=['*deinter*'])
    assert [os.path.basename(p) for p in found] == ['A_B_1_UOS-night_X.mpt']


def test_cycle_without_sweep_is_skipped():
    # EC-Lab's cycle 0 in some files: rows of zeros, no potential sweep
    z = np.zeros(106)
    st = cv_core.default_settings()
    assert cv_core.cycle_context(z, z, z, False, 'x', 0, st, mf.default_selection()) is None
    E, I = _cycle()
    assert cv_core.cycle_context(E, I, np.arange(E.size) * 0.1, False, 'x', 1, st,
                                 mf.default_selection()) is not None


if __name__ == '__main__':
    tests = [f for n, f in sorted(globals().items()) if n.startswith('test_')]
    for f in tests:
        f()
        print(f"ok  {f.__name__}")
    print(f"{len(tests)} passed")
