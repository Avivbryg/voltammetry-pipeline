"""
Unit checks for analyzer/metric_families.py (no window needed).

    python tests/test_metric_families.py      # or: python -m pytest tests
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'analyzer'))
import metric_families as mf  # noqa: E402

# The export columns of CV Analyzer before the metric-family refactor, in
# order. CV Explorer and existing exports depend on these names.
LEGACY_COLUMNS = (
    ['file', 'cycle',
     'anodic_E_raw', 'anodic_I_raw', 'cathodic_E_raw', 'cathodic_I_raw',
     'anodic_E_corr', 'anodic_I_corr', 'cathodic_E_corr', 'cathodic_I_corr',
     'I_ratio_raw', 'I_ratio_corr', 'dEp_raw', 'dEp_corr',
     'Q_end_raw', 'Q_end_corr']
    + [f'onset_raw_E_p{p}' for p in (5, 10, 15, 25)]
    + [f'onset_corr_E_p{p}' for p in (5, 10, 15, 25)]
    + [f'onset_raw_E_k{k}' for k in (2, 3, 4, 5, 8, 12, 15, 20)]
    + [f'onset_corr_E_k{k}' for k in (2, 3, 4, 5, 8, 12, 15, 20)]
    + [c for e in ('1', '1p1', '1p2', '1p375', '1p4', '1p45', '1p5', '1p55', '1p6')
       for c in (f'raw_I_fwd_{e}', f'raw_I_bwd_{e}', f'raw_I_for_back_{e}')]
    + ['raw_junction_E', 'raw_junction_I_fwd', 'raw_junction_I_bwd', 'raw_junction_for_back']
)


def synthetic_cycle(n=400):
    """A smooth CV-like loop 1.0 -> 1.6 -> 1.0 V with a redox pair and an OER tail."""
    half = n // 2
    E = np.concatenate([np.linspace(1.0, 1.6, half), np.linspace(1.6, 1.0, n - half)])
    fwd = np.arange(n) < half
    I = 0.05 + np.where(fwd, 1.0 * np.exp(-((E - 1.42) / 0.02) ** 2),
                        -0.8 * np.exp(-((E - 1.33) / 0.02) ** 2))
    I = I + 0.5 * np.exp((E - 1.6) / 0.03) * fwd
    t = np.arange(n) * 0.6
    return mf.Curve(E=E, I=I, t=t)


def make_ctx(corr=True):
    c = synthetic_cycle()
    return mf.CycleContext(file='x.mpt', cycle=1,
                           curves={'raw': c, 'corr': c if corr else None})


def test_columns_match_legacy():
    assert mf.all_columns() == LEGACY_COLUMNS


def test_row_has_every_column_and_values():
    row = mf.analyze_cycle(make_ctx())
    assert list(row) == LEGACY_COLUMNS
    assert abs(row['anodic_E_raw'] - 1.42) < 0.01
    assert abs(row['cathodic_E_raw'] - 1.33) < 0.01
    assert abs(row['dEp_raw'] - 0.09) < 0.02
    assert np.isfinite(row['raw_I_fwd_1p45'])


def test_missing_corr_curve_gives_blank_corr_columns():
    row = mf.analyze_cycle(make_ctx(corr=False))
    corr = [c for c in LEGACY_COLUMNS if 'corr' in c]
    assert corr and all(np.isnan(row[c]) for c in corr)
    assert np.isfinite(row['anodic_E_raw'])


def test_failing_family_blanks_only_its_columns():
    def boom(ctx, v, curve):
        raise ValueError("test failure")
    bad = mf.MetricFamily(key='bad', label='Bad', description='', curves=('raw',),
                          variants=[mf.Variant('v', 'V')], compute=boom,
                          columns=lambda v, curve: ['bad_raw'])
    ctx = make_ctx()
    row = mf.analyze_cycle(ctx, [mf.PEAKS, bad])
    assert np.isnan(row['bad_raw'])
    assert np.isfinite(row['anodic_E_raw'])
    assert len(ctx.errors) == 1 and 'test failure' in ctx.errors[0]


def test_ksigma_min_run_setting_is_used():
    ctx = make_ctx()
    v = mf.ONSET.variants[1]
    short = mf.Variant(v.key, v.label, params={**v.params, 'min_run': 1})
    longer = mf.Variant(v.key, v.label, params={**v.params, 'min_run': 40})
    a = mf.ONSET.compute(ctx, short, 'raw')['onset_raw_E_k2']
    b = mf.ONSET.compute(ctx, longer, 'raw')['onset_raw_E_k2']
    assert np.isfinite(a) and (np.isnan(b) or b >= a)


def _family_columns(fam):
    return [c for v in fam.variants for curve in fam.curves for c in fam.columns(v, curve)]


def test_default_preset_is_legacy():
    sel = mf.builtin_preset('Default')
    assert mf.selection_columns(sel) == LEGACY_COLUMNS
    row = mf.analyze_cycle(make_ctx(), mf.build_families(sel))
    ref = mf.analyze_cycle(make_ctx())
    assert list(row) == list(ref)
    assert all((np.isnan(row[c]) and np.isnan(ref[c])) or row[c] == ref[c]
               for c in LEGACY_COLUMNS[2:])


def test_family_off_removes_exactly_its_columns():
    for fam in mf.METRIC_FAMILIES:
        sel = mf.default_selection()
        sel['families'][fam.key]['on'] = False
        cols = mf.selection_columns(sel)
        expected = [c for c in LEGACY_COLUMNS if c not in set(_family_columns(fam))]
        assert cols == expected, fam.key
        row = mf.analyze_cycle(make_ctx(), mf.build_families(sel))
        assert list(row) == expected, fam.key


def test_variant_and_curve_off():
    sel = mf.default_selection()
    sel['families']['onset']['variants']['ksigma']['on'] = False
    sel['families']['peaks']['curves'] = ['raw']
    cols = mf.selection_columns(sel)
    assert not any('_E_k' in c for c in cols)
    assert 'onset_raw_E_p5' in cols and 'anodic_E_raw' in cols
    assert 'anodic_E_corr' not in cols and 'Q_end_corr' in cols


def test_parameter_values_name_the_columns():
    sel = mf.default_selection()
    sel['families']['onset']['variants']['percentile']['params']['percentiles'] = [7.5, 30]
    sel['families']['fixedE']['variants']['targets']['params']['targets'] = [1.425]
    cols = mf.selection_columns(sel)
    assert 'onset_raw_E_p7p5' in cols and 'onset_corr_E_p30' in cols
    assert [c for c in cols if c.startswith('raw_I_')] == \
        ['raw_I_fwd_1p425', 'raw_I_bwd_1p425', 'raw_I_for_back_1p425']
    row = mf.analyze_cycle(make_ctx(), mf.build_families(sel))
    assert np.isfinite(row['onset_raw_E_p7p5']) and np.isfinite(row['raw_I_fwd_1p425'])


def test_quick_preset():
    cols = mf.selection_columns(mf.builtin_preset('Quick'))
    assert 'anodic_E_raw' in cols and 'Q_end_raw' in cols and 'raw_I_fwd_1p45' in cols
    assert not any(c.startswith('onset_') or 'junction' in c or 'ratio' in c for c in cols)


def test_normalize_keeps_known_drops_unknown():
    stored = {'families': {'peaks': {'on': False, 'curves': ['raw', 'bogus']},
                           'gone': {'on': True},
                           'onset': {'variants': {'ksigma': {'params': {'ks': [3], 'x': 1}}}}}}
    sel = mf.normalize_selection(stored)
    assert sel['families']['peaks']['on'] is False
    assert sel['families']['peaks']['curves'] == ['raw']
    assert 'gone' not in sel['families']
    assert sel['families']['onset']['variants']['ksigma']['params'] == {'ks': [3], 'min_run': None, 'window': None}
    assert sel['families']['charge'] == mf.default_selection()['families']['charge']
    assert mf.normalize_selection(None) == mf.normalize_selection(mf.default_selection())


def test_parse_param():
    pct = mf.ONSET.variants[0].param_spec['percentiles']
    assert mf.parse_param(pct, '5, 10 ;7.5') == [5, 10, 7.5]
    for bad in ('', '5, 5', '0', '100', 'x'):
        try:
            mf.parse_param(pct, bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    rng = mf.JUNCTION.variants[0].param_spec['range']
    assert mf.parse_param(rng, '1.3, 1.37') == [1.3, 1.37]
    for bad in ('1.37, 1.3', '1.3'):
        try:
            mf.parse_param(rng, bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    mr = mf.ONSET.variants[1].param_spec['min_run']
    assert mf.parse_param(mr, '') is None and mf.parse_param(mr, '6') == 6
    spec = mf.ONSET.variants[1].param_spec['ks']
    assert mf.parse_param(spec, mf.format_param(spec, [2, 3.5])) == [2, 3.5]


def test_settings_record():
    rec = mf.settings_record(mf.default_selection(), 'Default', {'pH': 14.0},
                             LEGACY_COLUMNS, {'b.mpt', 'a.mpt'}, 3, '9.0')
    assert rec['files'] == ['a.mpt', 'b.mpt'] and rec['rows'] == 3
    assert rec['metrics']['preset'] == 'Default'
    assert mf.sidecar_path(r'C:\x\run.csv') == r'C:\x\run.settings.json'


def kinked_cycle(noise=0.0, n=1201):
    """Forward 1.0 -> 1.6 V and back. Baseline I = 0.02*(E-1); from 1.40 V on
    the forward sweep the current rises with an extra 2 mA/V. Every onset
    definition has a known answer on this curve."""
    half = n // 2
    E = np.concatenate([np.linspace(1.0, 1.6, half), np.linspace(1.6, 1.0, n - half)])
    I = 0.02 * (E - 1.0)
    fwd = np.arange(n) < half
    I = I + np.where(fwd, 2.0 * np.clip(E - 1.40, 0, None), 0.0)
    if noise:
        I = I + noise * np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    return mf.Curve(E=E, I=I, t=np.arange(n) * 0.1)


def _variant(key, **params):
    v = next(v for v in mf.ONSET.variants if v.key == key)
    return mf.Variant(v.key, v.label, params={**v.params, **params}, param_spec=v.param_spec)


def _onset(curve, key, **params):
    ctx = mf.CycleContext(file='k.mpt', cycle=1, curves={'raw': curve, 'corr': None},
                          an_window=(1.35, 1.50), onset_min_run=1)
    return mf.ONSET.compute(ctx, _variant(key, **params), 'raw')


def test_onset_absolute_threshold():
    r = _onset(kinked_cycle(), 'abs', thresholds_mA=[0.1, 0.5])
    # 0.02*0.4 + 2.02*(E-1.4) = 0.1  ->  E = 1.4 + 0.092/2.02
    assert abs(r['onset_abs0p1mA_raw'] - (1.4 + 0.092 / 2.02)) < 1e-6
    assert np.isnan(r['onset_abs0p5mA_raw'])          # 0.5 mA is not reached by 1.50 V


def test_onset_tangent():
    # every tangent to the straight rise meets the baseline at the kink
    assert abs(_onset(kinked_cycle(), 'tangent')['onset_tangent_raw'] - 1.40) < 2e-3


def test_onset_derivative_max():
    # tanh step centred at 1.42 V, width w: dI/dE peaks at the centre and
    # d2I/dE2 at centre - w*atanh(1/sqrt(3)) = centre - 0.658 w
    n, w = 2001, 0.01
    half = n // 2
    E = np.concatenate([np.linspace(1.0, 1.6, half), np.linspace(1.6, 1.0, n - half)])
    I = 0.5 * (1 + np.tanh((E - 1.42) / w))
    r = _onset(mf.Curve(E=E, I=I, t=np.arange(n) * 0.1), 'dmax')
    assert abs(r['onset_dImax_raw'] - 1.42) < 1e-3
    assert abs(r['onset_d2Imax_raw'] - (1.42 - w * np.arctanh(1 / np.sqrt(3)))) < 1e-3


def test_onset_above_baseline():
    r = _onset(kinked_cycle(noise=0.001), 'baseline', n_sigmas=[5])
    # sigma ~ 0.001 mA, so 5 sigma is reached 0.005/2 V above the kink (+/- noise)
    assert 1.40 < r['onset_base5sd_raw'] < 1.41


def test_cycle_starting_mid_range():
    # Same curve, but the cycle starts at 1.25 V on the way up: up to 1.6,
    # down to 1.0, back up to 1.25. The baseline window 1.00-1.10 is only on
    # the rising piece at the end; the results must not change.
    c = kinked_cycle()
    s = int(np.argmin(np.abs(c.E[:600] - 1.25)))
    rolled = mf.Curve(E=np.roll(c.E, -s), I=np.roll(c.I, -s), t=c.t)
    for key in ('tangent', 'abs'):
        a, b = _onset(c, key), _onset(rolled, key)
        assert a.keys() == b.keys()
        assert all((np.isnan(a[k]) and np.isnan(b[k])) or abs(a[k] - b[k]) < 1e-9
                   for k in a), key
    assert np.isfinite(_onset(rolled, 'tangent')['onset_tangent_raw'])


def test_onset_before_window_is_empty():
    # the window starts above the onset: the current is already over the
    # threshold at its first point, so the onset is unknown, not the edge
    r = _onset(kinked_cycle(), 'abs', thresholds_mA=[0.05], window=[1.45, 1.55])
    assert np.isnan(r['onset_abs0p05mA_raw'])


def test_new_onset_types_are_off_in_default():
    assert mf.selection_columns(mf.builtin_preset('Default')) == LEGACY_COLUMNS
    sel = mf.default_selection()
    for k in ('abs', 'baseline', 'tangent', 'dmax'):
        sel['families']['onset']['variants'][k]['on'] = True
    cols = mf.selection_columns(sel)
    new = [c for c in cols if c not in LEGACY_COLUMNS]
    assert new == ['onset_abs0p005mA_raw', 'onset_abs0p01mA_raw', 'onset_abs0p02mA_raw',
                   'onset_abs0p005mA_corr', 'onset_abs0p01mA_corr', 'onset_abs0p02mA_corr',
                   'onset_base3sd_raw', 'onset_base5sd_raw', 'onset_base10sd_raw',
                   'onset_base3sd_corr', 'onset_base5sd_corr', 'onset_base10sd_corr',
                   'onset_tangent_raw', 'onset_tangent_corr',
                   'onset_dImax_raw', 'onset_d2Imax_raw', 'onset_dImax_corr', 'onset_d2Imax_corr']
    row = mf.analyze_cycle(make_ctx(), mf.build_families(sel))
    assert list(row) == cols


# ---- capacitive current and peak integration ----

V_SCAN, I_CAP, S_PK = 0.01, 0.01, 0.015       # V/s, mA, V
A_AN, A_CA = 0.5, 0.4                         # mA
Q_AN = A_AN * S_PK * np.sqrt(np.pi) / V_SCAN  # analytic peak charges, mA*s
Q_CA = -A_CA * S_PK * np.sqrt(np.pi) / V_SCAN


def gaussian_cycle(start=None, n=6001):
    """1.0 -> 1.6 -> 1.0 V at V_SCAN. Forward: +I_CAP + Gaussian anodic peak
    at 1.42 V; backward: -I_CAP - Gaussian cathodic peak at 1.33 V. t follows
    the sweep, so the charges are known analytically. start: roll the cycle
    so that it begins there on the forward sweep."""
    half = n // 2
    E = np.concatenate([np.linspace(1.0, 1.6, half), np.linspace(1.6, 1.0, n - half)])
    fwd = np.arange(n) < half
    I = np.where(fwd, I_CAP + A_AN * np.exp(-((E - 1.42) / S_PK) ** 2),
                 -I_CAP - A_CA * np.exp(-((E - 1.33) / S_PK) ** 2))
    if start is not None:
        s = int(np.argmin(np.abs(E[:half] - start)))
        E, I = np.roll(E, -s), np.roll(I, -s)
    t = np.concatenate([[0.0], np.cumsum(np.abs(np.diff(E)) / V_SCAN)])
    return mf.Curve(E=E, I=I, t=t)


def _with(sel_changes):
    sel = mf.default_selection()
    for fam in ('capacitive', 'integration'):
        sel['families'][fam]['on'] = True
    for v in ('lin', 'none'):
        sel['families']['integration']['variants'][v]['on'] = True
    sel_changes(sel)
    return sel


def _row(curve, sel=None):
    sel = sel or _with(lambda s: None)
    ctx = mf.CycleContext(file='g.mpt', cycle=1, curves={'raw': curve, 'corr': curve},
                          **mf.shared_settings(sel))
    return mf.analyze_cycle(ctx, mf.build_families(sel))


def test_new_families_off_in_default():
    assert mf.selection_columns(mf.builtin_preset('Default')) == LEGACY_COLUMNS
    cols = mf.selection_columns(_with(lambda s: None))
    assert cols[:len(LEGACY_COLUMNS)] == LEGACY_COLUMNS
    assert cols[len(LEGACY_COLUMNS):] == [
        'cap_Ifwd_raw', 'cap_Ibwd_raw', 'cap_Ihalf_raw', 'cap_Cdl_mF_raw',
        'Qa_cap_raw', 'Qc_cap_raw', 'QcQa_cap_raw', 'Qa_cap_corr', 'Qc_cap_corr', 'QcQa_cap_corr',
        'Qa_lin_raw', 'Qc_lin_raw', 'QcQa_lin_raw', 'Qa_lin_corr', 'Qc_lin_corr', 'QcQa_lin_corr',
        'Qa_none_raw', 'Qc_none_raw', 'QcQa_none_raw',
        'Qa_none_corr', 'Qc_none_corr', 'QcQa_none_corr']


def test_capacitive_current():
    r = _row(gaussian_cycle())
    assert abs(r['cap_Ifwd_raw'] - I_CAP) < 1e-9
    assert abs(r['cap_Ibwd_raw'] + I_CAP) < 1e-9
    assert abs(r['cap_Ihalf_raw'] - I_CAP) < 1e-9
    assert abs(r['cap_Cdl_mF_raw'] - I_CAP / V_SCAN) < 1e-6     # 1 mF


def test_peak_charge_with_capacitive_baseline():
    r = _row(gaussian_cycle())
    assert abs(r['Qa_cap_raw'] - Q_AN) < 1e-4 * abs(Q_AN)
    assert abs(r['Qc_cap_raw'] - Q_CA) < 1e-4 * abs(Q_CA)
    assert abs(r['QcQa_cap_raw'] - A_CA / A_AN) < 1e-4
    # linear baseline: the window ends sit on the flat capacitive current
    assert abs(r['Qa_lin_raw'] - Q_AN) < 1e-3 * abs(Q_AN)
    # no baseline: plus the capacitive current over the 0.15 V window
    assert abs(r['Qa_none_raw'] - (Q_AN + I_CAP * 0.15 / V_SCAN)) < 1e-3


def test_integration_cycle_starting_mid_range():
    a, b = _row(gaussian_cycle()), _row(gaussian_cycle(start=1.25))
    for c in ('cap_Ifwd_raw', 'cap_Ibwd_raw', 'Qa_cap_raw', 'Qc_cap_raw', 'Qa_lin_raw'):
        assert abs(a[c] - b[c]) < 1e-6 * max(1, abs(a[c])), c


def test_integration_windows_and_shared_cap_window():
    # a capacitive window that cuts into the cathodic peak raises the
    # backward baseline: the setting must reach the integration
    moved = _with(lambda s: s['families']['capacitive']['variants']['mean']['params']
                  .update(window=[1.30, 1.36]))
    r0, r1 = _row(gaussian_cycle()), _row(gaussian_cycle(), moved)
    assert r1['cap_Ibwd_raw'] < r0['cap_Ibwd_raw'] - 0.01
    assert abs(r1['Qc_cap_raw'] - r0['Qc_cap_raw']) > 0.1
    # the integration's own window overrides the shared one
    own = _with(lambda s: (s['families']['capacitive']['variants']['mean']['params']
                           .update(window=[1.30, 1.36]),
                           s['families']['integration']['variants']['cap']['params']
                           .update(cap_window=[1.0, 1.1])))
    assert abs(_row(gaussian_cycle(), own)['Qc_cap_raw'] - r0['Qc_cap_raw']) < 1e-9
    # a window that misses the peak gives (almost) no charge
    off = _with(lambda s: s['families']['integration']['variants']['cap']['params']
                .update(an_window=[1.55, 1.60]))
    assert abs(_row(gaussian_cycle(), off)['Qa_cap_raw']) < 1e-6


# ---- plausibility checks ----

def _flags(curve, sel=None, **ctx_kw):
    sel = sel or _with(lambda s: None)
    ctx = mf.CycleContext(file='q.mpt', cycle=1, curves={'raw': curve, 'corr': curve},
                          **{**mf.shared_settings(sel), **ctx_kw})
    row = mf.analyze_cycle(ctx, mf.build_families(sel))
    return ctx.flags, row


def test_clean_cycle_has_no_warnings():
    flags, _ = _flags(gaussian_cycle())
    assert flags == [], flags


def test_quality_adds_no_columns_by_default():
    assert mf.quality_enabled(mf.builtin_preset('Default'))
    assert mf.selection_columns(mf.builtin_preset('Default')) == LEGACY_COLUMNS


def test_peak_at_window_edge():
    flags, _ = _flags(gaussian_cycle(), an_window=(1.30, 1.40))   # anodic peak is at 1.42
    assert ('peak_edge', 'anodic_E_raw') in {(k, s) for k, s, _ in flags}


def test_onset_before_window_flag():
    sel = mf.default_selection()
    sel['families']['onset']['variants']['abs'].update(
        on=True, params={'thresholds_mA': [0.05], 'min_run': None, 'window': [1.45, 1.55]})
    flags, row = _flags(kinked_cycle(), sel)
    assert np.isnan(row['onset_abs0p05mA_raw'])
    assert ('onset_window', 'onset_abs0p05mA_raw') in {(k, s) for k, s, _ in flags}


def test_value_checks_on_a_row():
    ctx = mf.CycleContext(file='q.mpt', cycle=1, curves={'raw': gaussian_cycle(), 'corr': None})
    row = {'Qc_cap_raw': 0.1, 'Qa_cap_raw': 0.5, 'Qa_cap_corr': -0.2, 'Qa_lin_raw': -0.1,
           'QcQa_lin_raw': 3.0, 'cap_Ihalf_raw': -0.01, 'cap_Ifwd_raw': 0.0, 'cap_Ibwd_raw': 0.02,
           'raw_I_fwd_1p7': np.nan, 'raw_I_fwd_1p5': 0.3}
    mf.plausibility_checks(ctx, row, qcqa_max=1.5, min_points=10)
    got = {(k, s) for k, s, _ in ctx.flags}
    assert got == {('charge_sign', 'Qc_cap_raw'), ('oer_flip', 'Qa_cap_corr'),
                   ('charge_sign', 'Qa_lin_raw'), ('ratio', 'QcQa_lin_raw'),
                   ('capacitive', 'cap_Ihalf_raw'), ('target_outside', '1.7 V')}, got


def test_few_points_in_window():
    flags, _ = _flags(gaussian_cycle(), an_window=(1.40, 1.4005))
    assert ('few_points', 'anodic window') in {(k, s) for k, s, _ in flags}


def test_flag_columns():
    sel = _with(lambda s: s['families']['quality']['variants']['flags'].update(on=True))
    cols = mf.selection_columns(sel)
    assert cols[-len(mf.CHECK_KEYS) - 1:] == [f'flag_{k}' for k in mf.CHECK_KEYS] + ['flag_count']
    _, row = _flags(gaussian_cycle(), sel, an_window=(1.30, 1.40))
    # (cutting the anodic window also cuts Qa, so QcQa is flagged too - correctly)
    assert row['flag_peak_edge'] == 1 and row['flag_ratio'] == 1 and row['flag_count'] >= 2
    _, row = _flags(gaussian_cycle(), sel)
    assert row['flag_count'] == 0


def test_quality_off_gives_no_warnings():
    sel = _with(lambda s: s['families']['quality'].update(on=False))
    assert not mf.quality_enabled(sel)
    flags, _ = _flags(gaussian_cycle(), sel, an_window=(1.30, 1.40))
    assert not [f for f in flags if f[0] == 'peak_edge']


# ---- peaks: E1/2 and FWHM ----

def _peaks_sel():
    sel = mf.default_selection()
    for v in ('Ehalf', 'fwhm'):
        sel['families']['peaks']['variants'][v]['on'] = True
    return sel


def test_ehalf_and_fwhm_off_in_default():
    assert mf.selection_columns(mf.builtin_preset('Default')) == LEGACY_COLUMNS
    new = [c for c in mf.selection_columns(_peaks_sel()) if c not in LEGACY_COLUMNS]
    assert new == ['Ehalf_raw', 'Ehalf_corr', 'FWHM_an_raw', 'FWHM_cath_raw',
                   'FWHM_an_corr', 'FWHM_cath_corr']


def test_ehalf_and_fwhm_gaussian():
    flags, row = _flags(gaussian_cycle(), _peaks_sel())
    assert abs(row['Ehalf_raw'] - (1.42 + 1.33) / 2) < 1e-3
    fwhm = 2 * S_PK * np.sqrt(np.log(2))          # of exp(-(x/s)^2)
    assert abs(row['FWHM_an_raw'] - fwhm) < 1e-4
    assert abs(row['FWHM_cath_raw'] - fwhm) < 1e-4


def test_fwhm_blank_when_peak_not_inside_window():
    # the window ends before the right half of the anodic peak
    _, row = _flags(gaussian_cycle(), _peaks_sel(), an_window=(1.35, 1.425))
    assert np.isnan(row['FWHM_an_raw'])
    assert np.isfinite(row['FWHM_cath_raw'])


# ---- a peak at the window edge: blank when asked ----

def test_peak_at_edge_blank_option():
    sel = _peaks_sel()
    flags, row = _flags(gaussian_cycle(), sel, an_window=(1.30, 1.40))   # peak at 1.42: cut
    assert np.isfinite(row['anodic_E_raw'])                  # default: the edge value
    sel['families']['peaks']['variants']['positions']['params']['edge_blank'] = True
    ctx = mf.CycleContext(file='q.mpt', cycle=1, curves={'raw': gaussian_cycle(), 'corr': None},
                          **{**mf.shared_settings(sel), 'an_window': (1.30, 1.40)})
    row = mf.analyze_cycle(ctx, mf.build_families(sel))
    assert np.isnan(row['anodic_E_raw']) and np.isnan(row['anodic_I_raw'])
    assert np.isnan(row['Ehalf_raw'])                        # depends on the anodic peak
    assert np.isfinite(row['cathodic_E_raw'])                # the cathodic peak is inside
    assert any(k == 'peak_edge' and 'blank' in d for k, _, d in ctx.flags)


def test_bool_param_round_trip():
    spec = mf.PEAKS.variants[0].param_spec['edge_blank']
    assert mf.parse_param(spec, mf.format_param(spec, True)) is True
    assert mf.parse_param(spec, mf.format_param(spec, False)) is False


# ---- OER / UOR activity ----

def tafel_cycle(b=0.060, i0=0.001, e0=1.40, n=5001):
    """1.0 -> 1.5 -> 1.0 V; forward current I = i0 * 10^((E - e0) / b) mA
    (a pure Tafel line), backward half of it."""
    half = n // 2
    E = np.concatenate([np.linspace(1.0, 1.5, half), np.linspace(1.5, 1.0, n - half)])
    fwd = np.arange(n) < half
    I = i0 * 10 ** ((E - e0) / b) * np.where(fwd, 1.0, 0.5)
    return mf.Curve(E=E, I=I, t=np.arange(n) * 0.1)


def _act_sel():
    sel = mf.default_selection()
    sel['families']['activity']['on'] = True
    return sel


def test_activity_off_in_default_and_columns():
    assert mf.selection_columns(mf.builtin_preset('Default')) == LEGACY_COLUMNS
    cols = [c for c in mf.selection_columns(_act_sel()) if c.startswith('act_')]
    assert cols == ['act_E_at_0p01mA_fwd_raw', 'act_E_at_0p02mA_fwd_raw', 'act_E_at_0p05mA_fwd_raw',
                    'act_tafel_bwd_mVdec_raw', 'act_tafel_bwd_R2_raw',     # Tafel: backward
                    'act_I_top_raw', 'act_E_top_raw']


def test_activity_on_a_tafel_line():
    flags, row = _flags(tafel_cycle(), _act_sel())
    # backward current is half the forward one: same slope
    assert abs(row['act_tafel_bwd_mVdec_raw'] - 60.0) < 0.01
    assert row['act_tafel_bwd_R2_raw'] > 0.99999
    assert abs(row['act_E_at_0p01mA_fwd_raw'] - 1.46) < 1e-3      # 1.40 + 0.06 * log10(10)
    assert abs(row['act_E_at_0p02mA_fwd_raw'] - (1.40 + 0.06 * np.log10(20))) < 1e-3
    assert np.isnan(row['act_E_at_0p05mA_fwd_raw'])                # top: 0.046 mA, never 0.05
    assert abs(row['act_E_top_raw'] - 1.5) < 1e-3
    assert abs(row['act_I_top_raw'] - 0.001 * 10 ** (0.1 / 0.06)) < 1e-3
    assert not [f for f in flags if f[0] == 'tafel_fit']


def test_tafel_fit_flag_when_not_linear():
    # a Gaussian peak in the Tafel window is no Tafel line
    sel = _act_sel()
    sel['families']['activity']['variants']['tafel']['params'].update(
        window=[1.38, 1.46], branch='forward')
    flags, row = _flags(gaussian_cycle(), sel)
    assert row['act_tafel_fwd_R2_raw'] < 0.9
    assert ('tafel_fit', 'act_tafel_fwd_R2_raw') in {(k, c) for k, c, _ in flags}


def test_activity_branch_choice():
    sel = _act_sel()
    v = sel['families']['activity']['variants']
    v['E_at_I']['params']['branch'] = 'backward'
    v['tafel']['params']['branch'] = 'forward'
    _, row = _flags(tafel_cycle(), sel)
    # backward current is half: 0.01 mA needs 0.06 * log10(2) V more
    assert abs(row['act_E_at_0p01mA_bwd_raw'] - (1.40 + 0.06 * np.log10(20))) < 1e-3
    assert abs(row['act_tafel_fwd_mVdec_raw'] - 60.0) < 0.01
    spec = mf.ACTIVITY.variants[1].param_spec['branch']
    assert mf.parse_param(spec, 'backward') == 'backward'
    try:
        mf.parse_param(spec, 'sideways')
    except ValueError:
        pass
    else:
        raise AssertionError('invalid choice accepted')


def two_slope_cycle(n=5001):
    """Tafel line of 60 mV/dec below 1.44 V and 120 mV/dec above it, on both
    sweeps (backward half the current)."""
    half = n // 2
    E = np.concatenate([np.linspace(1.0, 1.5, half), np.linspace(1.5, 1.0, n - half)])
    logI = np.where(E < 1.44, (E - 1.40) / 0.06, 0.04 / 0.06 + (E - 1.44) / 0.12) - 3
    I = 10 ** logI * np.where(np.arange(n) < half, 1.0, 0.5)
    return mf.Curve(E=E, I=I, t=np.arange(n) * 0.1)


def test_group_of_file():
    sel = mf.default_selection()
    assert mf.group_of('Acetate_D_23294_UOS-night_N.mpt', sel) == 'UOR'
    assert mf.group_of('C:/data/Acetate_C_35689_UAL-UOR-day_A.mpt', sel) == 'UOR'
    assert mf.group_of('Acetate_C_35684_UAL-ACT-night_N.mpt', sel) == 'OER'
    n = mf.normalize_selection(sel)
    n['uor']['names'] = ['urea']
    assert mf.group_of('x_UOS_y.mpt', n) == 'OER' and mf.group_of('x_Urea_y.mpt', n) == 'UOR'
    n['uor']['names'] = []
    assert mf.group_of('x_UOS_y.mpt', n) == 'OER'


def test_uor_values_default_to_oer_and_tafel_window():
    sel = mf.default_selection()
    sel['families']['fixedE']['variants']['targets']['params']['targets'] = [1.45]   # a preset
    n = mf.normalize_selection(sel)
    u = n['uor']['families']
    assert u['fixedE']['variants']['targets']['params']['targets'] == [1.45]   # copied
    assert u['activity']['variants']['tafel']['params']['window'] == [1.40, 1.48]  # UOR default
    assert n['families']['activity']['variants']['tafel']['params']['window'] == [1.44, 1.49]
    assert n['uor']['names'] == ['UOS', 'UOR']
    assert mf.normalize_selection(n) == n                      # stable


def test_old_tafel_uor_settings_are_taken_over():
    old = {'families': {'activity': {'variants': {'tafel': {'params': {
        'window': [1.44, 1.49], 'window_uor': [1.40, 1.43], 'uor_names': ['UOS', 'urea']}}}}}}
    n = mf.normalize_selection(old)
    assert n['uor']['names'] == ['UOS', 'urea']
    assert n['uor']['families']['activity']['variants']['tafel']['params']['window'] == [1.40, 1.43]
    assert 'window_uor' not in n['families']['activity']['variants']['tafel']['params']


def test_each_group_its_own_values():
    sel = mf.normalize_selection(_act_sel())
    sel['families']['activity']['variants']['tafel']['params']['window'] = [1.44, 1.49]
    sel['uor']['families']['activity']['variants']['tafel']['params']['window'] = [1.40, 1.43]
    out = {}
    for name in ('Acetate_C_1_UAL-ACT-night_N.mpt', 'Acetate_D_2_UOS-night_N.mpt'):
        fam = mf.build_families(mf.selection_for(sel, name))
        c = two_slope_cycle()
        ctx = mf.CycleContext(file=name, cycle=1, curves={'raw': c, 'corr': c})
        out[name] = mf.analyze_cycle(ctx, fam)['act_tafel_bwd_mVdec_raw']
    assert abs(out['Acetate_C_1_UAL-ACT-night_N.mpt'] - 120) < 0.5     # OER window: upper line
    assert abs(out['Acetate_D_2_UOS-night_N.mpt'] - 60) < 0.5          # UOR window: lower line


def test_columns_are_the_union_of_both_groups():
    sel = mf.normalize_selection(mf.default_selection())
    sel['families']['onset']['variants']['abs']['on'] = True
    sel['families']['onset']['variants']['abs']['params']['thresholds_mA'] = [0.01]
    sel['uor']['families']['onset']['variants']['abs']['params']['thresholds_mA'] = [0.05]
    cols = mf.selection_columns(sel)
    i, j = cols.index('onset_abs0p01mA_raw'), cols.index('onset_abs0p05mA_raw')
    assert abs(j - i) <= 2 and len(cols) == len(set(cols))     # side by side, no duplicates
    uor_cols = mf.all_columns(mf.build_families(mf.selection_for(sel, 'a_UOS_b.mpt')))
    assert 'onset_abs0p05mA_raw' in uor_cols and 'onset_abs0p01mA_raw' not in uor_cols
    # a file's selection: only its group's columns
    assert mf.selection_columns(mf.selection_for(sel, 'a_ACT_b.mpt')) == \
        mf.all_columns(mf.build_families(mf.selection_for(sel, 'a_ACT_b.mpt')))


def test_steepest_line_single_point_and_neighbourhood():
    E = np.linspace(1.0, 1.5, 101)
    I = np.where(E < 1.3, 0.0, (E - 1.3) * 2.0)          # kink at 1.3 V, slope 2 mA/V
    rng = np.random.default_rng(1)
    noisy = I + rng.normal(0, 0.004, E.size)
    noisy[70] += 0.05                                       # one spike: a steep single point
    s1, e1, _, _ = mf.steepest_line(E, noisy, 1)
    d1 = mf.safe_gradient(noisy, E)
    assert s1 == float(np.nanmax(d1)) and s1 > 5           # the spike wins with one point
    s9, em, ym, (a, b) = mf.steepest_line(E, noisy, 9)
    assert abs(s9 - 2.0) < 1.0 and a >= 1.29 and b - a == pytest_approx(8 * 0.005)
    assert np.isnan(mf.steepest_line(E[:4], I[:4], 1)[0])
    # 1 point = the former result exactly
    base = mf.fit_baseline(E, I, 1.0, 1.1)
    assert mf.onset_tangent(E, I, 1.2, 1.5, base) == mf.onset_tangent(E, I, 1.2, 1.5, base,
                                                                      fit_points=1)
    assert abs(mf.onset_tangent(E, noisy, 1.2, 1.5, base, fit_points=9) - 1.3) < 0.02


def pytest_approx(x, tol=1e-9):
    class _A:
        def __eq__(self, y):
            return abs(y - x) < tol
    return _A()


def test_tafel_overpotential():
    I = np.logspace(-3, 0, 60)                       # mA
    E_up = 1.30 + 0.060 * np.log10(I)                # 60 mV/dec
    E = np.concatenate([E_up, E_up[::-1]])
    Ic = np.concatenate([I, I[::-1]])
    a, b = mf.tafel_line(E, Ic, 1.1, 1.3, branch='forward')
    assert abs(a - 1.30) < 1e-9 and abs(b - 0.060) < 1e-9
    eta, li0 = mf.tafel_overpotential(a, b, 1.23, [0.05, 1.0])
    assert abs(eta[1.0] - 70.0) < 1e-6
    assert abs(eta[0.05] - (70.0 + 60.0 * np.log10(0.05))) < 1e-6
    assert abs(li0 - (1.23 - 1.30) / 0.060) < 1e-9
    sel = mf.normalize_selection(_act_sel())
    t = sel['families']['activity']['variants']['tafel']
    assert t['params']['overpotential'] is False          # off: no new columns
    t['params']['overpotential'] = True
    assert sel['uor']['families']['activity']['variants']['tafel']['params']['E_eq'] == 0.37
    assert t['params']['E_eq'] == 1.23
    fam = [f for f in mf.build_families(mf.group_selection(sel, 'OER')) if f.key == 'activity'][0]
    v = [x for x in fam.variants if x.key == 'tafel'][0]
    cols = fam.columns(v, 'raw')
    assert 'act_tafel_bwd_eta_0p05mA_mV_raw' in cols and 'act_tafel_bwd_log_i0_raw' in cols


def test_words_param():
    spec = mf.ParamSpec('names', 'words')
    assert mf.parse_param(spec, 'UOS, UOR ;urea') == ['UOS', 'UOR', 'urea']
    assert mf.parse_param(spec, mf.format_param(spec, ['UOS', 'UOR'])) == ['UOS', 'UOR']
    assert mf.parse_param(spec, '') == []



def test_onset_above_capacitive_line():
    # sloped capacitive line I = 0.01*E, then a faradaic rise from 1.40 V
    E = np.concatenate([np.linspace(1.0, 1.6, 601), np.linspace(1.6, 1.0, 601)[1:]])
    I = 0.01 * E + np.where(E > 1.40, 2.0 * (E - 1.40), 0.0)
    base = mf.fit_baseline(E, I, 1.0, 1.1)
    assert abs(base[0] - 0.01) < 1e-9
    res = mf.onset_above_line(E, I, 1.3, 1.6, base, [0.02, 0.1])
    assert abs(res[0.02] - 1.41) < 2e-3 and abs(res[0.1] - 1.45) < 2e-3
    # a plain absolute threshold would mix in the sloped capacitive current
    assert abs(mf.onset_absolute(E, I, 1.3, 1.6, [0.02])[0.02] - 1.41) > 0.005


def test_peak_tracking_currents():
    E = np.concatenate([np.linspace(1.0, 1.6, 601), np.linspace(1.6, 1.0, 601)[1:]])
    I = np.concatenate([np.full(601, 0.5), np.full(600, -0.3)]) + 0.0 * E
    ia, ic = mf.track_currents(E, I, 1.42, 1.33)
    assert abs(ia - 0.5) < 1e-9 and abs(ic + 0.3) < 1e-9
    assert all(np.isnan(x) for x in mf.track_currents(E, I, 1.7, 0.9))
    sel = mf.default_selection()
    assert not sel['families']['ptrack']['on']
    fam = mf.FAMILY_BY_KEY['ptrack']
    assert fam.columns(fam.variants[0], 'corr') == ['track_fix_Ic_gamma_corr',
                                                    'track_fix_Ic_beta_corr']
    v = mf.Variant('fixed', '', params={'E_gamma': 1.33, 'E_beta': 0.5})
    ctx = mf.CycleContext(file='f', cycle=1, curves={'raw': mf.Curve(E=E, I=I, t=np.arange(E.size))})
    out = fam.compute(ctx, v, 'raw')
    assert abs(out['track_fix_Ic_gamma_raw'] + 0.3) < 1e-9 and np.isnan(out['track_fix_Ic_beta_raw'])



def test_learned_track_cycles_and_means():
    ref, last = mf.track_learning_cycles(range(1, 1001), 100, 2)
    assert ref == [98, 99, 100, 101, 102] and last[-5:] == [996, 997, 998, 999, 1000]
    assert len(last) == 5 + mf.TRACK_LAST_SPARE
    assert mf.track_learning_cycles(range(1, 1001), 100, 0)[0] == [100]
    assert mf.track_learning_cycles(range(1, 51), 100, 2)[0] == []     # ends before X
    peaks = {99: {'raw': (1.4, 1.30)}, 100: {'raw': (1.4, 1.32)}, 101: {'raw': (1.4, np.nan)},
             998: {'raw': (1.4, 1.36)}, 999: {'raw': (1.4, 1.38)},
             1000: {'raw': (1.4, np.nan)}}                               # last cycle cut short
    lr = mf.learn_track_potentials(peaks, [99, 100, 101], [997, 998, 999, 1000], 1)['raw']
    assert abs(lr['gamma'] - 1.31) < 1e-12 and lr['used']['gamma'] == [99, 100]
    assert abs(lr['beta'] - 1.37) < 1e-12 and lr['used']['beta'] == [998, 999]
    assert np.isnan(mf.learn_track_potentials(peaks, [], [999], 0)['raw']['gamma'])
    spec = mf.PEAK_TRACK.variants[1].param_spec['pm']
    assert mf.parse_param(spec, '0') == 0


def test_learned_track_on_a_file():
    import cv_core
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'sample_data',
                        'ACT_A_10001_Nitrate_sample.mpt')
    sel = mf.default_selection()
    fam = sel['families']['ptrack']
    fam['on'] = True
    fam['curves'] = ['raw']
    fam['variants']['fixed']['on'] = False
    fam['variants']['learned']['on'] = True
    fam['variants']['learned']['params'].update(ref_cycle=2, pm=0)
    res = cv_core.analyze_file(path, cv_core.default_settings(), sel)
    assert 'track_fix_Ic_gamma_raw' not in res['columns'] and 'track_E_gamma_raw' in res['columns']
    rows = {r['cycle']: r for r in res['rows']}
    last = max(rows)
    # gamma: the cathodic peak of cycle 2; beta: of the last cycle; the same in every row
    assert rows[1]['track_E_gamma_raw'] == rows[2]['cathodic_E_raw'] == rows[last]['track_E_gamma_raw']
    assert rows[1]['track_E_beta_raw'] == rows[last]['cathodic_E_raw']
    # cycle 2 at its own cathodic peak potential: the peak current
    assert abs(rows[2]['track_Ic_gamma_raw'] - rows[2]['cathodic_I_raw']) < 1e-9
    assert all(np.isfinite(rows[c]['track_Ic_beta_raw']) for c in rows)

if __name__ == '__main__':
    tests = [f for n, f in sorted(globals().items()) if n.startswith('test_')]
    for f in tests:
        f()
        print(f"ok  {f.__name__}")
    print(f"{len(tests)} passed")
