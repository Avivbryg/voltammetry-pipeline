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
    assert mf.normalize_selection(None) == mf.default_selection()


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
        assert all(abs(a[k] - b[k]) < 1e-9 for k in a), key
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
    assert new == ['onset_abs0p05mA_raw', 'onset_abs0p1mA_raw', 'onset_abs0p2mA_raw',
                   'onset_abs0p05mA_corr', 'onset_abs0p1mA_corr', 'onset_abs0p2mA_corr',
                   'onset_base3sd_raw', 'onset_base5sd_raw', 'onset_base10sd_raw',
                   'onset_base3sd_corr', 'onset_base5sd_corr', 'onset_base10sd_corr',
                   'onset_tangent_raw', 'onset_tangent_corr',
                   'onset_dImax_raw', 'onset_d2Imax_raw', 'onset_dImax_corr', 'onset_d2Imax_corr']
    row = mf.analyze_cycle(make_ctx(), mf.build_families(sel))
    assert list(row) == cols


if __name__ == '__main__':
    tests = [f for n, f in sorted(globals().items()) if n.startswith('test_')]
    for f in tests:
        f()
        print(f"ok  {f.__name__}")
    print(f"{len(tests)} passed")
