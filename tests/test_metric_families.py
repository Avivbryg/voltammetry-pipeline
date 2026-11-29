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
    assert sel['families']['onset']['variants']['ksigma']['params'] == {'ks': [3], 'min_run': None}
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


if __name__ == '__main__':
    tests = [f for n, f in sorted(globals().items()) if n.startswith('test_')]
    for f in tests:
        f()
        print(f"ok  {f.__name__}")
    print(f"{len(tests)} passed")
