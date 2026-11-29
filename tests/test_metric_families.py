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


if __name__ == '__main__':
    tests = [f for n, f in sorted(globals().items()) if n.startswith('test_')]
    for f in tests:
        f()
        print(f"ok  {f.__name__}")
    print(f"{len(tests)} passed")
