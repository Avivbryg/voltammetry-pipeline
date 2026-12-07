"""
Checks for analyzer/metric_show.py: every variant that has a Show button
draws on a real cycle without error, and the values it shows are the values
the analysis exports for that cycle.

    python tests/test_metric_show.py      # or: python -m pytest tests
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'analyzer'))

import matplotlib            # noqa: E402
matplotlib.use('Agg')
from matplotlib.figure import Figure   # noqa: E402
import numpy as np           # noqa: E402
import cv_core               # noqa: E402
import metric_families as mf  # noqa: E402
import metric_show as ms     # noqa: E402

SAMPLE = os.path.join(HERE, '..', 'sample_data', 'ACT_A_10001_Nitrate_sample.mpt')


def _only(fam_key, var_key):
    sel = mf.default_selection()
    for k, f in sel['families'].items():
        f['on'] = k == fam_key
        for vk, v in f['variants'].items():
            v['on'] = k == fam_key and vk == var_key
    return sel


def test_every_variant_draws_the_exported_values():
    _, _, E, I, t, cyc, meta = cv_core.read_mpt(SAMPLE)
    settings = cv_core.default_settings()
    sm = cv_core.derivative_smoother(settings)
    c = sorted(set(int(x) for x in cyc))[1]
    m = cyc == c
    n = 0
    for fam_key in ms.SUPPORTED:
        for v0 in mf.FAMILY_BY_KEY[fam_key].variants:
            sel = _only(fam_key, v0.key)
            fam = mf.build_families(sel)[0]
            v = fam.variants[0]
            for curve in fam.curves:
                ctx = cv_core.cycle_context(E[m], I[m], t[m], meta.get('ocv', False),
                                            os.path.basename(SAMPLE), c, settings, sel, smoother=sm)
                explain, lines, shown = ms.draw(Figure(), ctx, fam, v, curve)
                assert explain and isinstance(lines, list)
                if ctx.curve(curve) is None:
                    continue
                ctx2 = cv_core.cycle_context(E[m], I[m], t[m], meta.get('ocv', False),
                                             os.path.basename(SAMPLE), c, settings, sel, smoother=sm)
                row = mf.analyze_cycle(ctx2, [fam])
                for col, x in shown.items():
                    y = row[col]
                    assert (np.isnan(x) and np.isnan(y)) or x == y, (col, x, y)
                n += 1
    assert n >= 12


def test_new_settings_draw_the_exported_values():
    """Tangent through several points, Tafel with overpotential columns."""
    _, _, E, I, t, cyc, meta = cv_core.read_mpt(SAMPLE)
    settings = cv_core.default_settings()
    sm = cv_core.derivative_smoother(settings)
    c = sorted(set(int(x) for x in cyc))[1]
    m = cyc == c
    for fk, vk, params in (('onset', 'tangent', {'fit_points': 7}),
                           ('activity', 'tafel', {'overpotential': True,
                                                  'eta_currents_mA': [0.01, 0.1],
                                                  'window': [1.50, 1.60],
                                                  'branch': 'forward'})):
        sel = _only(fk, vk)
        sel['families'][fk]['variants'][vk]['params'].update(params)
        fam = mf.build_families(sel)[0]
        v = fam.variants[0]
        ctx = cv_core.cycle_context(E[m], I[m], t[m], meta.get('ocv', False), 'x', c, settings,
                                    sel, smoother=sm)
        _, lines, shown = ms.draw(Figure(), ctx, fam, v, 'raw')
        ctx2 = cv_core.cycle_context(E[m], I[m], t[m], meta.get('ocv', False), 'x', c, settings,
                                     sel, smoother=sm)
        row = mf.analyze_cycle(ctx2, [fam])
        assert set(fam.columns(v, 'raw')) <= set(shown)
        for col, x in shown.items():
            assert (np.isnan(x) and np.isnan(row[col])) or x == row[col], col
        if vk == 'tafel':
            assert any('E_eq' in ln for ln in lines)


def test_missing_curve_is_explained_not_drawn():
    _, _, E, I, t, cyc, meta = cv_core.read_mpt(SAMPLE)
    c = sorted(set(int(x) for x in cyc))[0]
    m = cyc == c
    sel = _only('onset', 'abs')
    fam = mf.build_families(sel)[0]
    ctx = cv_core.cycle_context(E[m], I[m], t[m], False, 'x', c, cv_core.default_settings(), sel)
    ctx.curves['corr'] = None
    _, lines, values = ms.draw(Figure(), ctx, fam, fam.variants[0], 'corr')
    assert values == {} and lines == []


def test_trend_columns_leave_out_learned_potentials():
    cols = ['track_E_gamma_raw', 'track_E_beta_raw', 'track_Ic_gamma_raw', 'track_Ic_beta_raw']
    assert ms.trend_columns(cols) == ['track_Ic_gamma_raw', 'track_Ic_beta_raw']
    assert ms.trend_columns(['anodic_E_raw']) == ['anodic_E_raw']


def test_trend_plot():
    x = [1, 50, 100, 150]
    series = [dict(label='Qa_cap_raw', col='Qa_cap_raw', x=x, y=[1.0, 2.0, np.nan, 3.0]),
              dict(label='QcQa_cap_raw', col='QcQa_cap_raw', x=x, y=[0.4, 0.5, 0.55, 0.6])]
    fig = Figure()
    drawn = ms.draw_trend(fig, series, current=100, title='T')
    assert len(fig.get_axes()) == 2 and len(drawn) == 2     # the ratio on its own axis
    labels = [t.get_text() for t in fig.legends[0].get_texts()]
    assert 'Qa_cap_raw  (1 blank)' in labels and 'QcQa_cap_raw (right)' in labels
    two = [dict(label='exp A', col='onset_raw_E_p5', x=x, y=[1.3, 1.31, 1.32, 1.33], current=True),
           dict(label='exp B', col='onset_raw_E_p5', x=x, y=[1.2, 1.21, 1.22, 1.23], current=False)]
    ms.draw_trend(fig, two, current=50)
    assert len(fig.get_axes()) == 1
    assert [t.get_text() for t in fig.legends[0].get_texts()] == ['exp A', 'exp B']


def test_fit_score():
    smooth = {'a': list(np.linspace(1.30, 1.40, 30))}
    s = ms.fit_score(smooth, [False] * 30)
    assert s['filled'] == 1 and s['warn'] == 0 and s['noise'] < 0.15 and s['fit'] > 90
    rng = np.random.default_rng(0)
    noisy = {'a': list(rng.normal(size=300))}
    assert ms.fit_score(noisy, [False] * 300)['noise'] > 0.8
    blank = {'a': [np.nan] * 10}
    assert ms.fit_score(blank, [True] * 10)['fit'] == 0
    half = {'a': [1.0, np.nan] * 10}
    s = ms.fit_score(half, [True, False] * 10)
    assert s['filled'] == 0.5 and s['warn'] == 0.5


if __name__ == '__main__':
    tests = [f for k, f in sorted(globals().items()) if k.startswith('test_')]
    for f in tests:
        f()
        print(f"ok  {f.__name__}")
    print(f"{len(tests)} passed")
