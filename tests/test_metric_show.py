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


if __name__ == '__main__':
    tests = [f for k, f in sorted(globals().items()) if k.startswith('test_')]
    for f in tests:
        f()
        print(f"ok  {f.__name__}")
    print(f"{len(tests)} passed")
