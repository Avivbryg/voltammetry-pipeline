"""
Unit checks for explorer/screening.py on synthetic experiments with a known
answer.

    python tests/test_screening.py      # or: python -m pytest tests
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'explorer'))
import screening as sc  # noqa: E402

CYCLES = list(range(1, 201))


def synthetic(n_exp=24, seed=1):
    """Two measurement types. In every experiment all parameters drift with
    the cycle number (a shared time trend). Across experiments:
    - linked_I follows the experiment's target offset (a real relation),
    - trend_only only drifts with time (same drift in every experiment),
    - noise is random.
    Ehalf_raw is built from the target (derived)."""
    rng = np.random.default_rng(seed)
    rows = []
    for meas in ('UAL-ACT-night', 'UOS-night'):
        for k in range(n_exp):
            off = rng.normal(0, 0.01)                     # experiment's own offset (V)
            anion = ['Nitrate', 'Acetate', 'Iodide'][k % 3]
            for c in CYCLES:
                drift = 0.02 * (1 - np.exp(-c / 60))      # common activation drift
                tgt = 1.30 + off + drift + rng.normal(0, 0.0005)
                rows.append({
                    'experiment': f'{anion}_A_{k}_{meas}_X', 'anion': anion, 'station': 'A',
                    'electrode': str(k), 'meas': meas, 'laborant': 'X', 'cycle': c,
                    'cathodic_E_raw': tgt,
                    'linked_I': 0.5 + 20 * off + 0.3 * drift + rng.normal(0, 0.005),
                    'trend_only_I': 0.4 + 3.0 * drift + rng.normal(0, 0.005),
                    'noise_I': rng.normal(1, 0.1),
                    'Ehalf_raw': (tgt + 1.42) / 2,
                    'flag_count': 0,
                })
    return pd.DataFrame(rows)


DF = synthetic()


def test_param_columns_and_units():
    ps = sc.param_columns(DF)
    assert 'flag_count' not in ps and 'cycle' not in ps and 'linked_I' in ps
    assert sc.is_potential('cathodic_E_raw') and sc.is_potential('onset_tangent_raw')
    assert sc.is_potential('FWHM_cath_raw') and sc.is_potential('raw_junction_E')
    assert not sc.is_potential('raw_I_fwd_1p4') and not sc.is_potential('Qc_lin_raw')
    assert sc.unit_of('cap_Cdl_mF_raw') == 'mF' and sc.unit_of('Qc_lin_raw') == 'mA*s'


def test_at_cycle_median_over_window():
    v = sc.at_cycle(DF, 100, pm=2)
    assert len(v) == 48
    one = DF[(DF['experiment'] == v['experiment'][0]) & DF['cycle'].between(98, 102)]
    assert abs(v['linked_I'][0] - one['linked_I'].median()) < 1e-12


def test_cross_section_finds_the_real_relation_not_the_trend():
    cs = sc.cross_section(DF, 'cathodic_E_raw', [20, 100, 180], pm=2)
    for g in ('UAL-ACT-night', 'UOS-night'):
        sub = cs[cs['group'] == g].set_index(['N', 'param'])['r']
        for n in (20, 100, 180):
            assert sub[(n, 'linked_I')] > 0.8                  # real relation
            assert abs(sub[(n, 'trend_only_I')]) < 0.6         # shared trend only
    # pooling all cycles turns the shared trend into a clear correlation,
    # well above what any single cycle shows:
    pooled = DF[DF['meas'] == 'UOS-night']
    r_pooled = pooled['cathodic_E_raw'].rank().corr(pooled['trend_only_I'].rank())  # Spearman, no SciPy
    r_cross = cs[(cs['group'] == 'UOS-night') & (cs['param'] == 'trend_only_I')]['r'].abs()
    assert r_pooled > 0.35 and r_pooled > r_cross.max() + 0.15


def test_derived_parameters_are_marked():
    s = sc.summary(sc.cross_section(DF, 'cathodic_E_raw', [50, 150]), None,
                   'cathodic_E_raw', sc.param_columns(DF))
    eh = s[(s['param'] == 'Ehalf_raw')]
    assert eh['derived_from_target'].all()
    first = s[s['group'] == 'UOS-night'].iloc[0]
    assert first['param'] == 'linked_I' and first['same_sign'] == '2/2'


def test_normalize_difference_and_ratio():
    n = sc.normalize(DF, ref=(50, 80))
    e = DF['experiment'].iloc[0]
    sub, nsub = DF[DF['experiment'] == e], n[n['experiment'] == e]
    ref_e = sub[sub['cycle'].between(50, 80)]['cathodic_E_raw'].median()
    ref_i = sub[sub['cycle'].between(50, 80)]['linked_I'].median()
    assert abs(nsub['cathodic_E_raw'].iloc[150] - 1000 * (sub['cathodic_E_raw'].iloc[150] - ref_e)) < 1e-9
    assert abs(nsub['linked_I'].iloc[150] - 100 * sub['linked_I'].iloc[150] / ref_i) < 1e-9
    # a sign change against the reference gives a blank, not a huge ratio
    d = DF.copy()
    d.loc[d.index[0], 'noise_I'] = -1.0
    assert np.isnan(sc.normalize(d)['noise_I'].iloc[0])


def test_change_correlation():
    # the target's change 10 -> 150 is the common drift + noise; linked_I
    # changes by the same drift for everyone: no relation expected
    ch = sc.change(DF, 'cathodic_E_raw', 10, 150)
    assert set(ch['group']) == {'UAL-ACT-night', 'UOS-night'}
    real = ch[ch['param'] != 'Ehalf_raw']                    # Ehalf is the target itself
    assert real['r'].abs().max() < 0.8
    assert (ch[ch['param'] == 'Ehalf_raw']['r'] > 0.99).all()


def test_by_anion():
    b = sc.by_anion(DF, 'cathodic_E_raw', [10, 150])
    assert set(b['anion']) == {'Nitrate', 'Acetate', 'Iodide'}
    assert (b['n'] == 8).all()
    m = b[(b['group'] == 'UOS-night')].groupby('N')['mean'].mean()
    assert m[150] > m[10]                                      # the drift is visible


if __name__ == '__main__':
    tests = [f for n, f in sorted(globals().items()) if n.startswith('test_')]
    for f in tests:
        f()
        print(f"ok  {f.__name__}")
    print(f"{len(tests)} passed")
