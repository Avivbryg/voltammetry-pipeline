"""
Screening: which parameters go together with a target parameter (for
example the cathodic peak potential), across experiments.

No Tk; used by CV Explorer's Screening tab and usable from Python.

Data: a results folder of CV Analyzer (one CSV per experiment, or the
batch's _batch/all_cycles.csv). One row per cycle.

Three views, all comparing EXPERIMENTS (one value per experiment), so the
common drift with cycle number does not create correlations by itself:

- cross_section: at cycle N (median of N +/- pm), correlate the target with
  every parameter across experiments. Repeated at several N shows whether a
  relation is stable or appears with time.
- change: the change of the target between N1 and N2 against the change of
  every parameter (do experiments whose peak moves more also change more in
  X?).
- self-normalized values: every parameter relative to its own value in a
  reference range of cycles of the same experiment (default 50-80, where
  the peak has developed): a difference in mV for potentials and widths, a
  ratio in % for currents, charges and capacitance (blank where the
  reference is ~0 or of the other sign).

Correlations are computed within each measurement type (e.g. UAL-ACT-night
and UOS-night separately), since the protocols differ.
"""

import os
import re

import numpy as np
import pandas as pd

try:
    from scipy import stats
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False

META = ['experiment', 'anion', 'station', 'electrode', 'meas', 'laborant']
NAME_RE = re.compile(r'^(?P<anion>[^_]+)_(?P<station>[^_]+)_(?P<electrode>[^_]+)_'
                     r'(?P<meas>[^_]+)_(?P<laborant>[^_]+)$')
NOT_PARAMS = set(META) | {'file', 'cycle', 'n_points', 'scan_rate_mVs', 'E_min', 'E_max'}


# ---------------- loading ----------------

def load_results(folder):
    """Long table: META + cycle + parameters, one row per cycle. Uses
    _batch/all_cycles.csv when present, else every CSV at the top level."""
    combined = os.path.join(folder, '_batch', 'all_cycles.csv')
    if os.path.exists(combined):
        df = pd.read_csv(combined)
    else:
        parts = []
        for fn in sorted(os.listdir(folder)):
            if not fn.lower().endswith('.csv'):
                continue
            d = pd.read_csv(os.path.join(folder, fn))
            stem = os.path.splitext(fn)[0]
            m = NAME_RE.match(stem)
            meta = m.groupdict() if m else {k: 'Unknown' for k in META[1:]}
            d.insert(0, 'experiment', stem)
            for i, k in enumerate(META[1:], start=1):
                d.insert(i, k, meta[k])
            parts.append(d)
        df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=META)
    df['cycle'] = pd.to_numeric(df['cycle'], errors='coerce')
    return df.dropna(subset=['cycle'])


def param_columns(df):
    """Numeric metric columns (no ids, flags or scan information)."""
    return [c for c in df.columns
            if c not in NOT_PARAMS and not c.startswith('flag_')
            and pd.api.types.is_numeric_dtype(df[c]) and df[c].notna().any()]


def is_potential(param):
    """V-valued: peak and onset potentials, E1/2, dEp, junction E, widths."""
    p = param
    return ('_E_' in p or p.startswith(('onset_', 'Ehalf', 'dEp', 'FWHM'))
            or p.endswith('junction_E'))


def derived_from(target, params):
    """Parameters that contain the target by definition (or are the same
    quantity on another curve): a correlation with them says nothing."""
    out = set()
    if target.startswith('cathodic_E'):
        out |= {p for p in params if p.startswith(('cathodic_E', 'Ehalf', 'dEp'))}
    if target.startswith('anodic_E'):
        out |= {p for p in params if p.startswith(('anodic_E', 'Ehalf', 'dEp'))}
    base = re.sub(r'_(raw|corr)$', '', target)
    out |= {p for p in params if re.sub(r'_(raw|corr)$', '', p) == base}
    out.discard(target)
    return out


# ---------------- values per experiment ----------------

def at_cycle(df, n, pm=2, params=None):
    """One row per experiment: META + the median of every parameter over
    cycles n-pm .. n+pm (NaN if the experiment has none of them)."""
    params = params or param_columns(df)
    sel = df[(df['cycle'] >= n - pm) & (df['cycle'] <= n + pm)]
    meta = df.groupby('experiment')[META[1:]].first()
    val = sel.groupby('experiment')[params].median()
    return meta.join(val, how='left').reset_index()


def normalize(df, ref=(50, 80), params=None):
    """Every parameter relative to its experiment's median over cycles
    ref[0]..ref[1]: difference in mV for potentials, ratio in % otherwise
    (blank where |reference| is ~0 or the sign differs)."""
    params = params or param_columns(df)
    out = df.copy()
    sel = df[(df['cycle'] >= ref[0]) & (df['cycle'] <= ref[1])]
    refv = sel.groupby('experiment')[params].median()
    r = refv.reindex(df['experiment']).reset_index(drop=True)
    r.index = df.index
    for p in params:
        x, x0 = df[p], r[p]
        if is_potential(p):
            out[p] = (x - x0) * 1000.0
        else:
            scale = np.nanmedian(np.abs(df[p])) if df[p].notna().any() else 0.0
            ok = (np.abs(x0) > 1e-3 * scale) & (np.sign(x) == np.sign(x0))
            out[p] = np.where(ok, 100.0 * x / x0, np.nan)
    return out


def unit_of(param, normalized=False):
    if normalized:
        return 'mV' if is_potential(param) else '%'
    if is_potential(param):
        return 'V'
    if param.startswith('cap_Cdl'):
        return 'mF'
    if param.startswith(('Q', 'Qa', 'Qc')) and not param.startswith('QcQa'):
        return 'mA*s'
    if param.startswith('QcQa') or 'ratio' in param:
        return ''
    return 'mA'


# ---------------- correlations ----------------

MIN_N = 6   # fewer experiments than this: no correlation (it would mean nothing)


def _corr(x, y, method):
    m = np.isfinite(x) & np.isfinite(y)
    n = int(m.sum())
    if n < MIN_N or np.nanstd(x[m]) == 0 or np.nanstd(y[m]) == 0:
        return np.nan, np.nan, n
    if HAS_SCIPY:
        r, p = (stats.spearmanr if method == 'spearman' else stats.pearsonr)(x[m], y[m])
        return float(r), float(p), n
    # without SciPy: no p-value; Spearman as Pearson on the ranks (pandas'
    # own Series.corr needs SciPy for Spearman)
    xs, ys = pd.Series(x[m]), pd.Series(y[m])
    if method == 'spearman':
        xs, ys = xs.rank(), ys.rank()
    return float(np.corrcoef(xs, ys)[0, 1]), np.nan, n


def bh_q(p):
    """Benjamini-Hochberg q-values (NaN stays NaN)."""
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.sum():
        ps = p[ok]
        o = np.argsort(ps)
        ranked = ps[o] * len(ps) / (np.arange(len(ps)) + 1)
        ranked = np.minimum.accumulate(ranked[::-1])[::-1]
        qq = np.empty_like(ps)
        qq[o] = np.minimum(ranked, 1.0)
        q[ok] = qq
    return q


def cross_section(df, target, cycles, pm=2, method='spearman', group='meas', params=None):
    """Long table: group, N, param, r, p, q, n - target vs param across the
    experiments of each group at cycle N."""
    params = [p for p in (params or param_columns(df)) if p != target]
    rows = []
    for n in cycles:
        v = at_cycle(df, n, pm, params + [target])
        for g, sub in v.groupby(group):
            t = sub[target].to_numpy(dtype=float)
            res = [(p, *_corr(t, sub[p].to_numpy(dtype=float), method)) for p in params]
            q = bh_q([r[2] for r in res])
            rows += [{'group': g, 'N': n, 'param': p, 'r': r, 'p': pv, 'q': qv, 'n': k}
                     for (p, r, pv, k), qv in zip(res, q)]
    return pd.DataFrame(rows)


def change(df, target, n1, n2, pm=2, method='spearman', group='meas', params=None,
           normalized=False):
    """Change between cycle n1 and n2 (value at n2 minus value at n1; for
    normalized=True the input is already relative): target change vs every
    parameter's change, across the experiments of each group."""
    params = [p for p in (params or param_columns(df)) if p != target]
    a = at_cycle(df, n1, pm, params + [target]).set_index('experiment')
    b = at_cycle(df, n2, pm, params + [target]).set_index('experiment')
    d = b[params + [target]] - a[params + [target]]
    d[group] = a[group]
    rows = []
    for g, sub in d.groupby(group):
        t = sub[target].to_numpy(dtype=float)
        res = [(p, *_corr(t, sub[p].to_numpy(dtype=float), method)) for p in params]
        q = bh_q([r[2] for r in res])
        rows += [{'group': g, 'N1': n1, 'N2': n2, 'param': p, 'r': r, 'p': pv, 'q': qv, 'n': k}
                 for (p, r, pv, k), qv in zip(res, q)]
    return pd.DataFrame(rows)


def summary(cross, chg, target, params):
    """One row per group and parameter: r at every N, the median and sign
    agreement over N, the change correlation, and whether the parameter is
    derived from the target. Sorted by consistency, then |median r|."""
    derived = derived_from(target, params)
    out = []
    for (g, p), sub in cross.groupby(['group', 'param']):
        rs = sub.set_index('N')['r']
        fin = rs.dropna()
        med = float(fin.median()) if len(fin) else np.nan
        same = int((np.sign(fin) == np.sign(med)).sum()) if len(fin) and med == med else 0
        # out of every N looked at: an N without a correlation (too few
        # experiments with a value) counts against consistency
        row = {'group': g, 'param': p, 'derived_from_target': p in derived,
               'median_r': med, 'same_sign': f"{same}/{len(rs)}",
               'consistency': same / len(rs) if len(rs) else 0.0,
               'min_q': float(sub['q'].min()) if sub['q'].notna().any() else np.nan}
        for n, r in rs.items():
            row[f'r@{n}'] = r
        c = chg[(chg['group'] == g) & (chg['param'] == p)] if chg is not None and len(chg) else None
        if c is not None and len(c):
            row['r_change'] = float(c['r'].iloc[0])
            row['q_change'] = float(c['q'].iloc[0])
        out.append(row)
    s = pd.DataFrame(out)
    if len(s):
        s['abs_median_r'] = s['median_r'].abs()
        s = s.sort_values(['group', 'derived_from_target', 'consistency', 'abs_median_r'],
                          ascending=[True, True, False, False]).drop(columns='abs_median_r')
    return s


def by_anion(df, param, cycles, pm=2, group='meas'):
    """Mean, std and n of `param` per group and anion at every cycle N
    (stability of the structure by anion over time)."""
    rows = []
    for n in cycles:
        v = at_cycle(df, n, pm, [param])
        for (g, an), sub in v.groupby([group, 'anion']):
            x = sub[param].dropna()
            rows.append({'group': g, 'anion': an, 'N': n, 'mean': x.mean(),
                         'std': x.std(ddof=1) if len(x) > 1 else np.nan, 'n': len(x)})
    return pd.DataFrame(rows)
