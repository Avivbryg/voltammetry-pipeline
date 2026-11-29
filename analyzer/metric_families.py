"""
Metric families for CV Analyzer.

Every kind of per-cycle parameter (peaks, charge, onsets, currents at fixed
potentials, junction) is a MetricFamily: a self-contained unit that knows its
variants, which curves it runs on (raw and/or OER-corrected), how to compute
its columns from a CycleContext, and which column names it produces.

The analysis loop is only:

    for family in METRIC_FAMILIES:
        for variant in family.variants:
            for curve in family.curves:
                row.update(family.compute(ctx, variant, curve))

and the export columns are the same loop over family.columns(...), so the
table, the CSV and the computation cannot drift apart.

This module has no Tk dependency, so it can be tested and reused without the
program's window. See docs/metric_families_spec.md for the plan.

Step 1 of that plan (this file): the existing parameters only, with exactly
the column names, order and values of the program before the refactor.
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np


# ===================== Shared numerics =====================

def integrate_Q(I, t):
    n = len(I)
    if n == 0:
        return np.array([], dtype=float)
    if n == 1:
        return np.zeros(1, dtype=float)
    incremental = (I[1:] + I[:-1]) * 0.5 * np.diff(t)
    out = np.zeros(n, dtype=float)
    out[1:] = np.cumsum(incremental)
    return out


def safe_gradient(y, x):
    """
    Robust dy/dx with same-length output.
    Handles length mismatch + duplicate x steps.
    """
    y = np.asarray(y, dtype=float).ravel()
    x = np.asarray(x, dtype=float).ravel()

    # Align lengths defensively
    n = min(len(y), len(x))
    y = y[:n]
    x = x[:n]

    if n < 3:
        # not enough points for a stable gradient
        return np.full(n, np.nan)

    # Fix non-finite values (optional but helps avoid rare crashes)
    bad = ~(np.isfinite(y) & np.isfinite(x))
    if np.any(bad):
        good = ~bad
        if good.sum() < 3:
            return np.full(n, np.nan)
        idx = np.arange(n)
        y = np.interp(idx, idx[good], y[good])
        x = np.interp(idx, idx[good], x[good])

    # Avoid zero spacing (duplicate potentials) -> jitter very slightly
    dx = np.diff(x)
    if np.any(dx == 0):
        eps = np.finfo(float).eps * max(1.0, np.nanmax(np.abs(x)))
        x = x + eps * np.arange(n)

    # Proper dy/dx with correct shape
    return np.gradient(y, x, edge_order=1)


# ===================== Currents at fixed potentials =====================

# Potentials (V vs RHE) at which forward / backward / (fwd-bwd) currents are
# sampled, and the range searched for the forward/backward junction. These
# are the defaults of the fixed-potential and junction families.
TARGET_E = [1.0, 1.1, 1.2, 1.375, 1.4, 1.45, 1.5, 1.55, 1.6]
JUNCTION_RANGE = (1.30, 1.37)


def _ekey(E):
    # 1.1 -> "1p1", 1.375 -> "1p375"
    s = f"{float(E):g}"
    return s.replace('.', 'p').replace('-', 'm')


def _safe_interp_1d(x, y, xq):
    """
    Interpolate y(x) at xq safely.
    Returns np.nan if xq is out of range or if data is too short.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size < 2:
        return np.nan

    # remove non-finite
    m = np.isfinite(x) & np.isfinite(y)
    x = x[m]; y = y[m]
    if x.size < 2:
        return np.nan

    # sort by x, and keep the last of duplicate x values
    order = np.argsort(x)
    x = x[order]; y = y[order]
    _, idx2 = np.unique(x[::-1], return_index=True)
    idx_last = np.sort((x.size - 1) - idx2)
    x = x[idx_last]; y = y[idx_last]
    if x.size < 2:
        return np.nan

    if xq < x[0] or xq > x[-1]:
        return np.nan

    return float(np.interp(xq, x, y))


def split_forward_backward(E_seq, I_seq):
    """
    Split a CV cycle into forward/backward sweeps based on the max E point.
    Assumes the sequence is time-ordered.
    """
    E_seq = np.asarray(E_seq, dtype=float)
    I_seq = np.asarray(I_seq, dtype=float)
    if E_seq.size < 4:
        return None, None, None, None

    # peak E index (turning point)
    imax = int(np.nanargmax(E_seq))
    if imax < 1 or imax > E_seq.size - 2:
        return None, None, None, None

    Ef = E_seq[:imax+1]
    If = I_seq[:imax+1]
    Eb = E_seq[imax:]
    Ib = I_seq[imax:]
    return Ef, If, Eb, Ib


def sample_targets_forward_backward(E_seq, I_seq, targets):
    """
    For each target potential, return forward I, backward I, and (forward - backward).
    """
    Ef, If, Eb, Ib = split_forward_backward(E_seq, I_seq)
    out = {}
    if Ef is None:
        for Et in targets:
            k = _ekey(Et)
            out[f"I_fwd_{k}"] = np.nan
            out[f"I_bwd_{k}"] = np.nan
            out[f"I_for_back_{k}"] = np.nan
        return out

    for Et in targets:
        k = _ekey(Et)
        I_f = _safe_interp_1d(Ef, If, Et)
        I_b = _safe_interp_1d(Eb, Ib, Et)  # safe_interp sorts internally
        out[f"I_fwd_{k}"] = I_f
        out[f"I_bwd_{k}"] = I_b
        out[f"I_for_back_{k}"] = (I_f - I_b) if (np.isfinite(I_f) and np.isfinite(I_b)) else np.nan

    return out


def find_junction_in_range(E_seq, I_seq, junction_range=(1.30, 1.37), grid_n=250):
    """
    Find approximate forward/backward junction (where Ifwd ~= Ibwd) within a given E range.
    Returns dict: junction_E, junction_I_fwd, junction_I_bwd, junction_for_back
    """
    empty = {"junction_E": np.nan, "junction_I_fwd": np.nan,
             "junction_I_bwd": np.nan, "junction_for_back": np.nan}
    lo, hi = float(junction_range[0]), float(junction_range[1])
    Ef, If, Eb, Ib = split_forward_backward(E_seq, I_seq)
    if Ef is None:
        return empty

    grid = np.linspace(lo, hi, int(grid_n))
    diffs = []
    Ifs = []
    Ibs = []

    for Eg in grid:
        v1 = _safe_interp_1d(Ef, If, Eg)
        v2 = _safe_interp_1d(Eb, Ib, Eg)
        Ifs.append(v1)
        Ibs.append(v2)
        diffs.append(v1 - v2 if (np.isfinite(v1) and np.isfinite(v2)) else np.nan)

    diffs = np.asarray(diffs, dtype=float)
    Ifs = np.asarray(Ifs, dtype=float)
    Ibs = np.asarray(Ibs, dtype=float)
    m = np.isfinite(diffs)
    if not np.any(m):
        return empty

    idx = int(np.nanargmin(np.abs(diffs[m])))
    grid_idx = np.where(m)[0][idx]
    E_j = float(grid[grid_idx])
    I_f = float(Ifs[grid_idx])
    I_b = float(Ibs[grid_idx])
    return {"junction_E": E_j, "junction_I_fwd": I_f, "junction_I_bwd": I_b,
            "junction_for_back": (I_f - I_b)}


def compute_fixedE_metrics(E_seq, I_seq, targets, junction_range):
    """Convenience wrapper: targets + junction."""
    out = sample_targets_forward_backward(E_seq, I_seq, targets)
    out.update(find_junction_in_range(E_seq, I_seq, junction_range=junction_range))
    return out


# ===================== Peaks and onsets =====================

def find_peak_in_window(E, I, e_low, e_high, kind='anodic'):
    """(E, I) of the max (anodic) or min (cathodic) current inside [e_low, e_high]."""
    E = np.asarray(E, dtype=float)
    I = np.asarray(I, dtype=float)
    m = (E >= e_low) & (E <= e_high) & np.isfinite(E) & np.isfinite(I)
    if np.sum(m) < 3:
        return np.nan, np.nan
    Ew = E[m]; Iw = I[m]
    if kind == 'anodic':
        idx = int(np.argmax(Iw))
    else:
        idx = int(np.argmin(Iw))
    return float(Ew[idx]), float(Iw[idx])


def onset_percentiles(E, I, e_low, e_high, percentiles=(5, 10, 15, 25), forward_only=True):
    """
    Onset = first E within [e_low, e_high] where I crosses a threshold.
    Threshold is defined as: I_min + (p/100)*(I_max - I_min) computed within the selected region.

    forward_only=True restricts to forward scan (up to max(E)), preventing mixing with backward branch.
    Returns {'onset_E_p5': ..., ...}.
    """
    E = np.asarray(E, dtype=float)
    I = np.asarray(I, dtype=float)
    if len(E) < 5:
        return {f'onset_E_p{p}': np.nan for p in percentiles}

    if forward_only:
        idx_sw = int(np.argmax(E))  # switching potential index
        E = E[:idx_sw+1]
        I = I[:idx_sw+1]

    m = (E >= e_low) & (E <= e_high) & np.isfinite(E) & np.isfinite(I)
    if np.sum(m) < 5:
        return {f'onset_E_p{p}': np.nan for p in percentiles}

    Ew = E[m]
    Iw = I[m]

    # Sort by E (monotonic in forward branch, so this is safe)
    order = np.argsort(Ew)
    Ew = Ew[order]
    Iw = Iw[order]

    Imin = float(np.nanmin(Iw))
    Imax = float(np.nanmax(Iw))
    if not np.isfinite(Imin) or not np.isfinite(Imax) or (Imax <= Imin):
        return {f'onset_E_p{p}': np.nan for p in percentiles}

    res = {}
    for p in percentiles:
        thr = Imin + (float(p)/100.0) * (Imax - Imin)
        idxs = np.where(Iw >= thr)[0]
        res[f'onset_E_p{p}'] = float(Ew[idxs[0]]) if len(idxs) else np.nan

    return res


def onset_k_sigma(E, I, e_low, e_high, ks=(2, 3, 4, 5, 8, 12, 15, 20),
                  forward_only=True, min_run=4, smooth=None):
    """
    Onset by the integral of positive curvature: integrate max(d2I/dE2, 0)
    along E, take mean/std of the first 20 % of the integral as baseline, and
    report the first E where the integral stays above mean + k*std for
    `min_run` points. `smooth(y)` (optional) smooths I before differentiating.
    Returns {'onset_E_k2': ..., ...}.
    """
    E = np.asarray(E, dtype=float)
    I = np.asarray(I, dtype=float)

    out = {f'onset_E_k{int(k)}': np.nan for k in ks}
    if len(E) < 10:
        return out

    if forward_only:
        idx_sw = int(np.argmax(E))
        E = E[:idx_sw+1]
        I = I[:idx_sw+1]

    m = (E >= e_low) & (E <= e_high) & np.isfinite(E) & np.isfinite(I)
    if np.sum(m) < 10:
        return out

    Ew = E[m]
    Iw = I[m]

    # sort by E for stable derivative/integration
    o = np.argsort(Ew)
    Ew = Ew[o]
    Iw = Iw[o]

    min_run = max(1, int(min_run))

    Is = smooth(Iw) if smooth is not None else Iw

    d1 = safe_gradient(Is, Ew)
    d2 = safe_gradient(d1, Ew)

    # integrate only positive curvature
    dE = np.gradient(Ew)
    dE[~np.isfinite(dE)] = 0.0
    integ = np.cumsum(np.maximum(d2, 0.0) * np.abs(dE))

    # baseline = first 20% of points (at least 10)
    n0 = max(10, int(0.2 * len(integ)))
    base = integ[:n0]
    mu = float(np.nanmean(base))
    sd = float(np.nanstd(base))
    if (not np.isfinite(mu)) or (not np.isfinite(sd)) or sd <= 1e-12:
        return out

    for k in ks:
        thr = mu + float(k) * sd
        above = integ >= thr
        run = 0
        for i, a in enumerate(above):
            if a:
                run += 1
                if run >= min_run:
                    out[f'onset_E_k{int(k)}'] = float(Ew[i - min_run + 1])
                    break
            else:
                run = 0

    return out


# ===================== Cycle context =====================

@dataclass
class Curve:
    """One current trace of a cycle, cleaned and in time order."""
    E: np.ndarray
    I: np.ndarray
    t: np.ndarray


@dataclass
class CycleContext:
    """Everything the families of one cycle share, so nothing is computed twice.

    curves: {'raw': Curve, 'corr': Curve or None}. 'corr' is None when the
    OER correction is not valid for this cycle; every corr column is then
    empty.
    """
    file: str
    cycle: int
    curves: Dict[str, Optional[Curve]]
    an_window: Tuple[float, float] = (1.35, 1.50)
    cath_window: Tuple[float, float] = (1.25, 1.40)
    junction_range: Tuple[float, float] = JUNCTION_RANGE
    onset_min_run: int = 4
    # smooth(y) for derivatives (the program's smoothing settings); None = off
    smooth_derivatives: Optional[Callable] = None
    cache: dict = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)

    def curve(self, name):
        return self.curves.get(name)

    def peaks(self, curve):
        """(anodic E, anodic I, cathodic E, cathodic I), computed once per curve."""
        key = ('peaks', curve)
        if key not in self.cache:
            c = self.curve(curve)
            aE, aI = find_peak_in_window(c.E, c.I, *self.an_window, kind='anodic')
            cE, cI = find_peak_in_window(c.E, c.I, *self.cath_window, kind='cathodic')
            self.cache[key] = (aE, aI, cE, cI)
        return self.cache[key]


# ===================== Family definition =====================

@dataclass
class Variant:
    key: str
    label: str
    params: dict = field(default_factory=dict)
    default_on: bool = True


@dataclass
class MetricFamily:
    key: str                 # "onset", "fixedE", "peaks", ...
    label: str               # shown in the UI
    description: str         # one or two lines for the UI and the guide
    curves: tuple            # ("raw",), or ("raw", "corr")
    variants: List[Variant]
    compute: Callable        # compute(ctx, variant, curve) -> {column: value}
    columns: Callable        # columns(variant, curve) -> [column names]


# ---- Peaks ----

def _peaks_columns(v, curve):
    if v.key == 'positions':
        return [f'anodic_E_{curve}', f'anodic_I_{curve}',
                f'cathodic_E_{curve}', f'cathodic_I_{curve}']
    if v.key == 'ratio':
        return [f'I_ratio_{curve}']
    if v.key == 'dEp':
        return [f'dEp_{curve}']
    raise KeyError(v.key)


def _peaks_compute(ctx, v, curve):
    aE, aI, cE, cI = ctx.peaks(curve)
    if v.key == 'positions':
        return {f'anodic_E_{curve}': aE, f'anodic_I_{curve}': aI,
                f'cathodic_E_{curve}': cE, f'cathodic_I_{curve}': cI}
    if v.key == 'ratio':
        ok = np.isfinite(aI) and np.isfinite(cI) and cI != 0
        return {f'I_ratio_{curve}': (aI / abs(cI)) if ok else np.nan}
    if v.key == 'dEp':
        ok = np.isfinite(aE) and np.isfinite(cE)
        return {f'dEp_{curve}': (aE - cE) if ok else np.nan}
    raise KeyError(v.key)


PEAKS = MetricFamily(
    key='peaks', label='Peaks',
    description='Anodic maximum and cathodic minimum inside their windows, '
                'the ratio Ia/|Ic| and the peak separation dEp = Epa - Epc.',
    curves=('raw', 'corr'),
    variants=[Variant('positions', 'Peak potentials and currents'),
              Variant('ratio', 'Current ratio Ia/|Ic|'),
              Variant('dEp', 'Peak separation dEp')],
    compute=_peaks_compute, columns=_peaks_columns)


# ---- Charge ----

def _charge_compute(ctx, v, curve):
    c = ctx.curve(curve)
    Q = integrate_Q(c.I, c.t)
    return {f'Q_end_{curve}': float(Q[-1]) if len(Q) else np.nan}


CHARGE = MetricFamily(
    key='charge', label='Charge',
    description='Net charge over the cycle: the integral of I dt (mA*s).',
    curves=('raw', 'corr'),
    variants=[Variant('net', 'Net charge')],
    compute=_charge_compute,
    columns=lambda v, curve: [f'Q_end_{curve}'])


# ---- Onset ----

def _onset_columns(v, curve):
    if v.key == 'percentile':
        return [f'onset_{curve}_E_p{p}' for p in v.params['percentiles']]
    if v.key == 'ksigma':
        return [f'onset_{curve}_E_k{int(k)}' for k in v.params['ks']]
    raise KeyError(v.key)


def _onset_compute(ctx, v, curve):
    c = ctx.curve(curve)
    lo, hi = ctx.an_window
    if v.key == 'percentile':
        res = onset_percentiles(c.E, c.I, lo, hi, percentiles=tuple(v.params['percentiles']))
        return {f'onset_{curve}_E_p{p}': res.get(f'onset_E_p{p}', np.nan)
                for p in v.params['percentiles']}
    if v.key == 'ksigma':
        min_run = v.params.get('min_run') or ctx.onset_min_run
        res = onset_k_sigma(c.E, c.I, lo, hi, ks=tuple(v.params['ks']), forward_only=True,
                            min_run=min_run, smooth=ctx.smooth_derivatives)
        return {f'onset_{curve}_E_k{int(k)}': res.get(f'onset_E_k{int(k)}', np.nan)
                for k in v.params['ks']}
    raise KeyError(v.key)


ONSET = MetricFamily(
    key='onset', label='Onset potential',
    description='Onset of the anodic peak on the forward scan, inside the anodic window: '
                'by a percentile of the current range, or by the integral of positive '
                'curvature rising k standard deviations above its baseline.',
    curves=('raw', 'corr'),
    variants=[Variant('percentile', 'Percentile of I range',
                      params={'percentiles': [5, 10, 15, 25]}),
              Variant('ksigma', 'Curvature k*sigma',
                      params={'ks': [2, 3, 4, 5, 8, 12, 15, 20], 'min_run': None})],
    compute=_onset_compute, columns=_onset_columns)


# ---- Fixed potentials ----

def _fixedE_columns(v, curve):
    cols = []
    for Et in v.params['targets']:
        k = _ekey(Et)
        cols += [f"{curve}_I_fwd_{k}", f"{curve}_I_bwd_{k}", f"{curve}_I_for_back_{k}"]
    return cols


def _fixedE_compute(ctx, v, curve):
    c = ctx.curve(curve)
    res = sample_targets_forward_backward(c.E, c.I, v.params['targets'])
    return {f"{curve}_{k}": val for k, val in res.items()}


FIXED_E = MetricFamily(
    key='fixedE', label='Currents at fixed potentials',
    description='Forward, backward and forward-minus-backward current at set potentials '
                '(V vs RHE), interpolated on each branch of the scan.',
    curves=('raw',),
    variants=[Variant('targets', 'Fixed potentials', params={'targets': list(TARGET_E)})],
    compute=_fixedE_compute, columns=_fixedE_columns)


# ---- Junction ----

_JUNCTION_KEYS = ("junction_E", "junction_I_fwd", "junction_I_bwd", "junction_for_back")


def _junction_compute(ctx, v, curve):
    c = ctx.curve(curve)
    rng = v.params.get('range') or ctx.junction_range
    res = find_junction_in_range(c.E, c.I, junction_range=rng)
    return {f"{curve}_{k}": res[k] for k in _JUNCTION_KEYS}


JUNCTION = MetricFamily(
    key='junction', label='Forward/backward junction',
    description='Potential inside the junction range where the forward and backward '
                'currents meet, with the currents there.',
    curves=('raw',),
    variants=[Variant('range', 'Junction', params={'range': None})],
    compute=_junction_compute,
    columns=lambda v, curve: [f"{curve}_{k}" for k in _JUNCTION_KEYS])


# ===================== Registry and loop =====================

# Display and export order.
METRIC_FAMILIES = [PEAKS, CHARGE, ONSET, FIXED_E, JUNCTION]

ID_COLUMNS = ['file', 'cycle']


def _iter_units(families):
    for fam in families:
        for v in fam.variants:
            for curve in fam.curves:
                yield fam, v, curve


def all_columns(families=None):
    """Export columns, in order: id columns, then every family's columns."""
    families = METRIC_FAMILIES if families is None else families
    cols = list(ID_COLUMNS)
    for fam, v, curve in _iter_units(families):
        cols += fam.columns(v, curve)
    return cols


def analyze_cycle(ctx, families=None):
    """One row {column: value} for the cycle in `ctx`.

    A curve that is missing (corr when the OER correction is not valid) gives
    empty values. A family that fails gives empty values for its columns and
    a line in ctx.errors, so one bad family never loses the rest of the row.
    """
    families = METRIC_FAMILIES if families is None else families
    row = {'file': ctx.file, 'cycle': int(ctx.cycle)}
    for fam, v, curve in _iter_units(families):
        cols = fam.columns(v, curve)
        if ctx.curve(curve) is None:
            row.update({c: np.nan for c in cols})
            continue
        try:
            row.update(fam.compute(ctx, v, curve))
        except Exception as e:
            row.update({c: np.nan for c in cols})
            ctx.errors.append(f"{ctx.file} cycle {ctx.cycle}: {fam.label} "
                              f"({v.label}, {curve}) failed: {e}")
    return row
