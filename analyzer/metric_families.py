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

import os
import re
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
        return {f'onset_E_p{_ekey(p)}': np.nan for p in percentiles}

    if forward_only:
        idx_sw = int(np.argmax(E))  # switching potential index
        E = E[:idx_sw+1]
        I = I[:idx_sw+1]

    m = (E >= e_low) & (E <= e_high) & np.isfinite(E) & np.isfinite(I)
    if np.sum(m) < 5:
        return {f'onset_E_p{_ekey(p)}': np.nan for p in percentiles}

    Ew = E[m]
    Iw = I[m]

    # Sort by E (monotonic in forward branch, so this is safe)
    order = np.argsort(Ew)
    Ew = Ew[order]
    Iw = Iw[order]

    Imin = float(np.nanmin(Iw))
    Imax = float(np.nanmax(Iw))
    if not np.isfinite(Imin) or not np.isfinite(Imax) or (Imax <= Imin):
        return {f'onset_E_p{_ekey(p)}': np.nan for p in percentiles}

    res = {}
    for p in percentiles:
        thr = Imin + (float(p)/100.0) * (Imax - Imin)
        idxs = np.where(Iw >= thr)[0]
        res[f'onset_E_p{_ekey(p)}'] = float(Ew[idxs[0]]) if len(idxs) else np.nan

    return res


def k_sigma_trace(E, I, e_low, e_high, forward_only=True, smooth=None):
    """What onset_k_sigma works on: (E sorted, cumulative integral of the
    positive d2I/dE2, n baseline points, baseline mean, baseline std), or
    None when the window has fewer than 10 points. Also used to draw it."""
    E = np.asarray(E, dtype=float)
    I = np.asarray(I, dtype=float)
    if len(E) < 10:
        return None

    if forward_only:
        idx_sw = int(np.argmax(E))
        E = E[:idx_sw+1]
        I = I[:idx_sw+1]

    m = (E >= e_low) & (E <= e_high) & np.isfinite(E) & np.isfinite(I)
    if np.sum(m) < 10:
        return None

    Ew = E[m]
    Iw = I[m]

    # sort by E for stable derivative/integration
    o = np.argsort(Ew)
    Ew = Ew[o]
    Iw = Iw[o]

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
    return Ew, integ, n0, mu, sd


def onset_k_sigma(E, I, e_low, e_high, ks=(2, 3, 4, 5, 8, 12, 15, 20),
                  forward_only=True, min_run=4, smooth=None):
    """
    Onset by the integral of positive curvature: integrate max(d2I/dE2, 0)
    along E, take mean/std of the first 20 % of the integral as baseline, and
    report the first E where the integral stays above mean + k*std for
    `min_run` points. `smooth(y)` (optional) smooths I before differentiating.
    Returns {'onset_E_k2': ..., ...}.
    """
    out = {f'onset_E_k{_ekey(k)}': np.nan for k in ks}
    tr = k_sigma_trace(E, I, e_low, e_high, forward_only, smooth)
    if tr is None:
        return out
    Ew, integ, n0, mu, sd = tr
    if (not np.isfinite(mu)) or (not np.isfinite(sd)) or sd <= 1e-12:
        return out

    min_run = max(1, int(min_run))
    for k in ks:
        thr = mu + float(k) * sd
        above = integ >= thr
        run = 0
        for i, a in enumerate(above):
            if a:
                run += 1
                if run >= min_run:
                    out[f'onset_E_k{_ekey(k)}'] = float(Ew[i - min_run + 1])
                    break
            else:
                run = 0

    return out


# ---- More onset definitions (step 3) ----
#
# All of them work on the rising branch only (lowest to highest potential),
# inside an onset window, with the points sorted by E. A threshold onset is
# the first potential where the condition holds for `min_run` points in a
# row, interpolated linearly between the last point below and the first
# point above. If the condition already holds at the first point of the
# window, the onset lies before the window and the result is empty (NaN)
# rather than the window edge.

def forward_indices(E):
    """Time indices of the rising branch: from the lowest potential to the
    highest. A cycle that starts in the middle of the range (e.g. at 1.25 V:
    up to 1.6, down to 1.0, back up to 1.25) has its rising branch in two
    pieces, the end and the start of the cycle; both are included."""
    E = np.asarray(E, dtype=float)
    n = len(E)
    k = int(np.nanargmax(E))
    # walk back in time from the maximum (cyclically) to the nearest minimum;
    # a cycle that starts and ends at its minimum then uses the start
    back = (k - np.arange(n)) % n
    pos = int(np.nanargmin(E[back]))
    return back[:pos + 1][::-1]


def forward_window(E, I, lo, hi):
    """Rising-branch points with lo <= E <= hi, finite, sorted by E."""
    E = np.asarray(E, dtype=float)
    I = np.asarray(I, dtype=float)
    if E.size == 0 or not np.any(np.isfinite(E)):
        return E[:0], I[:0]
    idx = forward_indices(E)
    E, I = E[idx], I[idx]
    m = (E >= lo) & (E <= hi) & np.isfinite(E) & np.isfinite(I)
    E, I = E[m], I[m]
    o = np.argsort(E, kind='stable')
    return E[o], I[o]


def first_sustained_crossing(E, y, thr, min_run=1):
    """E where y first rises to >= thr and stays there for min_run points,
    interpolated between the point before and the first point of the run.
    NaN if never, or if y is already >= thr at the first point."""
    above = np.asarray(y) >= thr
    min_run = max(1, int(min_run))
    run = 0
    for i, a in enumerate(above):
        run = run + 1 if a else 0
        if run >= min_run:
            j = i - min_run + 1          # first point of the run
            if j == 0:
                return np.nan
            y0, y1 = float(y[j - 1]), float(y[j])
            if y1 == y0:
                return float(E[j])
            f = (thr - y0) / (y1 - y0)
            return float(E[j - 1] + f * (E[j] - E[j - 1]))
    return np.nan


def fit_baseline(E, I, lo, hi):
    """Straight line I = a*E + b through the forward-sweep points in [lo, hi].
    Returns (a, b, sigma of the residuals, n points), or NaNs if < 5 points."""
    Ew, Iw = forward_window(E, I, lo, hi)
    if Ew.size < 5 or np.ptp(Ew) <= 0:
        return np.nan, np.nan, np.nan, int(Ew.size)
    a, b = np.polyfit(Ew, Iw, 1)
    res = Iw - (a * Ew + b)
    sd = float(np.std(res, ddof=2)) if Ew.size > 2 else np.nan
    return float(a), float(b), sd, int(Ew.size)


def onset_absolute(E, I, lo, hi, thresholds_mA, min_run=1):
    """{threshold: first E where I >= threshold (mA)} on the forward sweep."""
    Ew, Iw = forward_window(E, I, lo, hi)
    out = {}
    for thr in thresholds_mA:
        out[thr] = (first_sustained_crossing(Ew, Iw, float(thr), min_run)
                    if Ew.size >= 3 else np.nan)
    return out


def onset_above_line(E, I, lo, hi, baseline, thresholds_mA, min_run=1):
    """{x: first E where I - (a*E + b) >= x mA} on the forward sweep, with
    (a, b) the straight line `baseline` = (a, b, sigma, n) from fit_baseline
    (fitted in the non-faradaic, capacitive region)."""
    a, b = baseline[0], baseline[1]
    out = {x: np.nan for x in thresholds_mA}
    if not (np.isfinite(a) and np.isfinite(b)):
        return out
    Ew, Iw = forward_window(E, I, lo, hi)
    if Ew.size < 3:
        return out
    excess = Iw - (a * Ew + b)
    for x in thresholds_mA:
        out[x] = first_sustained_crossing(Ew, excess, float(x), min_run)
    return out


def onset_above_baseline(E, I, lo, hi, baseline, n_sigmas, min_run=1):
    """{n: first E where I - baseline > n * sigma}. `baseline` = (a, b, sigma, n)
    from fit_baseline."""
    a, b, sd, _ = baseline
    out = {n: np.nan for n in n_sigmas}
    if not (np.isfinite(a) and np.isfinite(sd)) or sd <= 0:
        return out
    Ew, Iw = forward_window(E, I, lo, hi)
    if Ew.size < 3:
        return out
    excess = Iw - (a * Ew + b)
    for n in n_sigmas:
        out[n] = first_sustained_crossing(Ew, excess, float(n) * sd, min_run)
    return out


def steepest_line(Ew, Iw, n=1):
    """The steepest stretch of a rising branch (E sorted): (slope in mA/V,
    E, I of a point on the line, (E first, E last) of the stretch).

    n = 1: the derivative at a single point (dI/dE, central differences), the
    line through that point. n > 1: a straight line fitted by least squares
    to every run of n neighbouring points; the steepest one, through the
    mean of its points. A longer run is less sensitive to noise. NaNs when
    there are fewer points than n (or than 5)."""
    Ew = np.asarray(Ew, dtype=float)
    Iw = np.asarray(Iw, dtype=float)
    nan = (np.nan, np.nan, np.nan, (np.nan, np.nan))
    n = max(1, int(n or 1))
    if Ew.size < max(5, n):
        return nan
    if n == 1:
        d1 = safe_gradient(Iw, Ew)
        if not np.any(np.isfinite(d1)):
            return nan
        k = int(np.nanargmax(d1))
        return float(d1[k]), float(Ew[k]), float(Iw[k]), (float(Ew[k]), float(Ew[k]))
    x = Ew - np.mean(Ew)                       # centred, for precision
    w = np.ones(n)
    sx = np.convolve(x, w, 'valid')
    sy = np.convolve(Iw, w, 'valid')
    sxx = np.convolve(x * x, w, 'valid')
    sxy = np.convolve(x * Iw, w, 'valid')
    den = n * sxx - sx * sx
    with np.errstate(invalid='ignore', divide='ignore'):
        slope = np.where(den > 0, (n * sxy - sx * sy) / den, np.nan)
    if not np.any(np.isfinite(slope)):
        return nan
    k = int(np.nanargmax(slope))
    return (float(slope[k]), float(sx[k] / n + np.mean(Ew)), float(sy[k] / n),
            (float(Ew[k]), float(Ew[k + n - 1])))


def onset_tangent(E, I, lo, hi, baseline, smooth=None, fit_points=1):
    """Intersection of the baseline line with the tangent at the steepest
    point (max dI/dE) of the forward sweep inside [lo, hi]; with fit_points
    > 1 the steepest straight line through that many neighbouring points
    (steepest_line). NaN when the tangent is not steeper than the baseline,
    or the intersection is not below the steepest point."""
    a, b, _, _ = baseline
    if not (np.isfinite(a) and np.isfinite(b)):
        return np.nan
    Ew, Iw = forward_window(E, I, lo, hi)
    if Ew.size < 5:
        return np.nan
    Is = smooth(Iw) if smooth is not None else Iw
    s, Es, Ys, _ = steepest_line(Ew, Is, fit_points)
    if not np.isfinite(s) or not s > a:
        return np.nan
    Ex = (Ys - s * Es - b) / (a - s)
    return float(Ex) if np.isfinite(Ex) and Ex <= Es else np.nan


def onset_derivative_max(E, I, lo, hi, smooth=None):
    """(E of max dI/dE, E of max d2I/dE2) on the forward sweep inside [lo, hi]."""
    Ew, Iw = forward_window(E, I, lo, hi)
    if Ew.size < 5:
        return np.nan, np.nan
    Is = smooth(Iw) if smooth is not None else Iw
    d1 = safe_gradient(Is, Ew)
    d2 = safe_gradient(d1, Ew)
    e1 = float(Ew[int(np.nanargmax(d1))]) if np.any(np.isfinite(d1)) else np.nan
    e2 = float(Ew[int(np.nanargmax(d2))]) if np.any(np.isfinite(d2)) else np.nan
    return e1, e2


# ---- Branches, capacitive current, peak charge (step 3) ----

def backward_indices(E):
    """Time indices of the falling branch: from the highest potential to the
    next lowest one, wrapping around the end of the cycle if needed."""
    E = np.asarray(E, dtype=float)
    n = len(E)
    k = int(np.nanargmax(E))
    # walk forward in time from the maximum (cyclically) to the nearest minimum
    ahead = (k + np.arange(n)) % n
    pos = int(np.nanargmin(E[ahead]))
    return ahead[:pos + 1]


def branch_segments(E, branch, lo, hi):
    """Index arrays, in time order, of the points of one branch ('fwd' or
    'bwd') with lo <= E <= hi. Usually one segment; two when the window is
    split by the start of the cycle."""
    E = np.asarray(E, dtype=float)
    if E.size == 0 or not np.any(np.isfinite(E)):
        return []
    idx = forward_indices(E) if branch == 'fwd' else backward_indices(E)
    idx = idx[(E[idx] >= lo) & (E[idx] <= hi)]
    if idx.size == 0:
        return []
    cuts = np.where(np.diff(idx) != 1)[0] + 1
    return [s for s in np.split(idx, cuts) if s.size]


def mean_current(E, I, branch, lo, hi, min_points=3):
    """Mean current of one branch inside [lo, hi], NaN if too few points."""
    segs = branch_segments(E, branch, lo, hi)
    idx = np.concatenate(segs) if segs else np.array([], dtype=int)
    vals = np.asarray(I, dtype=float)[idx]
    vals = vals[np.isfinite(vals)]
    return float(np.mean(vals)) if vals.size >= min_points else np.nan


def scan_rate(E, t):
    """Median |dE/dt| in V/s (the same estimate the program shows per cycle)."""
    E = np.asarray(E, dtype=float)
    t = np.asarray(t, dtype=float)
    if E.size < 3:
        return np.nan
    dE, dt = np.diff(E), np.diff(t)
    m = dt > 0
    return float(np.nanmedian(np.abs(dE[m] / dt[m]))) if np.any(m) else np.nan


def branch_charge(E, I, t, branch, lo, hi, baseline='none', base_value=np.nan, min_points=3):
    """Charge (mA*s) of one branch inside [lo, hi], integrated over time,
    after subtracting a baseline:
      'none'     - nothing,
      'const'    - the constant current base_value (the capacitive current),
      'linear'   - the straight line between the current at the two window
                   ends of this branch.
    NaN when the window has too few points or the baseline is missing."""
    E = np.asarray(E, dtype=float)
    I = np.asarray(I, dtype=float)
    t = np.asarray(t, dtype=float)
    segs = branch_segments(E, branch, lo, hi)
    if sum(s.size for s in segs) < min_points:
        return np.nan
    if baseline == 'const':
        if not np.isfinite(base_value):
            return np.nan
        base = lambda e: np.full_like(e, base_value)
    elif baseline == 'linear':
        idx = np.concatenate(segs)
        i_lo, i_hi = idx[np.argmin(E[idx])], idx[np.argmax(E[idx])]
        e0, e1 = E[i_lo], E[i_hi]
        if not e1 > e0:
            return np.nan
        y0, y1 = I[i_lo], I[i_hi]
        base = lambda e: y0 + (y1 - y0) * (e - e0) / (e1 - e0)
    else:
        base = lambda e: np.zeros_like(e)
    q = 0.0
    for s in segs:
        if s.size >= 2:
            y = I[s] - base(E[s])
            q += float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(t[s])))
    return q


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
    # capacitive (non-faradaic) window: the capacitive family's setting,
    # shared with peak integration, which subtracts the current there
    cap_window: Tuple[float, float] = (1.00, 1.10)
    # a peak found at the very edge of its window is no peak (the extreme of
    # a monotonic stretch): blank it instead of reporting the edge
    peak_edge_blank: bool = False
    cache: dict = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    # plausibility warnings: (check key, column or subject, detail), see CHECKS
    flags: list = field(default_factory=list)
    # the row being built; the quality family reads the other families' values
    row: Optional[dict] = None
    # what was learned from the whole file before its cycles are analyzed
    # (see learn_track_potentials): {'ptrack': {curve: {...}}}
    learned: dict = field(default_factory=dict)

    def flag(self, key, subject, detail=''):
        self.flags.append((key, subject, detail))

    def e_step(self):
        """Typical potential step of the raw curve (V), for edge tolerances."""
        if 'e_step' not in self.cache:
            c = self.curve('raw')
            d = np.abs(np.diff(c.E)) if c is not None and len(c.E) > 1 else np.array([])
            d = d[np.isfinite(d) & (d > 0)]
            self.cache['e_step'] = float(np.median(d)) if d.size else 1e-3
        return self.cache['e_step']

    def curve(self, name):
        return self.curves.get(name)

    def scan_rate(self):
        """V/s, from the raw curve."""
        if 'scan_rate' not in self.cache:
            c = self.curve('raw')
            self.cache['scan_rate'] = scan_rate(c.E, c.t) if c is not None else np.nan
        return self.cache['scan_rate']

    def capacitive(self, curve, window=None):
        """(mean forward, mean backward current) in the capacitive window."""
        window = tuple(window) if window else tuple(self.cap_window)
        key = ('capacitive', curve, window)
        if key not in self.cache:
            c = self.curve(curve)
            self.cache[key] = (mean_current(c.E, c.I, 'fwd', *window),
                               mean_current(c.E, c.I, 'bwd', *window))
        return self.cache[key]

    def peaks(self, curve):
        """(anodic E, anodic I, cathodic E, cathodic I), computed once per curve."""
        key = ('peaks', curve)
        if key not in self.cache:
            c = self.curve(curve)
            aE, aI = find_peak_in_window(c.E, c.I, *self.an_window, kind='anodic')
            cE, cI = find_peak_in_window(c.E, c.I, *self.cath_window, kind='cathodic')
            if self.peak_edge_blank:
                tol = max(1.5 * self.e_step(), 1e-4)
                for kind, (lo, hi) in (('anodic', self.an_window), ('cathodic', self.cath_window)):
                    e = aE if kind == 'anodic' else cE
                    if np.isfinite(e) and (e - lo <= tol or hi - e <= tol):
                        self.flag('peak_edge', f'{kind}_E_{curve}',
                                  f"{e:.3f} V at the window edge {lo:g}-{hi:g} V: left blank")
                        if kind == 'anodic':
                            aE = aI = np.nan
                        else:
                            cE = cI = np.nan
            self.cache[key] = (aE, aI, cE, cI)
        return self.cache[key]


# ===================== Family definition =====================

@dataclass
class ParamSpec:
    """One user setting of a variant, as the Metrics panel edits it.

    kind: 'numbers' (list of floats), 'range' (two floats, low < high),
          'range_auto' (a range, or empty = the program's own window),
          'number' (one float), 'int' (one whole number >= 1),
          'bool' (yes / no, a checkbox in the panel),
          'choice' (one of `options`, a drop-down in the panel),
          'words' (comma-separated texts, e.g. parts of file names),
          'int_auto' (whole number >= 1, or empty = the program's setting).
    lo / hi: allowed bounds for every number (exclusive), or None.
    options: the values of a 'choice'.
    """
    label: str
    kind: str
    help: str = ''
    lo: Optional[float] = None
    hi: Optional[float] = None
    options: tuple = ()


@dataclass
class Variant:
    key: str
    label: str
    params: dict = field(default_factory=dict)
    default_on: bool = True
    param_spec: Dict[str, ParamSpec] = field(default_factory=dict)


@dataclass
class MetricFamily:
    key: str                 # "onset", "fixedE", "peaks", ...
    label: str               # shown in the UI
    description: str         # one or two lines for the UI and the guide
    curves: tuple            # ("raw",), or ("raw", "corr")
    variants: List[Variant]
    compute: Callable        # compute(ctx, variant, curve) -> {column: value}
    columns: Callable        # columns(variant, curve) -> [column names]
    default_on: bool = True  # new families are off in the Default preset


# ---- Peaks ----

def peak_fwhm_parts(E, I, branch, lo, hi, kind='anodic'):
    """The geometry of peak_fwhm, for drawing too: a dict with 'fwhm' and
    'E_top' (NaN when not found), and when there is a peak 'E' (window
    points, sorted), 'base' (the straight baseline there), 'half' (half the
    height above it) and 'left' / 'right' (where the half height is
    crossed, NaN if not)."""
    out = dict(fwhm=np.nan, E_top=np.nan)
    E = np.asarray(E, dtype=float)
    I = np.asarray(I, dtype=float)
    segs = branch_segments(E, branch, lo, hi)
    idx = np.concatenate(segs) if segs else np.array([], dtype=int)
    if idx.size < 5:
        return out
    o = np.argsort(E[idx], kind='stable')
    Ew, Iw = E[idx][o], I[idx][o]
    ok = np.isfinite(Ew) & np.isfinite(Iw)
    Ew, Iw = Ew[ok], Iw[ok]
    if Ew.size < 5 or not Ew[-1] > Ew[0]:
        return out
    # A window that cuts through the peak would tilt the baseline and still
    # give a number. The peak counts as inside only if the current at both
    # window ends is below half of the peak height (measured from the lowest
    # point of the window, before any baseline).
    r = (Iw - np.min(Iw)) if kind == 'anodic' else (np.max(Iw) - Iw)
    r_top = np.max(r)
    if not r_top > 0 or r[0] > r_top / 2 or r[-1] > r_top / 2:
        return out
    base = Iw[0] + (Iw[-1] - Iw[0]) * (Ew - Ew[0]) / (Ew[-1] - Ew[0])
    h = (Iw - base) if kind == 'anodic' else (base - Iw)
    k = int(np.argmax(h))
    top = h[k]
    if not top > 0:
        return out
    half = top / 2.0

    def cross(rng):
        prev = k
        for i in rng:
            if h[i] < half:
                f = (half - h[i]) / (h[prev] - h[i])
                return Ew[i] + f * (Ew[prev] - Ew[i])
            prev = i
        return np.nan

    left = cross(range(k - 1, -1, -1))
    right = cross(range(k + 1, Ew.size))
    out.update(E=Ew, base=base, half=half, left=left, right=right, E_top=float(Ew[k]))
    if np.isfinite(left) and np.isfinite(right):
        out['fwhm'] = float(right - left)
    return out


def peak_fwhm(E, I, t_unused, branch, lo, hi, kind='anodic'):
    """Full width at half maximum (V) of the peak on one branch inside
    [lo, hi], after subtracting the straight line between the current at the
    two window ends. Returns (fwhm, E of the peak top). NaN when the half
    height is not reached on both sides inside the window (the peak is not
    entirely inside it)."""
    r = peak_fwhm_parts(E, I, branch, lo, hi, kind)
    return r['fwhm'], r['E_top']


def _peaks_columns(v, curve):
    if v.key == 'Ehalf':
        return [f'Ehalf_{curve}']
    if v.key == 'fwhm':
        return [f'FWHM_an_{curve}', f'FWHM_cath_{curve}']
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
    if v.key == 'Ehalf':
        ok = np.isfinite(aE) and np.isfinite(cE)
        return {f'Ehalf_{curve}': (aE + cE) / 2.0 if ok else np.nan}
    if v.key == 'fwhm':
        c = ctx.curve(curve)
        fa, _ = peak_fwhm(c.E, c.I, c.t, 'fwd', *ctx.an_window, kind='anodic')
        fc, _ = peak_fwhm(c.E, c.I, c.t, 'bwd', *ctx.cath_window, kind='cathodic')
        return {f'FWHM_an_{curve}': fa, f'FWHM_cath_{curve}': fc}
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
                'the ratio Ia/|Ic|, the peak separation dEp = Epa - Epc, the half-wave '
                'potential E1/2 = (Epa + Epc) / 2 and the width of each peak (FWHM).',
    curves=('raw', 'corr'),
    variants=[Variant('positions', 'Peak potentials and currents',
                      params={'an_window': None, 'cath_window': None, 'edge_blank': False},
                      param_spec={
                          'an_window': ParamSpec(
                              'Anodic peak window (V vs RHE)', 'range_auto',
                              help='Forward-sweep maximum is searched here. Empty = the window '
                                   'in the main window. Also the default window of onset, peak '
                                   'integration and the quality checks.'),
                          'cath_window': ParamSpec(
                              'Cathodic peak window (V vs RHE)', 'range_auto',
                              help='Backward-sweep minimum is searched here. Empty = the window '
                                   'in the main window. Saved with the preset.'),
                          'edge_blank': ParamSpec(
                              'Peak at the window edge: leave blank', 'bool',
                              help='A maximum / minimum exactly at the edge of its window is the '
                                   'end of a slope, not a peak (e.g. in the first cycles, before '
                                   'the peak forms). On: blank, and a quality warning. Off: the '
                                   'edge value, as before. Applies to E1/2, dEp and ratio too.')}),
              Variant('ratio', 'Current ratio Ia/|Ic|'),
              Variant('dEp', 'Peak separation dEp'),
              Variant('Ehalf', 'Half-wave potential E1/2 = (Epa + Epc) / 2', default_on=False),
              Variant('fwhm', 'Peak width (FWHM)', default_on=False)],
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
#
# Existing types (percentile, ksigma) keep their legacy column names
# (onset_raw_E_p10, onset_raw_E_k5). The new types use the spec's pattern
# onset_<setting>_<curve> (onset_abs0p1mA_raw, onset_base5sd_raw,
# onset_tangent_raw, onset_dImax_raw) and are off in the Default preset, so
# Default keeps exporting exactly the columns it always did.
#
# Every onset variant has its own window setting; empty = the anodic window
# of the main window. A separate catalysis window (e.g. 1.45-1.60 V) gives
# the onset of OER/UOR instead of the onset of the redox peak.

BASELINE_WINDOW = [1.00, 1.10]   # below the redox peaks; same default as the capacitive window

_WINDOW_SPEC = ParamSpec(
    'Onset window (V vs RHE)', 'range_auto',
    help='Low, high. Empty = the anodic window of the main window.')
_BASELINE_SPEC = ParamSpec(
    'Baseline window (V vs RHE)', 'range',
    help='Straight line fitted to the forward sweep here, below the redox peak.')
_MIN_RUN_SPEC = ParamSpec(
    'Points in a row', 'int_auto',
    help='How many consecutive points must stay above the threshold. '
         'Empty = the program setting (Onset min run).')


def _onset_window(ctx, v):
    w = v.params.get('window')
    return tuple(w) if w else tuple(ctx.an_window)


def _min_run(ctx, v):
    return v.params.get('min_run') or ctx.onset_min_run


def _baseline(ctx, curve, window):
    key = ('baseline', curve, tuple(window))
    if key not in ctx.cache:
        c = ctx.curve(curve)
        ctx.cache[key] = fit_baseline(c.E, c.I, *window)
    return ctx.cache[key]


def capline_window(ctx, v):
    """The capacitive region of the 'capline' onset: its own window, or the
    window of the capacitive current family."""
    w = v.params.get('cap_window')
    return tuple(w) if w else tuple(ctx.cap_window)


def _onset_columns(v, curve):
    if v.key == 'percentile':
        return [f'onset_{curve}_E_p{_ekey(p)}' for p in v.params['percentiles']]
    if v.key == 'ksigma':
        return [f'onset_{curve}_E_k{_ekey(k)}' for k in v.params['ks']]
    if v.key == 'abs':
        return [f'onset_abs{_ekey(x)}mA_{curve}' for x in v.params['thresholds_mA']]
    if v.key == 'baseline':
        return [f'onset_base{_ekey(n)}sd_{curve}' for n in v.params['n_sigmas']]
    if v.key == 'capline':
        return [f'onset_cap{_ekey(x)}mA_{curve}' for x in v.params['thresholds_mA']]
    if v.key == 'tangent':
        return [f'onset_tangent_{curve}']
    if v.key == 'dmax':
        return [f'onset_dImax_{curve}', f'onset_d2Imax_{curve}']
    raise KeyError(v.key)


def _onset_compute(ctx, v, curve):
    c = ctx.curve(curve)
    lo, hi = _onset_window(ctx, v)
    ctx.cache[('onset_window', v.key)] = (lo, hi)   # for the plausibility checks
    if v.key == 'percentile':
        ps = tuple(v.params['percentiles'])
        res = onset_percentiles(c.E, c.I, lo, hi, percentiles=ps)
        return {f'onset_{curve}_E_p{_ekey(p)}': res.get(f'onset_E_p{_ekey(p)}', np.nan)
                for p in ps}
    if v.key == 'ksigma':
        ks = tuple(v.params['ks'])
        res = onset_k_sigma(c.E, c.I, lo, hi, ks=ks, forward_only=True,
                            min_run=_min_run(ctx, v), smooth=ctx.smooth_derivatives)
        return {f'onset_{curve}_E_k{_ekey(k)}': res.get(f'onset_E_k{_ekey(k)}', np.nan)
                for k in ks}
    if v.key == 'abs':
        xs = v.params['thresholds_mA']
        res = onset_absolute(c.E, c.I, lo, hi, xs, min_run=_min_run(ctx, v))
        Ew, Iw = forward_window(c.E, c.I, lo, hi)
        for x in xs:
            if np.isnan(res[x]) and Iw.size and Iw[0] >= float(x):
                ctx.flag('onset_window', f'onset_abs{_ekey(x)}mA_{curve}',
                         f"already {Iw[0]:.3g} mA at {lo:g} V")
        return {f'onset_abs{_ekey(x)}mA_{curve}': res[x] for x in xs}
    if v.key == 'baseline':
        ns = v.params['n_sigmas']
        base = _baseline(ctx, curve, v.params['baseline_window'])
        res = onset_above_baseline(c.E, c.I, lo, hi, base, ns, min_run=_min_run(ctx, v))
        Ew, Iw = forward_window(c.E, c.I, lo, hi)
        a, b, sd, _ = base
        if Iw.size and np.isfinite(sd) and sd > 0:
            excess0 = Iw[0] - (a * Ew[0] + b)
            for n in ns:
                if np.isnan(res[n]) and excess0 >= float(n) * sd:
                    ctx.flag('onset_window', f'onset_base{_ekey(n)}sd_{curve}',
                             f"already above the baseline at {lo:g} V")
        return {f'onset_base{_ekey(n)}sd_{curve}': res[n] for n in ns}
    if v.key == 'capline':
        xs = v.params['thresholds_mA']
        base = _baseline(ctx, curve, capline_window(ctx, v))
        res = onset_above_line(c.E, c.I, lo, hi, base, xs, min_run=_min_run(ctx, v))
        Ew, Iw = forward_window(c.E, c.I, lo, hi)
        a, b = base[0], base[1]
        if Iw.size and np.isfinite(a) and np.isfinite(b):
            excess0 = Iw[0] - (a * Ew[0] + b)
            for x in xs:
                if np.isnan(res[x]) and excess0 >= float(x):
                    ctx.flag('onset_window', f'onset_cap{_ekey(x)}mA_{curve}',
                             f"already {excess0:.3g} mA above the capacitive line at {lo:g} V")
        return {f'onset_cap{_ekey(x)}mA_{curve}': res[x] for x in xs}
    if v.key == 'tangent':
        base = _baseline(ctx, curve, v.params['baseline_window'])
        return {f'onset_tangent_{curve}':
                onset_tangent(c.E, c.I, lo, hi, base, smooth=ctx.smooth_derivatives,
                              fit_points=v.params.get('fit_points') or 1)}
    if v.key == 'dmax':
        e1, e2 = onset_derivative_max(c.E, c.I, lo, hi, smooth=ctx.smooth_derivatives)
        return {f'onset_dImax_{curve}': e1, f'onset_d2Imax_{curve}': e2}
    raise KeyError(v.key)


ONSET = MetricFamily(
    key='onset', label='Onset potential',
    description='Where the anodic current starts to rise on the forward scan, inside the '
                'onset window (by default the anodic window). Several definitions; each gives '
                'its own columns, so they can be compared.',
    curves=('raw', 'corr'),
    variants=[
        Variant('percentile', 'Percentile of I range',
                params={'percentiles': [5, 10, 15, 25], 'window': None},
                param_spec={
                    'percentiles': ParamSpec(
                        'Percentiles (%)', 'numbers', lo=0, hi=100,
                        help='Onset = first E where I >= I_min + p% of (I_max - I_min) '
                             'inside the window. One column per value.'),
                    'window': _WINDOW_SPEC}),
        Variant('ksigma', 'Curvature k*sigma',
                params={'ks': [2, 3, 4, 5, 8, 12, 15, 20], 'min_run': None, 'window': None},
                param_spec={
                    'ks': ParamSpec(
                        'k values', 'numbers', lo=0,
                        help='Onset = first E where the integral of positive d2I/dE2 '
                             'stays above baseline mean + k*std. One column per value.'),
                    'min_run': _MIN_RUN_SPEC,
                    'window': _WINDOW_SPEC}),
        Variant('abs', 'Absolute current threshold', default_on=False,
                params={'thresholds_mA': [0.005, 0.01, 0.02], 'min_run': None, 'window': None},
                param_spec={
                    'thresholds_mA': ParamSpec(
                        'Thresholds (mA)', 'numbers',
                        help='Onset = first E where I reaches the set current. Simple and '
                             'directly comparable between samples. One column per value.'),
                    'min_run': _MIN_RUN_SPEC,
                    'window': _WINDOW_SPEC}),
        Variant('baseline', 'Threshold above baseline', default_on=False,
                params={'n_sigmas': [3, 5, 10], 'baseline_window': list(BASELINE_WINDOW),
                        'min_run': None, 'window': None},
                param_spec={
                    'n_sigmas': ParamSpec(
                        'n (times sigma)', 'numbers', lo=0,
                        help='Onset = first E where I minus the baseline line exceeds n times '
                             'the scatter of the baseline points. One column per value.'),
                    'baseline_window': _BASELINE_SPEC,
                    'min_run': _MIN_RUN_SPEC,
                    'window': _WINDOW_SPEC}),
        Variant('capline', 'Absolute current above the capacitive line', default_on=False,
                params={'thresholds_mA': [0.005, 0.01, 0.02], 'cap_window': None,
                        'min_run': None, 'window': None},
                param_spec={
                    'thresholds_mA': ParamSpec(
                        'Thresholds above the line (mA)', 'numbers', lo=0,
                        help='Onset = first E where the current exceeds the capacitive line by '
                             'this much (an absolute current, not a multiple of the noise). '
                             'One column per value.'),
                    'cap_window': ParamSpec(
                        'Capacitive window (V vs RHE)', 'range_auto',
                        help='A straight line is fitted to the forward sweep here (no '
                             'faradaic current) and extended under the rise. Empty = the '
                             'window of Capacitive current.'),
                    'min_run': _MIN_RUN_SPEC,
                    'window': _WINDOW_SPEC}),
        Variant('tangent', 'Tangent intersection', default_on=False,
                params={'baseline_window': list(BASELINE_WINDOW), 'window': None,
                        'fit_points': 1},
                param_spec={
                    'baseline_window': _BASELINE_SPEC,
                    'fit_points': ParamSpec(
                        'Points for the steepest slope', 'int',
                        help='1: the tangent at the single steepest point (dI/dE). More: a '
                             'straight line fitted to that many neighbouring points, the '
                             'steepest such stretch: steadier on noisy data (e.g. 5-15).'),
                    'window': ParamSpec(
                        'Onset window (V vs RHE)', 'range_auto',
                        help='The tangent is taken at the steepest point (max dI/dE) in this '
                             'window; the onset is where it meets the baseline line. '
                             'Empty = the anodic window.')}),
        Variant('dmax', 'Derivative maximum', default_on=False,
                params={'window': None},
                param_spec={'window': ParamSpec(
                    'Onset window (V vs RHE)', 'range_auto',
                    help='E of the largest dI/dE (steepest rise) and of the largest d2I/dE2 '
                         '(sharpest bend) in this window. Empty = the anodic window.')}),
    ],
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
    variants=[Variant('targets', 'Fixed potentials', params={'targets': list(TARGET_E)},
                      param_spec={'targets': ParamSpec(
                          'Potentials (V vs RHE)', 'numbers',
                          help='Three columns per potential: forward, backward, '
                               'forward minus backward. Empty if the scan does not reach it.')})],
    compute=_fixedE_compute, columns=_fixedE_columns)


# ---- Peak tracking at set potentials ----
#
# The anodic peak is followed by the forward current at one potential, the
# cathodic peak by the backward current at another: unlike the peak search,
# the potential does not move from cycle to cycle, so the columns follow the
# current of the peak's place even when the peak shifts or fades. 'fixed'
# takes the two potentials as set. 'learned' takes them from the file: the
# anodic and the cathodic peak of cycle X (default 100) are the alpha/gamma
# couple (one peak each), those of the last cycle the beta/beta couple (the film ages from
# alpha/gamma Ni(OH)2/NiOOH into the beta phases); every cycle is then
# measured at all four potentials. The learning needs the whole file, so it
# runs once per file before the cycles (cv_core.learned_for_file) and
# reaches the cycles through CycleContext.learned.

TRACK_E = {'E_anodic': 1.42, 'E_cathodic': 1.33}
TRACK_LEARN = {'ref_cycle': 100, 'n_cycles': 1}
TRACK_LAST_SPARE = 5   # earlier cycles to fall back on when the last ones have no peak
TRACK_PHASES = ('ag', 'bb')          # alpha/gamma, beta/beta


def _track_columns(v, curve):
    if v.key == 'learned':
        return ([f'track_E_{pk}_{ph}_{curve}' for ph in TRACK_PHASES for pk in ('an', 'cat')]
                + [f'track_{ic}_{ph}_{curve}' for ic in ('Ia', 'Ic') for ph in TRACK_PHASES])
    return [f'track_Ia_{curve}', f'track_Ic_{curve}']


def track_learning_params(selection):
    """Settings of the learned peak tracking when it is on in `selection`
    (a file's group selection), else None."""
    try:
        fam = selection['families']['ptrack']
        v = fam['variants']['learned']
    except (KeyError, TypeError):
        return None
    if not (fam.get('on') and v.get('on') and fam.get('curves')):
        return None
    p = dict(TRACK_LEARN)
    p.update({k: v['params'][k] for k in TRACK_LEARN if v.get('params', {}).get(k)})
    return p


def track_learning_cycles(have, ref_cycle, n_cycles):
    """(cycles at ref_cycle, the last cycles) from the cycle numbers in the
    file `have`: cycle X itself (n_cycles = 1, the default), or n_cycles
    around it; the last n_cycles cycles, plus TRACK_LAST_SPARE earlier ones
    to fall back on (a last cycle cut short has no peak)."""
    have = sorted(int(c) for c in have)
    n = max(1, int(n_cycles))
    lo = int(ref_cycle) - (n - 1) // 2
    ref = [c for c in have if lo <= c < lo + n]
    return ref, have[-(n + TRACK_LAST_SPARE):]


def learn_track_potentials(peaks, ref, last, n_cycles=1):
    """peaks: {cycle: {curve: (anodic E, cathodic E)}}. Per curve, the peak
    potentials of the `ref` cycles (alpha/gamma; with several, their
    median) and of the last n_cycles of the `last` cycles that have that
    peak (beta/beta): {curve: {'an_ag', 'cat_ag', 'an_bb', 'cat_bb' (V,
    NaN if no peak was found), 'used': {same keys: [cycles]}}}."""
    n = max(1, int(n_cycles))
    out = {}
    for curve in ('raw', 'corr'):
        d = {'used': {}}
        for ph, cyc in (('ag', ref), ('bb', last)):
            for j, pk in enumerate(('an', 'cat')):
                got = [(c, peaks[c][curve][j]) for c in cyc
                       if c in peaks and curve in peaks[c] and np.isfinite(peaks[c][curve][j])]
                if ph == 'bb':
                    got = got[-n:]          # the latest cycles that have the peak
                d[f'{pk}_{ph}'] = float(np.median([e for _, e in got])) if got else np.nan
                d['used'][f'{pk}_{ph}'] = [c for c, _ in got]
        out[curve] = d
    return out


def track_currents(E, I, e_anodic, e_cathodic):
    """(forward current at e_anodic, backward current at e_cathodic), mA,
    interpolated on each branch; NaN where the scan does not reach it."""
    Ef, If, Eb, Ib = split_forward_backward(E, I)
    if Ef is None:
        return np.nan, np.nan
    return _safe_interp_1d(Ef, If, float(e_anodic)), _safe_interp_1d(Eb, Ib, float(e_cathodic))


def _track_compute(ctx, v, curve):
    c = ctx.curve(curve)
    if v.key == 'learned':
        lr = (ctx.learned.get('ptrack') or {}).get(curve) or {}
        out = {}
        for ph in TRACK_PHASES:
            ea, ec = lr.get(f'an_{ph}', np.nan), lr.get(f'cat_{ph}', np.nan)
            out[f'track_E_an_{ph}_{curve}'] = ea
            out[f'track_E_cat_{ph}_{curve}'] = ec
            ia, ic = track_currents(c.E, c.I, ea if np.isfinite(ea) else np.inf,
                                    ec if np.isfinite(ec) else np.inf)
            out[f'track_Ia_{ph}_{curve}'] = ia
            out[f'track_Ic_{ph}_{curve}'] = ic
        return out
    ia, ic = track_currents(c.E, c.I, v.params['E_anodic'], v.params['E_cathodic'])
    return {f'track_Ia_{curve}': ia, f'track_Ic_{curve}': ic}


PEAK_TRACK = MetricFamily(
    key='ptrack', label='Peak tracking at set potentials',
    description='Follows the anodic and the cathodic peak through the cycles by the current at '
                'the potential of each peak: the forward current at the anodic peak potential '
                'and the backward current at the cathodic one. The potentials stay the same in '
                'every cycle, so the columns show how the current at that place changes. Set '
                'by hand, or learned from the file: the peaks around cycle X (alpha/gamma) and '
                'of the last cycles (beta/beta).',
    curves=('raw', 'corr'),
    variants=[Variant('fixed', 'Set potentials',
                      params=dict(TRACK_E),
                      param_spec={
                          'E_anodic': ParamSpec(
                              'Anodic peak potential (V vs RHE)', 'number',
                              help='Forward-sweep current here: column track_Ia.'),
                          'E_cathodic': ParamSpec(
                              'Cathodic peak potential (V vs RHE)', 'number',
                              help='Backward-sweep current here: column track_Ic.')}),
              Variant('learned', 'Learned potentials: alpha/gamma and beta/beta',
                      default_on=False, params=dict(TRACK_LEARN),
                      param_spec={
                          'ref_cycle': ParamSpec(
                              'alpha/gamma cycle X', 'int',
                              help='The anodic and the cathodic peak of this cycle are the '
                                   'alpha/gamma couple (columns ..._ag); those of the last '
                                   'cycle the beta/beta couple (..._bb). The peaks are those '
                                   'of Peaks (its windows).'),
                          'n_cycles': ParamSpec(
                              'Cycles for each potential', 'int',
                              help='1 (default): the peak of cycle X and of the last cycle. '
                                   'More: the median peak potential of that many cycles around '
                                   'X and of that many last cycles. A last cycle without the '
                                   'peak (cut short) is skipped for the one before it.')})],
    compute=_track_compute, columns=_track_columns, default_on=False)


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
    variants=[Variant('range', 'Junction', params={'range': list(JUNCTION_RANGE)},
                      param_spec={'range': ParamSpec(
                          'Search range (V vs RHE)', 'range',
                          help='Low and high potential, e.g. 1.30, 1.37.')})],
    compute=_junction_compute,
    columns=lambda v, curve: [f"{curve}_{k}" for k in _JUNCTION_KEYS])


# ---- Capacitive (double layer) ----

CAP_WINDOW = [1.00, 1.10]   # below the redox peaks (decision 2026-11-23)


def _cap_compute(ctx, v, curve):
    win = v.params.get('window') or ctx.cap_window
    i_f, i_b = ctx.capacitive(curve, win)
    half = (i_f - i_b) / 2.0 if np.isfinite(i_f) and np.isfinite(i_b) else np.nan
    sr = ctx.scan_rate()
    cdl = half / sr if np.isfinite(half) and np.isfinite(sr) and sr > 0 else np.nan
    return {f'cap_Ifwd_{curve}': i_f, f'cap_Ibwd_{curve}': i_b,
            f'cap_Ihalf_{curve}': half, f'cap_Cdl_mF_{curve}': cdl}


CAPACITIVE = MetricFamily(
    key='capacitive', label='Capacitive current',
    description='Mean current in a non-faradaic window below the redox peaks, on the forward '
                'and on the backward sweep, and half their difference (the double-layer '
                'charging current). Cdl = half difference / scan rate. The forward and backward '
                'values are the baselines that peak integration subtracts.',
    curves=('raw',),
    variants=[Variant('mean', 'Mean current in the window', params={'window': list(CAP_WINDOW)},
                      param_spec={'window': ParamSpec(
                          'Capacitive window (V vs RHE)', 'range',
                          help='Low, high. One window for both sweeps. Peak integration uses '
                               'the same window unless it is given its own.')})],
    compute=_cap_compute,
    columns=lambda v, curve: [f'cap_Ifwd_{curve}', f'cap_Ibwd_{curve}',
                              f'cap_Ihalf_{curve}', f'cap_Cdl_mF_{curve}'],
    default_on=False)


# ---- Peak integration ----

_INTEG_BASELINE = {'cap': 'const', 'lin': 'linear', 'none': 'none'}


def _integ_columns(v, curve):
    return [f'Qa_{v.key}_{curve}', f'Qc_{v.key}_{curve}', f'QcQa_{v.key}_{curve}']


def _integ_compute(ctx, v, curve):
    c = ctx.curve(curve)
    a_lo, a_hi = v.params.get('an_window') or ctx.an_window
    c_lo, c_hi = v.params.get('cath_window') or ctx.cath_window
    kind = _INTEG_BASELINE[v.key]
    if kind == 'const':
        i_f, i_b = ctx.capacitive(curve, v.params.get('cap_window'))
    else:
        i_f = i_b = np.nan
    qa = branch_charge(c.E, c.I, c.t, 'fwd', a_lo, a_hi, kind, i_f)
    qc = branch_charge(c.E, c.I, c.t, 'bwd', c_lo, c_hi, kind, i_b)
    ratio = abs(qc) / qa if np.isfinite(qa) and np.isfinite(qc) and qa > 0 else np.nan
    return dict(zip(_integ_columns(v, curve), (qa, qc, ratio)))


def _integ_spec(extra=None):
    spec = {
        'an_window': ParamSpec('Anodic window (V vs RHE)', 'range_auto',
                               help='Forward sweep. Empty = the anodic peak window.'),
        'cath_window': ParamSpec('Cathodic window (V vs RHE)', 'range_auto',
                                 help='Backward sweep. Empty = the cathodic peak window.'),
    }
    spec.update(extra or {})
    return spec


INTEGRATION = MetricFamily(
    key='integration', label='Peak integration',
    description='Charge under the anodic peak (forward sweep, Qa) and the cathodic peak '
                '(backward sweep, Qc), in mA*s, after subtracting a baseline, and '
                'QcQa = |Qc| / Qa: how much of the oxidation charge comes back on reduction.',
    curves=('raw', 'corr'),
    variants=[
        Variant('cap', 'Capacitive baseline (main method)',
                params={'an_window': None, 'cath_window': None, 'cap_window': None},
                param_spec=_integ_spec({'cap_window': ParamSpec(
                    'Capacitive window (V vs RHE)', 'range_auto',
                    help='Subtracts the mean forward current of this window from the anodic '
                         'peak and the mean backward current from the cathodic peak. '
                         'Empty = the window set under Capacitive current.')})),
        Variant('lin', 'Linear baseline (check)', default_on=False,
                params={'an_window': None, 'cath_window': None},
                param_spec=_integ_spec()),
        Variant('none', 'No baseline (check)', default_on=False,
                params={'an_window': None, 'cath_window': None},
                param_spec=_integ_spec()),
    ],
    compute=_integ_compute, columns=_integ_columns,
    default_on=False)


# ---- OER / UOR activity ----
#
# Activity on the rising branch toward the top of the scan, the usual ways
# catalysts are compared: the potential needed for a set current (the
# inverse of "current at a fixed potential"), the Tafel slope, and the
# current at the highest potential reached (so a scan that stops short of a
# fixed potential still gives a value).

BRANCHES = ('forward', 'backward')
_BR = {'forward': 'fwd', 'backward': 'bwd'}


def branch_window(E, I, lo, hi, branch='forward'):
    """Points of one branch ('forward' = rising, 'backward' = falling) with
    lo <= E <= hi, finite, sorted by E."""
    if branch == 'forward':
        return forward_window(E, I, lo, hi)
    E = np.asarray(E, dtype=float)
    I = np.asarray(I, dtype=float)
    if E.size == 0 or not np.any(np.isfinite(E)):
        return E[:0], I[:0]
    idx = backward_indices(E)
    e, y = E[idx], I[idx]
    m = (e >= lo) & (e <= hi) & np.isfinite(e) & np.isfinite(y)
    e, y = e[m], y[m]
    o = np.argsort(e, kind='stable')
    return e[o], y[o]


def potentials_at_currents(E, I, currents_mA, min_run=1, branch='forward'):
    """{current: lowest E of the branch from which on I stays >= current},
    the whole branch (no window), going up in potential. Blank if never
    reached, or already at the lowest potential."""
    E = np.asarray(E, dtype=float)
    fin = E[np.isfinite(E)]
    if fin.size < 5:
        return {x: np.nan for x in currents_mA}
    Ew, Iw = branch_window(E, I, float(fin.min()), float(fin.max()), branch)
    return {x: (first_sustained_crossing(Ew, Iw, float(x), min_run) if Ew.size >= 3 else np.nan)
            for x in currents_mA}


def tafel_line(E, I, lo, hi, min_points=5, branch='forward'):
    """(a in V, b in V/decade) of E = a + b*log10(I / mA) through the points
    of one branch in [lo, hi] with I > 0, or NaNs."""
    Ew, Iw = branch_window(E, I, lo, hi, branch)
    m = Iw > 0
    Ew, Iw = Ew[m], Iw[m]
    if Ew.size < min_points:
        return np.nan, np.nan
    x = np.log10(Iw)
    if np.ptp(x) <= 0:
        return np.nan, np.nan
    b, a = np.polyfit(x, Ew, 1)
    return float(a), float(b)


def tafel_overpotential(a, b, E_eq, currents_mA):
    """From the Tafel line E = a + b*log10(I): {current: overpotential
    eta = E(I) - E_eq in mV} and log10 of the exchange current (mA), where
    the line reaches E_eq (eta = 0). Both are read off the fitted line, so
    outside the window they are extrapolations."""
    if not (np.isfinite(a) and np.isfinite(b)) or b == 0:
        return {x: np.nan for x in currents_mA}, np.nan
    eta = {x: ((a + b * np.log10(float(x)) - E_eq) * 1000.0 if float(x) > 0 else np.nan)
           for x in currents_mA}
    return eta, float((E_eq - a) / b)


def tafel_fit(E, I, lo, hi, min_points=5, branch='forward'):
    """Straight line E = a + b*log10(I) through the points of one branch in
    [lo, hi] with I > 0. Returns (b in mV/decade, R^2, n points)."""
    Ew, Iw = branch_window(E, I, lo, hi, branch)
    m = Iw > 0
    Ew, Iw = Ew[m], Iw[m]
    if Ew.size < min_points:
        return np.nan, np.nan, int(Ew.size)
    x = np.log10(Iw)
    if np.ptp(x) <= 0:
        return np.nan, np.nan, int(Ew.size)
    b, a = np.polyfit(x, Ew, 1)
    pred = a + b * x
    ss_res = float(np.sum((Ew - pred) ** 2))
    ss_tot = float(np.sum((Ew - Ew.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return float(b * 1000.0), r2, int(Ew.size)


def top_of_scan(E, I, n_steps=2.0):
    """(I, E) at the highest potential of the rising branch: the mean of the
    points within n_steps potential steps of the top."""
    E = np.asarray(E, dtype=float)
    I = np.asarray(I, dtype=float)
    idx = forward_indices(E) if np.any(np.isfinite(E)) else np.array([], dtype=int)
    if idx.size < 3:
        return np.nan, np.nan
    e, y = E[idx], I[idx]
    ok = np.isfinite(e) & np.isfinite(y)
    e, y = e[ok], y[ok]
    if e.size < 3:
        return np.nan, np.nan
    step = np.median(np.abs(np.diff(e))) or 1e-3
    top = e.max()
    m = e >= top - n_steps * step
    return float(np.mean(y[m])), float(top)



def _br(v):
    return _BR.get(v.params.get('branch') or 'forward', 'fwd')


def _act_columns(v, curve):
    if v.key == 'E_at_I':
        return [f'act_E_at_{_ekey(x)}mA_{_br(v)}_{curve}' for x in v.params['currents_mA']]
    if v.key == 'tafel':
        cols = [f'act_tafel_{_br(v)}_mVdec_{curve}', f'act_tafel_{_br(v)}_R2_{curve}']
        if v.params.get('overpotential'):
            cols += [f'act_tafel_{_br(v)}_eta_{_ekey(x)}mA_mV_{curve}'
                     for x in v.params.get('eta_currents_mA') or []]
            cols += [f'act_tafel_{_br(v)}_log_i0_{curve}']
        return cols
    if v.key == 'top':
        return [f'act_I_top_{curve}', f'act_E_top_{curve}']
    raise KeyError(v.key)


def _act_compute(ctx, v, curve):
    c = ctx.curve(curve)
    if v.key == 'E_at_I':
        xs = v.params['currents_mA']
        res = potentials_at_currents(c.E, c.I, xs, min_run=_min_run(ctx, v),
                                     branch=v.params.get('branch') or 'forward')
        return {f'act_E_at_{_ekey(x)}mA_{_br(v)}_{curve}': res[x] for x in xs}
    if v.key == 'tafel':
        win = tuple(v.params['window'])
        br = v.params.get('branch') or 'backward'
        b, r2, _n = tafel_fit(c.E, c.I, *win, branch=br)
        out = {f'act_tafel_{_br(v)}_mVdec_{curve}': b, f'act_tafel_{_br(v)}_R2_{curve}': r2}
        if v.params.get('overpotential'):
            xs = v.params.get('eta_currents_mA') or []
            aa, bb = tafel_line(c.E, c.I, *win, branch=br)
            eta, log_i0 = tafel_overpotential(aa, bb, float(v.params.get('E_eq', 1.23)), xs)
            for x in xs:
                out[f'act_tafel_{_br(v)}_eta_{_ekey(x)}mA_mV_{curve}'] = eta[x]
            out[f'act_tafel_{_br(v)}_log_i0_{curve}'] = log_i0
        return out
    if v.key == 'top':
        i_top, e_top = top_of_scan(c.E, c.I)
        return {f'act_I_top_{curve}': i_top, f'act_E_top_{curve}': e_top}
    raise KeyError(v.key)


ACTIVITY = MetricFamily(
    key='activity', label='OER / UOR activity',
    description='Activity toward the top of the scan on the rising branch: the potential '
                'needed for a set current, the Tafel slope with its R^2, and the current at the '
                'highest potential reached.',
    curves=('raw',),
    variants=[
        Variant('E_at_I', 'Potential at a set current',
                params={'currents_mA': [0.01, 0.02, 0.05], 'min_run': None, 'branch': 'forward'},
                param_spec={
                    'branch': ParamSpec(
                        'Sweep', 'choice', options=BRANCHES,
                        help='forward (rising) or backward (falling) sweep. Shown in the '
                             'column name (_fwd / _bwd).'),
                    'currents_mA': ParamSpec(
                        'Currents (mA)', 'numbers',
                        help='First potential on the rising branch where the current reaches '
                             'each value: the usual way to compare activity. One column per '
                             'value; blank if the scan never gets there.'),
                    'min_run': _MIN_RUN_SPEC}),
        Variant('tafel', 'Tafel slope',
                params={'window': [1.44, 1.49], 'branch': 'backward', 'overpotential': False,
                        'E_eq': 1.23, 'eta_currents_mA': [0.05]},
                param_spec={
                    'branch': ParamSpec(
                        'Sweep', 'choice', options=BRANCHES,
                        help='backward (default): on Ni(OH)2 the Ni2+/Ni3+ oxidation wave '
                             'overlaps this range on the forward sweep and bends the line; on '
                             'the backward sweep the nickel is already oxidized. Shown in the '
                             'column name (_fwd / _bwd).'),
                    'window': ParamSpec(
                        'Tafel window (V vs RHE)', 'range',
                        help='Straight line of E against log10(I) on that sweep here (positive '
                             'currents only): slope in mV/decade and R^2. A low R^2 means the '
                             'window is not a Tafel region. UOR and OER have their straight '
                             'stretches at different potentials: set it in each tab. Try '
                             'windows with Show or Test.'),
                    'overpotential': ParamSpec(
                        'Overpotential columns', 'bool',
                        help='Also the overpotential eta = E - E_eq (mV) at the currents below '
                             'and the exchange current log10(i0 / mA) where eta = 0, both read '
                             'off the fitted Tafel line (outside the window: extrapolated).'),
                    'E_eq': ParamSpec(
                        'Equilibrium potential E_eq (V vs RHE)', 'number',
                        help='OER: 1.23 V. UOR: 0.37 V (set in the UOR tab).'),
                    'eta_currents_mA': ParamSpec(
                        'Overpotential at currents (mA)', 'numbers', lo=0,
                        help='One column per current: eta at that current on the Tafel line.')}),
        Variant('top', 'Current at the top of the scan'),
    ],
    compute=_act_compute, columns=_act_columns,
    default_on=False)


# ---- Quality: plausibility checks ----
#
# The checks only warn: they never change or remove a value. Each warning
# names the check, the column (or window) and a short detail; the report
# groups them and says what to change. The family is on in the Default
# preset (the checks add no columns); flag columns and scan information are
# optional variants.

CHECKS = {
    # key: (title, what to do)
    'peak_edge': (
        "Peak at the edge of its window",
        "The real peak is probably outside the window: widen the anodic / cathodic "
        "window in the main window."),
    'onset_window': (
        "Onset at the start of its window",
        "The current already rises at the start of the onset window: start the window "
        "lower (Metrics… > Onset potential)."),
    'charge_sign': (
        "Peak charge with the wrong sign",
        "The integration window contains current of the opposite direction (with urea, "
        "for example, the backward sweep stays anodic above about 1.33 V): narrow the "
        "window to the peak (Metrics… > Peak integration)."),
    'oer_flip': (
        "OER correction reverses the anodic charge",
        "Qa is positive on the raw curve and negative after the OER correction: the "
        "correction is too large in this window; use the raw value."),
    'ratio': (
        "QcQa above the plausible maximum",
        "More charge comes back on reduction than went in on oxidation: check the windows "
        "and the baseline."),
    'target_outside': (
        "Potential outside the scanned range",
        "The scan does not reach this potential, so the column stays empty: remove it or "
        "use a lower one (Metrics… > Currents at fixed potentials)."),
    'capacitive': (
        "Capacitive window is not capacitive",
        "The forward current is not above the backward current there: move the capacitive "
        "window to a range without redox current (Metrics… > Capacitive current)."),
    'few_points': (
        "Too few points in a window",
        "The window is narrow for the potential step of the data: widen it."),
    'tafel_fit': (
        "Tafel fit is not a straight line",
        "E against log I is not linear in the Tafel window (R^2 below 0.9): move or narrow "
        "the window (Metrics… > OER / UOR activity)."),
}
CHECK_KEYS = list(CHECKS)


def _ekey_value(k):
    return float(k.replace('m', '-').replace('p', '.'))


def _branch_count(c, branch, lo, hi):
    return int(sum(s.size for s in branch_segments(c.E, branch, lo, hi)))


def plausibility_checks(ctx, row, qcqa_max=1.5, min_points=10):
    """Add warnings to ctx.flags for the values in `row`."""
    tol = max(1.5 * ctx.e_step(), 1e-4)
    fin = lambda x: isinstance(x, (int, float, np.floating)) and np.isfinite(x)
    raw = ctx.curve('raw')

    for col, val in row.items():
        if not isinstance(col, str):
            continue
        # peaks at a window edge
        for kind, (lo, hi) in (('anodic', ctx.an_window), ('cathodic', ctx.cath_window)):
            if col.startswith(f'{kind}_E_') and fin(val) and (val - lo <= tol or hi - val <= tol):
                ctx.flag('peak_edge', col, f"{val:.3f} V, window {lo:g}-{hi:g} V")
        # legacy onsets at the start of their window
        if col.startswith('onset_') and '_E_' in col and fin(val):
            vkey = 'percentile' if '_E_p' in col else 'ksigma'
            lo, hi = ctx.cache.get(('onset_window', vkey), ctx.an_window)
            if val - lo <= tol:
                ctx.flag('onset_window', col, f"{val:.3f} V, window starts at {lo:g} V")
        # peak charges
        if col.startswith('Qa_') and fin(val) and val < 0:
            other = row.get(col[:-5] + '_raw') if col.endswith('_corr') else None
            if fin(other) and other > 0:
                ctx.flag('oer_flip', col, f"{val:.3g} mA*s (raw {other:.3g})")
            else:
                ctx.flag('charge_sign', col, f"Qa = {val:.3g} mA*s < 0")
        if col.startswith('Qc_') and fin(val) and val > 0:
            ctx.flag('charge_sign', col, f"Qc = {val:.3g} mA*s > 0")
        if col.startswith('QcQa_') and fin(val) and val > qcqa_max:
            ctx.flag('ratio', col, f"{val:.3g} > {qcqa_max:g}")
        # capacitive window
        if col.startswith('cap_Ihalf_') and fin(val) and val <= 0:
            ctx.flag('capacitive', col, f"forward {row.get('cap_Ifwd_raw', np.nan):.3g} mA, "
                                        f"backward {row.get('cap_Ibwd_raw', np.nan):.3g} mA")
        # fixed potentials the scan does not reach
        if col.startswith('raw_I_fwd_') and not fin(val) and raw is not None and len(raw.E):
            try:
                Et = _ekey_value(col[len('raw_I_fwd_'):])
            except ValueError:
                continue
            e0, e1 = float(np.nanmin(raw.E)), float(np.nanmax(raw.E))
            if Et < e0 or Et > e1:
                ctx.flag('target_outside', col[len('raw_I_fwd_'):].replace('p', '.') + ' V',
                         f"scan reaches {e0:.4f}-{e1:.4f} V")

    # Tafel fits that are not straight lines
    for col, val in row.items():
        if (isinstance(col, str) and re.match(r'act_tafel_(fwd|bwd)_R2_', col)
                and fin(val) and val < 0.9):
            ctx.flag('tafel_fit', col, f"R^2 = {val:.2f}")

    # windows with too few points (raw curve), for the families that use them
    if raw is not None and len(raw.E):
        has = lambda *pre: any(isinstance(c, str) and c.startswith(pre) for c in row)
        wins = []
        if has('anodic_', 'onset_', 'Qa_'):
            wins.append(('anodic window', 'fwd', ctx.an_window))
        if has('cathodic_', 'Qc_'):
            wins.append(('cathodic window', 'bwd', ctx.cath_window))
        if has('cap_', 'Qa_cap', 'Qc_cap'):
            wins.append(('capacitive window (forward)', 'fwd', ctx.cap_window))
            wins.append(('capacitive window (backward)', 'bwd', ctx.cap_window))
        for name, branch, (lo, hi) in wins:
            n = _branch_count(raw, branch, lo, hi)
            if n < min_points:
                ctx.flag('few_points', name, f"{n} points in {lo:g}-{hi:g} V")


def _quality_columns(v, curve):
    if v.key == 'checks':
        return []
    if v.key == 'flags':
        return [f'flag_{k}' for k in CHECK_KEYS] + ['flag_count']
    if v.key == 'info':
        return ['scan_rate_mVs', 'E_min', 'E_max', 'n_points']
    raise KeyError(v.key)


def _quality_compute(ctx, v, curve):
    if v.key in ('checks', 'flags'):
        if not ctx.cache.get('checks_done'):
            p = v.params if v.key == 'checks' else ctx.cache.get('checks_params', {})
            plausibility_checks(ctx, ctx.row or {}, qcqa_max=p.get('qcqa_max', 1.5),
                                min_points=p.get('min_points', 10))
            ctx.cache['checks_done'] = True
            ctx.cache['checks_params'] = p
        if v.key == 'checks':
            return {}
        keys = {k for k, _, _ in ctx.flags}
        out = {f'flag_{k}': int(k in keys) for k in CHECK_KEYS}
        out['flag_count'] = len(ctx.flags)
        return out
    if v.key == 'info':
        c = ctx.curve('raw')
        sr = ctx.scan_rate()
        return {'scan_rate_mVs': sr * 1000 if np.isfinite(sr) else np.nan,
                'E_min': float(np.nanmin(c.E)), 'E_max': float(np.nanmax(c.E)),
                'n_points': int(len(c.E))}
    raise KeyError(v.key)


QUALITY = MetricFamily(
    key='quality', label='Quality checks',
    description='Checks whether the values are plausible (peak at a window edge, charge with '
                'the wrong sign, a potential the scan does not reach, ...) and lists the '
                'problems in the report with what to change. Nothing is changed or removed. '
                'Optionally adds flag columns and scan information to the export.',
    curves=('raw',),
    variants=[
        Variant('checks', 'Plausibility warnings in the report',
                params={'qcqa_max': 1.5, 'min_points': 10},
                param_spec={
                    'qcqa_max': ParamSpec('Largest plausible QcQa', 'number', lo=0,
                                          help='QcQa above this is reported.'),
                    'min_points': ParamSpec('Fewest points in a window', 'int',
                                            help='A peak, onset or capacitive window with '
                                                 'fewer points on its sweep is reported.')}),
        Variant('flags', 'Flag columns in the export', default_on=False,
                params={},
                param_spec={}),
        Variant('info', 'Scan information columns', default_on=False,
                params={}, param_spec={}),
    ],
    compute=_quality_compute, columns=_quality_columns)


def quality_enabled(sel):
    q = normalize_selection(sel)['families']['quality']
    return q['on'] and (q['variants']['checks']['on'] or q['variants']['flags']['on'])


# ===================== Registry and loop =====================

# Display and export order.
# QUALITY last: its checks read the values of all the others.
METRIC_FAMILIES = [PEAKS, CHARGE, ONSET, FIXED_E, PEAK_TRACK, JUNCTION, CAPACITIVE, INTEGRATION,
                   ACTIVITY, QUALITY]

ID_COLUMNS = ['file', 'cycle']


def _iter_units(families):
    for fam in families:
        for v in fam.variants:
            for curve in fam.curves:
                yield fam, v, curve


def all_columns(families=None):
    """Export columns, in order: id columns, then every family's columns.
    families=None means the Default preset."""
    families = build_families(default_selection()) if families is None else families
    cols = list(ID_COLUMNS)
    for fam, v, curve in _iter_units(families):
        cols += fam.columns(v, curve)
    return cols


def analyze_cycle(ctx, families=None):
    """One row {column: value} for the cycle in `ctx` (families=None: Default preset).

    A curve that is missing (corr when the OER correction is not valid) gives
    empty values. A family that fails gives empty values for its columns and
    a line in ctx.errors, so one bad family never loses the rest of the row.
    """
    families = build_families(default_selection()) if families is None else families
    row = {'file': ctx.file, 'cycle': int(ctx.cycle)}
    ctx.row = row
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


# ===================== Selection: what the user chose to compute =====================
#
# A selection is plain JSON, so it can be stored as a preset in the settings
# file and written into the settings record next to every export:
#
#   {"families": {
#       "<family key>": {"on": bool, "curves": ["raw", "corr"],
#                        "variants": {"<variant key>": {"on": bool,
#                                                       "params": {...}}}},
#       ...}}
#
# Families and variants missing from a stored selection get their defaults,
# and unknown ones are dropped, so presets survive added or removed families.

import copy as _copy
import datetime as _datetime

FAMILY_BY_KEY = {f.key: f for f in METRIC_FAMILIES}


# OER and UOR measurements are analyzed with the same families, variants
# and curves (what is on), each with its own settings values: the
# selection's 'families' hold the OER values, its 'uor' block the names that
# make a file a UOR measurement and the UOR values:
#
#   "uor": {"names": ["UOS", "UOR"],
#           "families": {"<family>": {"variants": {"<variant>": {"params": {...}}}}}}
#
# A selection without a 'uor' block (older presets and settings records)
# gets the OER values for UOR, except where UOR_DEFAULTS differ, and the
# Tafel slope's former 'window_uor' and 'uor_names' settings.

GROUPS = ('OER', 'UOR')
UOR_NAMES = ['UOS', 'UOR']
# UOR values that differ from the OER defaults: {(family, variant): {param: value}}
UOR_DEFAULTS = {('activity', 'tafel'): {'window': [1.40, 1.48], 'E_eq': 0.37}}


def default_selection(families=None):
    """Every family and variant with the values used so far (the Default preset)."""
    families = METRIC_FAMILIES if families is None else families
    return {'families': {
        fam.key: {
            'on': bool(fam.default_on),
            'curves': list(fam.curves),
            'variants': {v.key: {'on': bool(v.default_on), 'params': _copy.deepcopy(v.params)}
                         for v in fam.variants},
        } for fam in families}}
    # no 'uor' block: normalize_selection gives UOR the OER values (and
    # UOR_DEFAULTS), so a selection made by editing 'families' (a preset)
    # sets both groups


def normalize_selection(sel, families=None):
    """A complete, clean copy of `sel`: defaults for anything missing,
    unknown families / variants / params / curves dropped."""
    families = METRIC_FAMILIES if families is None else families
    out = default_selection(families)
    src = sel.get('families', {}) if isinstance(sel, dict) else {}
    for fam in families:
        s = src.get(fam.key)
        if not isinstance(s, dict):
            continue
        d = out['families'][fam.key]
        d['on'] = bool(s.get('on', d['on']))
        if isinstance(s.get('curves'), list):
            d['curves'] = [c for c in fam.curves if c in s['curves']]
        for v in fam.variants:
            sv = (s.get('variants') or {}).get(v.key)
            if not isinstance(sv, dict):
                continue
            dv = d['variants'][v.key]
            dv['on'] = bool(sv.get('on', dv['on']))
            for name, val in (sv.get('params') or {}).items():
                if name in dv['params']:
                    dv['params'][name] = _copy.deepcopy(val)
    _normalize_uor(sel if isinstance(sel, dict) else {}, out, families)
    return out


def _normalize_uor(src, out, families):
    """out['uor'] from src: the UOR values on top of the OER ones (and the
    UOR defaults); a selection without a 'uor' block also takes over the
    Tafel slope's former window_uor / uor_names settings."""
    su = src.get('uor') if isinstance(src.get('uor'), dict) else None
    old_tafel = (((src.get('families') or {}).get('activity') or {}).get('variants') or {}) \
        .get('tafel', {}).get('params') or {}
    names = su.get('names') if su and isinstance(su.get('names'), list) else \
        old_tafel.get('uor_names') if isinstance(old_tafel.get('uor_names'), list) else UOR_NAMES
    u = {'names': [str(x).strip() for x in names if str(x).strip()], 'families': {}}
    for fam in families:
        fu = u['families'][fam.key] = {'variants': {}}
        for v in fam.variants:
            params = _copy.deepcopy(out['families'][fam.key]['variants'][v.key]['params'])
            if su is None:
                params.update(_copy.deepcopy(UOR_DEFAULTS.get((fam.key, v.key), {})))
                if fam.key == 'activity' and v.key == 'tafel' and old_tafel.get('window_uor'):
                    params['window'] = list(old_tafel['window_uor'])
            else:
                given = (((su.get('families') or {}).get(fam.key) or {}).get('variants') or {}) \
                    .get(v.key, {}).get('params') or {}
                for name, val in given.items():
                    if name in params:
                        params[name] = _copy.deepcopy(val)
                for name, val in UOR_DEFAULTS.get((fam.key, v.key), {}).items():
                    if name not in given:
                        params[name] = _copy.deepcopy(val)
            fu['variants'][v.key] = {'params': params}
    out['uor'] = u


def group_of(file_name, sel):
    """'UOR' if the file name contains one of the selection's UOR names
    (case ignored), else 'OER'."""
    low = os.path.basename(str(file_name or '')).lower()
    names = (sel.get('uor') or {}).get('names') if isinstance(sel, dict) and 'uor' in sel \
        else normalize_selection(sel)['uor']['names']
    return 'UOR' if any(w.lower() in low for w in names or []) else 'OER'


def group_selection(sel, group):
    """The selection with the settings of one group ('OER' or 'UOR') in
    'families', ready for build_families; without the 'uor' block."""
    n = normalize_selection(sel)
    out = {'families': n['families'], 'group': group}
    if group == 'UOR':
        for fk, f in n['uor']['families'].items():
            for vk, v in f['variants'].items():
                out['families'][fk]['variants'][vk]['params'] = v['params']
    return out


def selection_for(sel, file_name):
    """The selection to analyze one file with: its group's settings."""
    if isinstance(sel, dict) and 'group' in sel and 'uor' not in sel:
        return sel                    # already one group's
    return group_selection(sel, group_of(file_name, sel))


def build_families(sel, families=None):
    """The families to compute for `sel`, in registry order: only families
    that are on, with only their chosen curves and variants, each variant
    carrying the chosen parameter values."""
    families = METRIC_FAMILIES if families is None else families
    sel = normalize_selection(sel, families)
    out = []
    for fam in families:
        s = sel['families'][fam.key]
        if not s['on']:
            continue
        curves = tuple(c for c in fam.curves if c in s['curves'])
        variants = [Variant(v.key, v.label,
                            params=_copy.deepcopy(s['variants'][v.key]['params']),
                            default_on=v.default_on, param_spec=v.param_spec)
                    for v in fam.variants if s['variants'][v.key]['on']]
        if curves and variants:
            out.append(MetricFamily(fam.key, fam.label, fam.description, curves,
                                    variants, fam.compute, fam.columns, fam.default_on))
    return out


def selection_columns(sel):
    """Every column the selection can give: the OER columns, and after each
    of them the UOR columns that differ (e.g. other thresholds), so a table
    of OER and UOR files has one column set."""
    if isinstance(sel, dict) and 'group' in sel and 'uor' not in sel:
        return all_columns(build_families(sel))
    oer = all_columns(build_families(group_selection(sel, 'OER')))
    uor = all_columns(build_families(group_selection(sel, 'UOR')))
    out = list(oer)
    prev = None
    for c in uor:
        if c in out:
            prev = c
            continue
        pos = out.index(prev) + 1 if prev is not None else len(ID_COLUMNS)
        out.insert(pos, c)
        prev = c
    return out


def same_selection(a, b):
    return normalize_selection(a) == normalize_selection(b)


# ---- Built-in presets ----

def _quick_selection():
    sel = default_selection()
    fams = sel['families']
    fams['onset']['on'] = False
    fams['junction']['on'] = False
    fams['peaks']['variants']['ratio']['on'] = False
    fams['fixedE']['variants']['targets']['params']['targets'] = [1.4, 1.45, 1.5]
    return sel


def _everything_selection():
    sel = default_selection()
    for fam in sel['families'].values():
        fam['on'] = True
        for v in fam['variants'].values():
            v['on'] = True
    return sel


BUILTIN_PRESETS = {
    'Default': default_selection,      # every parameter, with the values used so far
    'Quick': _quick_selection,         # peaks, charge and a few fixed potentials
    'Everything': _everything_selection,  # every family and variant, for screening
}


def builtin_preset(name):
    return BUILTIN_PRESETS[name]()


# ---- Parameter text <-> values (for the Metrics panel) ----

def format_param(spec, value):
    if spec.kind == 'numbers':
        return ', '.join(f"{float(x):g}" for x in value)
    if spec.kind in ('range', 'range_auto'):
        if not value:
            return ''
        return f"{float(value[0]):g}, {float(value[1]):g}"
    if spec.kind == 'int_auto':
        return '' if value in (None, '') else str(int(value))
    if spec.kind == 'bool':
        return 'yes' if value else 'no'
    if spec.kind == 'choice':
        return str(value)
    if spec.kind == 'words':
        return ', '.join(value or [])
    if spec.kind == 'number':
        return f"{float(value):g}"
    if spec.kind == 'int':
        return str(int(value))
    return str(value)


def _numbers(text):
    parts = [p for p in text.replace(';', ',').replace(' ', ',').split(',') if p.strip()]
    vals = []
    for p in parts:
        try:
            vals.append(float(p))
        except ValueError:
            raise ValueError(f"'{p}' is not a number")
    return vals


def parse_param(spec, text):
    """Value for `text` typed in the panel, or ValueError with a short reason."""
    text = (text or '').strip()
    if spec.kind == 'numbers':
        vals = _numbers(text)
        if not vals:
            raise ValueError("give at least one value")
        for x in vals:
            if (spec.lo is not None and x <= spec.lo) or (spec.hi is not None and x >= spec.hi):
                lo = '-inf' if spec.lo is None else f"{spec.lo:g}"
                hi = 'inf' if spec.hi is None else f"{spec.hi:g}"
                raise ValueError(f"{x:g} is outside ({lo}, {hi})")
        keys = [_ekey(x) for x in vals]
        dup = sorted({f"{x:g}" for x, k in zip(vals, keys) if keys.count(k) > 1})
        if dup:
            raise ValueError("value given twice: " + ", ".join(dup))
        # whole numbers stay ints, so a stored preset reads naturally
        return [int(x) if float(x).is_integer() else x for x in vals]
    if spec.kind == 'range_auto' and text == '':
        return None
    if spec.kind in ('range', 'range_auto'):
        vals = _numbers(text)
        if len(vals) != 2 or not vals[0] < vals[1]:
            raise ValueError("give two values, low then high")
        return vals
    if spec.kind == 'bool':
        return text.lower() in ('yes', 'true', '1', 'on')
    if spec.kind == 'words':
        return [w.strip() for w in text.replace(';', ',').split(',') if w.strip()]
    if spec.kind == 'choice':
        if text not in spec.options:
            raise ValueError("choose one of: " + ", ".join(spec.options))
        return text
    if spec.kind == 'number':
        vals = _numbers(text)
        if len(vals) != 1:
            raise ValueError("give one number")
        x = vals[0]
        if (spec.lo is not None and x <= spec.lo) or (spec.hi is not None and x >= spec.hi):
            raise ValueError(f"{x:g} is out of range")
        return x
    if spec.kind == 'int':
        try:
            n = int(text)
        except ValueError:
            raise ValueError("a whole number")
        if n < 1:
            raise ValueError("at least 1")
        return n
    if spec.kind == 'int_auto':
        if text == '':
            return None
        try:
            n = int(text)
        except ValueError:
            raise ValueError("a whole number, or empty")
        if n < 1:
            raise ValueError("at least 1")
        return n
    raise ValueError(f"unknown kind {spec.kind}")


# ---- Settings record (sidecar next to every export) ----

def sidecar_path(csv_path):
    base = csv_path[:-4] if csv_path.lower().endswith('.csv') else csv_path
    return base + '.settings.json'


def settings_record(selection, preset, run_settings, columns, files, n_rows, version):
    """What produced an export, as a JSON-ready dict."""
    return {
        'program': 'CV Analyzer',
        'version': version,
        'written': _datetime.datetime.now().isoformat(timespec='seconds'),
        'rows': int(n_rows),
        'files': sorted(files),
        'metrics': {'preset': preset, 'selection': normalize_selection(selection)},
        'analysis_settings': run_settings,
        'columns': list(columns),
    }


def shared_settings(sel):
    """Settings of one family that other families use, for CycleContext:
    the capacitive window, and the peak windows when they are set in the
    Metrics panel (otherwise the program's own windows apply). For a full
    selection, the OER values; pass selection_for(sel, file) for a file."""
    fams = (sel['families'] if isinstance(sel, dict) and 'group' in sel and 'uor' not in sel
            else normalize_selection(sel)['families'])
    out = {'cap_window': tuple(fams['capacitive']['variants']['mean']['params']['window'])}
    pos = fams['peaks']['variants']['positions']['params']
    if pos.get('an_window'):
        out['an_window'] = tuple(pos['an_window'])
    if pos.get('cath_window'):
        out['cath_window'] = tuple(pos['cath_window'])
    out['peak_edge_blank'] = bool(pos.get('edge_blank'))
    return out


def effective_windows(sel, settings):
    """(anodic, cathodic) peak windows used for `settings` and selection `sel`."""
    sh = shared_settings(sel)
    return (tuple(sh.get('an_window') or settings['anodic_window_V']),
            tuple(sh.get('cath_window') or settings['cathodic_window_V']))
