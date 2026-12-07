"""
What a metric variant measures, drawn on one real cycle.

draw(fig, ctx, fam, variant, curve) draws on a matplotlib Figure, with the
variant's own settings, how the value of one cycle comes about: the window,
the threshold or baseline, the fitted line, the area integrated, and the
point found. It returns the explanation and the values, for the text under
the figure. No Tk here, so the same drawings can be saved as images for the
guide.

The geometry comes from the same functions the analysis uses
(metric_families), so the picture shows what the column holds.
"""

import numpy as np

import metric_families as mf

# families that can be drawn (the quality checks are not a quantity of the curve)
SUPPORTED = ('peaks', 'charge', 'onset', 'fixedE', 'ptrack', 'junction', 'capacitive',
             'integration', 'activity')

GREY = '#b8b8b8'
LINE = '#1f5fa8'      # the branch the variant works on
WIN = '#dfe9f6'       # the window it looks in
BASE = '#2e8b57'      # baselines and fits
MARK = '#c0392b'      # the result
# distinct colours for experiments / columns in the trend plot
TREND_COLORS = ['#1f77b4', '#d62728', '#2ca02c', '#9467bd', '#ff7f0e', '#17becf', '#8c564b', '#e377c2',
                '#7f7f7f', '#bcbd22']
COLORS = ['#c0392b', '#d35400', '#8e44ad', '#16a085', '#2c3e50', '#7f8c8d', '#b7950b', '#1abc9c']

# How each variant works, in a few lines (shown above the values).
EXPLAIN = {
    ('peaks', 'positions'):
        "The anodic peak is the highest current of the rising branch inside the anodic window; "
        "the cathodic peak the lowest current of the falling branch inside the cathodic window. "
        "With 'Peak at the window edge: leave blank' on, a peak exactly at an edge is blank. "
        "The windows are the peak windows of the form (empty: the main window's).",
    ('peaks', 'ratio'):
        "Ia / |Ic|: the anodic peak current over the size of the cathodic peak current, both "
        "found in their windows (the peak windows, under Peak potentials).",
    ('peaks', 'dEp'):
        "dEp = Epa - Epc: the distance between the anodic and the cathodic peak potentials, "
        "both found in their windows (the peak windows, under Peak potentials).",
    ('peaks', 'Ehalf'):
        "E1/2 = (Epa + Epc) / 2: halfway between the anodic and the cathodic peak potentials "
        "(the peak windows, under Peak potentials).",
    ('peaks', 'fwhm'):
        "Width of each peak at half its height. A straight line joining the current at the two "
        "ends of the window is subtracted; the width is measured where the curve is half way "
        "between that line and the top. Blank when the peak is not entirely inside the window "
        "(the current at a window end is above half the height).",
    ('charge', 'net'):
        "The current integrated over time over the whole cycle (right: the running sum); the "
        "value is the sum at the end of the cycle, in mA*s.",
    ('fixedE', 'targets'):
        "At each set potential, the current of the rising and of the falling branch, "
        "interpolated between the two nearest points, and their difference. Blank if the scan "
        "does not reach that potential.",
    ('ptrack', 'fixed'):
        "The anodic peak is followed by the current of the rising branch at the anodic peak "
        "potential, the cathodic peak by the current of the falling branch at the cathodic "
        "peak potential. The potentials are the same in every cycle (right: the values "
        "against cycle show how the current at that place changes).",
    ('ptrack', 'learned'):
        "Learned from the whole file: the anodic and the cathodic peak of cycle X are the "
        "alpha/gamma couple, those of the last cycle the beta/beta couple (one peak each; a "
        "median of several cycles if set). "
        "Every cycle gives the current of the rising branch at both anodic potentials "
        "and of the falling branch at both cathodic ones (dashed: alpha/gamma, dotted: "
        "beta/beta), so the shift of the current from one phase to the other can be followed.",
    ('onset', 'capline'):
        "A straight line is fitted to the rising branch in the capacitive window (no "
        "faradaic current) and extended under the rise. The onset is the first potential "
        "where the current is above that line by the set current (dashed lines), for the "
        "set number of points in a row.",
    ('junction', 'range'):
        "Inside the search range, the potential where the rising and the falling branch meet "
        "(their currents are equal), with the current of each branch there.",
    ('capacitive', 'mean'):
        "In a window below the redox peaks (no faradaic current), the mean current of the "
        "rising and of the falling branch. Half their difference is the double-layer charging "
        "current; divided by the scan rate it gives Cdl. Peak integration subtracts these means "
        "as its baseline.",
    ('onset', 'percentile'):
        "Inside the onset window, on the rising branch, the current range is I_min ... I_max. "
        "For every percentile p the threshold is I_min + p% of that range; the onset is the "
        "first potential where the current reaches it.",
    ('onset', 'ksigma'):
        "The positive curvature (d2I/dE2 > 0) is added up along the rising branch inside the "
        "window (lower plot). Its first 20% of points give a baseline (mean and spread sigma); "
        "the onset is the first potential where the sum stays above mean + k*sigma for the set "
        "number of points: where the curve starts to bend upward.",
    ('onset', 'abs'):
        "The first potential on the rising branch, inside the window, where the current "
        "reaches a fixed value (and stays there for the set number of points). Blank if the "
        "current is already above it at the start of the window, or never gets there.",
    ('onset', 'baseline'):
        "A straight line is fitted to the rising branch in the baseline window (below the "
        "redox peak) and extended. sigma is the scatter of the points around it. The onset is "
        "the first potential in the onset window where the current exceeds the line by "
        "n*sigma.",
    ('onset', 'tangent'):
        "The baseline line (fitted in the baseline window) and the tangent at the steepest "
        "point of the rising branch in the onset window; with more than 1 point for the slope, "
        "the steepest straight line fitted through that many neighbouring points (circled). "
        "The onset is where the two lines cross.",
    ('onset', 'dmax'):
        "The potential of the steepest rise (largest dI/dE) and of the sharpest bend (largest "
        "d2I/dE2) on the rising branch inside the window. Curves on the right axis, scaled to "
        "their maximum.",
    ('integration', 'cap'):
        "Charge of the anodic peak (rising branch, anodic window) and the cathodic peak "
        "(falling branch, cathodic window) above the capacitive current: the mean current of "
        "that branch in the capacitive window, a horizontal line. Shaded: the area "
        "integrated. The charge is integrated over time, so it is this area divided by the "
        "scan rate.",
    ('integration', 'lin'):
        "Charge of each peak above a straight line joining the current at the two ends of "
        "its window (a check of the main method). Shaded: the area integrated.",
    ('integration', 'none'):
        "Charge of each peak with nothing subtracted: everything between the curve and zero "
        "current in the window (a check of the main method).",
    ('activity', 'E_at_I'):
        "The lowest potential from which on the current stays at or above each set value, "
        "on the chosen sweep, over the whole scan (no window). Right: the same on a log scale, "
        "where small currents are visible.",
    ('activity', 'tafel'):
        "Right: E against log10(I) on the chosen sweep (positive currents only). A straight "
        "line is fitted in the Tafel window; its slope is the Tafel slope (mV per decade) and "
        "R^2 tells how straight that stretch is. With the overpotential columns on, the "
        "overpotential eta = E - E_eq at the set currents and the exchange current are read off "
        "that line. The window and E_eq are set separately for OER and UOR measurements (the "
        "OER and UOR tabs of the Metrics panel).",
    ('activity', 'top'):
        "The current at the highest potential reached on the rising branch: the mean of the "
        "points within two potential steps of the top. Gives a value even when the scan stops "
        "short of a fixed potential.",
}


def supported(fam_key):
    return fam_key in SUPPORTED


def _fmt(x, unit=''):
    if x is None or not np.isfinite(x):
        return 'blank'
    return f"{x:.4g}{(' ' + unit) if unit else ''}"


def _full(ax, c, title=None):
    """The whole cycle in grey, as context."""
    ax.plot(c.E, c.I, color=GREY, lw=1.0, label='whole cycle')
    ax.axhline(0, color='#888888', lw=0.5)
    ax.set_xlabel('E (V vs RHE)')
    ax.set_ylabel('I (mA)')
    if title:
        ax.set_title(title, fontsize=9)


def _branch(c, branch):
    idx = mf.forward_indices(c.E) if branch == 'fwd' else mf.backward_indices(c.E)
    return c.E[idx], c.I[idx]


def _mark_v(ax, x, color, label=None):
    if np.isfinite(x):
        ax.axvline(x, color=color, lw=1.0, ls=':', label=label)


def _ylim_around(ax, y, pad=0.15):
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]
    if y.size:
        lo, hi = float(y.min()), float(y.max())
        d = (hi - lo) or abs(hi) or 1.0
        ax.set_ylim(lo - pad * d, hi + pad * d)


def _blank(ax, color, what, why=''):
    """A legend entry for a value that came out blank, with the reason."""
    ax.plot([], [], ls='--', color=color, label=f"{what}: blank" + (f" ({why})" if why else ''))


def _why_blank(y, thr):
    """Why a first-crossing of `thr` (rising, E-sorted values y) is blank."""
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]
    if not y.size:
        return 'no points'
    if y[0] >= thr:
        return 'already above it at the start'
    if y.max() < thr:
        return 'never reached'
    return 'does not stay above it long enough'


# ---------------------------------------------------------------- onset

def _onset(fig, ctx, v, curve, values):
    c = ctx.curve(curve)
    lo, hi = mf._onset_window(ctx, v)
    key = v.key
    lines = [f"Onset window {lo:g}-{hi:g} V."]
    if key == 'ksigma':
        ax0, ax1 = fig.add_subplot(2, 2, 1), fig.add_subplot(2, 2, 2)
        ax2 = fig.add_subplot(2, 1, 2)
    else:
        ax0, ax1 = fig.add_subplot(1, 2, 1), fig.add_subplot(1, 2, 2)
        ax2 = None
    _full(ax0, c, 'Whole cycle')
    ax0.axvspan(lo, hi, color=WIN, zorder=0, label='onset window')

    # detail: the rising branch, from the baseline window (if any) to the top of the window
    bw = (list(mf.capline_window(ctx, v)) if key == 'capline'
          else v.params.get('baseline_window'))
    d_lo = min(lo, bw[0]) if bw else lo
    Ef, If = mf.forward_window(c.E, c.I, d_lo, hi)
    Ew, Iw = mf.forward_window(c.E, c.I, lo, hi)
    ax1.axvspan(lo, hi, color=WIN, zorder=0)
    ax1.plot(Ef, If, color=LINE, lw=1.4, label='rising branch')
    ax1.set_xlabel('E (V vs RHE)')
    ax1.set_ylabel('I (mA)')
    ax1.set_title('Rising branch, detail', fontsize=9)

    if key == 'percentile':
        # as onset_percentiles: the cycle up to its highest potential, in the window
        k_top = int(np.argmax(c.E))
        Ep, Ip = c.E[:k_top + 1], c.I[:k_top + 1]
        mp = (Ep >= lo) & (Ep <= hi) & np.isfinite(Ep) & np.isfinite(Ip)
        if mp.sum() >= 5:
            i0, i1 = float(np.min(Ip[mp])), float(np.max(Ip[mp]))
            ax1.axhline(i0, color='#999999', lw=0.7, ls='--')
            ax1.axhline(i1, color='#999999', lw=0.7, ls='--')
            for j, p in enumerate(v.params['percentiles']):
                thr = i0 + p / 100.0 * (i1 - i0)
                e = values.get(f'onset_{curve}_E_p{mf._ekey(p)}', np.nan)
                col = COLORS[j % len(COLORS)]
                ax1.axhline(thr, color=col, lw=0.8, ls='--')
                if np.isfinite(e):
                    ax1.plot([e], [thr], 'o', color=col, label=f'p{p:g}: {e:.3f} V')
                    _mark_v(ax0, e, col)
                else:
                    _blank(ax1, col, f'p{p:g}')
            lines.append(f"I_min {i0:.4g} mA, I_max {i1:.4g} mA in the window.")

    elif key == 'abs':
        ax1.set_yscale('symlog', linthresh=max(min(v.params['thresholds_mA']) / 5, 1e-6))
        for j, x in enumerate(v.params['thresholds_mA']):
            e = values.get(f'onset_abs{mf._ekey(x)}mA_{curve}', np.nan)
            col = COLORS[j % len(COLORS)]
            ax1.axhline(x, color=col, lw=0.8, ls='--')
            if np.isfinite(e):
                ax1.plot([e], [x], 'o', color=col, label=f'{x:g} mA: {e:.3f} V')
                _mark_v(ax0, e, col)
            else:
                _blank(ax1, col, f'{x:g} mA', _why_blank(Iw, x))
        if Iw.size:
            lines.append(f"Current at the start of the window: {Iw[0]:.4g} mA "
                         f"(symmetric log scale on the right).")

    elif key in ('baseline', 'tangent'):
        a, b, sd, n = mf._baseline(ctx, curve, bw)
        ax1.axvspan(bw[0], bw[1], color='#e3f1e8', zorder=0, label='baseline window')
        ax0.axvspan(bw[0], bw[1], color='#e3f1e8', zorder=0)
        if np.isfinite(a):
            xs = np.array([d_lo, hi])
            ax1.plot(xs, a * xs + b, color=BASE, lw=1.2, label='baseline line')
            lines.append(f"Baseline: I = {a:.4g}*E + {b:.4g} mA from {n} points, "
                         f"sigma {sd:.3g} mA.")
        else:
            lines.append("Baseline: too few points in the baseline window.")
        if key == 'baseline' and np.isfinite(a):
            for j, k in enumerate(v.params['n_sigmas']):
                col = COLORS[j % len(COLORS)]
                xs = np.array([lo, hi])
                ax1.plot(xs, a * xs + b + k * sd, color=col, lw=0.8, ls='--')
                e = values.get(f'onset_base{mf._ekey(k)}sd_{curve}', np.nan)
                if np.isfinite(e):
                    ax1.plot([e], [a * e + b + k * sd], 'o', color=col,
                             label=f'{k:g} sigma: {e:.3f} V')
                    _mark_v(ax0, e, col)
                else:
                    _blank(ax1, col, f'{k:g} sigma',
                           _why_blank(Iw - (a * Ew + b), k * sd) if Ew.size else '')
        if key == 'tangent':
            # the rising branch above the window, up to the vertex, for perspective
            Er, Ir = mf.forward_window(c.E, c.I, hi, np.inf)
            if Er.size > 1:
                ax1.plot(Er, Ir, color='#aaaaaa', lw=1.2, label='rest of the rising branch')
                If = np.concatenate([If, Ir])
        if key == 'tangent' and np.isfinite(a) and Ew.size >= 5:
            Is = ctx.smooth_derivatives(Iw) if ctx.smooth_derivatives else Iw
            npts = int(v.params.get('fit_points') or 1)
            s, Es, Ys, (e0, e1) = mf.steepest_line(Ew, Is, npts)
            if np.isfinite(s):
                e = values.get(f'onset_tangent_{curve}', np.nan)
                x0 = e if np.isfinite(e) else lo
                xs = np.array([min(x0, Es) - 0.01, min(hi, max(Es + 0.03, e1 + 0.01))])
                ax1.plot(xs, Ys + s * (xs - Es), color='#8e44ad', lw=1.2,
                         label=('tangent at steepest point' if npts == 1 else
                                f'steepest line through {npts} points'))
                if npts > 1:
                    m = (Ew >= e0) & (Ew <= e1)
                    ax1.plot(Ew[m], Is[m], 'o', color='#8e44ad', ms=4, mfc='none')
                    lines.append(f"Steepest stretch {e0:.3f}-{e1:.3f} V ({npts} points), "
                                 f"slope {s:.4g} mA/V.")
                else:
                    lines.append(f"Steepest point {Es:.3f} V, slope {s:.4g} mA/V.")
                ax1.plot([Es], [Ys], 's', color='#8e44ad')
                if np.isfinite(e):
                    ax1.plot([e], [a * e + b], 'o', color=MARK, label=f'onset {e:.3f} V')
                    _mark_v(ax0, e, MARK)
                else:
                    lines.append("Blank: the tangent is not steeper than the baseline, or the "
                                 "lines cross above the steepest point.")
        _ylim_around(ax1, If)

    elif key == 'capline':
        a, b, sd, n = mf._baseline(ctx, curve, tuple(bw))
        ax1.axvspan(bw[0], bw[1], color='#e3f1e8', zorder=0, label='capacitive window')
        ax0.axvspan(bw[0], bw[1], color='#e3f1e8', zorder=0)
        if np.isfinite(a):
            xs = np.array([d_lo, hi])
            ax1.plot(xs, a * xs + b, color=BASE, lw=1.2, label='capacitive line')
            lines.append(f"Capacitive line: I = {a:.4g}*E + {b:.4g} mA from {n} points.")
            for j, x in enumerate(v.params['thresholds_mA']):
                col = COLORS[j % len(COLORS)]
                xs2 = np.array([lo, hi])
                ax1.plot(xs2, a * xs2 + b + x, color=col, lw=0.8, ls='--')
                e = values.get(f'onset_cap{mf._ekey(x)}mA_{curve}', np.nan)
                if np.isfinite(e):
                    ax1.plot([e], [a * e + b + x], 'o', color=col,
                             label=f'+{x:g} mA: {e:.3f} V')
                    _mark_v(ax0, e, col)
                else:
                    _blank(ax1, col, f'+{x:g} mA',
                           _why_blank(Iw - (a * Ew + b), x) if Ew.size else '')
        else:
            lines.append("Capacitive line: too few points in the capacitive window.")
        xmax = max([float(x) for x in v.params['thresholds_mA']] or [0])
        if np.isfinite(a) and xmax > 0:
            # zoomed on the line and the thresholds: the rise leaves through the top
            yl = a * np.array([d_lo, hi]) + b
            ax1.set_ylim(float(yl.min()) - 3 * xmax, float(yl.max()) + 6 * xmax)
            lines.append("Right: zoomed on the line and the thresholds (zoom out with the "
                         "toolbar to see the whole rise).")
        else:
            _ylim_around(ax1, If)

    elif key == 'dmax':
        if Ew.size >= 5:
            Is = ctx.smooth_derivatives(Iw) if ctx.smooth_derivatives else Iw
            d1 = mf.safe_gradient(Is, Ew)
            d2 = mf.safe_gradient(d1, Ew)
            axr = ax1.twinx()
            for y, col, lab in ((d1, '#d35400', 'dI/dE'), (d2, '#8e44ad', 'd2I/dE2')):
                mx = np.nanmax(np.abs(y)) if np.any(np.isfinite(y)) else 0
                if mx > 0:
                    axr.plot(Ew, y / mx, color=col, lw=0.9, label=f'{lab} (scaled)')
            axr.set_ylabel('scaled derivative')
            axr.legend(fontsize=7, loc='lower right')
        for name, col in ((f'onset_dImax_{curve}', '#d35400'), (f'onset_d2Imax_{curve}', '#8e44ad')):
            e = values.get(name, np.nan)
            if np.isfinite(e):
                ax1.axvline(e, color=col, lw=1.0, ls=':', label=f'{name.split("_")[1]}: {e:.3f} V')
                _mark_v(ax0, e, col)

    elif key == 'ksigma':
        tr = mf.k_sigma_trace(c.E, c.I, lo, hi, True, ctx.smooth_derivatives)
        if tr is None:
            lines.append("Fewer than 10 points in the window: nothing to compute.")
        else:
            Ek, integ, n0, mu, sd = tr
            ax2.plot(Ek, integ, color=LINE, lw=1.3, label='sum of positive curvature')
            ax2.axvspan(Ek[0], Ek[n0 - 1], color='#e3f1e8', zorder=0, label='baseline (first 20%)')
            for j, k in enumerate(v.params['ks']):
                col = COLORS[j % len(COLORS)]
                ax2.axhline(mu + k * sd, color=col, lw=0.7, ls='--')
                e = values.get(f'onset_{curve}_E_k{mf._ekey(k)}', np.nan)
                if np.isfinite(e):
                    ax2.plot([e], [np.interp(e, Ek, integ)], 'o', color=col, label=f'k={k:g}: {e:.3f} V')
                    ax1.axvline(e, color=col, lw=0.8, ls=':')
                    _mark_v(ax0, e, col)
                else:
                    _blank(ax2, col, f'k={k:g}', 'the sum never stays above it')
            ax2.set_xlabel('E (V vs RHE)')
            ax2.set_ylabel('cumulative d2I/dE2 > 0')
            ax2.legend(fontsize=7, loc='upper left', ncol=2)
            lines.append(f"Baseline of the sum: mean {mu:.3g}, sigma {sd:.3g} "
                         f"({n0} points); {mf._min_run(ctx, v)} points in a row.")

    if key in ('abs', 'baseline'):
        lines.append(f"Points in a row above the threshold: {mf._min_run(ctx, v)}.")
    ax1.legend(fontsize=7, loc='upper left')
    ax0.legend(fontsize=7, loc='upper left')
    return lines


# ---------------------------------------------------------------- integration

def _integration(fig, ctx, v, curve, values):
    c = ctx.curve(curve)
    a_lo, a_hi = v.params.get('an_window') or ctx.an_window
    c_lo, c_hi = v.params.get('cath_window') or ctx.cath_window
    kind = mf._INTEG_BASELINE[v.key]
    ax = fig.add_subplot(1, 1, 1)
    _full(ax, c, None)
    lines = [f"Anodic window {a_lo:g}-{a_hi:g} V (rising branch), "
             f"cathodic window {c_lo:g}-{c_hi:g} V (falling branch)."]
    i_f = i_b = np.nan
    if kind == 'const':
        cw = tuple(v.params.get('cap_window') or ctx.cap_window)
        i_f, i_b = ctx.capacitive(curve, cw)
        ax.axvspan(cw[0], cw[1], color='#e3f1e8', zorder=0, label='capacitive window')
        lines.append(f"Capacitive window {cw[0]:g}-{cw[1]:g} V: mean current "
                     f"{_fmt(i_f, 'mA')} rising, {_fmt(i_b, 'mA')} falling.")
    for br, lo, hi, base_val, col, name in (('fwd', a_lo, a_hi, i_f, '#c0392b', 'Qa'),
                                             ('bwd', c_lo, c_hi, i_b, '#1f5fa8', 'Qc')):
        ax.axvspan(lo, hi, color=WIN, alpha=0.6, zorder=0)
        segs = mf.branch_segments(c.E, br, lo, hi)
        if not segs:
            continue
        idx = np.concatenate(segs)
        if kind == 'const':
            if not np.isfinite(base_val):
                continue
            base = lambda e, bv=base_val: np.full_like(e, bv)
        elif kind == 'linear':
            i_lo, i_hi = idx[np.argmin(c.E[idx])], idx[np.argmax(c.E[idx])]
            e0, e1, y0, y1 = c.E[i_lo], c.E[i_hi], c.I[i_lo], c.I[i_hi]
            if not e1 > e0:
                continue
            base = lambda e, e0=e0, e1=e1, y0=y0, y1=y1: y0 + (y1 - y0) * (e - e0) / (e1 - e0)
        else:
            base = lambda e: np.zeros_like(e)
        for s in segs:
            ax.plot(c.E[s], c.I[s], color=col, lw=1.5)
            ax.plot(c.E[s], base(c.E[s]), color=BASE, lw=1.2)
            ax.fill_between(c.E[s], c.I[s], base(c.E[s]), color=col, alpha=0.25)
        ax.plot([], [], color=col, lw=6, alpha=0.3,
                label=f"{name} = {_fmt(values.get(f'{name}_{v.key}_{curve}'), 'mA*s')}")
    ax.plot([], [], color=BASE, lw=1.2, label='baseline')
    ax.legend(fontsize=8, loc='upper left')
    sr = ctx.scan_rate()
    lines.append(f"Scan rate {sr * 1000:.3g} mV/s." if np.isfinite(sr) else "Scan rate unknown.")
    return lines


# ---------------------------------------------------------------- activity

def _activity(fig, ctx, v, curve, values):
    c = ctx.curve(curve)
    ax0, ax1 = fig.add_subplot(1, 2, 1), fig.add_subplot(1, 2, 2)
    _full(ax0, c, 'Whole cycle')
    lines = []
    if v.key == 'E_at_I':
        br = v.params.get('branch') or 'forward'
        Eb, Ib = mf.branch_window(c.E, c.I, float(np.nanmin(c.E)), float(np.nanmax(c.E)), br)
        ax0.plot(Eb, Ib, color=LINE, lw=1.3, label=f'{br} sweep')
        pos = Ib > 0
        ax1.semilogy(Eb[pos], Ib[pos], color=LINE, lw=1.3)
        ax1.set_xlabel('E (V vs RHE)')
        ax1.set_ylabel('I (mA), log scale')
        ax1.set_title(f'{br} sweep, positive currents', fontsize=9)
        for j, x in enumerate(v.params['currents_mA']):
            col = COLORS[j % len(COLORS)]
            e = values.get(f'act_E_at_{mf._ekey(x)}mA_{mf._br(v)}_{curve}', np.nan)
            ax1.axhline(x, color=col, lw=0.8, ls='--')
            if np.isfinite(e):
                ax1.plot([e], [x], 'o', color=col, label=f'{x:g} mA: {e:.3f} V')
                _mark_v(ax0, e, col)
            else:
                _blank(ax1, col, f'{x:g} mA', _why_blank(Ib, x))
        lines.append(f"Points in a row: {mf._min_run(ctx, v)}.")
    elif v.key == 'tafel':
        br = v.params.get('branch') or 'backward'
        win = tuple(v.params['window'])
        Eb, Ib = mf.branch_window(c.E, c.I, float(np.nanmin(c.E)), float(np.nanmax(c.E)), br)
        ax0.plot(Eb, Ib, color=LINE, lw=1.3, label=f'{br} sweep')
        ax0.axvspan(win[0], win[1], color=WIN, zorder=0, label='Tafel window')
        pos = Ib > 0
        x, y = np.log10(Ib[pos]), Eb[pos]
        ax1.plot(x, y, '.', color=GREY, ms=3)
        m = (y >= win[0]) & (y <= win[1])
        ax1.plot(x[m], y[m], '.', color=LINE, ms=4, label='points in the window')
        slope = values.get(f'act_tafel_{mf._br(v)}_mVdec_{curve}', np.nan)
        r2 = values.get(f'act_tafel_{mf._br(v)}_R2_{curve}', np.nan)
        if np.isfinite(slope) and m.sum() >= 2:
            bb, aa = np.polyfit(x[m], y[m], 1)
            xs = np.array([x[m].min(), x[m].max()])
            ax1.plot(xs, aa + bb * xs, color=MARK, lw=1.5,
                     label=f'{slope:.0f} mV/dec, R2 {r2:.3f}')
        elif not np.isfinite(slope):
            in_win = (Eb >= win[0]) & (Eb <= win[1])
            lines.append(f"Blank: {int(m.sum())} point(s) with positive current in the window "
                         f"on this sweep ({int(in_win.sum())} in all); at least 5 are needed. "
                         f"Try the other sweep or another window.")
        ax1.axhspan(win[0], win[1], color=WIN, zorder=0)
        if v.params.get('overpotential'):
            e_eq = float(v.params.get('E_eq', 1.23))
            aa, bb = mf.tafel_line(c.E, c.I, *win, branch=br)
            xs_eta = [float(x) for x in v.params.get('eta_currents_mA') or [] if float(x) > 0]
            if np.isfinite(aa) and np.isfinite(bb):
                lx = [np.log10(x) for x in xs_eta]
                span = [min([x[m].min()] + lx), max([x[m].max()] + lx)] if m.any() else lx
                if span:
                    xx = np.array(span)
                    ax1.plot(xx, aa + bb * xx, color=MARK, lw=0.9, ls='--')
                for j, xi in enumerate(xs_eta):
                    col = COLORS[(j + 1) % len(COLORS)]
                    eta = values.get(f'act_tafel_{mf._br(v)}_eta_{mf._ekey(xi)}mA_mV_{curve}',
                                     np.nan)
                    if np.isfinite(eta):
                        ax1.plot([np.log10(xi)], [e_eq + eta / 1000.0], 'o', color=col,
                                 label=f'eta at {xi:g} mA: {eta:.0f} mV')
                li0 = values.get(f'act_tafel_{mf._br(v)}_log_i0_{curve}', np.nan)
                lines.append(f"E_eq {e_eq:g} V: overpotential eta = E - E_eq (right axis), "
                             f"read off the line; exchange current log10(i0 / mA) = "
                             f"{_fmt(li0)} (where the line reaches E_eq, far below the data: "
                             f"an extrapolation).")
            sec = ax1.secondary_yaxis('right', functions=(lambda E, q=e_eq: (E - q) * 1000.0,
                                                          lambda h, q=e_eq: q + h / 1000.0))
            sec.set_ylabel('eta (mV)')
        ax1.set_xlabel('log10(I / mA)')
        ax1.set_ylabel('E (V vs RHE)')
        ax1.set_title(f'Tafel plot, {br} sweep', fontsize=9)
        lines.append(f"Tafel window {win[0]:g}-{win[1]:g} V; {int(m.sum())} points in it.")
    elif v.key == 'top':
        Ef, If = _branch(c, 'fwd')
        ax0.plot(Ef, If, color=LINE, lw=1.3, label='rising branch')
        i_top = values.get(f'act_I_top_{curve}', np.nan)
        e_top = values.get(f'act_E_top_{curve}', np.nan)
        ok = np.isfinite(Ef) & np.isfinite(If)
        Ef, If = Ef[ok], If[ok]
        if Ef.size > 2 and np.isfinite(e_top):
            step = np.median(np.abs(np.diff(Ef))) or 1e-3
            m = Ef >= e_top - 2.0 * step
            near = Ef >= e_top - 0.08
            ax1.plot(Ef[near], If[near], '.-', color=LINE, ms=3, lw=0.8)
            ax1.plot(Ef[m], If[m], 'o', color=MARK, ms=5, label=f'{int(m.sum())} points averaged')
            ax1.axhline(i_top, color=MARK, lw=0.8, ls='--', label=f'I_top {i_top:.4g} mA')
            ax0.plot([e_top], [i_top], 'o', color=MARK)
            lines.append(f"Top of the scan {e_top:.3f} V, potential step {step * 1000:.2g} mV.")
        ax1.set_xlabel('E (V vs RHE)')
        ax1.set_ylabel('I (mA)')
        ax1.set_title('Top of the rising branch', fontsize=9)
    ax0.legend(fontsize=7, loc='upper left')
    if ax1.get_legend_handles_labels()[0]:
        ax1.legend(fontsize=7, loc='upper left')
    return lines


# ---------------------------------------------------------------- peaks

def _peak_windows(ax, ctx):
    a_lo, a_hi = ctx.an_window
    c_lo, c_hi = ctx.cath_window
    ax.axvspan(a_lo, a_hi, color='#f3c9c3', alpha=0.45, zorder=0, label='anodic window')
    ax.axvspan(c_lo, c_hi, color='#b9cfee', alpha=0.45, zorder=0, label='cathodic window')


def _peaks(fig, ctx, v, curve, values):
    c = ctx.curve(curve)
    ax = fig.add_subplot(1, 1, 1)
    _full(ax, c, None)
    _peak_windows(ax, ctx)
    a_lo, a_hi = ctx.an_window
    c_lo, c_hi = ctx.cath_window
    Ea, Ia = mf.branch_window(c.E, c.I, a_lo, a_hi, 'forward')
    Ec, Ic = mf.branch_window(c.E, c.I, c_lo, c_hi, 'backward')
    ax.plot(Ea, Ia, color='#c0392b', lw=1.5)
    ax.plot(Ec, Ic, color=LINE, lw=1.5)
    aE, aI, cE, cI = ctx.peaks(curve)
    lines = [f"Anodic window {a_lo:g}-{a_hi:g} V (rising branch), cathodic window "
             f"{c_lo:g}-{c_hi:g} V (falling branch)."]
    if np.isfinite(aE):
        ax.plot([aE], [aI], 'o', color='#c0392b', ms=7, label=f'anodic {aE:.3f} V, {aI:.4g} mA')
    else:
        _blank(ax, '#c0392b', 'anodic peak')
    if np.isfinite(cE):
        ax.plot([cE], [cI], 'o', color=LINE, ms=7, label=f'cathodic {cE:.3f} V, {cI:.4g} mA')
    else:
        _blank(ax, LINE, 'cathodic peak')
    both = np.isfinite(aE) and np.isfinite(cE)
    if v.key == 'ratio' and both:
        ax.axhline(aI, color='#c0392b', lw=0.8, ls='--')
        ax.axhline(cI, color=LINE, lw=0.8, ls='--')
        ax.plot([], [], ' ', label=f"Ia/|Ic| = {_fmt(values.get(f'I_ratio_{curve}'))}")
    if v.key == 'dEp' and both:
        y = 0.0
        ax.annotate('', xy=(aE, y), xytext=(cE, y),
                    arrowprops=dict(arrowstyle='<->', color=MARK, lw=1.4))
        _mark_v(ax, aE, '#c0392b')
        _mark_v(ax, cE, LINE)
        ax.plot([], [], ' ', label=f"dEp = {_fmt(values.get(f'dEp_{curve}'), 'V')}")
    if v.key == 'Ehalf' and both:
        e = values.get(f'Ehalf_{curve}', np.nan)
        _mark_v(ax, e, MARK, label=f'E1/2 = {_fmt(e, "V")}')
    if v.key == 'fwhm':
        for br, lo, hi, kind, col, name in (('fwd', a_lo, a_hi, 'anodic', '#c0392b', 'an'),
                                             ('bwd', c_lo, c_hi, 'cathodic', LINE, 'cath')):
            r = mf.peak_fwhm_parts(c.E, c.I, br, lo, hi, kind)
            w = values.get(f'FWHM_{name}_{curve}', np.nan)
            if 'E' in r:
                ax.plot(r['E'], r['base'], color=BASE, lw=1.0)
                sgn = 1 if kind == 'anodic' else -1
                if np.isfinite(r['left']) and np.isfinite(r['right']):
                    bl = np.interp([r['left'], r['right']], r['E'], r['base'])
                    ax.plot([r['left'], r['right']], bl + sgn * r['half'], color=col, lw=2.0,
                            label=f'FWHM {name} = {_fmt(w, "V")}')
                else:
                    _blank(ax, col, f'FWHM {name}', 'half height not reached on both sides')
            else:
                _blank(ax, col, f'FWHM {name}', 'the peak is not entirely inside the window')
        ax.plot([], [], color=BASE, lw=1.0, label='baseline (window ends)')
    if ctx.peak_edge_blank:
        lines.append("A peak exactly at a window edge is left blank.")
    ax.legend(fontsize=8, loc='upper left')
    return lines


# ---------------------------------------------------------------- charge

def _charge(fig, ctx, v, curve, values):
    c = ctx.curve(curve)
    ax0, ax1 = fig.add_subplot(1, 2, 1), fig.add_subplot(1, 2, 2)
    _full(ax0, c, 'Whole cycle')
    Q = mf.integrate_Q(c.I, c.t)
    tt = np.asarray(c.t, dtype=float) - float(c.t[0]) if len(c.t) else np.array([])
    ax1.plot(tt, Q, color=LINE, lw=1.3, label='running sum of I dt')
    q = values.get(f'Q_end_{curve}', np.nan)
    if len(Q):
        ax1.plot([tt[-1]], [Q[-1]], 'o', color=MARK, label=f'Q_end = {_fmt(q, "mA*s")}')
    ax1.axhline(0, color='#888888', lw=0.5)
    ax1.set_xlabel('time in the cycle (s)')
    ax1.set_ylabel('charge (mA*s)')
    ax1.set_title('Charge over the cycle', fontsize=9)
    ax1.legend(fontsize=8, loc='upper left')
    return [f"{len(Q)} points over {tt[-1]:.4g} s." if len(Q) else "No points."]


# ---------------------------------------------------------------- fixed potentials

def _fixedE(fig, ctx, v, curve, values):
    c = ctx.curve(curve)
    ax = fig.add_subplot(1, 1, 1)
    _full(ax, c, None)
    Ef, If = _branch(c, 'fwd')
    Eb, Ib = _branch(c, 'bwd')
    ax.plot(Ef, If, color='#c0392b', lw=1.2, label='rising branch')
    ax.plot(Eb, Ib, color=LINE, lw=1.2, label='falling branch')
    lines = []
    for j, Et in enumerate(v.params['targets']):
        k = mf._ekey(Et)
        i_f = values.get(f'{curve}_I_fwd_{k}', np.nan)
        i_b = values.get(f'{curve}_I_bwd_{k}', np.nan)
        d = values.get(f'{curve}_I_for_back_{k}', np.nan)
        col = COLORS[j % len(COLORS)]
        ax.axvline(Et, color=col, lw=0.9, ls='--')
        if np.isfinite(i_f):
            ax.plot([Et], [i_f], 'o', color='#c0392b', ms=6)
        if np.isfinite(i_b):
            ax.plot([Et], [i_b], 's', color=LINE, ms=6)
        ax.plot([], [], color=col, ls='--',
                label=f'{Et:g} V: fwd {_fmt(i_f)}, bwd {_fmt(i_b)}, diff {_fmt(d)} mA')
        if not np.isfinite(i_f) and not np.isfinite(i_b):
            lines.append(f"{Et:g} V: blank, the scan reaches "
                         f"{np.nanmin(c.E):.3f}-{np.nanmax(c.E):.3f} V.")
    ax.legend(fontsize=8, loc='upper left')
    return lines


# ---------------------------------------------------------------- peak tracking

def _ptrack_learned(fig, ctx, v, curve, values):
    c = ctx.curve(curve)
    ax = fig.add_subplot(1, 1, 1)
    _full(ax, c, None)
    Ef, If = _branch(c, 'fwd')
    Eb, Ib = _branch(c, 'bwd')
    ax.plot(Ef, If, color='#c0392b', lw=1.2, label='rising branch')
    ax.plot(Eb, Ib, color=LINE, lw=1.2, label='falling branch')
    lr = (ctx.learned.get('ptrack') or {}).get(curve) or {}
    lines = []
    if not lr:
        lines.append("Nothing learned for this file (no peaks around cycle X or at the end).")
    for ph, ls, name in (('ag', '--', 'alpha/gamma'), ('bb', ':', 'beta/beta')):
        for pk, what, col, mk in (('an', 'Ia', '#c0392b', 'o'), ('cat', 'Ic', LINE, 's')):
            Et = values.get(f'track_E_{pk}_{ph}_{curve}', np.nan)
            val = values.get(f'track_{what}_{ph}_{curve}', np.nan)
            if np.isfinite(Et):
                ax.axvline(Et, color=col, lw=1.0, ls=ls)
                if np.isfinite(val):
                    ax.plot([Et], [val], mk, color=col, ms=7,
                            mfc=col if ph == 'ag' else 'white', mew=1.5)
            ax.plot([], [], color=col, ls=ls,
                    label=f'{what} {name} at {_fmt(Et, "V")}: {_fmt(val, "mA")}')
    used = lr.get('used') or {}

    def span(cyc):
        cyc = sorted(cyc or [])
        return (f"cycles {cyc[0]}-{cyc[-1]}" if len(cyc) > 1 else
                f"cycle {cyc[0]}" if cyc else "no cycle with this peak")
    for ph, name in (('ag', 'alpha/gamma'), ('bb', 'beta/beta')):
        lines.append(f"{name}: Epa {_fmt(lr.get('an_' + ph), 'V')} from "
                     f"{span(used.get('an_' + ph))}, Epc {_fmt(lr.get('cat_' + ph), 'V')} from "
                     f"{span(used.get('cat_' + ph))} (Peaks windows).")
    ag = set(used.get('an_ag', []) + used.get('cat_ag', []))
    bb = set(used.get('an_bb', []) + used.get('cat_bb', []))
    if ag & bb:
        lines.append("The file ends at cycle X: the alpha/gamma and beta/beta potentials come "
                     "from the same cycle.")
    ax.legend(fontsize=8, loc='upper left')
    return lines


def _ptrack(fig, ctx, v, curve, values):
    if v.key == 'learned':
        return _ptrack_learned(fig, ctx, v, curve, values)
    c = ctx.curve(curve)
    ax = fig.add_subplot(1, 1, 1)
    _full(ax, c, None)
    Ef, If = _branch(c, 'fwd')
    Eb, Ib = _branch(c, 'bwd')
    ax.plot(Ef, If, color='#c0392b', lw=1.2, label='rising branch')
    ax.plot(Eb, Ib, color=LINE, lw=1.2, label='falling branch')
    lines = []
    for name, col, mk, what in (('E_anodic', '#c0392b', 'o', 'Ia'), ('E_cathodic', LINE, 's', 'Ic')):
        Et = float(v.params[name])
        val = values.get(f'track_{what}_{curve}', np.nan)
        ax.axvline(Et, color=col, lw=0.9, ls='--')
        if np.isfinite(val):
            ax.plot([Et], [val], mk, color=col, ms=7)
        ax.plot([], [], color=col, ls='--', label=f'{what} at {Et:g} V: {_fmt(val, "mA")}')
        if not np.isfinite(val):
            lines.append(f"{what}: blank, the scan reaches {np.nanmin(c.E):.3f}-"
                         f"{np.nanmax(c.E):.3f} V.")
    aE, _, cE, _ = ctx.peaks(curve)
    if np.isfinite(aE) or np.isfinite(cE):
        lines.append(f"In this cycle the peak search finds Epa {_fmt(aE, 'V')}, "
                     f"Epc {_fmt(cE, 'V')}.")
    ax.legend(fontsize=8, loc='upper left')
    return lines


# ---------------------------------------------------------------- junction

def _junction(fig, ctx, v, curve, values):
    c = ctx.curve(curve)
    lo, hi = v.params.get('range') or ctx.junction_range
    ax0, ax1 = fig.add_subplot(1, 2, 1), fig.add_subplot(1, 2, 2)
    _full(ax0, c, 'Whole cycle')
    ax0.axvspan(lo, hi, color=WIN, zorder=0, label='search range')
    pad = max(0.02, (hi - lo) * 0.5)
    Ef, If = mf.branch_window(c.E, c.I, lo - pad, hi + pad, 'forward')
    Eb, Ib = mf.branch_window(c.E, c.I, lo - pad, hi + pad, 'backward')
    ax1.axvspan(lo, hi, color=WIN, zorder=0)
    ax1.plot(Ef, If, color='#c0392b', lw=1.4, label='rising branch')
    ax1.plot(Eb, Ib, color=LINE, lw=1.4, label='falling branch')
    e = values.get(f'{curve}_junction_E', np.nan)
    i_f = values.get(f'{curve}_junction_I_fwd', np.nan)
    i_b = values.get(f'{curve}_junction_I_bwd', np.nan)
    if np.isfinite(e):
        ax1.plot([e], [i_f], 'o', color=MARK, ms=7, label=f'junction {e:.3f} V')
        _mark_v(ax0, e, MARK)
    else:
        _blank(ax1, MARK, 'junction', 'the branches do not meet in the range')
    ax1.set_xlabel('E (V vs RHE)')
    ax1.set_ylabel('I (mA)')
    ax1.set_title('Search range, detail', fontsize=9)
    _ylim_around(ax1, np.concatenate([If, Ib]) if If.size + Ib.size else [0])
    ax0.legend(fontsize=7, loc='upper left')
    ax1.legend(fontsize=7, loc='upper left')
    return [f"Search range {lo:g}-{hi:g} V; currents there: rising {_fmt(i_f, 'mA')}, "
            f"falling {_fmt(i_b, 'mA')}."]


# ---------------------------------------------------------------- capacitive

def _capacitive(fig, ctx, v, curve, values):
    c = ctx.curve(curve)
    lo, hi = v.params.get('window') or ctx.cap_window
    ax0, ax1 = fig.add_subplot(1, 2, 1), fig.add_subplot(1, 2, 2)
    _full(ax0, c, 'Whole cycle')
    ax0.axvspan(lo, hi, color='#e3f1e8', zorder=0, label='capacitive window')
    pad = max(0.03, (hi - lo))
    ax1.axvspan(lo, hi, color='#e3f1e8', zorder=0)
    Ef, If = mf.branch_window(c.E, c.I, lo - pad, hi + pad, 'forward')
    Eb, Ib = mf.branch_window(c.E, c.I, lo - pad, hi + pad, 'backward')
    ax1.plot(Ef, If, color='#c0392b', lw=1.2, label='rising branch')
    ax1.plot(Eb, Ib, color=LINE, lw=1.2, label='falling branch')
    i_f = values.get(f'cap_Ifwd_{curve}', np.nan)
    i_b = values.get(f'cap_Ibwd_{curve}', np.nan)
    half = values.get(f'cap_Ihalf_{curve}', np.nan)
    cdl = values.get(f'cap_Cdl_mF_{curve}', np.nan)
    for y, col, name in ((i_f, '#c0392b', 'mean rising'), (i_b, LINE, 'mean falling')):
        if np.isfinite(y):
            ax1.plot([lo, hi], [y, y], color=col, lw=2.2, label=f'{name} {y:.4g} mA')
    if np.isfinite(i_f) and np.isfinite(i_b):
        xm = (lo + hi) / 2
        ax1.annotate('', xy=(xm, i_f), xytext=(xm, i_b),
                     arrowprops=dict(arrowstyle='<->', color=BASE, lw=1.2))
        ax1.plot([], [], color=BASE, label=f'half difference {_fmt(half, "mA")}')
    ax1.set_xlabel('E (V vs RHE)')
    ax1.set_ylabel('I (mA)')
    ax1.set_title('Capacitive window, detail', fontsize=9)
    _ylim_around(ax1, np.concatenate([If, Ib]) if If.size + Ib.size else [0], pad=0.4)
    ax0.legend(fontsize=7, loc='upper left')
    ax1.legend(fontsize=7, loc='upper left')
    sr = ctx.scan_rate()
    return [f"Window {lo:g}-{hi:g} V. Scan rate {sr * 1000:.3g} mV/s; Cdl = half difference / "
            f"scan rate = {_fmt(cdl, 'mF')}." if np.isfinite(sr) else "Scan rate unknown: no Cdl."]


_DRAW = {'peaks': _peaks, 'charge': _charge, 'onset': _onset, 'fixedE': _fixedE,
         'ptrack': _ptrack,
         'junction': _junction, 'capacitive': _capacitive, 'integration': _integration,
         'activity': _activity}


# ---------------------------------------------------------------- fit of a variant to an experiment

NOISE_FULL = 0.4   # median cycle-to-cycle step / (p90 - p10) of independent random values


def fit_score(values, flagged):
    """How well a variant works on one experiment, from its values on a
    spread of cycles. values: {column: [value per cycle, in cycle order]};
    flagged: [True per cycle with a quality warning on these columns].

    filled: share of the values that are not blank.
    warn:   share of the cycles with a warning.
    noise:  how jumpy the values are from cycle to cycle, against their
            overall spread: median |step| / (p90 - p10), divided by what
            pure random values give (about 0.4), capped at 1. A smooth
            trend gives ~0.1 or less; 1 means it looks like noise. NaN with
            fewer than 5 values in every column.
    fit = 100 * filled * (1 - warn/2) * (1 - noise/2): 100 = always filled,
    no warnings, smooth; a value that is always blank scores 0."""
    arr = [np.asarray(v, dtype=float) for v in values.values()]
    n = sum(a.size for a in arr)
    if not n:
        return dict(fit=np.nan, filled=np.nan, warn=np.nan, noise=np.nan, n=0)
    filled = sum(int(np.isfinite(a).sum()) for a in arr) / n
    warn = float(np.mean(flagged)) if len(flagged) else 0.0
    noises = []
    for a in arr:
        y = a[np.isfinite(a)]
        if y.size >= 5:
            spread = float(np.percentile(y, 90) - np.percentile(y, 10))
            step = float(np.median(np.abs(np.diff(y))))
            noises.append(min(1.0, step / spread / NOISE_FULL) if spread > 0 else 0.0)
    noise = float(np.mean(noises)) if noises else np.nan
    fit = 100.0 * filled * (1 - warn / 2) * (1 - (noise if np.isfinite(noise) else 0.0) / 2)
    return dict(fit=fit, filled=filled, warn=warn, noise=noise, n=max(len(a) for a in arr))


# ---------------------------------------------------------------- values vs cycle

def _right_axis(col):
    """Columns drawn on the right axis of the trend plot: a different
    quantity from the variant's main one (a ratio, R^2, a potential next to
    a current)."""
    return (col.startswith(('QcQa_', 'act_E_top_', 'I_ratio_', 'cap_Cdl_')) or '_R2_' in col
            or '_log_i0_' in col or ('_eta_' in col and col.startswith('act_tafel_'))
            or '_junction_E' in col or col.startswith(('anodic_E_', 'cathodic_E_')))


def _unit(col):
    if (col.startswith(('onset_', 'act_E_', 'anodic_E_', 'cathodic_E_', 'Ehalf_'))
            or '_junction_E' in col):
        return 'V vs RHE'
    if col.startswith(('dEp_', 'FWHM_')):
        return 'V'
    if col.startswith(('anodic_I_', 'cathodic_I_', 'cap_I')) or '_I_' in col[:10] \
            or '_junction_I' in col:
        return 'mA'
    if col.startswith('Q_end_'):
        return 'mA*s'
    if col.startswith('cap_Cdl_'):
        return 'mF'
    if col.startswith('I_ratio_'):
        return ''
    if col.startswith(('Qa_', 'Qc_')):
        return 'mA*s'
    if col.startswith('QcQa_') or '_R2_' in col:
        return ''
    if '_mVdec_' in col:
        return 'mV/decade'
    if col.startswith('act_tafel_') and '_eta_' in col:
        return 'mV (eta)'
    if col.startswith('act_I_'):
        return 'mA'
    return ''


def draw_trend(fig, series, current=None, title=''):
    """Values against cycle number. series: list of dicts with 'label',
    'col' (the column, for its unit and axis), 'x' (cycles) and 'y'
    (values), and optionally 'current': True for the experiment drawn on the
    left. current: that experiment's cycle, marked with a dotted line and a
    ring on its series. A ratio, R^2 or a potential next to a current goes on
    a right axis. Returns [(line, series)] for click handling."""
    fig.clear()
    ax = fig.add_subplot(1, 1, 1)
    axr = None
    left_units, right_units = set(), set()
    drawn = []
    for j, s in enumerate(series):
        x = np.asarray(s['x'], dtype=float)
        y = np.asarray(s['y'], dtype=float)
        col_c = TREND_COLORS[j % len(TREND_COLORS)]
        if _right_axis(s['col']):
            axr = axr or ax.twinx()
            target = axr
            right_units.add(_unit(s['col']))
        else:
            target = ax
            left_units.add(_unit(s['col']))
        n_ok = int(np.isfinite(y).sum())
        label = (s['label'] + ('' if n_ok == y.size else f'  ({y.size - n_ok} blank)')
                 + (' (right)' if target is axr else ''))
        line, = target.plot(x, y, '.-', color=col_c, ms=4, lw=0.8, label=label,
                            alpha=1.0 if s.get('current', True) else 0.8)
        drawn.append((line, s))
        if current is not None and s.get('current', True) and current in list(s['x']):
            yc = y[list(s['x']).index(current)]
            if np.isfinite(yc):
                target.plot([current], [yc], 'o', ms=9, mfc='none', mec='#222222', mew=1.4)
    if current is not None:
        ax.axvline(current, color='#333333', lw=1.0, ls=':')
    ax.set_xlabel('cycle')
    ax.set_ylabel(', '.join(u for u in left_units if u) or 'value')
    if axr is not None:
        axr.set_ylabel(', '.join(u for u in right_units if u) or 'ratio')
    ax.set_title((title or 'Values against cycle') + '\n(click a point to show that cycle)',
                 fontsize=9)
    handles, labels = ax.get_legend_handles_labels()
    if axr is not None:
        h2, l2 = axr.get_legend_handles_labels()
        handles, labels = handles + h2, labels + l2
    if handles:
        fig.legend(handles, labels, fontsize=7, loc='lower center', ncol=1, frameon=False)
    n = max(1, len(labels))
    fig.subplots_adjust(left=0.17, right=0.85 if axr is not None else 0.95, top=0.88,
                        bottom=min(0.55, 0.12 + 0.035 * n))
    return drawn


def draw(fig, ctx, fam, v, curve, title_prefix=''):
    """Draw variant `v` of family `fam` (as built by mf.build_families, with
    the settings to show) on cycle `ctx`, curve 'raw' or 'corr'. Returns
    (explanation, [lines about this cycle], {column: value})."""
    fig.clear()
    c = ctx.curve(curve)
    if c is None:
        ax = fig.add_subplot(1, 1, 1)
        ax.text(0.5, 0.5, f"No '{curve}' curve for this cycle (the OER correction is not "
                          f"valid here).", ha='center', va='center', transform=ax.transAxes)
        ax.set_axis_off()
        return EXPLAIN.get((fam.key, v.key), ''), [], {}
    values = fam.compute(ctx, v, curve)
    lines = _DRAW[fam.key](fig, ctx, v, curve, values)
    fig.suptitle(f"{title_prefix}{fam.label} - {v.label}  |  {ctx.file}, cycle {ctx.cycle}, {curve}",
                 fontsize=10)
    fig.tight_layout()
    for k, s, d in ctx.flags:
        if s in values:
            title, _advice = mf.CHECKS.get(k, (k, ''))
            lines.append(f"! {title} - {s}: {d}")
    return EXPLAIN.get((fam.key, v.key), fam.description), lines, values
