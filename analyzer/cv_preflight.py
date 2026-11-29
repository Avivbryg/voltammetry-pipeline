"""
Preflight check for a batch run: before analyzing every cycle of every
experiment, look at a few cycles of each file and report, over the whole
folder, whether the settings fit the data.

- What is in the data: cycles per file, requested cycles that are missing,
  potential range actually scanned, scan rates.
- The plausibility warnings of the quality checks, as a share of the
  experiments (not file by file).
- Where the peaks really are: the anodic peak on the forward sweep and the
  cathodic peak on the backward sweep are located in the data itself,
  independently of the windows set, by anion - with the share that falls
  inside the current windows and a suggested window.

Used by cv_batch.py --check (and after every batch run for the warnings).
No Tk.
"""

import os
import statistics
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import cv_core
import metric_families as mf

try:
    from scipy.signal import find_peaks, peak_widths
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False


# ---------------- locating peaks without windows ----------------

def locate_peak(E, I, branch, edge=0.03, min_prominence=0.02):
    """The most prominent peak of one branch ('fwd': maximum, 'bwd':
    minimum), away from the ends of the scan. Returns (E_peak, width_V,
    prominence_mA) or None when the branch has no peak (e.g. the current
    only rises, as with urea oxidation).
    min_prominence: share of the branch's current range a peak must stand
    out by."""
    if not HAS_SCIPY:
        return None
    E = np.asarray(E, dtype=float)
    I = np.asarray(I, dtype=float)
    idx = mf.forward_indices(E) if branch == 'fwd' else mf.backward_indices(E)
    e, y = E[idx], I[idx]
    ok = np.isfinite(e) & np.isfinite(y)
    e, y = e[ok], y[ok]
    if e.size < 20:
        return None
    o = np.argsort(e, kind='stable')
    e, y = e[o], y[o]
    inner = (e >= e[0] + edge) & (e <= e[-1] - edge)
    e, y = e[inner], y[inner]
    if e.size < 20:
        return None
    s = cv_core.moving_average(y if branch == 'fwd' else -y, 5)
    span = float(np.ptp(s))
    if span <= 0:
        return None
    pk, props = find_peaks(s, prominence=min_prominence * span)
    if not len(pk):
        return None
    k = int(np.argmax(props['prominences']))
    w = peak_widths(s, pk[k:k + 1], rel_height=0.5)
    left = float(np.interp(w[2][0], np.arange(e.size), e))
    right = float(np.interp(w[3][0], np.arange(e.size), e))
    return float(e[pk[k]]), right - left, float(props['prominences'][k])


# ---------------- one file (worker) ----------------

def sample_cycles(available, n=3):
    """First, middle and last cycle (n spread evenly)."""
    av = sorted(available)
    if len(av) <= n:
        return av
    pos = np.linspace(0, len(av) - 1, n).round().astype(int)
    return sorted({av[i] for i in pos})


def check_file(path, settings, selection, cycles_requested, n_sample=3):
    """Look at a few cycles of one file. Never raises."""
    out = {'source': path, 'ok': True, 'error': '', 'n_cycles': 0, 'cycle_range': '',
           'missing_requested': [], 'E_min': np.nan, 'E_max': np.nan, 'scan_rates': [],
           'flags': [], 'anodic': [], 'cathodic': [], 'sampled': []}
    try:
        _, _, E, I, t, cyc, meta = cv_core.read_mpt(path)
        have = sorted(set(int(c) for c in cyc))
        out['n_cycles'] = len(have)
        out['cycle_range'] = f"{have[0]}-{have[-1]}" if have else ''
        if cycles_requested is not None:
            out['missing_requested'] = sorted(set(cycles_requested) - set(have))
        pool = have if cycles_requested is None else [c for c in have if c in set(cycles_requested)] or have
        picks = sample_cycles(pool, n_sample)
        out['sampled'] = picks
        res = cv_core.analyze_file(path, settings, selection, picks)
        out['flags'] = res['flags']
        for c in picks:
            m = cyc == c
            Er = cv_core.convert_reference(E[m], settings['reference_electrode'], float(settings['pH']))
            Er = np.asarray(Er, dtype=float)
            if Er.size:
                out['E_min'] = np.nanmin([out['E_min'], np.nanmin(Er)])
                out['E_max'] = np.nanmax([out['E_max'], np.nanmax(Er)])
                sr = cv_core.estimate_scan_rate(Er, t[m])
                if np.isfinite(sr):
                    out['scan_rates'].append(round(float(sr) * 1000, 1))
            a = locate_peak(Er, I[m], 'fwd')
            b = locate_peak(Er, I[m], 'bwd')
            out['anodic'].append(a)
            out['cathodic'].append(b)
    except Exception as e:
        out['ok'] = False
        out['error'] = f"{type(e).__name__}: {e}"
    return out


# ---------------- the folder ----------------

def _with_checks(selection):
    """The selection with the plausibility checks switched on."""
    sel = mf.normalize_selection(selection)
    q = sel['families']['quality']
    q['on'] = True
    q['variants']['checks']['on'] = True
    return sel


def run_preflight(paths, names, settings, selection, cycles_requested=None,
                  n_sample=3, workers=None):
    """check_file for every path (in parallel); returns the list of results
    with the experiment details from `names` ({path: (name, meta)})."""
    sel = _with_checks(selection)
    workers = max(1, int(workers or (os.cpu_count() or 2) - 1))
    args = [(p, settings, sel, cycles_requested, n_sample) for p in paths]
    if workers == 1 or len(paths) <= 1:
        results = [check_file(*a) for a in args]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(check_file, *zip(*args)))
    for r in results:
        name, meta = names.get(r['source'], (os.path.basename(r['source']), {}))
        r['name'] = name
        r['anion'] = meta.get('anion') or '?'
    return results


def _fmt_range(vals, unit='V', nd=3):
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    if not vals:
        return '-'
    return f"{min(vals):.{nd}f}-{max(vals):.{nd}f} {unit}"


def warnings_summary(flags_by_experiment, n_experiments):
    """Lines: for every check and column, how many experiments have it.
    flags_by_experiment: {experiment: [(file, cycle, check, column, detail)]}"""
    hits = {}
    for exp, flags in flags_by_experiment.items():
        for _f, _c, key, col, det in flags:
            hits.setdefault(key, {}).setdefault(col, {})
            hits[key][col].setdefault(exp, det)
    lines = []
    if not hits:
        return ["  No plausibility warnings."]
    for key in mf.CHECK_KEYS:
        if key not in hits:
            continue
        title, advice = mf.CHECKS[key]
        lines.append(f"  ! {title}")
        for col, exps in sorted(hits[key].items(), key=lambda kv: -len(kv[1])):
            n = len(exps)
            example = next(iter(exps.values()))
            lines.append(f"      {col:<28} {n}/{n_experiments} experiments "
                         f"({100 * n / max(1, n_experiments):.0f}%)   e.g. {example}")
        lines.append(f"      -> {advice}")
    return lines


def report(results, settings, cycles_requested=None):
    """The preflight report as a list of text lines."""
    L = []
    ok = [r for r in results if r['ok']]
    bad = [r for r in results if not r['ok']]
    an_w, ca_w = settings['anodic_window_V'], settings['cathodic_window_V']

    L.append("PREFLIGHT CHECK")
    L.append("=" * 78)
    L.append(f"{len(results)} file(s); {len(bad)} could not be read. "
             f"Sampled cycles per file: first, middle, last.")
    for r in bad:
        L.append(f"  cannot read: {r['name']}: {r['error']}")
    L.append("")

    L.append("DATA")
    L.append("-" * 78)
    nc = [r['n_cycles'] for r in ok]
    if nc:
        L.append(f"  Cycles per file:   {min(nc)}-{max(nc)} (median {statistics.median(nc):g})")
    L.append(f"  Potential scanned: lowest {_fmt_range([r['E_min'] for r in ok])}, "
             f"highest {_fmt_range([r['E_max'] for r in ok])} (V vs RHE)")
    srs = sorted({s for r in ok for s in r['scan_rates']})
    if srs:
        L.append(f"  Scan rates:        {', '.join(f'{s:g}' for s in srs[:8])} mV/s"
                 + (" ..." if len(srs) > 8 else ""))
    if cycles_requested is not None:
        miss = [r for r in ok if r['missing_requested']]
        L.append(f"  Requested cycles:  missing in {len(miss)}/{len(ok)} file(s)")
        for r in miss[:10]:
            L.append(f"      {r['name']}: has {r['cycle_range']}, missing "
                     f"{cv_core.format_cycle_list(r['missing_requested'])}")
        if len(miss) > 10:
            L.append(f"      ... and {len(miss) - 10} more")
    L.append("")

    L.append("WHERE THE PEAKS ARE (found in the data, independent of the windows)")
    L.append("-" * 78)
    if not HAS_SCIPY:
        L.append("  SciPy is not installed: peak search skipped.")
    else:
        anions = sorted({r['anion'] for r in ok})
        for label, key, win in (("Anodic peak, forward sweep", 'anodic', an_w),
                                ("Cathodic peak, backward sweep", 'cathodic', ca_w)):
            L.append(f"  {label} - current window {win[0]:g}-{win[1]:g} V")
            all_e, all_w = [], []
            for an in anions:
                rs = [r for r in ok if r['anion'] == an]
                found = [p for r in rs for p in r[key] if p is not None]
                n_cyc = sum(len(r[key]) for r in rs)
                if not found:
                    L.append(f"      {an:<12} no peak in {n_cyc} sampled cycle(s)"
                             + (" - the current only rises (e.g. urea oxidation)"
                                if key == 'anodic' else ""))
                    continue
                es = [p[0] for p in found]
                ws = [p[1] for p in found]
                inside = sum(1 for e in es if win[0] <= e <= win[1])
                head = (f"      {an:<12} peak in {len(found)}/{n_cyc} cycle(s) at "
                        f"{min(es):.3f}-{max(es):.3f} V (median {statistics.median(es):.3f}), "
                        f"width ~{1000 * statistics.median(ws):.0f} mV")
                if len(found) < 0.5 * n_cyc:
                    # seen in few cycles: probably a bump, not this peak
                    L.append(head + " - sporadic, probably not a real peak; not used")
                    continue
                all_e += es
                all_w += ws
                pad = max(0.03, 1.5 * statistics.median(ws))
                L.append(head + f"; {inside}/{len(es)} inside the window; "
                                f"window for {an}: {min(es) - pad:.2f}-{max(es) + pad:.2f} V")
            if all_e:
                lo = min(all_e) - max(0.03, 1.5 * statistics.median(all_w))
                hi = max(all_e) + max(0.03, 1.5 * statistics.median(all_w))
                inside = sum(1 for e in all_e if win[0] <= e <= win[1])
                tag = "OK" if inside == len(all_e) and win[0] <= lo + 0.02 and win[1] >= hi - 0.02 \
                    else "CHECK"
                L.append(f"      suggested window (all anions): {lo:.2f}-{hi:.2f} V   [{tag}]")
            L.append("")

    L.append("PLAUSIBILITY CHECKS on the sampled cycles")
    L.append("-" * 78)
    L += warnings_summary({r['name']: r['flags'] for r in ok}, len(ok))
    L.append("")
    L.append("The suggestions are a starting point: look at a few curves before changing "
             "the windows.")
    return L


def per_file_rows(results):
    """Rows for _batch/preflight.csv."""
    rows = []
    for r in results:
        a = [p for p in r['anodic'] if p is not None]
        c = [p for p in r['cathodic'] if p is not None]
        rows.append({
            'experiment': r['name'], 'anion': r['anion'], 'readable': r['ok'],
            'error': r['error'], 'cycles': r['n_cycles'], 'cycle_range': r['cycle_range'],
            'sampled': cv_core.format_cycle_list(r['sampled']),
            'missing_requested': cv_core.format_cycle_list(r['missing_requested']),
            'E_min': r['E_min'], 'E_max': r['E_max'],
            'scan_rates_mVs': ' '.join(f'{s:g}' for s in sorted(set(r['scan_rates']))),
            'anodic_peak_E': ' '.join(f'{p[0]:.3f}' for p in a),
            'cathodic_peak_E': ' '.join(f'{p[0]:.3f}' for p in c),
            'warnings': len(r['flags']),
            'source': r['source'],
        })
    return rows
