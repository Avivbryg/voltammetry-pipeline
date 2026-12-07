"""
CV Analyzer core: reading data files and preparing one cycle for the metric
families, without any window (no Tk). The program, the batch runner
(cv_batch.py) and the tests all use these functions, so a cycle is prepared
the same way everywhere.

Contents: file reading (EC-Lab .mpt, MPR Converter .csv/.txt), reference
conversion, the Mode-A OER correction, cleaning, scan rate, smoothing, the
CycleContext of one cycle, analysis of one file, and the CSV writer.
"""

import json
import os

import numpy as np

import metric_families as mf

# Written into the settings record of every export (program and batch).
VERSION = '9.2'

try:
    from scipy.signal import savgol_filter
    HAS_SAVGOL = True
except Exception:
    HAS_SAVGOL = False

# =================== Robust EC-Lab ASCII reader (CV + OCV) ===================
# Data files the library lists: EC-Lab ASCII exports (.mpt), and the CSV / TXT
# files MPR Converter writes from binary .mpr files. Converter output keeps the
# original EC-Lab column names (Ewe/V, <I>/mA, cycle number, time/s), so the
# same reader handles both.
DATA_EXTS = ('.mpt', '.txt', '.csv')
DATA_FILETYPES = [("CV data (.mpt, MPR Converter .csv/.txt)", "*.mpt *.csv *.txt"),
                  ("EC-Lab ASCII", "*.mpt"),
                  ("MPR Converter output", "*.csv *.txt")]


def _header_delimiter(line):
    """Column separator of a header line: tab (EC-Lab, converter .txt),
    ';' or ',' (converter .csv)."""
    if '\t' in line:
        return '\t'
    if ';' in line:
        return ';'
    if ',' in line:
        return ','
    return '\t'


def is_cv_data_file(path):
    """True for a .mpt, or for a .csv / .txt whose header has a potential and
    a current column (MPR Converter output). Other CSV / TXT files in the
    folder, including this program's own analysis exports, are left out.
    Reads only the first lines, so listing a folder stays fast."""
    ext = os.path.splitext(path)[1].lower()
    if ext == '.mpt':
        return True
    if ext not in DATA_EXTS:
        return False
    try:
        with open(path, 'r', encoding='latin1') as f:
            for _ in range(5):
                s = f.readline()
                if not s:
                    break
                if 'Ewe' in s and ('<I>' in s or 'I/mA' in s or 'I/A' in s):
                    return True
    except OSError:
        pass
    return False


def read_mpt(path):
    """
    Returns:
        header, data, E (np.ndarray), I (np.ndarray), t (np.ndarray), cyc (np.ndarray), meta(dict)
        meta['ocv'] == True if file detected as OCV (no current column)
    """
    with open(path, 'r', encoding='latin1') as f:
        lines = f.readlines()

    header_index = None
    mode_hint = None  # "CV" or "OCV"
    for i, line in enumerate(lines):
        s = line.strip()
        if ('Ewe/V' in s or 'Ewe' in s) and ('<I>' in s or 'I/mA' in s or '</mA>' in s or '<I>/A' in s):
            header_index = i
            mode_hint = 'CV'
            break
        if s.lower().startswith('record') and '<ewe>' in s.lower():
            for j in range(i + 1, min(i + 8, len(lines))):
                if ('time' in lines[j].lower()) and ('ewe' in lines[j].lower()):
                    header_index = j
                    mode_hint = 'OCV'
                    break
        if header_index is not None:
            break

    if header_index is None:
        for i, line in enumerate(lines):
            s = line.lower()
            if ('time' in s) and ('ewe' in s):
                header_index = i
                mode_hint = 'OCV'
                break

    if header_index is None:
        raise ValueError("Could not find data header (time/Ewe).")

    delim = _header_delimiter(lines[header_index])
    if delim == '\t':
        # EC-Lab .mpt / MPR Converter .txt. A comma here can only be a
        # decimal comma (European locale exports).
        raw_header = lines[header_index].strip().replace(',', '.')
        header = [h.strip() for h in raw_header.split('\t') if h.strip() != '']
    else:
        # MPR Converter .csv (',') or a ';'-separated export. Cells keep
        # their position, so an empty cell becomes NaN instead of shifting
        # the columns after it.
        header = [h.strip().strip('"') for h in lines[header_index].strip().split(delim)]

    rows = []
    for line in lines[header_index + 1:]:
        if delim == '\t':
            parts = [p for p in line.strip().split('\t') if p != '']
        else:
            parts = [p.strip().strip('"') for p in line.strip().split(delim)]
            if parts == ['']:
                parts = []
        if len(parts) < 1:
            continue
        try:
            if delim == ',':
                row = [float(x) if x != '' else np.nan for x in parts]
            else:
                row = [float(x.replace(',', '.')) if x != '' else np.nan for x in parts]
            rows.append(row)
        except Exception:
            if line.strip().lower().startswith('mode'):
                break
            continue

    if not rows:
        data = np.zeros((0, len(header)), dtype=float)
    else:
        max_cols = max(len(r) for r in rows)
        if max_cols < len(header):
            header = header[:max_cols]
        padded = [r + [np.nan] * (len(header) - len(r)) if len(r) < len(header) else r[:len(header)] for r in rows]
        data = np.array(padded, dtype=float)

    def find(*names):
        for name in names:
            for i, h in enumerate(header):
                if name.lower() in h.lower():
                    return i
        return None

    idx_E = find('Ewe/V', 'Ewe')
    idx_I = find('<I>/mA', '<I>/A', 'I/mA', '<I>')
    idx_t = find('time/s', 'time')
    idx_cyc = find('cycle number', 'cycle', 'Cycle', 'Ns')

    if idx_E is None:
        raise ValueError("Could not find Ewe column in data.")

    E = data[:, idx_E] if data.shape[0] else np.array([], dtype=float)
    if idx_I is None:
        I = np.zeros_like(E)
    else:
        I = data[:, idx_I]

    if idx_t is None:
        t = np.arange(len(E), dtype=float)
    else:
        t = data[:, idx_t]

    if idx_cyc is None or len(data) == 0:
        cyc = np.zeros(len(E), dtype=int)
    else:
        cyc = data[:, idx_cyc].astype(int, copy=False)

    meta = {'ocv': idx_I is None, 'mode_hint': mode_hint, 'header_line': header_index}
    return header, data, E, I, t, cyc, meta

# =================== Reference conversion ===================
def convert_reference(E, ref_type, pH):
    if ref_type == 'RHE':
        return E
    REF = {
        'Ag/AgCl 3M KCl': 0.205,
        'Ag/AgCl sat. KCl': 0.197,
        'Hg/HgO 1M KOH': 0.098,
        'Hg/HgO 0.1M KOH': 0.165,
        'SCE': 0.241
    }
    return E + REF.get(ref_type, 0) + 0.059 * pH

# integrate_Q (Q integration, length-safe) lives in metric_families.py.

# =================== OER subtraction (Mode A) ===================
def oer_subtract_modeA(E, I):
    debug = {'valid': False, 'fw_pos': 0, 'bw_pos': 0, 'applied': 0}
    n = len(E)
    if n < 3:
        return I.copy(), np.zeros_like(I, dtype=bool), debug

    idx_sw = int(np.argmax(E))
    fw_mask = np.arange(n) <= idx_sw
    bw_mask = ~fw_mask

    Ef, If = E[fw_mask], I[fw_mask]
    Eb, Ib = E[bw_mask], I[bw_mask]

    pos_f = If > 0
    pos_b = Ib > 0
    debug['fw_pos'] = int(np.sum(pos_f))
    debug['bw_pos'] = int(np.sum(pos_b))
    if np.sum(pos_f) < 3 or np.sum(pos_b) < 3:
        return I.copy(), np.zeros_like(I, dtype=bool), debug

    Ef_pos, If_pos = Ef[pos_f], If[pos_f]
    Eb_pos, Ib_pos = Eb[pos_b], Ib[pos_b]

    of = np.argsort(Ef_pos)
    ob = np.argsort(Eb_pos)
    Ef_pos = Ef_pos[of]; If_pos = If_pos[of]
    Eb_pos = Eb_pos[ob]; Ib_pos = Ib_pos[ob]

    E_low = max(Ef_pos.min(), Eb_pos.min())
    E_high = min(Ef_pos.max(), Eb_pos.max())
    if not (E_high > E_low):
        return I.copy(), np.zeros_like(I, dtype=bool), debug

    in_fw_win = (Ef_pos >= E_low) & (Ef_pos <= E_high)
    if np.sum(in_fw_win) < 3:
        return I.copy(), np.zeros_like(I, dtype=bool), debug

    Ib_interp = np.interp(Ef_pos[in_fw_win], Eb_pos, Ib_pos)

    I_blend = I.copy()
    overlap_mask = np.zeros_like(I, dtype=bool)

    fw_idx_all = np.where(fw_mask)[0]
    fw_pos_idx = fw_idx_all[pos_f][of]
    apply_idx = fw_pos_idx[in_fw_win]

    I_blend[apply_idx] = If_pos[in_fw_win] - Ib_interp
    overlap_mask[apply_idx] = True

    debug['valid'] = True
    debug['applied'] = int(np.sum(overlap_mask))
    return I_blend, overlap_mask, debug

# =================== Cleaning helpers ===================
def clean_xy(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = min(len(x), len(y))
    x0 = x[:m]
    y0 = y[:m]
    ok = np.isfinite(x0) & np.isfinite(y0)
    removed = int(np.sum(~ok))
    return x0[ok], y0[ok], ok, removed


# =================== Scan-rate estimator ===================
def estimate_scan_rate(E, t):
    if len(E) < 3 or len(t) < 3:
        return np.nan
    dE = np.diff(E)
    dt = np.diff(t)
    mask = dt > 0
    if not np.any(mask):
        return np.nan
    sr = np.nanmedian(np.abs(dE[mask] / dt[mask]))  # V/s
    return sr

# =================== Smoothing helpers ===================
def moving_average(y, w):
    y = np.asarray(y, dtype=float)
    w = int(max(1, w))
    if w == 1 or len(y) < w:
        return y.copy()
    kernel = np.ones(w, dtype=float) / float(w)
    pad = w // 2
    ypad = np.pad(y, (pad, pad), mode='edge')
    ys = np.convolve(ypad, kernel, mode='valid')
    return ys


# =================== Local cache of parsed files ===================
# Reading a large EC-Lab file means parsing ~600k text lines (seconds, and
# more from a network drive such as Google Drive). The parsed arrays are kept
# in a compressed local file (~1/8 of the source), keyed by the file's path,
# size and modification time, so a file that changes is read again. The
# arrays are stored exactly (float64), so results do not change.

CACHE_DIR = os.environ.get('CV_ANALYZER_CACHE') or os.path.join(
    os.path.expanduser('~'), '.cv_analyzer_cache')


def _cache_file(path):
    import hashlib
    st = os.stat(path)
    key = f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime_ns}"
    return os.path.join(CACHE_DIR, hashlib.sha1(key.encode('utf-8')).hexdigest() + '.npz')


def read_cached(path, use_cache=True):
    """Like read_mpt, without header and data table: (E, I, t, cyc, meta).
    Uses / fills the local cache when use_cache is True; any cache problem
    falls back to reading the file."""
    if use_cache:
        try:
            cf = _cache_file(path)
            if os.path.exists(cf):
                z = np.load(cf)
                return (z['E'], z['I'], z['t'], z['cyc'].astype(int),
                        {'ocv': bool(z['ocv'])})
        except Exception:
            pass
    _, _, E, I, t, cyc, meta = read_mpt(path)
    if use_cache:
        try:
            os.makedirs(CACHE_DIR, exist_ok=True)
            cf = _cache_file(path)
            tmp = cf + f'.{os.getpid()}.tmp.npz'
            np.savez_compressed(tmp, E=E, I=I, t=t, cyc=np.asarray(cyc, dtype=np.int64),
                                ocv=np.array(bool(meta.get('ocv', False))))
            os.replace(tmp, cf)
        except Exception:
            pass
    return E, I, t, cyc, meta


def cache_info():
    """(number of files, MB) in the local cache."""
    if not os.path.isdir(CACHE_DIR):
        return 0, 0.0
    fs = [os.path.join(CACHE_DIR, f) for f in os.listdir(CACHE_DIR) if f.endswith('.npz')]
    return len(fs), sum(os.path.getsize(f) for f in fs) / 1e6


def clear_cache():
    n = 0
    if os.path.isdir(CACHE_DIR):
        for f in os.listdir(CACHE_DIR):
            if f.endswith('.npz'):
                os.remove(os.path.join(CACHE_DIR, f))
                n += 1
    return n


# =================== Smoothing (pure) ===================
def smooth_series(y, method, window, poly=2):
    """The program's smoothing: 'None', 'Moving average' or 'Savitzky-Golay'
    with a window in points (made odd for Savitzky-Golay)."""
    y = np.asarray(y, dtype=float)
    if len(y) == 0:
        return y
    w = max(1, int(window))
    if method == 'Savitzky-Golay' and w % 2 == 0:
        w += 1
    if method == 'None':
        return y
    if method == 'Moving average':
        return moving_average(y, w)
    if method == 'Savitzky-Golay':
        if not HAS_SAVGOL:
            return y
        try:
            poly = int(float(poly))
        except Exception:
            poly = 2
        poly = max(0, poly)
        if w <= poly:
            w = poly + 3
            if w % 2 == 0:
                w += 1
        if w < 3:
            w = 3
        w = min(w, len(y) if len(y) % 2 == 1 else len(y) - 1)
        if w < 3:
            return y
        try:
            return savgol_filter(y, w, poly)
        except Exception:
            return y
    return y


# =================== Analysis settings ===================
def default_settings():
    """The program's settings on a fresh start (reference, pH, windows,
    onset min run, smoothing). A plain dict, so it can go to worker
    processes and into the settings record."""
    return {
        'reference_electrode': 'RHE', 'pH': 14.0,
        'anodic_window_V': [1.35, 1.50], 'cathodic_window_V': [1.25, 1.40],
        'onset_min_run': 4,
        'smoothing': {'method': 'None', 'window': 9, 'savgol_poly': 2,
                      'for_peaks': False, 'for_derivatives': True},
    }


def derivative_smoother(settings):
    sm = settings.get('smoothing') or {}
    if not sm.get('for_derivatives', True):
        return lambda y: np.asarray(y, dtype=float)
    method, w, poly = sm.get('method', 'None'), sm.get('window', 9), sm.get('savgol_poly', 2)
    return lambda y: smooth_series(y, method, w, poly)


# =================== One cycle ===================
MIN_SWEEP_V = 0.01   # a "cycle" whose potential spans less than this is not a CV cycle

def cycle_context(E, I, t, is_ocv, file, cycle, settings, selection, smoother=None,
                  learned=None):
    """CycleContext for one cycle, or None if the cycle has too few points.

    E: potential as recorded (converted here to RHE), I in mA, t in s.
    The raw curve is the cycle with non-finite points removed, in time
    order. `learned`: what learned_for_file found in the whole file.
    The OER correction is always attempted; when it is not valid, or
    the file is OCV, the corr curve is None and every corr column stays
    empty. The corr curve keeps the same E points as the raw one.
    """
    E_rhe = convert_reference(np.asarray(E, dtype=float), settings['reference_electrode'],
                              float(settings['pH']))
    E_rhe = np.asarray(E_rhe, dtype=float)
    t = np.asarray(t, dtype=float)
    I = np.asarray(I, dtype=float)
    if len(E_rhe) == 0:
        return None
    m0 = min(len(E_rhe), len(I), len(t))
    if m0 < 5:
        return None
    E0, I0, t0 = E_rhe[:m0], I[:m0], t[:m0]
    # No potential sweep (e.g. EC-Lab's cycle 0: a block of zero rows at the
    # start of some files): not a cycle, nothing to analyze.
    fin = E0[np.isfinite(E0)]
    if fin.size < 5 or float(np.ptp(fin)) < MIN_SWEEP_V:
        return None

    I_corr = None
    if not is_ocv:
        I_try, _m, dbg = oer_subtract_modeA(E0, I0)
        if bool(dbg.get('valid', False)) and int(dbg.get('applied', 0)) >= 3:
            I_corr = np.asarray(I_try, dtype=float)

    E_use, I_use, m_raw, _ = clean_xy(E0, I0)
    if E_use is None or len(E_use) < 5:
        return None
    raw = mf.Curve(E=E_use, I=I_use, t=t0[m_raw])

    corr = None
    if I_corr is not None:
        E_c, I_c, m_c, _ = clean_xy(E0[m_raw], I_corr[m_raw])
        if E_c is not None and len(E_c) >= 5:
            corr = mf.Curve(E=E_c, I=I_c, t=raw.t[m_c])

    kw = {'an_window': tuple(settings['anodic_window_V']),
          'cath_window': tuple(settings['cathodic_window_V'])}
    kw.update(mf.shared_settings(mf.selection_for(selection, file)))   # Metrics windows win
    return mf.CycleContext(
        file=file, cycle=int(cycle), curves={'raw': raw, 'corr': corr},
        junction_range=mf.JUNCTION_RANGE, onset_min_run=int(settings.get('onset_min_run') or 4),
        smooth_derivatives=smoother or derivative_smoother(settings), learned=learned or {},
        **kw)


_LEARNED = {}     # learned_for_file results, by file and settings


def learned_for_file(path, settings, selection, cycles=None, cycles_all=None, ocv=False,
                     data=None):
    """What the analysis of a cycle needs from the whole file: {} unless the
    learned peak tracking is on for this file's group; then {'ptrack':
    {curve: ...}} (mf.learn_track_potentials) from the peaks around cycle X
    and of the last cycles.

    cycles: {cycle: (E, I, t)} in memory (may be only some of them);
    cycles_all: every cycle number of the file (None: the keys of
    `cycles`). data: the whole file (E, I, t, cyc), if already read. Cycles
    needed but not in `cycles` or `data` are read from the file."""
    name = os.path.basename(path)
    sel = mf.selection_for(selection, name)
    lp = mf.track_learning_params(sel)
    if lp is None:
        return {}
    have = sorted(cycles_all if cycles_all is not None else (cycles or {}))
    ref, last = mf.track_learning_cycles(have, lp['ref_cycle'], lp['n_cycles'])
    key = (os.path.abspath(path), tuple(ref), tuple(last), bool(ocv),
           json.dumps(settings, sort_keys=True, default=str),
           json.dumps(mf.shared_settings(sel), sort_keys=True, default=str))
    if key in _LEARNED:
        return _LEARNED[key]
    file_data = [] if data is None else [tuple(data) + (None,)]

    def get(c):
        if cycles and c in cycles:
            return cycles[c]
        if not file_data:
            try:
                file_data.append(read_cached(path))
            except Exception:
                file_data.append(None)
        if file_data[0] is None:
            return None
        E, I, t, cyc, _meta = file_data[0]
        m = np.asarray(cyc) == c
        return (E[m], I[m], t[m]) if np.any(m) else None

    peaks = {}
    for c in sorted(set(ref) | set(last)):
        d = get(c)
        if d is None:
            continue
        ctx = cycle_context(d[0], d[1], d[2], ocv, name, c, settings, sel)
        if ctx is None:
            continue
        peaks[c] = {cv: (lambda pk: (pk[0], pk[2]))(ctx.peaks(cv))
                    for cv in ('raw', 'corr') if ctx.curve(cv) is not None}
    out = {'ptrack': mf.learn_track_potentials(peaks, ref, last, lp['n_cycles'])}
    if len(_LEARNED) > 500:
        _LEARNED.clear()
    _LEARNED[key] = out
    return out


# =================== One file ===================
def parse_cycle_list(text, plus_minus=0):
    """'10, 100, 500-510' -> sorted cycle numbers, each widened by
    +/- plus_minus. Empty text -> None (all cycles)."""
    text = (text or '').strip()
    if not text:
        return None
    out = set()
    for part in text.replace(';', ',').split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            a, b = part.split('-', 1)
            rng = range(int(a), int(b) + 1)
        else:
            rng = [int(part)]
        for n in rng:
            out.update(range(n - plus_minus, n + plus_minus + 1))
    return sorted(c for c in out if c >= 0)


def format_cycle_list(nums):
    """[1,2,3,7] -> '1-3, 7'."""
    nums = sorted(nums)
    if not nums:
        return ''
    out, start, prev = [], nums[0], nums[0]
    for x in nums[1:]:
        if x == prev + 1:
            prev = x
            continue
        out.append(f"{start}" if start == prev else f"{start}-{prev}")
        start = prev = x
    out.append(f"{start}" if start == prev else f"{start}-{prev}")
    return ', '.join(out)


def analyze_file(path, settings, selection, cycles=None, use_cache=False):
    """Analyze the cycles of one file (all, or those in `cycles`).

    Returns dict: rows (list of row dicts), columns, flags [(file, cycle,
    check, column, detail)], errors [str], corr_valid (count), and
    missing_cycles (requested but not in the file).
    """
    E, I, t, cyc, meta = read_cached(path, use_cache)
    name = os.path.basename(path)
    selection = mf.selection_for(selection, name)    # the file's group: OER or UOR values
    families = mf.build_families(selection)
    smoother = derivative_smoother(settings)
    quality = mf.quality_enabled(selection)
    have = sorted(set(int(c) for c in cyc))
    todo = have if cycles is None else [c for c in have if c in set(cycles)]
    learned = learned_for_file(path, settings, selection, cycles_all=have,
                               ocv=meta.get('ocv', False), data=(E, I, t, cyc))
    out = {'rows': [], 'columns': mf.all_columns(families), 'flags': [], 'errors': [],
           'corr_valid': 0,
           'missing_cycles': [] if cycles is None else sorted(set(cycles) - set(have))}
    for c in todo:
        sel = (cyc == c)
        ctx = cycle_context(E[sel], I[sel], t[sel], meta.get('ocv', False), name, c,
                            settings, selection, smoother, learned=learned)
        if ctx is None:
            continue
        row = mf.analyze_cycle(ctx, families)
        out['rows'].append(row)
        out['errors'] += ctx.errors
        out['corr_valid'] += ctx.curve('corr') is not None
        if quality:
            out['flags'] += [(name, c, k, col, det) for k, col, det in ctx.flags]
    return out


# =================== CSV ===================
def write_rows_csv(fn, cols, rows):
    """The export CSV: one header line, then one line per row; empty cell
    for missing / non-finite values. Raises OSError if the file cannot be
    written (e.g. open in Excel)."""
    with open(fn, 'w', encoding='utf-8') as f:
        f.write(','.join(cols) + '\n')
        for r in rows:
            cells = []
            for c in cols:
                v = r.get(c, '')
                if v is None or (isinstance(v, float) and not np.isfinite(v)):
                    cells.append('')
                else:
                    cells.append(str(v))
            f.write(','.join(cells) + '\n')
