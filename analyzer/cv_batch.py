"""
CV Analyzer batch run: analyze a whole folder of CV files without the
window, in parallel, and write one CSV per experiment plus its settings
record, ready for CV Explorer.

    python analyzer/cv_batch.py SOURCE_FOLDER --out OUT_FOLDER
    python analyzer/cv_batch.py SOURCE_FOLDER --out OUT --cycles "10,100,500,1000" --pm 2
    python analyzer/cv_batch.py SOURCE_FOLDER --out OUT --preset Everything --workers 8

--cycles     only these cycles (ranges allowed: "1-20, 100, 500"), each widened
             by --pm cycles on both sides; default: every cycle
--preset     Default | Quick | Everything | a user preset name | a .json
             selection file (default: Default)
--force      analyze again even if an up-to-date result exists

Output folder:
  <name>.csv, <name>.settings.json   one pair per experiment. <name> follows
                                     CV Explorer's Anion_Station_Electrode_
                                     Measurement_Laborant pattern, guessed from
                                     the source path (folders included).
  experiments.csv                    source file -> output name and the guessed
                                     anion / station / electrode / measurement /
                                     laborant, rows, status. Check it: the
                                     guesses come from file and folder names.

A file is skipped when its CSV exists and its settings record shows the same
source file (size and time), selection, settings, cycles and version.
Source files are only read, never changed.
"""

import argparse
import csv
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import cv_core                 # noqa: E402  (no Tk)
import metric_families as mf   # noqa: E402

VERSION = cv_core.VERSION


# ---------------- finding files and naming them ----------------

def find_data_files(sources, exclude=None):
    """Every CV data file under the given folders / files, sorted."""
    exclude = os.path.abspath(exclude) if exclude else None
    out = []
    for src in sources:
        src = os.path.abspath(src)
        if os.path.isfile(src):
            out.append(src)
            continue
        for root, dirs, files in os.walk(src):
            if exclude and os.path.abspath(root).startswith(exclude):
                continue
            dirs.sort()
            for fn in sorted(files):
                p = os.path.join(root, fn)
                if cv_core.is_cv_data_file(p):
                    out.append(p)
    return out


def _clean(part):
    """A name field for CV Explorer: no '_' (it separates the fields), no
    spaces or brackets."""
    s = re.sub(r'[^0-9A-Za-z.\-]+', '-', str(part)).strip('-.')
    return re.sub(r'-{2,}', '-', s) or 'NA'


def guess_meta(path, root):
    """Anion / station / electrode / measurement / laborant from the path of
    the file relative to the source folder (folder names included)."""
    rel = os.path.relpath(path, root) if root else os.path.basename(path)
    rel = rel.replace('\\', '/')
    try:
        import cv_analyzer   # the program's own guesser and naming lists
        g = cv_analyzer.guess_name_parts(rel)
    except Exception:
        g = {'anion': '', 'station': '', 'electrode': '', 'meas': '', 'laborant': ''}
    folder = os.path.basename(os.path.dirname(path))
    stem = os.path.splitext(os.path.basename(path))[0]
    return {
        'anion': g.get('anion') or '',
        'station': g.get('station') or '',
        # no electrode number in the name: the folder name identifies it
        'electrode': g.get('electrode') or _clean(folder),
        # no known measurement type: the file name (e.g. UOR_CV vs UOR_CV_slow)
        'meas': g.get('meas') or _clean(stem),
        'laborant': g.get('laborant') or '',
        'relative_path': rel,
    }


def output_names(paths, root):
    """{path: (name, meta)} with unique names."""
    used, out = set(), {}
    for p in paths:
        m = guess_meta(p, root)
        base = '_'.join(_clean(m[k]) for k in ('anion', 'station', 'electrode', 'meas', 'laborant'))
        name, i = base, 2
        while name.lower() in used:
            name, i = f"{base}-{i}", i + 1
        used.add(name.lower())
        out[p] = (name, m)
    return out


# ---------------- one file (runs in a worker process) ----------------

def _fingerprint(path, selection, settings, cycles):
    st = os.stat(path)
    return {'source_file': os.path.abspath(path), 'source_size': st.st_size,
            'source_mtime': int(st.st_mtime), 'selection': mf.normalize_selection(selection),
            'settings': settings, 'cycles_requested': cycles, 'version': VERSION}


def _up_to_date(csv_path, fp):
    """The existing settings record if the result is up to date, else None."""
    side = mf.sidecar_path(csv_path)
    if not (os.path.exists(csv_path) and os.path.exists(side)):
        return None
    try:
        with open(side, encoding='utf-8') as fh:
            rec = json.load(fh)
    except Exception:
        return None
    return rec if rec.get('batch_fingerprint') == json.loads(json.dumps(fp)) else None


def run_one(path, out_csv, meta, settings, selection, preset, cycles, force):
    """Analyze one file and write its CSV and settings record. Returns a
    summary dict; never raises."""
    t0 = time.perf_counter()
    summary = {'source': path, 'output': os.path.basename(out_csv), 'status': '', 'rows': 0,
               'warnings': 0, 'errors': 0, 'missing_cycles': '', 'seconds': 0.0, **meta}
    try:
        fp = _fingerprint(path, selection, settings, cycles)
        old = None if force else _up_to_date(out_csv, fp)
        if old is not None:
            summary.update(status='up to date (skipped)', rows=old.get('rows', 0),
                           warnings=len(old.get('plausibility_warnings', [])),
                           errors=len(old.get('metric_errors', [])),
                           missing_cycles=old.get('missing_cycles', ''))
            return summary
        res = cv_core.analyze_file(path, settings, selection, cycles)
        cv_core.write_rows_csv(out_csv, res['columns'], res['rows'])
        rec = mf.settings_record(selection, preset, settings, res['columns'],
                                 {os.path.basename(path)}, len(res['rows']), VERSION)
        rec['batch_fingerprint'] = fp
        rec['experiment'] = meta
        rec['plausibility_warnings'] = [list(f) for f in res['flags']]
        rec['metric_errors'] = res['errors']
        rec['corr_valid_cycles'] = res['corr_valid']
        rec['missing_cycles'] = cv_core.format_cycle_list(res['missing_cycles'])
        with open(mf.sidecar_path(out_csv), 'w', encoding='utf-8') as fh:
            json.dump(rec, fh, indent=1, ensure_ascii=False, default=str)
        summary.update(status='analyzed', rows=len(res['rows']), warnings=len(res['flags']),
                       errors=len(res['errors']),
                       missing_cycles=cv_core.format_cycle_list(res['missing_cycles']))
    except Exception as e:
        summary['status'] = f'FAILED: {type(e).__name__}: {e}'
    summary['seconds'] = round(time.perf_counter() - t0, 2)
    return summary


# ---------------- the whole batch ----------------

def run_batch(sources, out_dir, settings=None, selection=None, preset='Default',
              cycles=None, workers=None, force=False, progress=None):
    """Analyze every CV file under `sources` into `out_dir`. `progress(done,
    total, summary)` is called after each file. Returns the list of
    summaries (also written to out_dir/experiments.csv)."""
    settings = settings or cv_core.default_settings()
    selection = mf.normalize_selection(selection or mf.builtin_preset('Default'))
    os.makedirs(out_dir, exist_ok=True)
    paths = find_data_files(sources, exclude=out_dir)
    root = os.path.abspath(sources[0]) if len(sources) == 1 and os.path.isdir(sources[0]) else None
    names = output_names(paths, root)
    workers = max(1, int(workers or (os.cpu_count() or 2) - 1))

    jobs = [(p, os.path.join(out_dir, names[p][0] + '.csv'), names[p][1]) for p in paths]
    summaries = []
    if workers == 1 or len(jobs) <= 1:
        for i, (p, o, m) in enumerate(jobs):
            s = run_one(p, o, m, settings, selection, preset, cycles, force)
            summaries.append(s)
            if progress:
                progress(i + 1, len(jobs), s)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(run_one, p, o, m, settings, selection, preset, cycles, force)
                    for p, o, m in jobs]
            for i, f in enumerate(as_completed(futs)):
                s = f.result()
                summaries.append(s)
                if progress:
                    progress(i + 1, len(jobs), s)

    summaries.sort(key=lambda s: s['source'])
    cols = ['output', 'anion', 'station', 'electrode', 'meas', 'laborant', 'status', 'rows',
            'warnings', 'errors', 'missing_cycles', 'seconds', 'relative_path', 'source']
    with open(os.path.join(out_dir, 'experiments.csv'), 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        w.writerows(summaries)
    return summaries


def load_selection(preset):
    """(selection, preset name) for a built-in preset, a user preset saved in
    the program, or a .json file."""
    if preset in mf.BUILTIN_PRESETS:
        return mf.builtin_preset(preset), preset
    if preset.lower().endswith('.json') and os.path.exists(preset):
        with open(preset, encoding='utf-8') as fh:
            return mf.normalize_selection(json.load(fh)), os.path.basename(preset)
    try:
        with open(os.path.join(os.path.expanduser('~'), '.cv_overlay_settings.json'),
                  encoding='utf-8') as fh:
            user = json.load(fh).get('metric_presets') or {}
        if preset in user:
            return mf.normalize_selection(user[preset]), preset
    except Exception:
        pass
    raise SystemExit(f"Unknown preset '{preset}'. Built-in: {', '.join(mf.BUILTIN_PRESETS)}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument('sources', nargs='+', help='folders and/or files')
    ap.add_argument('--out', required=True, help='output folder')
    ap.add_argument('--cycles', default='', help='e.g. "10,100,500,1000" (default: all)')
    ap.add_argument('--pm', type=int, default=0, help='widen every cycle by +/- this many')
    ap.add_argument('--preset', default='Default')
    ap.add_argument('--workers', type=int, default=0, help='parallel processes (default: cores - 1)')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--ref', default='RHE', help='reference electrode (as in the program)')
    ap.add_argument('--ph', type=float, default=14.0)
    ap.add_argument('--an', default='1.35,1.50', help='anodic peak window, V vs RHE')
    ap.add_argument('--cath', default='1.25,1.40', help='cathodic peak window, V vs RHE')
    a = ap.parse_args(argv)

    settings = cv_core.default_settings()
    settings.update({'reference_electrode': a.ref, 'pH': a.ph,
                     'anodic_window_V': [float(x) for x in a.an.split(',')],
                     'cathodic_window_V': [float(x) for x in a.cath.split(',')]})
    selection, preset = load_selection(a.preset)
    cycles = cv_core.parse_cycle_list(a.cycles, a.pm)
    t0 = time.perf_counter()

    def progress(done, total, s):
        print(f"[{done}/{total}] {s['status']:<22} {s['rows']:>5} rows  {s['seconds']:>6.1f} s  "
              f"{s['output']}", flush=True)

    res = run_batch(a.sources, a.out, settings, selection, preset, cycles,
                    a.workers or None, a.force, progress)
    n_rows = sum(s['rows'] for s in res)
    failed = [s for s in res if s['status'].startswith('FAILED')]
    print(f"\n{len(res)} file(s), {n_rows} cycle row(s), {len(failed)} failed, "
          f"{time.perf_counter() - t0:.1f} s. List: {os.path.join(a.out, 'experiments.csv')}")
    for s in failed:
        print(f"  {s['relative_path']}: {s['status']}")
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
