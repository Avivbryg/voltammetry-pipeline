"""
CV Analyzer batch run: analyze a whole folder of CV files without the
window, in parallel, and write one CSV per experiment plus its settings
record, ready for CV Explorer.

    python analyzer/cv_batch.py SOURCE_FOLDER --out OUT --check      (run this first)
    python analyzer/cv_batch.py SOURCE_FOLDER --out OUT_FOLDER
    python analyzer/cv_batch.py SOURCE_FOLDER --out OUT --cycles "10,100,500,1000" --pm 2
    python analyzer/cv_batch.py SOURCE_FOLDER --out OUT --preset Everything --workers 8

--check      preflight only: a few cycles of every file, then a report on
             whether the settings fit the data (missing cycles, scanned range,
             where the peaks really are by anion, with suggested windows,
             plausibility warnings). Writes only _batch/preflight.*.
--cycles     only these cycles (ranges allowed: "1-20, 100, 500"), each widened
             by --pm cycles on both sides; default: every cycle
--preset     Default | Quick | Everything | a user preset name | a .json
             selection file (default: Default)
--force      analyze again even if an up-to-date result exists
--top-only   only the files directly in the source folder, not in subfolders
--skip PAT   leave out files whose name matches PAT ("*DEINTER*"); repeatable
--no-cache   do not use the local cache of parsed files (~/.cv_analyzer_cache;
             a file read once is read from there next time, much faster)

Output folder:
  <name>.csv, <name>.settings.json   one pair per experiment. <name> follows
                                     CV Explorer's Anion_Station_Electrode_
                                     Measurement_Laborant pattern, guessed from
                                     the source path (folders included).
  _batch/experiments.csv             source file -> output name and the guessed
                                     anion / station / electrode / measurement /
                                     laborant, rows, status. Check it: the
                                     guesses come from file and folder names.
  _batch/all_cycles.csv              every experiment's rows in one table, with
                                     the experiment details in front
  _batch/warnings_summary.txt        plausibility warnings over the whole run
  _batch/preflight.txt, .csv         the --check report
  _previous/<time>/                  earlier results replaced by a new run

CV Explorer loads only the top level of the folder, so _batch and _previous
never appear there as experiments.

A file is skipped when its CSV exists and its settings record shows the same
source file (size and time), selection, settings, cycles and version. A
result that is replaced is moved to _previous, never deleted. Source files
are only read, never changed.
"""

import argparse
import csv
import fnmatch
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
BATCH_DIR = '_batch'        # lists, reports, the combined CSV (not loaded by CV Explorer)
PREVIOUS_DIR = '_previous'  # earlier results replaced by a new run, kept
META_COLS = ['experiment', 'anion', 'station', 'electrode', 'meas', 'laborant']


# ---------------- finding files and naming them ----------------

def find_data_files(sources, exclude=None, recursive=True, skip=(), name=()):
    """Every CV data file under the given folders / files, sorted.
    recursive=False: only the files directly in each folder.
    skip: file-name patterns to leave out (e.g. '*DEINTER*')."""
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
            if not recursive:
                dirs[:] = []
            for fn in sorted(files):
                p = os.path.join(root, fn)
                if any(fnmatch.fnmatch(fn.lower(), pat.lower()) for pat in skip):
                    continue
                if name and not any(n.lower() in fn.lower() for n in name):
                    continue
                if cv_core.is_cv_data_file(p):
                    out.append(p)
    return out


def _clean(part):
    """A name field for CV Explorer: no '_' (it separates the fields), no
    spaces or brackets."""
    s = re.sub(r'[^0-9A-Za-z.\-]+', '-', str(part)).strip('-.')
    return re.sub(r'-{2,}', '-', s) or 'NA'


# CV Explorer's file name pattern: five fields separated by '_'
PATTERN_RE = re.compile(r'^(?P<anion>[^_]+)_(?P<station>[^_]+)_(?P<electrode>[^_]+)_'
                        r'(?P<meas>[^_]+)_(?P<laborant>[^_]+)$')


def guess_meta(path, root):
    """Anion / station / electrode / measurement / laborant. A file already
    named in CV Explorer's pattern keeps its name exactly; otherwise the
    fields are guessed from the path relative to the source folder (folder
    names included)."""
    rel = os.path.relpath(path, root) if root else os.path.basename(path)
    rel = rel.replace('\\', '/')
    stem = os.path.splitext(os.path.basename(path))[0]
    m = PATTERN_RE.match(stem)
    if m and all(re.fullmatch(r'[0-9A-Za-z.\-]+', v) for v in m.groupdict().values()):
        return {**m.groupdict(), 'relative_path': rel, 'named': 'kept'}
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
        'named': 'guessed',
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


def _source_root(sources):
    return os.path.abspath(sources[0]) if len(sources) == 1 and os.path.isdir(sources[0]) else None


# ---------------- keeping earlier results ----------------

def _stamp_of(csv_path):
    """When the existing result was written, for its archive folder name."""
    try:
        with open(mf.sidecar_path(csv_path), encoding='utf-8') as fh:
            rec = json.load(fh)
        # one folder per earlier run (its start time), else when it was written
        w = rec.get('batch_run') or rec.get('written', '')
        if w:
            return w.replace(':', '-')
    except Exception:
        pass
    return time.strftime('%Y-%m-%dT%H-%M-%S', time.localtime(os.path.getmtime(csv_path)))


def archive_previous(out_csv):
    """Move an existing result (CSV and settings record) that is about to be
    replaced into _previous/<when it was written>/. Returns that folder
    (relative), or '' if there was nothing to keep. Nothing is deleted."""
    if not os.path.exists(out_csv):
        return ''
    out_dir = os.path.dirname(out_csv)
    dest = os.path.join(out_dir, PREVIOUS_DIR, _stamp_of(out_csv))
    os.makedirs(dest, exist_ok=True)
    for src in (out_csv, mf.sidecar_path(out_csv)):
        if os.path.exists(src):
            target = os.path.join(dest, os.path.basename(src))
            if os.path.exists(target):       # same stamp twice: keep both
                base, ext = os.path.splitext(target)
                target = f"{base}-{int(time.time() * 1000)}{ext}"
            os.replace(src, target)
    return os.path.relpath(dest, out_dir)


def _keep_old_top_level_list(out_dir):
    """The first batch version wrote experiments.csv next to the results,
    where CV Explorer would load it as an experiment: move it to _previous."""
    old = os.path.join(out_dir, 'experiments.csv')
    if os.path.exists(old):
        dest = os.path.join(out_dir, PREVIOUS_DIR, time.strftime(
            '%Y-%m-%dT%H-%M-%S', time.localtime(os.path.getmtime(old))))
        os.makedirs(dest, exist_ok=True)
        os.replace(old, os.path.join(dest, 'experiments.csv'))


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


def run_one(path, out_csv, meta, settings, selection, preset, cycles, force, run_id='',
            use_cache=True):
    """Analyze one file and write its CSV and settings record. An earlier
    result is moved to _previous first. Returns a summary dict; never raises."""
    t0 = time.perf_counter()
    summary = {'source': path, 'output': os.path.basename(out_csv), 'status': '', 'rows': 0,
               'warnings': 0, 'errors': 0, 'missing_cycles': '', 'seconds': 0.0,
               'previous': '', **meta}
    try:
        fp = _fingerprint(path, selection, settings, cycles)
        old = None if force else _up_to_date(out_csv, fp)
        if old is not None:
            summary.update(status='up to date (skipped)', rows=old.get('rows', 0),
                           warnings=len(old.get('plausibility_warnings', [])),
                           errors=len(old.get('metric_errors', [])),
                           missing_cycles=old.get('missing_cycles', ''))
            return summary
        res = cv_core.analyze_file(path, settings, selection, cycles, use_cache=use_cache)
        summary['previous'] = archive_previous(out_csv)
        cv_core.write_rows_csv(out_csv, res['columns'], res['rows'])
        rec = mf.settings_record(selection, preset, settings, res['columns'],
                                 {os.path.basename(path)}, len(res['rows']), VERSION)
        rec['batch_fingerprint'] = fp
        rec['batch_run'] = run_id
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
              cycles=None, workers=None, force=False, progress=None, recursive=True,
              skip=(), use_cache=True, name=()):
    """Analyze every CV file under `sources` into `out_dir`. `progress(done,
    total, summary)` is called after each file. Returns the list of
    summaries (also written to _batch/experiments.csv)."""
    settings = settings or cv_core.default_settings()
    selection = mf.normalize_selection(selection or mf.builtin_preset('Default'))
    os.makedirs(out_dir, exist_ok=True)
    paths = find_data_files(sources, exclude=out_dir, recursive=recursive, skip=skip, name=name)
    names = output_names(paths, _source_root(sources))
    workers = max(1, int(workers or (os.cpu_count() or 2) - 1))
    run_id = time.strftime('%Y-%m-%dT%H:%M:%S')

    jobs = [(p, os.path.join(out_dir, names[p][0] + '.csv'), names[p][1]) for p in paths]
    summaries = []
    if workers == 1 or len(jobs) <= 1:
        for i, (p, o, m) in enumerate(jobs):
            s = run_one(p, o, m, settings, selection, preset, cycles, force, run_id,
                        use_cache)
            summaries.append(s)
            if progress:
                progress(i + 1, len(jobs), s)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(run_one, p, o, m, settings, selection, preset, cycles, force,
                              run_id, use_cache) for p, o, m in jobs]
            for i, f in enumerate(as_completed(futs)):
                s = f.result()
                summaries.append(s)
                if progress:
                    progress(i + 1, len(jobs), s)

    summaries.sort(key=lambda s: s['source'])
    bdir = os.path.join(out_dir, BATCH_DIR)
    os.makedirs(bdir, exist_ok=True)
    _keep_old_top_level_list(out_dir)
    cols = ['output', 'named', 'anion', 'station', 'electrode', 'meas', 'laborant', 'status', 'rows',
            'warnings', 'errors', 'missing_cycles', 'seconds', 'previous', 'relative_path',
            'source']
    with open(os.path.join(bdir, 'experiments.csv'), 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        w.writerows(summaries)
    write_combined(out_dir, summaries)
    with open(os.path.join(bdir, 'warnings_summary.txt'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(batch_warnings(out_dir, summaries)) + '\n')
    return summaries


def write_combined(out_dir, summaries):
    """_batch/all_cycles.csv: every experiment's rows in one table, with the
    experiment details in front. Built from the per-experiment CSVs, which
    stay the source. Columns are the union, in first-seen order."""
    tables, cols = [], []
    for s in summaries:
        p = os.path.join(out_dir, s['output'])
        if s['status'].startswith('FAILED') or not os.path.exists(p):
            continue
        with open(p, newline='', encoding='utf-8') as fh:
            r = csv.reader(fh)
            head = next(r, [])
            rows = list(r)
        for c in head:
            if c not in cols:
                cols.append(c)
        tables.append((s, head, rows))
    path = os.path.join(out_dir, BATCH_DIR, 'all_cycles.csv')
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(META_COLS + cols)
        for s, head, rows in tables:
            meta = [os.path.splitext(s['output'])[0]] + [s.get(k, '') for k in META_COLS[1:]]
            pos = {c: i for i, c in enumerate(head)}
            for row in rows:
                w.writerow(meta + [row[pos[c]] if c in pos and pos[c] < len(row) else ''
                                   for c in cols])
    return path


def batch_warnings(out_dir, summaries):
    """Plausibility warnings of the whole run, by check and column, as a
    share of the experiments (read from the settings records)."""
    import cv_preflight
    flags = {}
    for s in summaries:
        side = mf.sidecar_path(os.path.join(out_dir, s['output']))
        try:
            with open(side, encoding='utf-8') as fh:
                flags[s['output']] = [tuple(f) for f in
                                      json.load(fh).get('plausibility_warnings', [])]
        except Exception:
            continue
    return (["PLAUSIBILITY CHECKS over the whole run", "-" * 78]
            + cv_preflight.warnings_summary(flags, len(flags)))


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


# ---------------- command line ----------------

def preflight_main(a, settings, selection, cycles, t0):
    import cv_preflight
    paths = find_data_files(a.sources, exclude=a.out, recursive=not a.top_only, skip=a.skip,
                            name=[n.strip() for n in a.name.split(',') if n.strip()])
    names = output_names(paths, _source_root(a.sources))
    print(f"Preflight: {len(paths)} file(s), {a.sample} cycle(s) each ...", flush=True)
    results = cv_preflight.run_preflight(paths, names, settings, selection, cycles,
                                         a.sample, a.workers or None)
    an_w, ca_w = mf.effective_windows(selection, settings)   # Metrics windows win
    lines = cv_preflight.report(results, dict(settings, anodic_window_V=list(an_w),
                                              cathodic_window_V=list(ca_w)), cycles)
    print('\n'.join(lines))
    bdir = os.path.join(a.out, BATCH_DIR)
    os.makedirs(bdir, exist_ok=True)
    with open(os.path.join(bdir, 'preflight.txt'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')
    rows = cv_preflight.per_file_rows(results)
    with open(os.path.join(bdir, 'preflight.csv'), 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ['experiment'])
        w.writeheader()
        w.writerows(rows)
    print(f"\n{time.perf_counter() - t0:.1f} s. Report: {os.path.join(bdir, 'preflight.txt')}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument('sources', nargs='+', help='folders and/or files')
    ap.add_argument('--out', required=True, help='output folder')
    ap.add_argument('--check', action='store_true', help='preflight report only')
    ap.add_argument('--sample', type=int, default=3, help='cycles per file for --check')
    ap.add_argument('--cycles', default='', help='e.g. "10,100,500,1000" (default: all)')
    ap.add_argument('--pm', type=int, default=0, help='widen every cycle by +/- this many')
    ap.add_argument('--preset', default='Default')
    ap.add_argument('--workers', type=int, default=0, help='parallel processes (default: cores - 1)')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--no-cache', action='store_true',
                    help='do not use / fill the local cache of parsed files')
    ap.add_argument('--skip', action='append', default=[], metavar='PATTERN',
                    help='leave out files whose name matches, e.g. "*DEINTER*" (repeatable)')
    ap.add_argument('--top-only', action='store_true',
                    help='only the files directly in the source folder(s), not in subfolders')
    ap.add_argument('--ref', default='RHE', help='reference electrode (as in the program)')
    ap.add_argument('--ph', type=float, default=14.0)
    ap.add_argument('--an', default='1.35,1.50', help='anodic peak window, V vs RHE')
    ap.add_argument('--cath', default='1.25,1.40', help='cathodic peak window, V vs RHE')
    ap.add_argument('--settings', help='analysis settings as a .json (the format of the settings '
                                       'record); replaces --ref, --ph, --an, --cath')
    ap.add_argument('--name', default='', help='only files whose name contains one of these '
                                               '(comma separated)')
    ap.add_argument('--preset-label', default='', help='name written into the settings records')
    a = ap.parse_args(argv)

    settings = cv_core.default_settings()
    settings.update({'reference_electrode': a.ref, 'pH': a.ph,
                     'anodic_window_V': [float(x) for x in a.an.split(',')],
                     'cathodic_window_V': [float(x) for x in a.cath.split(',')]})
    if a.settings:
        with open(a.settings, encoding='utf-8') as fh:
            settings.update(json.load(fh))
    selection, preset = load_selection(a.preset)
    if a.preset_label:
        preset = a.preset_label
    name_filter = [n.strip() for n in a.name.split(',') if n.strip()]
    cycles = cv_core.parse_cycle_list(a.cycles, a.pm)
    t0 = time.perf_counter()

    if a.check:
        return preflight_main(a, settings, selection, cycles, t0)

    def progress(done, total, s):
        print(f"[{done}/{total}] {s['status']:<22} {s['rows']:>5} rows  {s['seconds']:>6.1f} s  "
              f"{s['output']}", flush=True)

    res = run_batch(a.sources, a.out, settings, selection, preset, cycles,
                    a.workers or None, a.force, progress, recursive=not a.top_only,
                    skip=a.skip, use_cache=not a.no_cache, name=name_filter)
    n_rows = sum(s['rows'] for s in res)
    failed = [s for s in res if s['status'].startswith('FAILED')]
    bdir = os.path.join(a.out, BATCH_DIR)
    print()
    with open(os.path.join(bdir, 'warnings_summary.txt'), encoding='utf-8') as fh:
        print(fh.read())
    kept = [s for s in res if s.get('previous')]
    print(f"{len(res)} file(s), {n_rows} cycle row(s), {len(failed)} failed, "
          f"{time.perf_counter() - t0:.1f} s.")
    if kept:
        print(f"{len(kept)} earlier result(s) kept in {os.path.join(a.out, PREVIOUS_DIR)}")
    print(f"List: {os.path.join(bdir, 'experiments.csv')}\n"
          f"All cycles in one table: {os.path.join(bdir, 'all_cycles.csv')}")
    for s in failed:
        print(f"  {s['relative_path']}: {s['status']}")
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
