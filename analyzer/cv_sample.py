"""
Read a sample of cycles from many CV files, in parallel, for the Test
button of the Metrics panel (and for quick checks from the command line).

Only the sampled cycles are kept, so the result is small and a Test on
dozens of experiments takes seconds once the sample is loaded.

    python analyzer/cv_sample.py SOURCE --out sample.pkl [options]

Files:
  --files all | spread:N | random:N      (default spread:5)
  --name TEXT[,TEXT]   keep files whose name contains any of these
  --skip PATTERN       leave out matching file names (repeatable)
  --top-only           not in subfolders
Cycles per file:
  --cycles fml:N       first ... last, N spread evenly (default fml:3)
           list:1-10,65,998   these cycles (+/- --pm)
           every:K     every K-th cycle
           random:K    K random cycles
  --pm N --seed N --workers N

The output is a pickle: {'files': {path: {'ocv', 'cycles_all',
'data': {cycle: (E, I, t)}}}, 'errors': {...}, 'description': str}.
Progress lines "PROGRESS done total" go to stdout.
"""

import argparse
import fnmatch
import os
import pickle
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import cv_core  # noqa: E402  (no Tk)


# ---------------- choosing ----------------

def list_files(sources, recursive=True, skip=(), name=()):
    out = []
    for src in sources:
        src = os.path.abspath(src)
        if os.path.isfile(src):
            out.append(src)
            continue
        for root, dirs, files in os.walk(src):
            dirs.sort()
            if not recursive:
                dirs[:] = []
            for fn in sorted(files):
                low = fn.lower()
                if any(fnmatch.fnmatch(low, p.lower()) for p in skip):
                    continue
                if name and not any(n.lower() in low for n in name):
                    continue
                p = os.path.join(root, fn)
                if cv_core.is_cv_data_file(p):
                    out.append(p)
    return out


def pick_files(paths, rule, seed=0):
    """rule: 'all', 'spread:N' or 'random:N'."""
    kind, _, arg = rule.partition(':')
    if kind == 'all' or not paths:
        return list(paths)
    n = max(1, int(arg or 5))
    if n >= len(paths):
        return list(paths)
    if kind == 'random':
        return sorted(random.Random(seed).sample(list(paths), n))
    pos = np.linspace(0, len(paths) - 1, n).round().astype(int)
    return [paths[i] for i in sorted(set(pos))]


def pick_cycles(have, rule, pm=0, seed=0):
    """Cycles of one file. rule: 'fml:N', 'list:1-10,65', 'every:K', 'random:K'."""
    have = sorted(have)
    if not have:
        return []
    kind, _, arg = rule.partition(':')
    if kind == 'list':
        want = set(cv_core.parse_cycle_list(arg, pm) or [])
        return [c for c in have if c in want]
    if kind == 'every':
        k = max(1, int(arg or 100))
        return [c for c in have if (c - have[0]) % k == 0]
    if kind == 'random':
        k = min(len(have), max(1, int(arg or 10)))
        return sorted(random.Random(seed).sample(have, k))
    n = min(len(have), max(1, int(arg or 3)))           # fml: first ... last
    pos = np.linspace(0, len(have) - 1, n).round().astype(int)
    return sorted({have[i] for i in pos})


def describe(files_rule, cycles_rule, pm, n_files, n_cycles, name=(), skip=()):
    f = {'all': 'all files', 'spread': 'files spread over the folder',
         'random': 'random files'}[files_rule.partition(':')[0]]
    c = cycles_rule.partition(':')
    cd = {'fml': f"first ... last ({c[2] or 3} per file)", 'list': f"cycles {c[2]}" + (f" ±{pm}" if pm else ""),
          'every': f"every {c[2]}th cycle", 'random': f"{c[2]} random cycles per file"}[c[0]]
    extra = (f"; names containing {', '.join(name)}" if name else "") + \
            (f"; skipping {', '.join(skip)}" if skip else "")
    return f"{n_files} {f}{extra}; {cd}: {n_cycles} cycles"


# ---------------- reading (worker) ----------------

def sample_one(path, cycles_rule, pm, seed, use_cache=True):
    """Read one file (through the local cache) and keep only the sampled
    cycles. Never raises."""
    try:
        E, I, t, cyc, meta = cv_core.read_cached(path, use_cache)
        have = sorted(set(int(c) for c in cyc))
        data = {}
        for c in pick_cycles(have, cycles_rule, pm, seed):
            m = cyc == c
            data[c] = (E[m].copy(), I[m].copy(), t[m].copy())
        return path, {'ocv': bool(meta.get('ocv', False)), 'cycles_all': have, 'data': data}, None
    except Exception as e:
        return path, None, f"{type(e).__name__}: {e}"


def load_sample(sources, files_rule='spread:5', cycles_rule='fml:3', pm=0, seed=0,
                recursive=True, skip=(), name=(), workers=None, progress=None):
    paths = pick_files(list_files(sources, recursive, skip, name), files_rule, seed)
    workers = max(1, int(workers or (os.cpu_count() or 2) - 1))
    out = {'files': {}, 'errors': {}}
    if workers == 1 or len(paths) <= 1:
        it = (sample_one(p, cycles_rule, pm, seed) for p in paths)
        results = it
    else:
        ex = ProcessPoolExecutor(max_workers=min(workers, len(paths)))
        futs = [ex.submit(sample_one, p, cycles_rule, pm, seed) for p in paths]
        results = (f.result() for f in as_completed(futs))
    for i, (p, res, err) in enumerate(results):
        if err:
            out['errors'][p] = err
        else:
            out['files'][p] = res
        if progress:
            progress(i + 1, len(paths))
    if workers > 1 and len(paths) > 1:
        ex.shutdown()
    n_cyc = sum(len(v['data']) for v in out['files'].values())
    out['description'] = describe(files_rule, cycles_rule, pm, len(out['files']), n_cyc,
                                  name, skip)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument('sources', nargs='+')
    ap.add_argument('--out', required=True)
    ap.add_argument('--files', default='spread:5')
    ap.add_argument('--cycles', default='fml:3')
    ap.add_argument('--pm', type=int, default=0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--name', default='')
    ap.add_argument('--skip', action='append', default=[])
    ap.add_argument('--top-only', action='store_true')
    ap.add_argument('--workers', type=int, default=0)
    a = ap.parse_args(argv)
    t0 = time.perf_counter()
    name = [n.strip() for n in a.name.split(',') if n.strip()]
    res = load_sample(a.sources, a.files, a.cycles, a.pm, a.seed, not a.top_only, a.skip, name,
                      a.workers or None,
                      progress=lambda d, n: print(f"PROGRESS {d} {n}", flush=True))
    res['seconds'] = time.perf_counter() - t0
    with open(a.out, 'wb') as fh:
        pickle.dump(res, fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"DONE {res['description']} ({res['seconds']:.1f} s)", flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
