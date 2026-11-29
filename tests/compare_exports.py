"""
Check that a change to CV Analyzer leaves the exported CSV unchanged.

Exports the given files twice, once with the code in this checkout and once
with the code of a git ref (default: main), and compares the two CSV files:
same columns in the same order, same rows, and every number equal within a
tolerance (default 1e-12, relative or absolute). Empty cells must be empty in
both.

Usage:
    python tests/compare_exports.py FILE [FILE ...]
    python tests/compare_exports.py --ref main --tol 1e-12 sample_data/demo_large/*.csv
    python tests/compare_exports.py --keep out_dir FILE ...   # keep the CSVs

Exit code 0 when every file matches, 1 otherwise.
"""

import argparse
import csv
import glob
import math
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
HEADLESS = os.path.join(HERE, 'export_headless.py')


def run_export(analyzer_dir, out_dir, files):
    cmd = [sys.executable, HEADLESS, analyzer_dir, out_dir] + list(files)
    res = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write(res.stdout)
    if res.returncode != 0:
        sys.stderr.write(res.stderr)
        raise SystemExit(f"export failed with {analyzer_dir}")


def read_csv(path):
    with open(path, newline='', encoding='utf-8') as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def same_value(a, b, tol):
    if a == b:
        return True
    if a == '' or b == '':
        return False
    try:
        x, y = float(a), float(b)
    except ValueError:
        return False
    if math.isnan(x) and math.isnan(y):
        return True
    return abs(x - y) <= tol * max(1.0, abs(x), abs(y))


def compare(ref_csv, new_csv, tol, max_report=10):
    """Return a list of differences (empty when the files match)."""
    h_ref, r_ref = read_csv(ref_csv)
    h_new, r_new = read_csv(new_csv)
    diffs = []
    if h_ref != h_new:
        missing = [c for c in h_ref if c not in h_new]
        extra = [c for c in h_new if c not in h_ref]
        diffs.append(f"columns differ: missing {missing}, extra {extra}"
                     + ("" if missing or extra else " (same set, different order)"))
        return diffs
    if len(r_ref) != len(r_new):
        diffs.append(f"row count {len(r_ref)} vs {len(r_new)}")
        return diffs
    for i, (a, b) in enumerate(zip(r_ref, r_new)):
        for col, va, vb in zip(h_ref, a, b):
            if not same_value(va, vb, tol):
                diffs.append(f"row {i + 1} ({a[0]} cycle {a[1]}), {col}: {va!r} vs {vb!r}")
                if len(diffs) >= max_report:
                    diffs.append("...")
                    return diffs
    return diffs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument('files', nargs='+')
    ap.add_argument('--ref', default='main', help='git ref to compare against (default main)')
    ap.add_argument('--tol', type=float, default=1e-12)
    ap.add_argument('--keep', help='folder to keep the exported CSV files in')
    args = ap.parse_args()

    # Expand wildcards here too: cmd.exe and PowerShell pass "*.mpt" as is.
    files = []
    for pattern in args.files:
        hits = sorted(glob.glob(os.path.expanduser(pattern)))
        if not hits and not os.path.exists(os.path.expanduser(pattern)):
            raise SystemExit(f"no file matches {pattern}")
        files += [os.path.abspath(f) for f in (hits or [os.path.expanduser(pattern)])]
    work = tempfile.mkdtemp(prefix='cv_compare_')
    tree = os.path.join(work, 'ref_tree')
    try:
        subprocess.run(['git', '-C', REPO, 'worktree', 'add', '--detach', tree, args.ref],
                       check=True, capture_output=True, text=True)
        out_ref = os.path.join(args.keep or work, 'ref')
        out_new = os.path.join(args.keep or work, 'new')
        print(f"--- export with {args.ref}")
        run_export(os.path.join(tree, 'analyzer'), out_ref, files)
        print("--- export with this checkout")
        run_export(os.path.join(REPO, 'analyzer'), out_new, files)

        print("--- compare")
        ok = True
        for f in files:
            name = os.path.basename(f) + '.csv'
            d = compare(os.path.join(out_ref, name), os.path.join(out_new, name), args.tol)
            if d:
                ok = False
                print(f"DIFFERENT  {name}")
                for line in d:
                    print("    " + line)
            else:
                print(f"identical  {name}")
        print("ALL IDENTICAL" if ok else "DIFFERENCES FOUND")
        return 0 if ok else 1
    finally:
        subprocess.run(['git', '-C', REPO, 'worktree', 'remove', '--force', tree],
                       capture_output=True)
        shutil.rmtree(work, ignore_errors=True)


if __name__ == '__main__':
    sys.exit(main())
