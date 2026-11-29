"""
Check that the batch runner (analyzer/cv_batch.py) gives exactly the same
CSV as the program itself, for the same files, metric selection and
analysis settings.

    python tests/compare_batch.py FILE [FILE ...]
    python tests/compare_batch.py --preset Everything --smoothing sg FILE ...

--smoothing  none (the program's default) | ma (moving average, 7 points) |
             sg (Savitzky-Golay, 11 points, order 3)

Exit code 0 when every file matches.
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, 'analyzer'))
sys.path.insert(0, HERE)

import cv_batch                 # noqa: E402
import cv_core                  # noqa: E402
import metric_families as mf    # noqa: E402
from compare_exports import compare  # noqa: E402

SMOOTHING = {
    'none': {'method': 'None', 'window': 9, 'savgol_poly': 2, 'for_peaks': False,
             'for_derivatives': True},
    'ma': {'method': 'Moving average', 'window': 7, 'savgol_poly': 2, 'for_peaks': False,
           'for_derivatives': True},
    'sg': {'method': 'Savitzky-Golay', 'window': 11, 'savgol_poly': 3, 'for_peaks': False,
           'for_derivatives': True},
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument('files', nargs='+')
    ap.add_argument('--preset', default='Default')
    ap.add_argument('--selection', help='a .json metric selection instead of --preset')
    ap.add_argument('--smoothing', default='none', choices=sorted(SMOOTHING))
    a = ap.parse_args()
    files = []
    for pat in a.files:
        files += sorted(glob.glob(os.path.expanduser(pat))) or [pat]
    files = [os.path.abspath(f) for f in files]

    work = tempfile.mkdtemp(prefix='cv_batch_cmp_')
    settings = cv_core.default_settings()
    settings['smoothing'] = SMOOTHING[a.smoothing]
    if a.selection:
        selection = mf.normalize_selection(json.load(open(a.selection, encoding='utf-8')))
        a.preset = os.path.basename(a.selection)
    else:
        selection = mf.builtin_preset(a.preset)
    sel_f, set_f = os.path.join(work, 'sel.json'), os.path.join(work, 'set.json')
    json.dump(selection, open(sel_f, 'w'))
    json.dump(settings, open(set_f, 'w'))

    gui_dir, batch_dir = os.path.join(work, 'program'), os.path.join(work, 'batch')
    res = subprocess.run([sys.executable, os.path.join(HERE, 'export_headless.py'),
                          '--selection', sel_f, '--settings', set_f,
                          os.path.join(REPO, 'analyzer'), gui_dir] + files,
                         capture_output=True, text=True)
    if res.returncode:
        print(res.stdout, res.stderr)
        return 1
    summaries = cv_batch.run_batch(files, batch_dir, settings, selection, a.preset, workers=4)

    ok = True
    for s in summaries:
        ref = os.path.join(gui_dir, os.path.basename(s['source']) + '.csv')
        new = os.path.join(batch_dir, s['output'])
        d = compare(ref, new, 1e-12)
        print(("identical  " if not d else "DIFFERENT  ") + os.path.basename(s['source']))
        for line in d:
            print("    " + line)
        ok = ok and not d
    print(f"preset {a.preset}, smoothing {a.smoothing}: "
          + ("ALL IDENTICAL" if ok else "DIFFERENCES FOUND"))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
