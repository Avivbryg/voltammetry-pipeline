"""
Run CV Analyzer without its window and export one CSV per input file.

Used by compare_exports.py, which runs it once with the code in this checkout
and once with the code of another git ref, in separate processes, so the two
versions of cv_analyzer never share a module.

Usage:
    python tests/export_headless.py ANALYZER_DIR OUT_DIR FILE [FILE ...]

Every cycle of every file is analyzed with the program's default settings
(pH, reference, windows, smoothing as on a fresh start), and the result is
written to OUT_DIR/<file name>.csv exactly as "Export Analysis CSV" writes it.
"""

import os
import sys


def main(argv):
    if len(argv) < 4:
        print(__doc__)
        return 2
    analyzer_dir, out_dir, files = argv[1], argv[2], argv[3:]
    sys.path.insert(0, os.path.abspath(analyzer_dir))

    import tkinter as tk
    import cv_analyzer as cva

    root = tk.Tk()
    root.withdraw()
    app = cva.CVApp(root)
    # Nothing that CVApp schedules (tutorial, auto-plot) may run here.
    for job in root.tk.call('after', 'info'):
        root.after_cancel(job)

    os.makedirs(out_dir, exist_ok=True)
    for path in files:
        path = os.path.abspath(path)
        _, _, E, I, t, cyc, meta = cva.read_mpt(path)
        app.cache[path] = {'E': E, 'I': I, 't': t, 'cyc': cyc,
                           'ocv': meta.get('ocv', False)}
        pairs = [(path, int(c)) for c in sorted(set(cyc))]
        n = app.run_analysis(pairs, interactive=False)
        out = os.path.join(out_dir, os.path.basename(path) + '.csv')
        ok, err = app._write_analysis_csv(out)
        if not ok:
            print(f"ERROR writing {out}: {err}")
            return 1
        print(f"{os.path.basename(path)}: {n} rows, "
              f"{app._last_analysis_seconds:.1f} s -> {out}")
    root.destroy()
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
