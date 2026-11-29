"""
Run CV Analyzer without its window and export one CSV per input file.

Used by compare_exports.py, which runs it once with the code in this checkout
and once with the code of another git ref, in separate processes, so the two
versions of cv_analyzer never share a module.

Usage:
    python tests/export_headless.py [--selection SEL.json] [--settings SET.json]
                                    ANALYZER_DIR OUT_DIR FILE [FILE ...]

Every cycle of every file is analyzed with the program's default settings
(pH, reference, windows, smoothing as on a fresh start) and the Default
metric preset, or the metric selection in SEL.json (and the analysis
settings in SET.json, in the settings-record format), and the result is
written to OUT_DIR/<file name>.csv exactly as "Export Analysis CSV" writes it,
with its settings record (<file name>.settings.json).
"""

import os
import sys


def main(argv):
    if len(argv) < 4:
        print(__doc__)
        return 2
    selection_file = settings_file = None
    while len(argv) > 2 and argv[1] in ('--selection', '--settings'):
        if argv[1] == '--selection':
            selection_file = argv[2]
        else:
            settings_file = argv[2]
        argv = argv[:1] + argv[3:]
    analyzer_dir, out_dir, files = argv[1], argv[2], argv[3:]
    sys.path.insert(0, os.path.abspath(analyzer_dir))

    import json
    import tkinter as tk
    import cv_analyzer as cva

    root = tk.Tk()
    root.withdraw()
    app = cva.CVApp(root)
    # Nothing that CVApp schedules (tutorial, auto-plot) may run here.
    for job in root.tk.call('after', 'info'):
        root.after_cancel(job)

    # Analyzers with metric selection: use the Default preset (or the given
    # selection file), never the selection saved on this computer, and do
    # not save anything.
    if hasattr(app, 'set_metric_selection'):
        if selection_file:
            with open(selection_file, encoding='utf-8') as fh:
                sel = json.load(fh)
            app.set_metric_selection(sel, preset='custom', save=False)
        else:
            app.set_metric_selection(cva.mf.builtin_preset('Default'), preset='Default', save=False)
    elif selection_file:
        print("ERROR: this analyzer version has no metric selection")
        return 2

    # Analysis settings in the format of the settings record
    # (cv_core.default_settings): set the program's fields to them.
    if settings_file:
        with open(settings_file, encoding='utf-8') as fh:
            st = json.load(fh)
        app.ref_var.set(st['reference_electrode'])
        app.ph_var.set(str(st['pH']))
        app.an_low.set(str(st['anodic_window_V'][0])); app.an_high.set(str(st['anodic_window_V'][1]))
        app.cath_low.set(str(st['cathodic_window_V'][0])); app.cath_high.set(str(st['cathodic_window_V'][1]))
        app.onset_min_run.set(int(st['onset_min_run']))
        sm = st['smoothing']
        app.smooth_method.set(sm['method'])
        app.smooth_window_i.set(int(sm['window']))
        app.savgol_poly.set(str(sm['savgol_poly']))
        app.use_smoothing_for_peaks.set(bool(sm['for_peaks']))
        app.use_smoothing_for_derivatives.set(bool(sm['for_derivatives']))
        for job in root.tk.call('after', 'info'):   # traces may schedule a replot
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
