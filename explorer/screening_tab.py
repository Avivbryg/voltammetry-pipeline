"""
CV Explorer - Screening tab: which parameters go together with a target
parameter across experiments (see screening.py for the method).

Left: target, method, cycles N, the change N1 -> N2, absolute or
self-normalized values. Right: the summary table (one row per measurement
type and parameter, sorted by consistency) and, for the selected row,
three plots: r against N, the target against the parameter at one N
(coloured by anion), and the parameter by anion over the cycles.
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

import screening as sc
import param_names as pn

TAB_TEXT = "Screening"


def _ints(text):
    out = []
    for part in str(text).replace(';', ',').split(','):
        part = part.strip()
        if part:
            out.append(int(float(part)))
    return out


class ScreeningTab:
    def __init__(self, app):
        self.app = app
        self.summary = None
        self.long = None
        self.cross = None
        self._job = None
        self._quiet = False
        self._ran = None          # the settings of the last run (see _signature)
        root = ttk.Frame(app.nb)
        self.tab = root
        app.nb.add(root, text=TAB_TEXT)

        left = ttk.Frame(root, width=300)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        right = ttk.PanedWindow(root, orient=tk.VERTICAL)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        def row(label, widget_factory, default=None):
            ttk.Label(left, text=label).pack(anchor='w', pady=(6, 0))
            w = widget_factory()
            w.pack(anchor='w', fill=tk.X)
            if default is not None:
                if isinstance(w, ttk.Combobox):
                    w.set(default)
                else:
                    w.insert(0, default)
            return w

        self.target = row("Target parameter", lambda: ttk.Combobox(left, state='readonly', width=32))
        self.method = row("Method", lambda: ttk.Combobox(left, state='readonly', width=32,
                                                          values=['spearman', 'pearson']),
                          'spearman')
        self.cycles = row("Cycles N (comma separated)", lambda: ttk.Entry(left, width=34),
                          "10, 30, 65, 100, 300, 998")
        self.pm = row("± cycles around each N (median)", lambda: ttk.Entry(left, width=8), "2")
        self.change = row("Change from N1 to N2", lambda: ttk.Entry(left, width=34), "65, 998")

        ttk.Label(left, text="Values").pack(anchor='w', pady=(6, 0))
        self.norm = tk.StringVar(value='absolute')
        ttk.Radiobutton(left, text="absolute", value='absolute',
                        variable=self.norm, command=self.schedule).pack(anchor='w')
        nr = ttk.Frame(left)
        nr.pack(anchor='w', fill=tk.X)
        ttk.Radiobutton(nr, text="relative to cycles", value='normalized',
                        variable=self.norm, command=self.schedule).pack(side=tk.LEFT)
        self.ref = ttk.Entry(nr, width=9)
        self.ref.insert(0, "50-80")
        self.ref.pack(side=tk.LEFT, padx=(4, 0))
        ttk.Label(left, text="(ΔmV for potentials, % for currents\nand charges, per experiment)",
                  foreground='#666666').pack(anchor='w')

        ttk.Label(left, text="Uses the experiments of the current filter\n"
                             "(anion / type at the top). Correlations are\n"
                             "computed within each measurement type.",
                  foreground='#666666', justify='left').pack(anchor='w', pady=(10, 0))
        bf = ttk.Frame(left)
        bf.pack(anchor='w', pady=(10, 0), fill=tk.X)
        ttk.Button(bf, text="Run screening", command=self.run).pack(side=tk.LEFT)
        ttk.Button(bf, text="Export table…", command=self.export).pack(side=tk.LEFT, padx=(6, 0))
        self.status = ttk.Label(left, text="", foreground='#0a4d8c', wraplength=280, justify='left')
        self.status.pack(anchor='w', pady=(8, 0))

        # summary table
        top = ttk.Frame(right)
        right.add(top, weight=1)
        self.tree = ttk.Treeview(top, show='headings', height=10)
        ys = ttk.Scrollbar(top, orient='vertical', command=self.tree.yview)
        xs = ttk.Scrollbar(top, orient='horizontal', command=self.tree.xview)
        self.tree.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        ys.pack(side=tk.RIGHT, fill=tk.Y)
        xs.pack(side=tk.BOTTOM, fill=tk.X)
        self.tree.pack(fill=tk.BOTH, expand=True)
        self.tree.tag_configure('derived', foreground='#9a9a9a')
        self.tree.bind('<<TreeviewSelect>>', lambda e: self.plot_selected())

        # plots
        bottom = ttk.Frame(right)
        right.add(bottom, weight=2)
        ctl = ttk.Frame(bottom)
        ctl.pack(fill=tk.X)
        ttk.Label(ctl, text="Scatter at N:").pack(side=tk.LEFT)
        self.scatter_n = ttk.Combobox(ctl, state='readonly', width=8)
        self.scatter_n.pack(side=tk.LEFT, padx=(4, 0))
        self.scatter_n.bind('<<ComboboxSelected>>', lambda e: self.plot_selected())
        self.fig = Figure(figsize=(10, 3.6), dpi=100, constrained_layout=True)
        self.canvas = FigureCanvasTkAgg(self.fig, master=bottom)
        NavigationToolbar2Tk(self.canvas, bottom).update()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        app.nb.bind('<<NotebookTabChanged>>', self._on_tab, add='+')
        # any change re-runs (the cycle boxes on Enter or when left)
        for w in (self.target, self.method):
            w.bind('<<ComboboxSelected>>', lambda e: self.schedule(), add='+')
        for w in (self.cycles, self.pm, self.change, self.ref):
            w.bind('<Return>', lambda e: self.schedule(), add='+')
            w.bind('<FocusOut>', lambda e: self.schedule(), add='+')

    def _signature(self):
        return (tuple(self.app._get_filtered_experiment_stems()), len(self.app.experiments),
                pn.cb_get(self.target), self.method.get(), self.cycles.get(), self.pm.get(),
                self.change.get(), self.norm.get(), self.ref.get())

    def schedule(self, delay=300):
        """Run again shortly, if the tab is in view and something changed."""
        if self._job is not None:
            self.app.after_cancel(self._job)
        self._job = self.app.after(delay, self._auto_run)

    def _auto_run(self):
        self._job = None
        if self.app.nb.select() != str(self.tab) or not self.app.experiments:
            return
        if self._signature() == self._ran:
            return
        self._quiet = True
        try:
            self.run()
        finally:
            self._quiet = False

    def _msg(self, kind, text):
        if self._quiet:
            self.status.config(text=text)
        else:
            getattr(messagebox, kind)("Screening", text)

    # ---------------- data ----------------
    def _on_tab(self, _e=None):
        if self.app.nb.select() == str(self.tab):
            self.refresh_targets()
            self.schedule(50)

    def refresh_targets(self):
        stems = self.app._get_filtered_experiment_stems()
        params = sorted({p for s in stems for p in self.app.experiments[s].numeric_cols
                         if p not in sc.NOT_PARAMS and not p.startswith('flag_')})
        keep = pn.cb_get(self.target)
        if keep not in params:
            keep = 'cathodic_E_raw' if 'cathodic_E_raw' in params else (params[0] if params else None)
        pn.set_combobox(self.target, params, keep=keep)

    def refresh_names(self):
        """Columns renamed, or names switched: the target box, table and plots."""
        self.refresh_targets()
        if self.summary is not None:
            sel = self.tree.selection()
            self._fill_table(self.summary, self.cycles_used)
            if sel and self.tree.exists(sel[0]):
                self.tree.selection_set(sel[0])
            self.plot_selected()

    def _long_table(self):
        parts = []
        for stem in self.app._get_filtered_experiment_stems():
            exp = self.app.experiments[stem]
            d = exp.df.copy()
            meta = {'experiment': stem, 'anion': exp.meta.get('anion', 'Unknown'),
                    'station': exp.meta.get('station', ''), 'electrode': exp.meta.get('electrode', ''),
                    'meas': exp.meta.get('experimenttype', 'Unknown'),
                    'laborant': exp.meta.get('operator', '')}
            for i, (k, v) in enumerate(meta.items()):
                d.insert(i, k, v)
            parts.append(d)
        return pd.concat(parts, ignore_index=True) if parts else None

    # ---------------- run ----------------
    def run(self):
        target = pn.cb_get(self.target)
        if not target:
            self.refresh_targets()
            target = pn.cb_get(self.target)
        df = self._long_table()
        if df is None or not target:
            self._msg('showwarning', "Load experiments first (a results folder).")
            return
        try:
            cycles = _ints(self.cycles.get())
            pm = int(self.pm.get())
            n1, n2 = _ints(self.change.get())[:2]
            ref = tuple(_ints(self.ref.get().replace('-', ',')))[:2]
        except Exception:
            self._msg('showerror', "Check the cycle numbers (N, ±, N1/N2, reference).")
            return
        params = [p for p in sc.param_columns(df)]
        if target not in params:
            self._msg('showerror', f"'{pn.name(target)}' has no values in these experiments.")
            return
        self._ran = self._signature()
        prev = self.tree.selection()
        prev = tuple(self.summary.loc[int(prev[0]), ['group', 'param']]) if (
            prev and self.summary is not None) else None
        normalized = self.norm.get() == 'normalized'
        if normalized:
            df = sc.normalize(df, ref=ref, params=params)
        self.app.config(cursor='watch')
        self.app.update_idletasks()
        try:
            method = self.method.get()
            cross = sc.cross_section(df, target, cycles, pm, method, params=params)
            chg = sc.change(df, target, n1, n2, pm, method, params=params)
            s = sc.summary(cross, chg, target, params)
        finally:
            self.app.config(cursor='')
        self.long, self.cross, self.summary = df, cross, s
        self.normalized, self.cycles_used, self.pm_used = normalized, cycles, pm
        self.scatter_n['values'] = cycles
        self.scatter_n.set(str(cycles[len(cycles) // 2]))
        self._fill_table(s, cycles)
        if prev is not None:          # the row shown before, if it is still there
            hit = s.index[(s['group'] == prev[0]) & (s['param'] == prev[1])]
            if len(hit):
                self.tree.selection_set(str(hit[0]))
                self.tree.see(str(hit[0]))
        groups = ', '.join(f"{g} ({cross[(cross['group'] == g)]['n'].max()} exp.)"
                           for g in sorted(cross['group'].unique()))
        self.status.config(text=f"{len(params) - 1} parameters × {len(cycles)} cycles; "
                                f"groups: {groups}. Grey rows contain the target by "
                                f"definition. Select a row for its plots.")

    def _fill_table(self, s, cycles):
        cols = ['group', 'param', 'median_r', 'same_sign'] + [f'r@{n}' for n in cycles] + \
               ['r_change', 'q_change', 'min_q']
        cols = [c for c in cols if c in s.columns]
        self.tree.delete(*self.tree.get_children())
        self.tree['columns'] = cols
        for c in cols:
            self.tree.heading(c, text=c)
            self.tree.column(c, width=230 if c == 'param' else (130 if c == 'group' else 72),
                             anchor='w' if c in ('group', 'param') else 'e', stretch=False)

        def fmt(v):
            if isinstance(v, (float, np.floating)):
                return '' if not np.isfinite(v) else f"{v:.2f}" if abs(v) >= 0.01 else f"{v:.0e}"
            return str(v)
        for i, r in s.iterrows():
            vals = [pn.name(r[c]) if c == 'param' else fmt(r.get(c, '')) for c in cols]
            self.tree.insert('', 'end', iid=str(i), values=vals,
                             tags=('derived',) if r['derived_from_target'] else ())

    def export(self):
        if self.summary is None:
            return
        fn = filedialog.asksaveasfilename(defaultextension='.csv',
                                          initialfile=f"screening_{pn.cb_get(self.target)}.csv")
        if fn:
            self.summary.to_csv(fn, index=False)
            self.status.config(text=f"Saved {fn}")

    # ---------------- plots ----------------
    def plot_selected(self):
        sel = self.tree.selection()
        if not sel or self.summary is None:
            return
        r = self.summary.loc[int(sel[0])]
        g, p, target = r['group'], r['param'], pn.cb_get(self.target)
        n = int(self.scatter_n.get() or self.cycles_used[0])
        unit = lambda q: sc.unit_of(q, self.normalized)
        self.fig.clear()
        a1, a2, a3 = self.fig.subplots(1, 3)

        cs = self.cross[self.cross['param'] == p]
        for grp, sub in cs.groupby('group'):
            a1.plot(sub['N'], sub['r'], 'o-', label=grp, lw=2 if grp == g else 1)
        a1.axhline(0, color='k', lw=0.6)
        a1.set_ylim(-1.05, 1.05)
        a1.set_xscale('log')
        a1.set_xlabel('cycle N')
        a1.set_ylabel(f"{self.method.get()} r")
        a1.set_title(f"{pn.name(p)} vs {pn.name(target)}", fontsize=9)
        a1.legend(fontsize=7)

        v = sc.at_cycle(self.long[self.long['meas'] == g], n, self.pm_used, [p, target])
        for an, sub in v.groupby('anion'):
            a2.scatter(sub[p], sub[target], label=an, s=28)
        a2.set_xlabel(pn.label(p, unit(p)))
        a2.set_ylabel(pn.label(target, unit(target)))
        a2.set_title(f"{g}, cycle {n} ± {self.pm_used}", fontsize=9)
        a2.legend(fontsize=6, ncol=2)

        b = sc.by_anion(self.long[self.long['meas'] == g], p, self.cycles_used, self.pm_used)
        for an, sub in b.groupby('anion'):
            a3.errorbar(sub['N'], sub['mean'], yerr=sub['std'], marker='o', capsize=2,
                        label=f"{an} (n={int(sub['n'].max())})")
        a3.set_xscale('log')
        a3.set_xlabel('cycle N')
        a3.set_ylabel(pn.label(p, unit(p)))
        a3.set_title(f"{pn.name(p)} by anion ({g}), mean ± sd", fontsize=9)
        a3.legend(fontsize=6, ncol=2)
        self.canvas.draw_idle()


def install_screening_tab(app):
    inst = ScreeningTab(app)
    app.screening = inst
    return inst
