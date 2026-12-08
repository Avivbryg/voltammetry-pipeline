#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CV Metrics Explorer (Tkinter + Matplotlib) - stage 2 of the voltammetry pipeline.

Reads the per-cycle CSV files exported by CV Analyzer (stage 1) and compares
the parameters between experiments, anions and cycle number.

- Each CSV file is one experiment.
- Rows are cycles (expects a 'cycle' column; otherwise uses row index + 1).
- Experiment metadata is parsed from the file name, which is the name CV
  Analyzer's export dialog writes:
    Anion_Station_Electrode_Measurement_Laborant.csv
  Example: Carbonate_A_20002_ACT-night_Maya-R..csv

Tabs:
1) Params vs Cycles (one experiment, multiple parameters)
2) Experiments vs Cycles (one parameter, multiple experiments) - the main view
3) Scatter (two parameters, many experiments) - experimental
4) Correlation Matrix (filter by experiment type + anion) - experimental
5) Target Correlations (target vs all others) - experimental
6) Appendix Page (arrange graphs from the other tabs on a printable page)

Dependencies: Python 3.9+ with Tkinter, pandas, numpy, matplotlib, pillow
"""

import datetime
import math
import os
import re
import json
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import matplotlib.colors as mcolors


import numpy as np
import pandas as pd
import itertools

try:
    import screening as _sc   # is_potential(): difference (mV) or ratio (%)
except Exception:             # Explorer run from another folder
    _sc = None
try:
    import param_catalog as _pc   # where every CV Analyzer column belongs, and its unit
except Exception:
    _pc = None
import param_names as pn          # readable names of the columns (lists and plots)
import pickle
import textwrap

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, AutoMinorLocator, ScalarFormatter, MultipleLocator
from matplotlib.lines import Line2D
from matplotlib.backends.backend_agg import FigureCanvasAgg
from PIL import Image



# ========== SECTION 1: COLOR MAPPING ==========
def group_color_map(group_names):
    """
    Deterministic mapping from group name -> matplotlib color (uses default color cycle).
    Returns dict: group -> color
    """
    cycle = matplotlib.rcParams.get("axes.prop_cycle", None)
    colors = None
    if cycle is not None:
        try:
            colors = cycle.by_key().get("color", None)
        except Exception:
            colors = None
    if not colors:
        colors = ["C0","C1","C2","C3","C4","C5","C6","C7","C8","C9"]

    groups_sorted = sorted({g for g in group_names if g is not None})
    cmap = {}
    it = itertools.cycle(colors)
    for g in groups_sorted:
        cmap[g] = next(it)
    return cmap


# ========== SECTION 1B: FAVORITE PARAMETERS (persisted) ==========
try:
    _APP_DIR = os.path.dirname(os.path.abspath(__file__))
except Exception:
    _APP_DIR = os.getcwd()

FAV_PATH = os.path.join(_APP_DIR, "cv_explorer_favorites.json")
pn.load(_APP_DIR)


def load_favorite_params() -> set:
    try:
        with open(FAV_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return set(data)
    except Exception:
        pass
    return set()


def save_favorite_params(favs: set):
    try:
        with open(FAV_PATH, "w", encoding="utf-8") as f:
            json.dump(sorted(favs), f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"[WARN] Could not save favorites: {e}")


FAVORITE_PARAMS = load_favorite_params()
_PARAM_TREE_INSTANCES = []  # all live ParamTree widgets, so favorites stay in sync everywhere

CONFIG_PATH = os.path.join(_APP_DIR, "cv_explorer_config.json")


def load_config() -> dict:
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return {}


def save_config(cfg: dict):
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"[WARN] Could not save config: {e}")


# ========== SECTION 2: PARAM TREE (CUSTOM) ==========
# Potentials (V vs RHE) at which CV Analyzer samples the forward / backward
# currents. Must match TARGET_E in analyzer/cv_analyzer.py; the column names
# are built the same way (1.1 -> "1p1", 1.375 -> "1p375").
TARGET_E = [1.0, 1.1, 1.2, 1.375, 1.4, 1.45, 1.5, 1.55, 1.6]


def _ekey(E):
    return f"{float(E):g}".replace(".", "p").replace("-", "m")


def _fixed_e_cols(kind):
    return [f"raw_I_{kind}_{_ekey(E)}" for E in TARGET_E]


PARAM_TREE = {
    "Raw": {
        "Onset": {
            "Percentiles": [
                "onset_raw_E_p5", "onset_raw_E_p10",
                "onset_raw_E_p15", "onset_raw_E_p25"
            ],
            "Curvature (k)": [
                "onset_raw_E_k2", "onset_raw_E_k3", "onset_raw_E_k4",
                "onset_raw_E_k5", "onset_raw_E_k8", "onset_raw_E_k12",
                "onset_raw_E_k15", "onset_raw_E_k20"
            ],
            "Junction": [
                "raw_junction_E"
            ]
        },
        "Activity": {
            "I @ E (Forward)": _fixed_e_cols("fwd"),
            "I @ E (Backward)": _fixed_e_cols("bwd"),
            "I @ E (Forward-Backward)": _fixed_e_cols("for_back"),
            "Junction currents": [
                "raw_junction_I_fwd","raw_junction_I_bwd","raw_junction_for_back"
            ]
        },
        "Peaks": {
            "Peak E": ["anodic_E_raw", "cathodic_E_raw"],
            "Peak I": ["anodic_I_raw", "cathodic_I_raw"],
            "I ratio": ["I_ratio_raw"],
            "ΔEp": ["dEp_raw"]
        },
        "Charge": {
            "Q end": ["Q_end_raw"]
        }
    },

    # OER-corrected values. CV Analyzer computes the fixed-potential currents
    # on the raw curve only, so there is no "Activity" group here.
    "Corr": {
        "Onset": {
            "Percentiles": [
                "onset_corr_E_p5", "onset_corr_E_p10",
                "onset_corr_E_p15", "onset_corr_E_p25"
            ],
            "Curvature (k)": [
                "onset_corr_E_k2", "onset_corr_E_k3",
                "onset_corr_E_k4", "onset_corr_E_k5",
                "onset_corr_E_k8", "onset_corr_E_k12",
                "onset_corr_E_k15", "onset_corr_E_k20"
            ]
        },
        "Peaks": {
            "Peak E": ["anodic_E_corr", "cathodic_E_corr"],
            "Peak I": ["anodic_I_corr", "cathodic_I_corr"],
            "I ratio": ["I_ratio_corr"],
            "ΔEp": ["dEp_corr"]
        },
        "Charge": {
            "Q end": ["Q_end_corr"]
        }
    }
}

_TREE_PARAMS = {p for groups in PARAM_TREE.values() for blocks in groups.values()
                for params in blocks.values() for p in params}

# Numeric columns of the loaded files that are not in PARAM_TREE (for example
# from an older or newer Analyzer version). Shown under "Other columns" so
# that no column is hidden from the parameter trees.
LOADED_EXTRA_PARAMS = set()
# Every numeric column of the loaded files. With param_catalog the parameter
# trees are built from these (curve -> family -> group); PARAM_TREE above is
# only the fallback when nothing is loaded or the catalog is missing.
LOADED_PARAMS = set()


# ========== SECTION 3: TREE WIDGETS ==========
def _betainc(a, b, x):
    """Regularized incomplete beta function I_x(a, b) (continued fraction,
    as in Numerical Recipes), so p-values need no SciPy."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log(1.0 - x))
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - _betainc(b, a, 1.0 - x)
    tiny = 1e-300
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    f = d
    for m in range(1, 300):
        for num in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
                    -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d = 1.0 + num * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + num / c
            c = c if abs(c) > tiny else tiny
            f *= c * d
        if abs(c * d - 1.0) < 1e-12:
            break
    return front * f / a


def corr_pvalue(r, n):
    """Two-sided p-value of a correlation r from n pairs (t test with n - 2
    degrees of freedom; the same test as for the slope of the line, and the
    usual approximation for Spearman's rho)."""
    if not np.isfinite(r) or n < 3:
        return np.nan
    df = n - 2
    if abs(r) >= 1.0:
        return 0.0
    t2 = r * r * df / (1.0 - r * r)
    return float(_betainc(df / 2.0, 0.5, df / (df + t2)))


def spearman_pvalue(rx, ry, rho):
    """Two-sided p of Spearman's rho from the ranks: exact (every
    permutation) up to 8 points, where the t approximation is poor (it gives
    p = 0 for rho = 1, while 3 points are in order by chance one time in 6);
    the t approximation above that."""
    n = len(rx)
    if not np.isfinite(rho) or n < 3:
        return np.nan
    if n > 8:
        if abs(rho) >= 1.0:
            return 2.0 / math.factorial(n)
        return corr_pvalue(rho, n)
    perms = np.array(list(itertools.permutations(range(n))))
    ryp = np.asarray(ry, dtype=float)[perms]
    a = np.asarray(rx, dtype=float) - np.mean(rx)
    b = ryp - ryp.mean(axis=1, keepdims=True)
    r = (b @ a) / (np.sqrt((b * b).sum(axis=1)) * np.sqrt((a * a).sum()))
    return float(np.mean(np.abs(r) >= abs(rho) - 1e-12))


def linear_fit(x, y):
    """Least-squares line through the finite (x, y) pairs: dict with slope,
    intercept, r2, p (two-sided, slope = 0), rho and p_rho (Spearman, on the
    ranks with ties averaged) and n; None with fewer than 3 points or no
    spread in x."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if x.size < 3 or np.ptp(x) == 0:
        return None
    n = int(x.size)
    slope, intercept = np.polyfit(x, y, 1)
    ss_res = float(np.sum((y - (slope * x + intercept)) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    r = float(np.corrcoef(x, y)[0, 1]) if ss_tot > 0 else np.nan
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    rho = float(np.corrcoef(rx, ry)[0, 1]) if np.ptp(ry) > 0 else np.nan
    return dict(slope=float(slope), intercept=float(intercept), r2=r2, n=n,
                p=corr_pvalue(r, n), rho=rho, p_rho=spearman_pvalue(rx, ry, rho))


def fmt_p(p):
    if not np.isfinite(p):
        return "n/a"
    if p < 1e-16:
        return "< 1e-16"
    return f"{p:.2g}" if p >= 1e-3 else f"{p:.1e}"


class ParamTree(ttk.Frame):
    """
    A tree widget for choosing parameter names: every parameter has a check
    box (a click ticks or unticks it, in the Favorites folder too; the same
    parameter is ticked wherever it appears). Ctrl / Shift click selects rows
    without ticking, for the favorite buttons.
    Includes a "Favorites" section (persisted to disk) for quick access,
    plus a right-click menu / button to toggle favorites for the current
    selection.
    """
    BOX_OFF, BOX_ON = "\u2610 ", "\u2611 "

    def __init__(self, parent, on_change=None):
        super().__init__(parent)
        self.checked = set()        # ticked parameters
        self.on_change = on_change  # called after the ticks change
        self._items = {}            # parameter -> [tree rows showing it]

        self.tree = ttk.Treeview(self, show="tree", selectmode="extended")
        ysb = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=ysb.set)

        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        ysb.pack(side=tk.RIGHT, fill=tk.Y)

        # Right click -> context menu with "toggle favorite"
        self.tree.bind("<Button-3>", self._on_right_click)
        # Double click on a parameter -> quick toggle favorite
        self.tree.bind("<Double-Button-1>", self._on_double_click)
        # Click on a parameter -> tick / untick it
        self.tree.bind("<Button-1>", self._on_click, add="+")

        _PARAM_TREE_INSTANCES.append(self)
        self._build_tree()

    def destroy(self):
        try:
            _PARAM_TREE_INSTANCES.remove(self)
        except ValueError:
            pass
        super().destroy()

    def _leaf_text(self, p, unit="", star=True):
        box = self.BOX_ON if p in self.checked else self.BOX_OFF
        unit = pn.unit(p) or unit
        shown = pn.name(p)
        return box + (f"★ {shown}" if star and p in FAVORITE_PARAMS else shown) + (f"   [{unit}]" if unit else "")

    def _add_leaf(self, parent, p, unit="", star=True):
        iid = self.tree.insert(parent, "end", text=self._leaf_text(p, unit, star),
                               values=(p, unit, int(star)))
        self._items.setdefault(p, []).append(iid)

    def _refresh_leaf(self, p):
        for iid in self._items.get(p, []):
            _p, unit, star = (list(self.tree.item(iid, "values")) + ["", 1])[:3]
            self.tree.item(iid, text=self._leaf_text(p, unit, str(star) == "1"))

    def _changed(self):
        if self.on_change is not None:
            self.on_change()

    def set_checked(self, params, notify=True):
        old = self.checked
        self.checked = set(params)
        for p in old ^ self.checked:
            self._refresh_leaf(p)
        if notify and old != self.checked:
            self._changed()

    def _on_click(self, event):
        if event.state & 0x0005:        # Shift / Ctrl: select only (for favorites)
            return
        item = self.tree.identify_row(event.y)
        if not item or self.tree.identify_region(event.x, event.y) not in ("tree", "cell"):
            return
        vals = self.tree.item(item, "values")
        if not vals:
            return
        p = vals[0]
        self.checked.symmetric_difference_update({p})
        self._refresh_leaf(p)
        self._changed()

    def _build_tree(self):
        self.tree.delete(*self.tree.get_children(""))
        self._items = {}

        if FAVORITE_PARAMS:
            fav_id = self.tree.insert("", "end", text="★ Favorites", open=True)
            for p in sorted(FAVORITE_PARAMS, key=lambda q: pn.name(q).lower()):
                self._add_leaf(fav_id, p, _pc.unit_of(p) if _pc is not None else "", star=False)

        if _pc is not None and LOADED_PARAMS:
            tree, other = _pc.build_tree(sorted(LOADED_PARAMS))
            for curve, fams in tree.items():
                c_id = self.tree.insert("", "end", text=curve, open=(curve == "Raw"))
                for fam, groups in fams.items():
                    f_id = self.tree.insert(c_id, "end", text=fam, open=False)
                    for group, params in groups.items():
                        g_id = self.tree.insert(f_id, "end", text=group, open=False)
                        for p in params:
                            self._add_leaf(g_id, p, _pc.unit_of(p))
            if other:
                o_id = self.tree.insert("", "end", text="Other columns", open=False)
                for p in other:
                    self._add_leaf(o_id, p)
            return

        for domain, groups in PARAM_TREE.items():
            dom_id = self.tree.insert("", "end", text=domain, open=True)
            for group, blocks in groups.items():
                g_id = self.tree.insert(dom_id, "end", text=group, open=False)
                for subgroup, params in blocks.items():
                    sg_id = self.tree.insert(g_id, "end", text=subgroup, open=False)
                    for p in params:
                        # starred where favorited, so they're recognizable
                        # wherever they show up in the tree
                        self._add_leaf(sg_id, p)

        if LOADED_EXTRA_PARAMS:
            other_id = self.tree.insert("", "end", text="Other columns", open=False)
            for p in sorted(LOADED_EXTRA_PARAMS):
                self._add_leaf(other_id, p)

    def _leaves(self, node=""):
        for child in self.tree.get_children(node):
            if self.tree.item(child, "values"):
                yield child
            yield from self._leaves(child)

    def get_selected_params(self) -> list:
        """The ticked parameters, in tree order (Favorites first)."""
        selected = [self.tree.item(i, "values")[0] for i in self._leaves()]
        selected = [p for p in selected if p in self.checked]
        # de-duplicate (a param can appear both under Favorites and its normal spot)
        seen = set()
        out = []
        for p in selected:
            if p not in seen:
                out.append(p)
                seen.add(p)
        return out

    def clear_selection(self):
        self.tree.selection_remove(self.tree.selection())
        self.set_checked(())

    def select_all_leaves(self):
        self.set_checked(self.tree.item(i, "values")[0] for i in self._leaves())

    def toggle_favorites_for_selection(self):
        """Toggle favorite status for every selected leaf param."""
        changed = False
        for item in self.tree.selection():
            vals = self.tree.item(item, "values")
            if not vals:
                continue
            p = vals[0]
            if p in FAVORITE_PARAMS:
                FAVORITE_PARAMS.discard(p)
            else:
                FAVORITE_PARAMS.add(p)
            changed = True
        if changed:
            save_favorite_params(FAVORITE_PARAMS)
            for inst in list(_PARAM_TREE_INSTANCES):
                try:
                    inst._build_tree()
                except Exception:
                    pass

    def _on_double_click(self, event):
        item = self.tree.identify_row(event.y)
        if not item:
            return
        vals = self.tree.item(item, "values")
        if not vals:
            return  # double-clicked a category header, not a param
        self.tree.selection_set(item)
        self.toggle_favorites_for_selection()
        return "break"

    def _on_right_click(self, event):
        item = self.tree.identify_row(event.y)
        if not item:
            return
        vals = self.tree.item(item, "values")
        if not vals:
            return
        if item not in self.tree.selection():
            self.tree.selection_set(item)

        menu = tk.Menu(self, tearoff=0)
        p = vals[0]
        menu.add_command(label=f"Column: {p}", state="disabled")
        menu.add_separator()
        is_fav = p in FAVORITE_PARAMS
        label = "Remove from favorites ☆" if is_fav else "Add to favorites ★"
        menu.add_command(label=label, command=self.toggle_favorites_for_selection)
        menu.add_command(label="Rename…", command=lambda: rename_param_dialog(self, p))
        if p in pn.CUSTOM:
            menu.add_command(label=f"Built-in name ({pn.default_name(p)})",
                             command=lambda: (pn.rename(p, ""), names_changed()))
        menu.add_command(label="Copy column name",
                         command=lambda: (self.clipboard_clear(), self.clipboard_append(p)))
        try:
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            menu.grab_release()


def names_changed():
    """A column was renamed or the names switched: lists and plots again."""
    for inst in list(_PARAM_TREE_INSTANCES):
        try:
            inst._build_tree()
        except Exception:
            pass
    app = _APP[0]
    if app is not None:
        app._names_changed()


_APP = [None]       # the running CVExplorer (for names_changed)


def rename_param_dialog(parent, p):
    """Ask for a new name of column p (empty: the built-in name)."""
    from tkinter import simpledialog
    new = simpledialog.askstring(
        "Rename parameter",
        f"Name shown for the column\n{p}\n\n(empty: the built-in name "
        f"\"{pn.default_name(p)}\"; the CSV files keep the column name)",
        initialvalue=pn.name(p) if not pn.STATE["columns"] else (pn.CUSTOM.get(p) or pn.default_name(p)),
        parent=parent)
    if new is None:
        return
    pn.rename(p, new)
    names_changed()


class AnionExperimentTree(ttk.Frame):
    """
    Tree for selecting experiments grouped by anion.
    Leaf nodes are experiment stems (values contain the stem).
    """
    def __init__(self, parent):
        super().__init__(parent)

        self.tree = ttk.Treeview(self, show="tree", selectmode="extended")
        ysb = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=ysb.set)

        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        ysb.pack(side=tk.RIGHT, fill=tk.Y)

        self._anion_nodes = {}
        self._anion_labels = {}  # node_id -> plain anion name (without checkbox glyph/count)

        # Clicking an anion header toggles selection of every experiment under it,
        # like a group checkbox. Clicking a leaf (an experiment) behaves normally.
        self.tree.bind("<Button-1>", self._on_click)
        self.tree.bind("<<TreeviewSelect>>", self._update_group_checkboxes)

    def set_experiments(self, stems: list, experiments_by_stem: dict):
        prev = set(self.get_selected_stems())

        self.tree.delete(*self.tree.get_children(""))
        self._anion_nodes.clear()
        self._anion_labels.clear()

        groups = {}
        for stem in stems:
            exp = experiments_by_stem.get(stem)
            anion = exp.anion if exp is not None else "Unknown"
            groups.setdefault(anion, []).append(stem)

        for anion in sorted(groups.keys()):
            a_id = self.tree.insert("", "end", text=anion, open=False)
            self._anion_nodes[anion] = a_id
            self._anion_labels[a_id] = anion
            for stem in sorted(groups[anion]):
                self.tree.insert(a_id, "end", text=stem, values=(stem,))

        to_select = []
        def walk(node=""):
            for child in self.tree.get_children(node):
                vals = self.tree.item(child, "values")
                if vals and vals[0] in prev:
                    to_select.append(child)
                walk(child)
        walk("")
        if to_select:
            self.tree.selection_set(to_select)
        self._update_group_checkboxes()

    def _on_click(self, event):
        # Don't hijack clicks on the expand/collapse arrow (+/-) — let the user
        # open the group and then click individual experiments normally.
        elem = self.tree.identify("element", event.x, event.y)
        if "indicator" in elem:
            return

        item = self.tree.identify_row(event.y)
        if not item:
            return
        if item in self._anion_labels:
            # Anion header clicked (on its label/text, not the arrow): toggle-select
            # all experiments in that group, like a checkbox ("all selected" ->
            # deselect all, otherwise -> select all).
            children = self.tree.get_children(item)
            if not children:
                return "break"
            current = set(self.tree.selection())
            all_selected = all(c in current for c in children)
            if all_selected:
                new_sel = current - set(children)
            else:
                new_sel = current | set(children)
            self.tree.selection_set(list(new_sel))
            return "break"
        # Otherwise let the default Treeview click/selection behavior run.

    def _update_group_checkboxes(self, event=None):
        sel = set(self.tree.selection())
        for a_id, anion in self._anion_labels.items():
            children = self.tree.get_children(a_id)
            n = len(children)
            if n == 0:
                continue
            selected_n = sum(1 for c in children if c in sel)
            if selected_n == 0:
                box = "☐"
            elif selected_n == n:
                box = "☑"
            else:
                box = "◐"
            self.tree.item(a_id, text=f"{box} {anion} ({n})")

    def get_selected_stems(self) -> list:
        stems = []
        for item in self.tree.selection():
            txt = self.tree.item(item, "text")
            vals = self.tree.item(item, "values")
            if vals:
                stems.append(vals[0])
            elif "_" in txt:
                stems.append(txt)

        seen=set()
        out=[]
        for s in stems:
            if s not in seen:
                out.append(s); seen.add(s)
        return out

    def clear_selection(self):
        self.tree.selection_remove(self.tree.selection())

    def select_all_leaves(self):
        leaves = []
        def walk(node=""):
            for child in self.tree.get_children(node):
                if self.tree.item(child, "values"):
                    leaves.append(child)
                walk(child)
        walk("")
        self.tree.selection_set(leaves)


# ========== SECTION 4: METADATA PARSING ==========
META_RE = re.compile(
    r"^(?P<anion>[^_]+)_(?P<station>[^_]+)_(?P<electrode>[^_]+)_(?P<experimenttype>[^_]+)_(?P<operator>[^_]+)$"
)

# Experiment type (as written in the file name / shown in the filter) -> wording used in graph titles.
# The measurement types set in CV Analyzer (File -> Naming settings...) are read from the
# same settings file, so a type only has to be described once. The rows below are fallbacks.
# Matching is case-insensitive and by substring; add more rows here if needed.
ANALYZER_SETTINGS_PATH = os.path.join(os.path.expanduser("~"), ".cv_overlay_settings.json")

EXPERIMENT_TYPE_DESCRIPTIONS = [
    ("ACT-night", "activation, no additive"),
    ("STB-day", "stability, with additive"),
    ("UAL-ACT-night", "activation without urea"),
    ("UOS-night", "activation with urea"),
]


def _analyzer_type_descriptions() -> list:
    """[(measurement name, wording), ...] from CV Analyzer's naming settings, if any."""
    try:
        with open(ANALYZER_SETTINGS_PATH, "r", encoding="utf-8") as f:
            meas = (json.load(f).get("naming") or {}).get("meas") or []
    except Exception:
        return []
    out = []
    for row in meas:
        if isinstance(row, (list, tuple)) and len(row) >= 3 and str(row[1]).strip() and str(row[2]).strip():
            out.append((str(row[1]).strip(), str(row[2]).strip()))
    return out


def describe_experiment_type(exp_type: str) -> str:
    t = (exp_type or "").lower()
    rows = _analyzer_type_descriptions() + EXPERIMENT_TYPE_DESCRIPTIONS
    # longest key first, so "UAL-ACT-night" wins over "ACT-night"
    for key, desc in sorted(rows, key=lambda r: -len(r[0])):
        if key.lower() in t:
            return desc
    return ""


def parse_meta_from_stem(stem: str) -> dict:
    m = META_RE.match(stem)
    if not m:
        return {
            "anion": "Unknown",
            "station": "Unknown",
            "electrode": "Unknown",
            "experimenttype": "Unknown",
            "operator": "Unknown",
            "stem": stem,
        }
    d = m.groupdict()
    d["stem"] = stem
    return d


# ========== SECTION 5: UNITS ==========
def infer_unit(param: str):
    """
    Heuristic units inference:
    - E or dEp -> V
    - I -> mA (CV Analyzer keeps EC-Lab's units)
    - Q -> mC (mA * s)
    - ratios -> None (unitless)
    """
    if _pc is not None and param and _pc.classify(param) is not None:
        u = _pc.unit_of(param)
        return u.replace("*", "\u00b7") if u else None

    p = (param or "").lower()

    # unitless
    if "ratio" in p:
        return None
    if p.startswith("corr") or "_corr" in p:
        # these are still physical features usually, but correlation results are unitless;
        # here the 'corr' in name means corrected, not correlation. Don't use this.
        pass

    if "dep" in p or p.endswith("_ep") or "ep_" in p:
        return "V"

    # Voltage-like
    if "_e_" in p or p.endswith("_e") or p.startswith("onset_") and "_e_" in p:
        return "V"
    if p.endswith("_e_raw") or p.endswith("_e_corr") or "junction_e" in p:
        return "V"

    # Current-like (CV Analyzer keeps EC-Lab's mA)
    if "_i_" in p or p.endswith("_i") or "junction_i" in p or "junction_for_back" in p:
        return "mA"

    # Charge-like (integral of mA over s = mC)
    if p.startswith("q") or "_q" in p:
        return "mC"

    return None

def label_with_unit(param: str) -> str:
    u = infer_unit(param)
    return f"{pn.name(param)} [{u}]" if u else pn.name(param)

def y_label_for_param(param: str) -> str:
    return label_with_unit(param)


# ========== SECTION 6: DATA STORE ==========
class Experiment:
    def __init__(self, path: str, df: pd.DataFrame):
        self.path = path
        self.stem = os.path.splitext(os.path.basename(path))[0]
        self.meta = parse_meta_from_stem(self.stem)

        self.df = df.copy()
        if "cycle" not in self.df.columns:
            self.df.insert(0, "cycle", np.arange(1, len(self.df) + 1))

        self.df["cycle"] = pd.to_numeric(self.df["cycle"], errors="coerce")
        self.df = self.df.dropna(subset=["cycle"])
        self.df["cycle"] = self.df["cycle"].astype(int)

        self.numeric_cols = [
            c for c in self.df.columns
            if c not in ("cycle",) and pd.api.types.is_numeric_dtype(self.df[c])
        ]

        # The settings record written next to the CSV (<name>.settings.json):
        # what produced the file, and - from the batch runner - every
        # plausibility warning as (cycle, column).
        self.record = None
        self.flagged = set()
        side = os.path.splitext(path)[0] + ".settings.json"
        if os.path.exists(side):
            try:
                with open(side, encoding="utf-8") as fh:
                    self.record = json.load(fh)
                for w in self.record.get("plausibility_warnings", []):
                    if len(w) >= 4:
                        col = str(w[3])
                        self.flagged.add((int(w[1]), col))
                        # a poor Tafel fit is recorded on its R^2 column; the
                        # slope next to it is the value that is unreliable
                        if col.startswith("act_tafel_") and "_R2_" in col:
                            self.flagged.add((int(w[1]), col.replace("_R2_", "_mVdec_")))
            except Exception:
                self.record = None

    def flagged_mask(self, param: str, cycles) -> np.ndarray:
        """True where the value of `param` in that cycle has a quality warning."""
        if not self.flagged:
            return np.zeros(len(cycles), dtype=bool)
        return np.array([(int(c), param) in self.flagged for c in cycles], dtype=bool)

    @property
    def anion(self) -> str:
        return self.meta.get("anion", "Unknown")

    @property
    def experimenttype(self) -> str:
        return self.meta.get("experimenttype", "Unknown")

    def label(self) -> str:
        return f"{self.stem}"


# ========== SECTION 7: UI HELPERS ==========
def safe_read_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if df.shape[1] == 1:
        df = pd.read_csv(path, sep=";")
    return df

def set_combobox_values(cb: ttk.Combobox, values: list, keep=None):
    cb["values"] = values
    if keep is not None and keep in values:
        cb.set(keep)
    elif values:
        cb.set(values[0])
    else:
        cb.set("")


# ========== SECTION 8: MAIN APP ==========
def safe_file_name(text, most=150):
    """text without the characters a Windows file name cannot hold."""
    text = re.sub(r'[\\/:*?"<>|\r\n\t]+', "-", text)
    text = re.sub(r"\s+", "_", text)
    text = re.sub(r"[-_]{2,}", lambda m: "_" if "_" in m[0] else "-", text).strip(" ._-")
    return text[:most].rstrip(" ._-") or "figure"


def unique_file_name(folder, stem, ext):
    """stem + ext, or stem_2 + ext, ... if that file is already in folder."""
    if not folder:
        return stem + ext
    name, k = stem + ext, 2
    while os.path.exists(os.path.join(folder, name)):
        name, k = f"{stem}_{k}{ext}", k + 1
    return name


class CVExplorer(tk.Tk):
    def __init__(self, paths=None):
        """paths: CSV files and/or folders to load at start (from the command
        line, e.g. when CV Analyzer opens the Explorer); without them the
        last folder is loaded as before."""
        super().__init__()
        self.title("CV Metrics Explorer")
        self.geometry("1280x820")
        self.minsize(1100, 700)

        self.experiments: dict = {}  # stem -> Experiment

        # ---------- Correlation filter state (Matrix tab) ----------
        self.corr_abs_var = tk.BooleanVar(value=True)
        self.corr_low_var = tk.DoubleVar(value=0.70)
        self.corr_high_var = tk.DoubleVar(value=1.00)
        self._corr_last_raw = None
        self._corr_last_title = ""
        self._corr_cbar = None

        # ---------- Target correlations (Special tab) ----------
        self.tcorr_abs_var = tk.BooleanVar(value=True)
        self.tcorr_minabs_var = tk.DoubleVar(value=0.00)
        self.tcorr_topn_var = tk.IntVar(value=30)
        self._tcorr_last_series = None
        self._tcorr_last_title = ""

        # ---------- Plot font sizes (global; live) ----------
        self.fs_title  = tk.IntVar(value=12)
        self.fs_label  = tk.IntVar(value=11)
        self.fs_ticks  = tk.IntVar(value=10)
        self.fs_legend = tk.IntVar(value=9)

        # ---------- Legend visibility (per tab; live) ----------
        self.pvc_legend_var = tk.BooleanVar(value=True)
        self.evc_legend_var = tk.BooleanVar(value=True)
        self.sc_legend_var  = tk.BooleanVar(value=True)

        # ---------- Experiments-vs-Cycles: merge legend by anion ----------
        self.evc_legend_by_anion_var = tk.BooleanVar(value=True)

        # ---------- Experiments-vs-Cycles: fixed Y range ----------
        # True => Y axis spans the min/max of the chosen parameter over all loaded experiments
        # of the SAME experiment type as the plotted ones, so graphs of different anions
        # (same measurement type) are directly comparable.
        self.evc_fixed_y_var = tk.BooleanVar(value=True)
        self._evc_last_auto_title = ""  # lets us tell "auto-filled" from "typed by the user"
        self._evc_replot_id = None      # pending (debounced) automatic re-plot of the Experiments-vs-Cycles tab

        # ---------- X tick step (cycles) for the cycle-axis tabs ----------
        self.pvc_xtick_step_var = tk.StringVar(value="")
        self.evc_xtick_step_var = tk.StringVar(value="")

        # cached legend handles/labels per tab, so the "show legend" toggle
        # can restore a legend without needing to re-plot
        self._pvc_legend_hl = None
        self._evc_legend_hl = None
        self._sc_legend_hl = None

        # ---------- Per-tab label controls (editable; live) ----------
        # empty string => "auto"
        self.pvc_title_var  = tk.StringVar(value="")
        self.pvc_xlabel_var = tk.StringVar(value="Cycle")
        self.pvc_ylabel_var = tk.StringVar(value="")
        self.pvc_minor_var  = tk.BooleanVar(value=False)

        self.evc_title_var  = tk.StringVar(value="")
        self.evc_xlabel_var = tk.StringVar(value="Cycle")
        self.evc_ylabel_var = tk.StringVar(value="")
        self.evc_minor_var  = tk.BooleanVar(value=False)

        self.sc_title_var   = tk.StringVar(value="")
        self.sc_xlabel_var  = tk.StringVar(value="")
        self.sc_ylabel_var  = tk.StringVar(value="")
        self.sc_minor_var   = tk.BooleanVar(value=False)

        self.corr_title_var  = tk.StringVar(value="")
        self.corr_xlabel_var = tk.StringVar(value="")
        self.corr_ylabel_var = tk.StringVar(value="")
        self.corr_minor_var  = tk.BooleanVar(value=False)

        self.tcorr_title_var  = tk.StringVar(value="")
        self.tcorr_xlabel_var = tk.StringVar(value="Correlation r")
        self.tcorr_ylabel_var = tk.StringVar(value="")
        self.tcorr_minor_var  = tk.BooleanVar(value=False)

        # ---------- auto titles (fallback) ----------
        self._auto = {
            "pvc": {"title": "", "xlabel": "Cycle", "ylabel": "Value"},
            "evc": {"title": "", "xlabel": "Cycle", "ylabel": ""},
            "sc":  {"title": "", "xlabel": "", "ylabel": ""},
            "corr":{"title": "", "xlabel": "", "ylabel": ""},
            "tcorr":{"title": "", "xlabel": "Correlation r", "ylabel": ""},
        }

        _APP[0] = self
        self._build_topbar()
        self._build_notebook()

        self._install_live_style_traces()
        self._refresh_filters_and_lists()
        if paths:
            self._load_start_paths(paths)
        else:
            self._auto_load_last_folder()

    # ========== SECTION 8.1: LIVE STYLE ==========
    def _install_live_style_traces(self):
        vars_to_trace = [
            self.fs_title, self.fs_label, self.fs_ticks, self.fs_legend,
            self.pvc_title_var, self.pvc_xlabel_var, self.pvc_ylabel_var, self.pvc_minor_var,
            self.pvc_legend_var, self.pvc_xtick_step_var,
            self.evc_title_var, self.evc_xlabel_var, self.evc_ylabel_var, self.evc_minor_var,
            self.evc_legend_var, self.evc_xtick_step_var,
            self.sc_title_var, self.sc_xlabel_var, self.sc_ylabel_var, self.sc_minor_var,
            self.sc_legend_var,
            self.corr_title_var, self.corr_xlabel_var, self.corr_ylabel_var, self.corr_minor_var,
            self.tcorr_title_var, self.tcorr_xlabel_var, self.tcorr_ylabel_var, self.tcorr_minor_var,
        ]
        for v in vars_to_trace:
            try:
                v.trace_add("write", lambda *_: self._apply_styles_all())
            except Exception:
                pass

        # This one changes *what* is grouped, not just styling, so it triggers a re-plot
        try:
            self.evc_legend_by_anion_var.trace_add("write", lambda *_: self._evc_on_group_toggle())
            self.evc_fixed_y_var.trace_add("write", lambda *_: self._evc_on_group_toggle())
        except Exception:
            pass

    # ---------- automatic re-plot of every tab ----------
    # A change of what a tab plots (parameters, experiments, modes, values)
    # redraws that tab shortly after; a tab not in view is redrawn when shown.
    AUTO_PLOT = {"pvc": "plot_params_vs_cycles", "sc": "plot_scatter",
                 "corr": "plot_correlation_matrix", "tcorr": "plot_target_correlations"}
    _quiet = None          # the tab being redrawn automatically (no pop-ups)

    def _tab_key(self):
        try:
            cur = self.nb.select()
        except Exception:
            return None
        for key, tab in (("pvc", "tab_params"), ("evc", "tab_exps"), ("sc", "tab_scatter"),
                         ("corr", "tab_corr"), ("tcorr", "tab_tcorr")):
            if str(getattr(self, tab, "")) == cur:
                return key
        return None

    def _schedule_plot(self, key, *_):
        if key == "evc":
            self._evc_schedule_replot()
            return
        jobs = self.__dict__.setdefault("_plot_jobs", {})
        dirty = self.__dict__.setdefault("_plot_dirty", set())
        if self._tab_key() != key:
            dirty.add(key)
            return
        if jobs.get(key) is not None:
            try:
                self.after_cancel(jobs[key])
            except Exception:
                pass
        jobs[key] = self.after(150 if key in ("pvc", "sc") else 300, lambda: self._auto_plot(key))

    def _auto_plot(self, key):
        self.__dict__.setdefault("_plot_jobs", {})[key] = None
        self.__dict__.setdefault("_plot_dirty", set()).discard(key)
        self._quiet = key
        try:
            getattr(self, self.AUTO_PLOT[key])()
        except Exception as e:
            print(f"[WARN] automatic {key} plot: {e}")
        finally:
            self._quiet = None

    def _on_tab_changed(self, _e=None):
        key = self._tab_key()
        if key in self.__dict__.get("_plot_dirty", set()):
            self._schedule_plot(key)

    def _note(self, kind, title, msg):
        """A message box, or during an automatic redraw the message on the
        emptied plot instead."""
        key = self._quiet
        if not key:
            getattr(messagebox, kind)(title, msg)
            return
        ax, canvas = getattr(self, f"{key}_ax", None), getattr(self, f"{key}_canvas", None)
        if ax is None:
            return
        for cb in ("_sc_cbar", "_corr_cbar"):
            if key in cb and getattr(self, cb, None) is not None:
                try:
                    getattr(self, cb).remove()
                except Exception:
                    pass
                setattr(self, cb, None)
        if key == "corr":
            self._corr_last_raw = None
            self.corr_pairs_lb.delete(0, tk.END)
        if key == "tcorr":
            self._tcorr_last_series = None
            self.tcorr_lb.delete(0, tk.END)
        if key in ("pvc", "evc"):
            self._drop_twin(key)
        ax.clear()
        ax.text(0.5, 0.5, msg, ha="center", va="center", wrap=True, color="#777777",
                transform=ax.transAxes)
        ax.set_xticks([]); ax.set_yticks([])
        if canvas is not None:
            canvas.draw_idle()

    def _evc_on_group_toggle(self):
        try:
            stems = self.evc_exp_tree.get_selected_stems() if hasattr(self, "evc_exp_tree") else []
        except Exception:
            stems = []
        if stems and self._evc_current_params():
            self.plot_experiments_vs_cycles()

    def _apply_styles_all(self):
        # Apply styles to all axes that exist (if plotted)
        self._apply_style_to_one("pvc", getattr(self, "pvc_ax", None), getattr(self, "pvc_canvas", None), x_is_cycle=True)
        self._apply_style_to_one("evc", getattr(self, "evc_ax", None), getattr(self, "evc_canvas", None), x_is_cycle=True)
        self._apply_style_to_one("sc",  getattr(self, "sc_ax", None),  getattr(self, "sc_canvas", None),  x_is_cycle=False)
        self._apply_style_to_one("corr",getattr(self, "corr_ax", None),getattr(self, "corr_canvas", None),x_is_cycle=False, is_matrix=True)
        self._apply_style_to_one("tcorr",getattr(self, "tcorr_ax", None),getattr(self, "tcorr_canvas", None),x_is_cycle=False)

    def _get_user_or_auto(self, tabkey: str, which: str) -> str:
        # which: title/xlabel/ylabel
        user_var = {
            ("pvc","title"): self.pvc_title_var, ("pvc","xlabel"): self.pvc_xlabel_var, ("pvc","ylabel"): self.pvc_ylabel_var,
            ("evc","title"): self.evc_title_var, ("evc","xlabel"): self.evc_xlabel_var, ("evc","ylabel"): self.evc_ylabel_var,
            ("sc","title"):  self.sc_title_var,  ("sc","xlabel"):  self.sc_xlabel_var,  ("sc","ylabel"):  self.sc_ylabel_var,
            ("corr","title"):self.corr_title_var,("corr","xlabel"):self.corr_xlabel_var,("corr","ylabel"):self.corr_ylabel_var,
            ("tcorr","title"):self.tcorr_title_var,("tcorr","xlabel"):self.tcorr_xlabel_var,("tcorr","ylabel"):self.tcorr_ylabel_var,
        }.get((tabkey, which), None)

        if user_var is None:
            return self._auto.get(tabkey, {}).get(which, "")

        val = user_var.get().strip()
        if val == "":
            return self._auto.get(tabkey, {}).get(which, "")
        return val

    def _minor_enabled(self, tabkey: str) -> bool:
        v = {
            "pvc": self.pvc_minor_var,
            "evc": self.evc_minor_var,
            "sc": self.sc_minor_var,
            "corr": self.corr_minor_var,
            "tcorr": self.tcorr_minor_var,
        }.get(tabkey, None)
        return bool(v.get()) if v is not None else False

    def _disable_offset(self, ax):
        # Prevent "+1.468" offset text. Only on numeric axes: an axis with
        # text tick labels (parameter names in the correlation tabs) keeps
        # its own formatter, otherwise the names turn into 0, 1, 2, ...
        for axis in (ax.xaxis, ax.yaxis):
            if not isinstance(axis.get_major_formatter(), ScalarFormatter):
                continue
            fmt = ScalarFormatter(useOffset=False)
            fmt.set_scientific(False)
            axis.set_major_formatter(fmt)
            try:
                axis.offsetText.set_visible(False)
            except Exception:
                pass

    def _apply_style_to_one(self, tabkey: str, ax, canvas, x_is_cycle: bool, is_matrix: bool=False):
        if ax is None or canvas is None:
            return

        # If nothing plotted yet, don't fight default formatting too hard
        # (still safe to apply)
        title  = self._get_user_or_auto(tabkey, "title")
        xlabel = self._get_user_or_auto(tabkey, "xlabel")
        ylabel = self._get_user_or_auto(tabkey, "ylabel")

        # Apply texts
        if title:
            ax.set_title(title, fontsize=int(self.fs_title.get()))
        ax.set_xlabel(xlabel, fontsize=int(self.fs_label.get()))
        if tabkey in ("pvc", "evc"):     # a long title: more lines, not cut off
            ylabel = fit_axis_label(ylabel, ax.figure, int(self.fs_label.get()))
        ax.set_ylabel(ylabel, fontsize=int(self.fs_label.get()))

        # Tick sizes
        ax.tick_params(axis="both", which="both", labelsize=int(self.fs_ticks.get()))

        # Minor ticks
        if self._minor_enabled(tabkey) and not is_matrix:
            ax.minorticks_on()
            ax.xaxis.set_minor_locator(AutoMinorLocator())
            ax.yaxis.set_minor_locator(AutoMinorLocator())
        else:
            # matrix heatmaps look messy with minor ticks
            if not is_matrix:
                ax.minorticks_off()

        # Integers for cycle x-axis, with an optional fixed tick step
        if x_is_cycle:
            step_var = {
                "pvc": getattr(self, "pvc_xtick_step_var", None),
                "evc": getattr(self, "evc_xtick_step_var", None),
            }.get(tabkey)
            step_val = None
            if step_var is not None:
                raw = step_var.get().strip()
                if raw:
                    try:
                        step_val = int(raw)
                    except ValueError:
                        step_val = None
            if step_val and step_val > 0:
                ax.xaxis.set_major_locator(MultipleLocator(step_val))
            else:
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))

        # Disable offset text
        self._disable_offset(ax)

        # Params / Experiments vs Cycles: the right-hand axis of a second unit
        ax2 = getattr(self, f"{tabkey}_ax2", None) if tabkey in ("pvc", "evc") else None
        if ax2 is not None:
            ax2.set_ylabel(fit_axis_label(self._auto.get(tabkey, {}).get("ylabel2", ""),
                                          ax.figure, int(self.fs_label.get())),
                           fontsize=int(self.fs_label.get()))
            ax2.tick_params(axis="both", which="both", labelsize=int(self.fs_ticks.get()))
            if self._minor_enabled(tabkey):
                ax2.yaxis.set_minor_locator(AutoMinorLocator())
            self._disable_offset(ax2)

        # Legend show/hide (uses cached handles/labels so it can be restored
        # even after being hidden, without needing to re-plot)
        legend_var = {
            "pvc": getattr(self, "pvc_legend_var", None),
            "evc": getattr(self, "evc_legend_var", None),
            "sc":  getattr(self, "sc_legend_var", None),
        }.get(tabkey)
        hl_attr = {"pvc": "_pvc_legend_hl", "evc": "_evc_legend_hl", "sc": "_sc_legend_hl"}.get(tabkey)

        leg_ax = ax2 if ax2 is not None else ax     # the top axes: lines do not cover it
        if legend_var is not None:
            for a in (ax, ax2):
                if a is not None and a.get_legend() is not None:
                    a.get_legend().remove()
            if legend_var.get():
                hl = getattr(self, hl_attr, None) if hl_attr else None
                if hl and hl[0]:
                    handles, labels = hl
                    leg_ax.legend(handles, labels, loc="best")

        # Legend font size (if legend exists)
        leg = leg_ax.get_legend()
        if leg is not None:
            for t in leg.get_texts():
                t.set_fontsize(int(self.fs_legend.get()))

        canvas.draw_idle()

    def _add_style_controls(self, parent: ttk.Frame, tabkey: str, x_is_cycle: bool=False, show_legend: bool=False):
        """
        Adds:
        - Title/X/Y label entries (empty => auto title/labels)
        - Minor ticks checkbox
        - X tick step entry (only for cycle-axis tabs)
        - Show legend checkbox (+ merge-by-anion for evc)
        - Global font size spinboxes (shared)
        """
        # Label edit box
        box = ttk.LabelFrame(parent, text="Plot labels (live)")
        box.pack(fill=tk.X, pady=(8, 6))

        def row(lbl, var):
            r = ttk.Frame(box); r.pack(fill=tk.X, padx=6, pady=2)
            ttk.Label(r, text=lbl, width=8).pack(side=tk.LEFT)
            e = ttk.Entry(r, textvariable=var)
            e.pack(side=tk.LEFT, fill=tk.X, expand=True)

        title_var = {"pvc": self.pvc_title_var, "evc": self.evc_title_var, "sc": self.sc_title_var,
                     "corr": self.corr_title_var, "tcorr": self.tcorr_title_var}[tabkey]
        xlabel_var = {"pvc": self.pvc_xlabel_var, "evc": self.evc_xlabel_var, "sc": self.sc_xlabel_var,
                      "corr": self.corr_xlabel_var, "tcorr": self.tcorr_xlabel_var}[tabkey]
        ylabel_var = {"pvc": self.pvc_ylabel_var, "evc": self.evc_ylabel_var, "sc": self.sc_ylabel_var,
                      "corr": self.corr_ylabel_var, "tcorr": self.tcorr_ylabel_var}[tabkey]
        minor_var = {"pvc": self.pvc_minor_var, "evc": self.evc_minor_var, "sc": self.sc_minor_var,
                     "corr": self.corr_minor_var, "tcorr": self.tcorr_minor_var}[tabkey]

        row("Title", title_var)
        row("X label", xlabel_var)
        row("Y label", ylabel_var)

        ttk.Checkbutton(box, text="Minor ticks", variable=minor_var).pack(anchor="w", padx=6, pady=(4, 2))

        if x_is_cycle:
            xtick_var = {"pvc": self.pvc_xtick_step_var, "evc": self.evc_xtick_step_var}.get(tabkey)
            if xtick_var is not None:
                r = ttk.Frame(box); r.pack(fill=tk.X, padx=6, pady=2)
                ttk.Label(r, text="X tick step", width=10).pack(side=tk.LEFT)
                ttk.Entry(r, textvariable=xtick_var, width=8).pack(side=tk.LEFT)
                ttk.Label(r, text="(cycles; empty = auto)", foreground="#666").pack(side=tk.LEFT, padx=(6, 0))

        if show_legend:
            legend_var = {"pvc": self.pvc_legend_var, "evc": self.evc_legend_var, "sc": self.sc_legend_var}.get(tabkey)
            if legend_var is not None:
                ttk.Checkbutton(box, text="Show legend", variable=legend_var).pack(anchor="w", padx=6, pady=(4, 2))
            if tabkey == "evc":
                ttk.Checkbutton(
                    box, text="Merge legend by anion", variable=self.evc_legend_by_anion_var
                ).pack(anchor="w", padx=6, pady=(0, 6))

        # Font controls box (shared vars)
        fb = ttk.LabelFrame(parent, text="Font sizes (global; live)")
        fb.pack(fill=tk.X, pady=(0, 6))

        def spin(lbl, var):
            r = ttk.Frame(fb); r.pack(fill=tk.X, padx=6, pady=2)
            ttk.Label(r, text=lbl, width=8).pack(side=tk.LEFT)
            ttk.Spinbox(r, from_=6, to=40, width=6, textvariable=var).pack(side=tk.LEFT)

        spin("Title",  self.fs_title)
        spin("Labels", self.fs_label)
        spin("Ticks",  self.fs_ticks)
        spin("Legend", self.fs_legend)

    # ========== SECTION 8.2: LAYOUT ==========
    def _build_topbar(self):
        top = ttk.Frame(self)
        top.pack(side=tk.TOP, fill=tk.X, padx=10, pady=8)

        ttk.Button(top, text="Load CSV files…", command=self.load_files).pack(side=tk.LEFT)
        ttk.Button(top, text="Load a folder…", command=self.load_folder).pack(side=tk.LEFT, padx=(8, 0))
        ttk.Button(top, text="↻ Reload last folder", command=self._auto_load_last_folder).pack(side=tk.LEFT, padx=(8, 0))
        ttk.Button(top, text="Clear", command=self.clear_all).pack(side=tk.LEFT, padx=(8, 0))
        ttk.Button(top, text="Save (tight)…", command=self.save_current_figure).pack(side=tk.LEFT, padx=(8, 0))


        ttk.Separator(top, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=10)

        ttk.Label(top, text="Filter: Anion").pack(side=tk.LEFT)
        self.filter_anion = ttk.Combobox(top, state="readonly", width=18)
        self.filter_anion.pack(side=tk.LEFT, padx=(6, 12))
        self.filter_anion.bind("<<ComboboxSelected>>", lambda e: self._refresh_filters_and_lists())

        ttk.Label(top, text="Filter: Experiment type").pack(side=tk.LEFT)
        self.filter_type = ttk.Combobox(top, state="readonly", width=18)
        self.filter_type.pack(side=tk.LEFT, padx=(6, 12))
        self.filter_type.bind("<<ComboboxSelected>>", lambda e: self._refresh_filters_and_lists())

        ttk.Separator(top, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        pn.STATE["columns"] = bool(load_config().get("show_column_names", False))
        self.colnames_var = tk.BooleanVar(value=pn.STATE["columns"])
        ttk.Checkbutton(top, text="Column names", variable=self.colnames_var,
                        command=self._toggle_column_names).pack(side=tk.LEFT)

        self.status_var = tk.StringVar(value="Load one or more CSV files to begin.")
        ttk.Label(top, textvariable=self.status_var).pack(side=tk.RIGHT)

    def _toggle_column_names(self):
        """Show the CSV column names instead of the readable names, or back."""
        pn.STATE["columns"] = bool(self.colnames_var.get())
        cfg = load_config()
        cfg["show_column_names"] = pn.STATE["columns"]
        save_config(cfg)
        names_changed()

    def _names_changed(self):
        self._refresh_filters_and_lists()
        if hasattr(self, "evc_param_rows"):
            self._evc_refresh_fav_btns()
        if hasattr(self, "nb"):
            self._schedule_plot("evc")
            for key in self.AUTO_PLOT:
                self._schedule_plot(key)
        if getattr(self, "screening", None) is not None:
            self.screening.refresh_names()

    def _build_notebook(self):
        nb = ttk.Notebook(self)
        nb.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))
        self.nb = nb

        self.tab_params = self._build_tab_params_vs_cycles(nb)
        self.tab_exps = self._build_tab_exps_vs_cycles(nb)
        self.tab_scatter = self._build_tab_scatter(nb)
        self.tab_corr = self._build_tab_corr(nb)
        self.tab_tcorr = self._build_tab_target_corr(nb)

        nb.add(self.tab_params, text="Params vs Cycles")
        nb.add(self.tab_exps, text="Experiments vs Cycles")
        nb.add(self.tab_scatter, text="Scatter")
        nb.add(self.tab_corr, text="Correlation Matrix")
        nb.add(self.tab_tcorr, text="Target Correlations")
        nb.bind("<<NotebookTabChanged>>", self._on_tab_changed, add="+")

    def _make_plot_area(self, parent: ttk.Frame):
        fig = Figure(figsize=(6, 4), dpi=110, constrained_layout=True)
        ax = fig.add_subplot(111)
        canvas = FigureCanvasTkAgg(fig, master=parent)
        widget = canvas.get_tk_widget()
        toolbar = NavigationToolbar2Tk(canvas, parent)
        toolbar.update()
        widget.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        return fig, ax, canvas

    def _make_scrollable_left(self, parent: ttk.Frame, width: int = 320):
        """
        Left control panels have grown (labels, font sizes, tick step,
        legend options, favorites...) and can exceed the window height,
        which hides buttons like "Plot" below the visible area.
        This wraps the panel in a scrollable canvas so everything stays
        reachable (mouse wheel or the scrollbar) regardless of window size.
        Returns (container, inner_frame): pack the container, add widgets to inner_frame.
        """
        container = ttk.Frame(parent)
        canvas = tk.Canvas(container, highlightthickness=0, width=width)
        vsb = ttk.Scrollbar(container, orient="vertical", command=canvas.yview)
        inner = ttk.Frame(canvas)

        inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.configure(yscrollcommand=vsb.set)

        canvas.pack(side=tk.LEFT, fill=tk.Y, expand=False)
        vsb.pack(side=tk.LEFT, fill=tk.Y)

        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        def _bind_wheel(_e=None):
            canvas.bind_all("<MouseWheel>", _on_mousewheel)

        def _unbind_wheel(_e=None):
            canvas.unbind_all("<MouseWheel>")

        canvas.bind("<Enter>", _bind_wheel)
        canvas.bind("<Leave>", _unbind_wheel)

        return container, inner

    # ========== SECTION 9: TABS ==========
    PVC_FIXED_Y = ("off", "same experiment type", "all loaded experiments")

    def _build_tab_params_vs_cycles(self, nb: ttk.Notebook):
        root = ttk.Frame(nb)
        left_container, left = self._make_scrollable_left(root)
        right = ttk.Frame(root)
        left_container.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        ttk.Label(left, text="Experiment").pack(anchor="w")
        self.pvc_exp_cb = ttk.Combobox(left, state="readonly", width=42)
        self.pvc_exp_cb.pack(anchor="w", pady=(0, 8))
        self.pvc_exp_cb.bind("<<ComboboxSelected>>",
                             lambda e: (self._pvc_on_experiment_changed(), self._schedule_plot("pvc")))
        ttk.Button(left, text="Settings record…", command=self._show_record).pack(anchor="w", pady=(0, 8))

        ttk.Label(left, text="Parameters (tick the boxes; double-click: favorite)").pack(anchor="w")
        self.pvc_param_tree = ParamTree(left, on_change=lambda: self._schedule_plot("pvc"))
        self.pvc_param_tree.pack(anchor="w", fill=tk.BOTH, expand=True)

        btnrow = ttk.Frame(left)
        btnrow.pack(fill=tk.X, pady=(6, 0))
        ttk.Button(btnrow, text="Select all", command=self.pvc_param_tree.select_all_leaves).pack(side=tk.LEFT)
        ttk.Button(btnrow, text="Clear", command=self.pvc_param_tree.clear_selection).pack(side=tk.LEFT, padx=(6, 0))
        ttk.Button(btnrow, text="★ Toggle favorite", command=self.pvc_param_tree.toggle_favorites_for_selection).pack(side=tk.LEFT, padx=(6, 0))

        fy = ttk.Frame(left)
        fy.pack(anchor="w", fill=tk.X, pady=(8, 0))
        ttk.Label(fy, text="Fixed Y range").pack(side=tk.LEFT)
        self.pvc_fixed_y = ttk.Combobox(fy, state="readonly", width=24, values=self.PVC_FIXED_Y)
        self.pvc_fixed_y.set(self.PVC_FIXED_Y[0])
        self.pvc_fixed_y.pack(side=tk.LEFT, padx=(6, 0))
        self.pvc_fixed_y.bind("<<ComboboxSelected>>", lambda e: self._schedule_plot("pvc"))
        ttk.Label(
            left, text="(from the lowest to the highest value of the ticked parameters among the "
                       "loaded files, so every experiment is drawn on the same scale)",
            foreground="#666", wraplength=300
        ).pack(anchor="w")

        self._add_norm_controls(left, "pvc")

        self._add_style_controls(left, "pvc", x_is_cycle=True, show_legend=True)

        ttk.Button(left, text="Plot", command=self.plot_params_vs_cycles).pack(anchor="w", pady=(6, 0))

        self.pvc_fig, self.pvc_ax, self.pvc_canvas = self._make_plot_area(right)
        # the window resized: wrap the y-axis titles to the new height
        self.pvc_canvas.mpl_connect("resize_event", lambda e: self._apply_style_to_one(
            "pvc", self.pvc_ax, self.pvc_canvas, x_is_cycle=True))
        return root

    def _build_tab_exps_vs_cycles(self, nb: ttk.Notebook):
        root = ttk.Frame(nb)
        left_container, left = self._make_scrollable_left(root)
        right = ttk.Frame(root)
        left_container.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        ttk.Label(left, text="Parameters (each its own line style)").pack(anchor="w")
        self.evc_params_box = ttk.Frame(left)
        self.evc_params_box.pack(anchor="w", fill=tk.X)
        self.evc_param_rows = []          # [{"frame", "cb", "fav", "rm"}]
        self._evc_params_all = []         # the parameters the boxes offer
        self._evc_add_param_row()
        ttk.Button(left, text="+ Add parameter", command=self._evc_add_param_row).pack(
            anchor="w", pady=(2, 0))
        ttk.Label(left, text="(a second unit gets the right-hand axis)",
                  foreground="#666").pack(anchor="w", pady=(0, 8))

        ttk.Label(left, text="Experiments (multi-select)").pack(anchor="w")
        self.evc_exp_tree = AnionExperimentTree(left)
        self.evc_exp_tree.pack(anchor="w", fill=tk.BOTH, expand=True)
        # any change of the experiment selection (incl. clicking an anion header) re-plots
        self.evc_exp_tree.tree.bind("<<TreeviewSelect>>", lambda e: self._evc_schedule_replot(), add="+")

        btnrow = ttk.Frame(left)
        btnrow.pack(fill=tk.X, pady=(6, 0))
        ttk.Button(btnrow, text="Select all", command=self.evc_exp_tree.select_all_leaves).pack(side=tk.LEFT)
        ttk.Button(btnrow, text="Clear", command=self.evc_exp_tree.clear_selection).pack(side=tk.LEFT, padx=(6, 0))

        ttk.Checkbutton(
            left, text="Fixed Y range (same experiment type)", variable=self.evc_fixed_y_var
        ).pack(anchor="w", pady=(8, 0))
        ttk.Label(
            left, text="(most extreme value of this parameter among loaded files of the same experiment type)",
            foreground="#666", wraplength=300
        ).pack(anchor="w")

        self._add_norm_controls(left, "evc")
        self.evc_anion_mean_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            left, text="Median per anion (25-75 % band)", variable=self.evc_anion_mean_var,
            command=self._evc_schedule_replot
        ).pack(anchor="w", pady=(4, 0))
        ttk.Label(
            left, text="(one line per anion: the median of its selected experiments at each "
                       "cycle; the band holds the middle half of them)",
            foreground="#666", wraplength=300
        ).pack(anchor="w")

        self._add_style_controls(left, "evc", x_is_cycle=True, show_legend=True)

        ttk.Button(left, text="Plot", command=self.plot_experiments_vs_cycles).pack(anchor="w", pady=(6, 0))

        self.evc_fig, self.evc_ax, self.evc_canvas = self._make_plot_area(right)
        self.evc_canvas.mpl_connect("resize_event", lambda e: self._apply_style_to_one(
            "evc", self.evc_ax, self.evc_canvas, x_is_cycle=True))
        return root

    def _build_tab_scatter(self, nb: ttk.Notebook):
        root = ttk.Frame(nb)
        left_container, left = self._make_scrollable_left(root)
        right = ttk.Frame(root)
        left_container.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        ttk.Label(left, text="X parameter").pack(anchor="w")
        self.sc_x_cb = ttk.Combobox(left, state="readonly", width=42)
        self.sc_x_cb.pack(anchor="w", pady=(0, 8))

        ttk.Label(left, text="Y parameter").pack(anchor="w")
        self.sc_y_cb = ttk.Combobox(left, state="readonly", width=42)
        self.sc_y_cb.pack(anchor="w", pady=(0, 8))

        ttk.Label(left, text="Experiments (multi-select)").pack(anchor="w")
        self.sc_exp_tree = AnionExperimentTree(left)
        self.sc_exp_tree.pack(anchor="w", fill=tk.BOTH, expand=True)
        self.sc_exp_tree.tree.bind("<<TreeviewSelect>>", lambda e: self._schedule_plot("sc"), add="+")

        btnrow = ttk.Frame(left)
        btnrow.pack(fill=tk.X, pady=(6, 0))
        ttk.Button(btnrow, text="Select all", command=self.sc_exp_tree.select_all_leaves).pack(side=tk.LEFT)
        ttk.Button(btnrow, text="Clear", command=self.sc_exp_tree.clear_selection).pack(side=tk.LEFT, padx=(6, 0))

        ttk.Separator(left, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=8)

        ttk.Label(left, text="Point mode").pack(anchor="w")
        self.sc_mode = ttk.Combobox(
            left, state="readonly", width=28,
            values=["Per cycle points", "One point per experiment (mean)", "One point per experiment (last cycle)"]
        )
        self.sc_mode.pack(anchor="w", pady=(0, 8))
        self.sc_mode.set("Per cycle points")

        ttk.Label(left, text="Color by").pack(anchor="w")
        self.sc_color_by = ttk.Combobox(left, state="readonly", width=22, values=["Experiment", "Anion", "Experiment type"])
        self.sc_color_by.pack(anchor="w", pady=(0, 8))
        self.sc_color_by.set("Experiment")
        for w in (self.sc_x_cb, self.sc_y_cb, self.sc_mode, self.sc_color_by):
            w.bind("<<ComboboxSelected>>", lambda e: self._schedule_plot("sc"), add="+")

        self._add_norm_controls(left, "sc")

        fit = ttk.LabelFrame(left, text="Linear regression")
        fit.pack(fill=tk.X, pady=(8, 0))
        self.sc_fit = ttk.Combobox(fit, state="readonly", width=30,
                                   values=["No fit", "One line, all points", "One line per colour group"])
        self.sc_fit.set("No fit")
        self.sc_fit.pack(anchor="w", padx=6, pady=(4, 2))
        self.sc_fit.bind("<<ComboboxSelected>>", lambda e: self._schedule_plot("sc"))
        self.sc_fit_lbl = ttk.Label(fit, text="", foreground="#0a4d8c", wraplength=290, justify="left")
        self.sc_fit_lbl.pack(anchor="w", padx=6, pady=(0, 4))

        exc = ttk.LabelFrame(left, text="Excluded points")
        exc.pack(fill=tk.X, pady=(8, 0))
        ttk.Label(exc, text="Click a point on the plot to exclude it (grey x, left out of the "
                            "fit); click it again to bring it back. Kept for each X / Y pair "
                            "and point mode. Not while zoom or pan is on.",
                  foreground="#666", wraplength=290).pack(anchor="w", padx=6, pady=(4, 2))
        er = ttk.Frame(exc); er.pack(fill=tk.X, padx=6, pady=(0, 4))
        self.sc_exc_lbl = ttk.Label(er, text="none")
        self.sc_exc_lbl.pack(side=tk.LEFT)
        self.sc_hide_exc_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(er, text="hide them", variable=self.sc_hide_exc_var,
                        command=lambda: self._schedule_plot("sc")).pack(side=tk.LEFT, padx=(8, 0))
        ttk.Button(er, text="Include all", command=self._sc_clear_excluded).pack(side=tk.RIGHT)

        self._add_style_controls(left, "sc", x_is_cycle=False, show_legend=True)

        ttk.Button(left, text="Plot", command=self.plot_scatter).pack(anchor="w", pady=(6, 0))

        self.sc_fig, self.sc_ax, self.sc_canvas = self._make_plot_area(right)
        self._sc_excluded = set()     # (x param, y param, point mode, experiment, cycle)
        self._sc_points = []          # [(x, y, exclusion key)] as plotted, for clicks
        self.sc_canvas.mpl_connect("button_press_event", self._sc_click)
        return root

    def _build_tab_corr(self, nb: ttk.Notebook):
        root = ttk.Frame(nb)
        left_container, left = self._make_scrollable_left(root)
        right = ttk.Frame(root)
        left_container.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        ttk.Label(left, text="Correlation mode").pack(anchor="w")
        self.corr_mode = ttk.Combobox(
            left, state="readonly", width=34,
            values=["Across experiments (aggregate cycles)", "Across all cycles (stacked)"]
        )
        self.corr_mode.pack(anchor="w", pady=(0, 8))
        self.corr_mode.set("Across experiments (aggregate cycles)")

        ttk.Label(left, text="Aggregation (for 'Across experiments')").pack(anchor="w")
        self.corr_agg = ttk.Combobox(left, state="readonly", width=34, values=["mean", "median", "last"])
        self.corr_agg.pack(anchor="w", pady=(0, 8))
        self.corr_agg.set("mean")

        ttk.Label(left, text="Method").pack(anchor="w")
        self.corr_method = ttk.Combobox(left, state="readonly", width=34, values=["pearson", "spearman"])
        self.corr_method.pack(anchor="w", pady=(0, 8))
        self.corr_method.set("pearson")
        for w in (self.corr_mode, self.corr_agg, self.corr_method):
            w.bind("<<ComboboxSelected>>", lambda e: self._schedule_plot("corr"), add="+")

        ttk.Separator(left, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=8)

        ttk.Label(left, text="Parameters (tick the boxes; double-click: favorite)").pack(anchor="w")
        self.corr_param_tree = ParamTree(left, on_change=lambda: self._schedule_plot("corr"))
        self.corr_param_tree.pack(anchor="w", fill=tk.BOTH, expand=False)

        btnrow = ttk.Frame(left)
        btnrow.pack(fill=tk.X, pady=(6, 0))
        ttk.Button(btnrow, text="Select all", command=self.corr_param_tree.select_all_leaves).pack(side=tk.LEFT)
        ttk.Button(btnrow, text="Clear", command=self.corr_param_tree.clear_selection).pack(side=tk.LEFT, padx=(6, 0))
        ttk.Button(btnrow, text="★ Toggle favorite", command=self.corr_param_tree.toggle_favorites_for_selection).pack(side=tk.LEFT, padx=(6, 0))

        # Style controls (note: minor ticks not recommended for matrix, but checkbox exists; we ignore it in renderer)
        self._add_style_controls(left, "corr", x_is_cycle=False, show_legend=False)

        ttk.Button(left, text="Compute", command=self.plot_correlation_matrix).pack(anchor="w", pady=(6, 6))

        ttk.Separator(left, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=8)

        flt = ttk.LabelFrame(left, text="Filter displayed correlations")
        flt.pack(fill=tk.X, pady=(0, 8))

        ttk.Checkbutton(
            flt, text="Use absolute values (|r|)",
            variable=self.corr_abs_var,
            command=self._corr_on_filter_change
        ).pack(anchor="w", padx=6, pady=(4, 2))

        r1 = ttk.Frame(flt); r1.pack(fill=tk.X, padx=6, pady=(2, 2))
        ttk.Label(r1, text="Low").pack(side=tk.LEFT)
        self.corr_low_scale = tk.Scale(
            r1, from_=0.0, to=1.0, resolution=0.01, orient="horizontal",
            variable=self.corr_low_var, command=lambda _v: self._corr_on_filter_change()
        )
        self.corr_low_scale.pack(side=tk.RIGHT, fill=tk.X, expand=True)

        r2 = ttk.Frame(flt); r2.pack(fill=tk.X, padx=6, pady=(2, 4))
        ttk.Label(r2, text="High").pack(side=tk.LEFT)
        self.corr_high_scale = tk.Scale(
            r2, from_=0.0, to=1.0, resolution=0.01, orient="horizontal",
            variable=self.corr_high_var, command=lambda _v: self._corr_on_filter_change()
        )
        self.corr_high_scale.pack(side=tk.RIGHT, fill=tk.X, expand=True)

        self.corr_range_lbl = ttk.Label(flt, text="Showing: |r| in [0.70, 1.00]")
        self.corr_range_lbl.pack(anchor="w", padx=6, pady=(0, 6))

        pairs_box = ttk.LabelFrame(left, text="Pairs (in range)")
        pairs_box.pack(fill=tk.BOTH, expand=True, pady=(0, 8))

        self.corr_pairs_lb = tk.Listbox(pairs_box, width=44, height=10, exportselection=False)
        self.corr_pairs_lb.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        sb = ttk.Scrollbar(pairs_box, orient="vertical", command=self.corr_pairs_lb.yview)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self.corr_pairs_lb.config(yscrollcommand=sb.set)

        self.corr_fig, self.corr_ax, self.corr_canvas = self._make_plot_area(right)
        return root

    def _build_tab_target_corr(self, nb: ttk.Notebook):
        root = ttk.Frame(nb)
        left_container, left = self._make_scrollable_left(root)
        right = ttk.Frame(root)
        left_container.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        ttk.Label(left, text="Mode (observations)").pack(anchor="w")
        self.tcorr_mode = ttk.Combobox(
            left, state="readonly", width=34,
            values=["Across experiments (aggregate cycles)", "Across all cycles (stacked)"]
        )
        self.tcorr_mode.pack(anchor="w", pady=(0, 2))
        self.tcorr_mode.set("Across experiments (aggregate cycles)")
        self.tcorr_warn = ttk.Label(left, text="", foreground="#b00020", wraplength=300,
                                    justify="left")
        self.tcorr_warn.pack(anchor="w", pady=(0, 8))

        def _tcorr_mode_note(_e=None):
            stacked = "stacked" in self.tcorr_mode.get()
            self.tcorr_warn.config(text=(
                "Stacking every cycle of every experiment turns the common drift with "
                "cycle number into correlations. To compare experiments at the same "
                "cycle, use the Screening tab." if stacked else ""))
        self.tcorr_mode.bind("<<ComboboxSelected>>", _tcorr_mode_note, add="+")

        ttk.Label(left, text="Aggregation (for 'Across experiments')").pack(anchor="w")
        self.tcorr_agg = ttk.Combobox(left, state="readonly", width=34, values=["mean", "median", "last"])
        self.tcorr_agg.pack(anchor="w", pady=(0, 8))
        self.tcorr_agg.set("mean")

        ttk.Label(left, text="Method").pack(anchor="w")
        self.tcorr_method = ttk.Combobox(left, state="readonly", width=34, values=["pearson", "spearman"])
        self.tcorr_method.pack(anchor="w", pady=(0, 8))
        self.tcorr_method.set("pearson")
        for w in (self.tcorr_mode, self.tcorr_agg, self.tcorr_method):
            w.bind("<<ComboboxSelected>>", lambda e: self._schedule_plot("tcorr"), add="+")

        ttk.Separator(left, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=8)

        ttk.Label(left, text="Target parameter").pack(anchor="w")
        self.tcorr_target_cb = ttk.Combobox(left, state="readonly", width=34, values=[])
        self.tcorr_target_cb.pack(anchor="w", pady=(0, 8))
        self.tcorr_target_cb.bind("<<ComboboxSelected>>", lambda e: self._schedule_plot("tcorr"))

        ttk.Checkbutton(
            left, text="Sort by |r| (strength)",
            variable=self.tcorr_abs_var,
            command=self._tcorr_render_last
        ).pack(anchor="w", pady=(0, 6))

        minrow = ttk.LabelFrame(left, text="Display filter")
        minrow.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(minrow, text="Min |r|").pack(anchor="w", padx=6, pady=(4, 0))
        self.tcorr_min_scale = tk.Scale(
            minrow, from_=0.0, to=1.0, resolution=0.01, orient="horizontal",
            variable=self.tcorr_minabs_var, command=lambda _v: self._tcorr_render_last()
        )
        self.tcorr_min_scale.pack(fill=tk.X, padx=6, pady=(0, 6))

        topnrow = ttk.Frame(left)
        topnrow.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(topnrow, text="Top N").pack(side=tk.LEFT)
        self.tcorr_topn_spin = tk.Spinbox(
            topnrow, from_=5, to=200, width=6,
            textvariable=self.tcorr_topn_var, command=self._tcorr_render_last
        )
        self.tcorr_topn_spin.pack(side=tk.LEFT, padx=(8, 0))
        ttk.Label(topnrow, text="(bars shown)").pack(side=tk.LEFT, padx=(6, 0))

        self._add_style_controls(left, "tcorr", x_is_cycle=False, show_legend=False)

        ttk.Button(left, text="Compute", command=self.plot_target_correlations).pack(anchor="w", pady=(6, 6))

        box = ttk.LabelFrame(left, text="Target vs others (in range)")
        box.pack(fill=tk.BOTH, expand=True)
        self.tcorr_lb = tk.Listbox(box, width=44, height=14, exportselection=False)
        self.tcorr_lb.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb = ttk.Scrollbar(box, orient="vertical", command=self.tcorr_lb.yview)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self.tcorr_lb.config(yscrollcommand=sb.set)

        self.tcorr_fig, self.tcorr_ax, self.tcorr_canvas = self._make_plot_area(right)
        return root

    # ========== SECTION 10: LOAD / CLEAR ==========
    def load_files(self):
        paths = filedialog.askopenfilenames(
            title="Select CSV files",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if not paths:
            return
        self._load_paths(list(paths))

    def load_folder(self):
        folder = filedialog.askdirectory(title="Select a folder containing CSV files")
        if not folder:
            return
        paths = [
            os.path.join(folder, fn) for fn in os.listdir(folder)
            if fn.lower().endswith(".csv")
        ]
        if not paths:
            messagebox.showinfo("No CSV files", "No .csv files found in the selected folder.")
            return
        self._load_paths(paths)

        cfg = load_config()
        cfg["last_folder"] = folder
        save_config(cfg)

    def _auto_load_last_folder(self):
        """Silently (re)load CSVs from the last folder used with 'Load a folder…',
        if any. Runs once automatically on startup, and can be re-triggered
        manually from the toolbar."""
        cfg = load_config()
        folder = cfg.get("last_folder")
        if not folder or not os.path.isdir(folder):
            return
        paths = [
            os.path.join(folder, fn) for fn in os.listdir(folder)
            if fn.lower().endswith(".csv")
        ]
        if not paths:
            return
        self._load_paths(paths)
        self.status_var.set(
            f"Auto-loaded {len(paths)} file(s) from last folder: {folder}"
        )

    def _load_start_paths(self, paths):
        """Load the files and folders given at start. A folder loads its top
        level CSVs, as 'Load a folder…' does (and becomes the last folder)."""
        files, missing = [], []
        for p in paths:
            if os.path.isdir(p):
                files += sorted(os.path.join(p, fn) for fn in os.listdir(p)
                                if fn.lower().endswith(".csv"))
                cfg = load_config()
                cfg["last_folder"] = p
                save_config(cfg)
            elif os.path.isfile(p):
                files.append(p)
            else:
                missing.append(p)
        if files:
            self._load_paths(list(dict.fromkeys(files)))
        if missing:
            self.status_var.set(self.status_var.get() + "  Not found: " + ", ".join(missing))
        elif not files:
            self.status_var.set("No CSV files in: " + ", ".join(paths))

    # Columns of CV Analyzer's combined table (_batch/all_cycles.csv) that
    # describe the experiment rather than measure something.
    COMBINED_META = ("experiment", "anion", "station", "electrode", "meas", "laborant")

    def _load_paths(self, paths: list):
        loaded = 0
        skipped = 0
        not_data = []
        combined = []
        for p in paths:
            try:
                df = safe_read_csv(p)
                if "cycle" not in df.columns:
                    # a list or report (e.g. _batch/experiments.csv), not cycle data
                    not_data.append(os.path.basename(p))
                    continue
                if "experiment" in df.columns and "anion" in df.columns:
                    n = self._load_combined(p, df)
                    loaded += n
                    combined.append(f"{os.path.basename(p)}: {n} experiments")
                    continue
                exp = Experiment(p, df)
                self.experiments[exp.stem] = exp
                loaded += 1
            except Exception as e:
                skipped += 1
                print(f"[WARN] Failed to load {p}: {e}")

        msg = f"Loaded {loaded} experiment(s), skipped {skipped}."
        if combined:
            msg += " Combined table split: " + "; ".join(combined) + "."
        if not_data:
            msg += f" Not cycle data (no 'cycle' column), left out: {', '.join(not_data)}."
        self.status_var.set(msg + f" Total experiments: {len(self.experiments)}")
        self._refresh_filters_and_lists()

    def _load_combined(self, path: str, df: pd.DataFrame) -> int:
        """Split CV Analyzer's combined table (one row per cycle of every
        experiment, the experiment's details in the first columns) back into
        experiments. The details come from the experiment name when it follows
        the Anion_Station_Electrode_Measurement_Laborant pattern, else from
        the columns. Each experiment finds its settings record next to its own
        CSV (the folder above _batch)."""
        base = os.path.dirname(os.path.abspath(path))
        if os.path.basename(base) == "_batch":
            base = os.path.dirname(base)
        meta_cols = [c for c in self.COMBINED_META if c in df.columns]
        n = 0
        for name, sub in df.groupby("experiment", sort=False):
            name = str(name)
            data = sub.drop(columns=meta_cols).reset_index(drop=True)
            exp = Experiment(os.path.join(base, f"{name}.csv"), data)
            if exp.meta.get("anion") == "Unknown":
                first = sub.iloc[0]
                for col, key in (("anion", "anion"), ("station", "station"),
                                 ("electrode", "electrode"), ("meas", "experimenttype"),
                                 ("laborant", "operator")):
                    v = first.get(col)
                    if v is not None and not (isinstance(v, float) and np.isnan(v)) and str(v):
                        exp.meta[key] = str(v)
            self.experiments[exp.stem] = exp
            n += 1
        return n

    def clear_all(self):
        self.experiments.clear()
        self.status_var.set("Cleared. Load one or more CSV files to begin.")
        self._refresh_filters_and_lists()

        for ax, canvas in [
            (getattr(self, "pvc_ax", None), getattr(self, "pvc_canvas", None)),
            (getattr(self, "evc_ax", None), getattr(self, "evc_canvas", None)),
            (getattr(self, "sc_ax", None), getattr(self, "sc_canvas", None)),
            (getattr(self, "corr_ax", None), getattr(self, "corr_canvas", None)),
            (getattr(self, "tcorr_ax", None), getattr(self, "tcorr_canvas", None)),
        ]:
            if ax is not None:
                ax.clear()
                if canvas is not None:
                    canvas.draw_idle()
                    
    def save_current_figure(self):
        tab = self.nb.tab(self.nb.select(), "text")
    
        mapping = {
            "Params vs Cycles": ("pvc_fig",),
            "Experiments vs Cycles": ("evc_fig",),
            "Scatter": ("sc_fig",),
            "Correlation Matrix": ("corr_fig",),
            "Target Correlations": ("tcorr_fig",),
        }
        scr = getattr(self, "screening", None)
        if scr is not None and self.nb.select() == str(scr.tab):
            fig, key = scr.fig, "screening"
        else:
            fig_name = mapping.get(tab, ("pvc_fig",))[0]
            fig = getattr(self, fig_name, None)
            key = {"pvc_fig": "pvc", "evc_fig": "evc", "sc_fig": "sc",
                   "corr_fig": "corr", "tcorr_fig": "tcorr"}[fig_name]
        if fig is None:
            return

        try:
            suggested = self.suggest_figure_name(key)
        except Exception:
            suggested = "figure_" + datetime.date.today().isoformat()
        folder = load_config().get("last_save_folder")
        folder = folder if folder and os.path.isdir(folder) else None
        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            initialdir=folder,
            initialfile=unique_file_name(folder, suggested, ".png"),
            filetypes=[("PNG", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg"), ("All files", "*.*")]
        )
        if not path:
            return

        fig.savefig(path, bbox_inches="tight", pad_inches=0.25, dpi=300)
        cfg = load_config()
        cfg["last_save_folder"] = os.path.dirname(path)
        save_config(cfg)

    # ---------- the file name offered when a figure is saved ----------
    def _fn_scope(self, stems=None):
        """Anion(s) and experiment type(s) of the plotted experiments, for a
        file name: the filters when set, otherwise the experiments."""
        exps = [self.experiments[s] for s in (stems or []) if s in self.experiments]
        fa, ft = self.filter_anion.get(), self.filter_type.get()
        an = [fa] if fa and fa != "All" else sorted({e.anion for e in exps if e.anion != "Unknown"})
        ty = [ft] if ft and ft != "All" else sorted({e.experimenttype for e in exps
                                                    if e.experimenttype != "Unknown"})
        parts = []
        if an:
            parts.append("-".join(an) if len(an) <= 3 else f"{len(an)}anions")
        if ty:
            parts.append("-".join(ty) if len(ty) <= 2 else f"{len(ty)}types")
        return parts

    @staticmethod
    def _fn_params(params, most=3):
        return "+".join(params) if len(params) <= most else f"{len(params)}params"

    def suggest_figure_name(self, key):
        """A file name (no extension) that says what the figure shows, e.g.
        EvC_anodic_E_raw+cathodic_E_raw_Nitrate-Carbonate_ACT_rel_2026-12-08."""
        parts = []
        if key == "pvc":
            parts = ["PvC", self.pvc_exp_cb.get(),
                     self._fn_params(self.pvc_param_tree.get_selected_params())]
            if self._norm_settings("pvc")[0] == "relative":
                parts.append("rel")
        elif key == "evc":
            stems = self.evc_exp_tree.get_selected_stems()
            parts = ["EvC", self._fn_params(self._evc_current_params())] + self._fn_scope(stems)
            if self._norm_settings("evc")[0] == "relative":
                parts.append("rel")
            if self.evc_anion_mean_var.get():
                parts.append("median")
        elif key == "sc":
            stems = self.sc_exp_tree.get_selected_stems()
            parts = ["Scatter", f"{pn.cb_get(self.sc_y_cb)}_vs_{pn.cb_get(self.sc_x_cb)}"] + \
                self._fn_scope(stems)
            if self._norm_settings("sc")[0] == "relative":
                parts.append("rel")
        elif key == "corr":
            n = len(self.corr_param_tree.get_selected_params())
            parts = ["CorrMatrix", f"{n}params", self.corr_method.get()] + \
                self._fn_scope(self._get_filtered_experiment_stems())
        elif key == "tcorr":
            parts = ["TargetCorr", pn.cb_get(self.tcorr_target_cb), self.tcorr_method.get()] + \
                self._fn_scope(self._get_filtered_experiment_stems())
        elif key == "screening":
            scr = self.screening
            sel = scr.tree.selection()
            row = scr.summary.loc[int(sel[0])] if sel and scr.summary is not None else None
            parts = ["Screening", pn.cb_get(scr.target)]
            if row is not None:
                parts += ["vs", str(row["param"]), str(row["group"])]
        parts.append(datetime.date.today().isoformat())
        return safe_file_name("_".join(str(x) for x in parts if x))


    # ========== SECTION 11: FILTERING + LISTS ==========
    def _get_filtered_experiment_stems(self) -> list:
        stems = sorted(self.experiments.keys())
        fa = self.filter_anion.get()
        ft = self.filter_type.get()

        def ok(stem: str) -> bool:
            exp = self.experiments[stem]
            if fa and fa != "All" and exp.anion != fa:
                return False
            if ft and ft != "All" and exp.experimenttype != ft:
                return False
            return True

        return [s for s in stems if ok(s)]

    def _all_numeric_params(self, stems: list) -> list:
        s = set()
        for stem in stems:
            s |= set(self.experiments[stem].numeric_cols)
        return sorted(s)

    def _refresh_filters_and_lists(self):
        anions = sorted({e.anion for e in self.experiments.values()}) if self.experiments else []
        types = sorted({e.experimenttype for e in self.experiments.values()}) if self.experiments else []

        current_anion = self.filter_anion.get() or "All"
        current_type = self.filter_type.get() or "All"

        set_combobox_values(self.filter_anion, ["All"] + anions, keep=current_anion)
        set_combobox_values(self.filter_type, ["All"] + types, keep=current_type)

        filtered = self._get_filtered_experiment_stems()

        set_combobox_values(self.pvc_exp_cb, filtered, keep=self.pvc_exp_cb.get() if hasattr(self, "pvc_exp_cb") else None)
        self._pvc_on_experiment_changed()

        all_params = self._all_numeric_params(filtered)

        # Columns the parameter trees don't list yet -> "Other columns"
        loaded = set(self._all_numeric_params(sorted(self.experiments)))
        extra = loaded - _TREE_PARAMS
        if extra != LOADED_EXTRA_PARAMS or loaded != LOADED_PARAMS:
            LOADED_EXTRA_PARAMS.clear()
            LOADED_EXTRA_PARAMS.update(extra)
            LOADED_PARAMS.clear()
            LOADED_PARAMS.update(loaded)
            for inst in list(_PARAM_TREE_INSTANCES):
                try:
                    inst._build_tree()
                except Exception:
                    pass

        if hasattr(self, "evc_param_rows"):
            self._evc_set_param_values(all_params)
        if hasattr(self, "evc_exp_tree"):
            self.evc_exp_tree.set_experiments(filtered, self.experiments)
            self._evc_schedule_replot()  # filters / loaded files changed -> redraw

        pn.set_combobox(self.sc_x_cb, all_params, keep=pn.cb_get(self.sc_x_cb), favorites=FAVORITE_PARAMS)
        pn.set_combobox(self.sc_y_cb, all_params, keep=pn.cb_get(self.sc_y_cb), favorites=FAVORITE_PARAMS)
        if hasattr(self, "sc_exp_tree"):
            self.sc_exp_tree.set_experiments(filtered, self.experiments)

        if hasattr(self, "tcorr_target_cb"):
            pn.set_combobox(self.tcorr_target_cb, all_params, keep=pn.cb_get(self.tcorr_target_cb),
                            favorites=FAVORITE_PARAMS)
        if hasattr(self, "nb"):
            for key in self.AUTO_PLOT:
                self._schedule_plot(key)
        if getattr(self, "screening", None) is not None:
            if self.nb.select() == str(self.screening.tab):
                self.screening.refresh_targets()
            self.screening.schedule()

    def _pvc_on_experiment_changed(self):
        stem = self.pvc_exp_cb.get()
        if not stem or stem not in self.experiments:
            return

    # ---- Experiments vs Cycles: the parameter boxes ----
    EVC_STYLES = [("-", None), ("--", None), (":", None), ("-.", None),
                  ("-", "o"), ("--", "s"), (":", "^"), ("-.", "D")]

    def _evc_add_param_row(self, col=None):
        """One more parameter box (empty, or set to col)."""
        row = ttk.Frame(self.evc_params_box)
        row.pack(anchor="w", fill=tk.X, pady=(0, 2))
        cb = ttk.Combobox(row, state="readonly", width=34)
        cb.pack(side=tk.LEFT)
        r = {"frame": row, "cb": cb}
        r["fav"] = ttk.Button(row, text="☆", width=3, command=lambda: self._evc_toggle_favorite(cb))
        r["fav"].pack(side=tk.LEFT, padx=(4, 0))
        r["rm"] = ttk.Button(row, text="✕", width=3, command=lambda: self._evc_remove_param_row(r))
        cb.bind("<<ComboboxSelected>>",
                lambda e: (self._evc_refresh_fav_btns(), self._evc_schedule_replot()))
        self.evc_param_rows.append(r)
        pn.set_combobox(cb, self._evc_params_all, keep=col, favorites=FAVORITE_PARAMS)
        self._evc_layout_rows()
        self._evc_refresh_fav_btns()
        return r

    def _evc_remove_param_row(self, r):
        if len(self.evc_param_rows) <= 1:
            return
        self.evc_param_rows.remove(r)
        r["frame"].destroy()
        self._evc_layout_rows()
        self._evc_schedule_replot()

    def _evc_layout_rows(self):
        """The ✕ buttons only while there is more than one box."""
        many = len(self.evc_param_rows) > 1
        for r in self.evc_param_rows:
            if many and not r["rm"].winfo_ismapped():
                r["rm"].pack(side=tk.LEFT, padx=(2, 0))
            elif not many:
                r["rm"].pack_forget()

    @property
    def evc_param_cb(self):
        """The first parameter box."""
        return self.evc_param_rows[0]["cb"]

    def _evc_current_params(self) -> list:
        """The chosen parameters, in box order, each once."""
        out = []
        for r in getattr(self, "evc_param_rows", []):
            c = pn.cb_get(r["cb"])
            if c and c not in out:
                out.append(c)
        return out

    def _evc_current_param(self) -> str:
        ps = self._evc_current_params()
        return ps[0] if ps else ""

    def _evc_set_param_values(self, all_params: list, keep: str = None):
        """Fill every parameter box (favorites first, starred), keeping each one's choice."""
        self._evc_params_all = list(all_params)
        for r in self.evc_param_rows:
            pn.set_combobox(r["cb"], all_params, keep=pn.cb_get(r["cb"]) or None,
                            favorites=FAVORITE_PARAMS)
        self._evc_refresh_fav_btns()

    def _evc_refresh_fav_btns(self, event=None):
        for r in getattr(self, "evc_param_rows", []):
            p = pn.cb_get(r["cb"])
            r["fav"].config(text=("★" if p and p in FAVORITE_PARAMS else "☆"))

    def _evc_toggle_favorite(self, cb):
        p = pn.cb_get(cb)
        if not p:
            return
        if p in FAVORITE_PARAMS:
            FAVORITE_PARAMS.discard(p)
        else:
            FAVORITE_PARAMS.add(p)
        save_favorite_params(FAVORITE_PARAMS)
        self._refresh_filters_and_lists()      # stars in every box
        # keep the parameter trees (Params vs Cycles / Correlation Matrix) in sync
        for inst in list(_PARAM_TREE_INSTANCES):
            try:
                inst._build_tree()
            except Exception:
                pass

    # ========== SECTION 12: PLOTTING ==========
    def _show_record(self):
        """What produced the selected experiment's CSV (its .settings.json)."""
        stem = self.pvc_exp_cb.get()
        exp = self.experiments.get(stem)
        if exp is None:
            messagebox.showwarning("Settings record", "Select an experiment.")
            return
        rec = exp.record
        if not rec:
            messagebox.showinfo("Settings record",
                                f"{stem}\n\nNo settings record next to this file (it was "
                                "exported by an older CV Analyzer, or the .settings.json was "
                                "not copied with it).")
            return
        st = rec.get("analysis_settings", {})
        sm = st.get("smoothing", {}) or {}
        sel = (rec.get("metrics", {}) or {}).get("selection", {}).get("families", {})
        fams = [k for k, v in sel.items() if v.get("on")]
        peaks = (sel.get("peaks", {}).get("variants", {}).get("positions", {}) or {}).get("params", {})
        warn = rec.get("plausibility_warnings", [])
        by = {}
        for w in warn:
            by[w[2]] = by.get(w[2], 0) + 1
        lines = [
            f"{stem}",
            "",
            f"Written:        {rec.get('written', '?')}   by {rec.get('program', '?')} {rec.get('version', '')}",
            f"Preset:         {(rec.get('metrics') or {}).get('preset', '?')}",
            f"Families on:    {', '.join(fams) if fams else '?'}",
            f"Rows / columns: {rec.get('rows', '?')} / {len(rec.get('columns', []))}",
            f"Reference, pH:  {st.get('reference_electrode', '?')}, {st.get('pH', '?')}",
            f"Anodic window:  {peaks.get('an_window') or st.get('anodic_window_V', '?')} V",
            f"Cathodic window:{' '}{peaks.get('cath_window') or st.get('cathodic_window_V', '?')} V",
            f"Smoothing:      {sm.get('method', '?')}, window {sm.get('window', '?')}"
            f"{', for derivatives' if sm.get('for_derivatives') else ''}",
            f"Source:         {(rec.get('experiment') or {}).get('relative_path') or ', '.join(rec.get('files', []))}",
            "",
            f"Quality warnings: {len(warn)}" + ("" if not by else "  (" + ", ".join(f"{k}: {v}" for k, v in sorted(by.items())) + ")"),
        ]
        w = tk.Toplevel(self)
        w.title("Settings record")
        t = tk.Text(w, font=("Consolas", 9), width=100, height=len(lines) + 2, wrap="word")
        t.insert("1.0", "\n".join(lines))
        t.config(state="disabled")
        t.pack(fill="both", expand=True, padx=8, pady=8)

    # ---------- self-normalized values (relative to a range of cycles) ----------
    def _add_norm_controls(self, parent, key):
        """'Values: absolute / relative to cycles a-b' for a cycle plot."""
        box = ttk.LabelFrame(parent, text="Values")
        box.pack(fill=tk.X, pady=(8, 0))
        norm = tk.StringVar(value="absolute")
        ref = tk.StringVar(value="50-80")
        setattr(self, f"{key}_norm_var", norm)
        setattr(self, f"{key}_ref_var", ref)
        replot = lambda *_: self._schedule_plot(key)
        ttk.Radiobutton(box, text="absolute", value="absolute", variable=norm,
                        command=replot).pack(anchor="w", padx=6)
        row = ttk.Frame(box)
        row.pack(anchor="w", padx=6, pady=(0, 2))
        ttk.Radiobutton(row, text="relative to cycles", value="relative", variable=norm,
                        command=replot).pack(side=tk.LEFT)
        ent = ttk.Entry(row, textvariable=ref, width=8)
        ent.pack(side=tk.LEFT, padx=(4, 0))
        ent.bind("<Return>", lambda e: replot())
        ent.bind("<FocusOut>", lambda e: replot())
        ttk.Label(box, text="Each experiment against its own median over those cycles: "
                            "Δ in mV for potentials and widths, % for currents and charges.",
                  foreground="#666", wraplength=290).pack(anchor="w", padx=6, pady=(0, 4))
        hide = tk.BooleanVar(value=False)
        setattr(self, f"{key}_hide_flagged_var", hide)
        ttk.Checkbutton(box, text="Hide values with a quality warning", variable=hide,
                        command=replot).pack(anchor="w", padx=6)
        ttk.Label(box, text="(from the settings record of batch results: only the warned "
                            "values of the plotted parameter are hidden)",
                  foreground="#666", wraplength=290).pack(anchor="w", padx=6, pady=(0, 4))

    def _norm_settings(self, key):
        """(mode, (first, last)) of a cycle plot; mode 'absolute' or 'relative'."""
        mode = getattr(self, f"{key}_norm_var").get()
        try:
            a, b = [int(float(v)) for v in
                    getattr(self, f"{key}_ref_var").get().replace("\u2013", "-").split("-")[:2]]
            ref = (min(a, b), max(a, b))
        except Exception:
            ref = (50, 80)
        return mode, ref

    @staticmethod
    def _is_potential(param):
        if _sc is not None:
            return _sc.is_potential(param)
        return infer_unit(param) == "V"

    def _transform(self, param, x, y, mode, ref):
        """y as plotted: unchanged, or relative to the median over cycles ref."""
        if mode != "relative":
            return y
        m = (x >= ref[0]) & (x <= ref[1]) & np.isfinite(y)
        if not np.any(m):
            return np.full_like(y, np.nan, dtype=float)
        y0 = float(np.median(y[m]))
        if self._is_potential(param):
            return (y - y0) * 1000.0
        if y0 == 0:
            return np.full_like(y, np.nan, dtype=float)
        out = 100.0 * y / y0
        out[np.sign(y) != np.sign(y0)] = np.nan      # a ratio across zero means nothing
        return out

    def _norm_ylabel(self, param, mode, ref):
        if mode != "relative":
            return y_label_for_param(param)
        if self._is_potential(param):
            return f"Δ {pn.name(param)} [mV] vs cycles {ref[0]}-{ref[1]}"
        return f"{pn.name(param)} [% of cycles {ref[0]}-{ref[1]}]"

    def plot_params_vs_cycles(self):
        stem = self.pvc_exp_cb.get()
        if not stem or stem not in self.experiments:
            self._note("showwarning", "No experiment", "Select an experiment.")
            return

        params = self.pvc_param_tree.get_selected_params() if hasattr(self, "pvc_param_tree") else []
        if not params:
            self._note("showwarning", "No parameters", "Select one or more parameters.")
            return

        exp = self.experiments[stem]
        df = exp.df

        self._drop_twin("pvc")
        self.pvc_ax.clear()
        x = df["cycle"].values.astype(int)  # force integer cycle
        norm = self._norm_settings("pvc")

        # one axis per unit: the first unit on the left, a second on the right;
        # with three or more units everything shares the left axis
        drawn = [p for p in params if p in df.columns]
        units = []
        for p in drawn:
            u = self._evc_unit(p, norm)
            if u not in units:
                units.append(u)
        if len(units) == 2:
            self.pvc_ax2 = self.pvc_ax.twinx()
        ax_of = {p: (self.pvc_ax2 if self.pvc_ax2 is not None and self._evc_unit(p, norm) == units[1]
                     else self.pvc_ax) for p in drawn}

        plotted = []
        for k, p in enumerate(drawn):
            y = pd.to_numeric(df[p], errors="coerce").values.astype(float)
            if self.pvc_hide_flagged_var.get():
                y[exp.flagged_mask(p, x)] = np.nan
            y = self._transform(p, x, y, *norm)
            m = ~np.isnan(y)
            if not np.any(m):
                continue
            # dots only; one colour per parameter, on both axes
            side = " (right axis)" if ax_of[p] is not self.pvc_ax else ""
            name = label_with_unit(p) if norm[0] != "relative" else pn.name(p)
            ax_of[p].scatter(x[m], y[m], label=name + side, s=18, alpha=0.9,
                             color=f"C{k % 10}", marker="o" if not side else "s")
            plotted.append(p)

        if not plotted:
            self._drop_twin("pvc")
            self._note("showinfo", "Nothing to plot", "Selected parameters not found / empty in this experiment.")
            return

        left = [p for p in plotted if ax_of[p] is self.pvc_ax]
        right = [p for p in plotted if ax_of[p] is not self.pvc_ax]
        if self.pvc_ax2 is not None and not right:
            self._drop_twin("pvc")

        fixed = self.pvc_fixed_y.get()
        if fixed != self.PVC_FIXED_Y[0]:
            types = {exp.experimenttype} if fixed == self.PVC_FIXED_Y[1] else None
            for ax, ps in ((self.pvc_ax, left), (self.pvc_ax2, right)):
                if ax is None or not ps:
                    continue
                lims = [self._evc_global_ylim(p, types,
                                              norm=norm if norm[0] == "relative" else None)
                        for p in ps]
                lims = [l for l in lims if l is not None]
                if lims:
                    ax.set_ylim(min(l[0] for l in lims), max(l[1] for l in lims))

        # Auto title/labels: the y axis named after its parameter(s)
        self._auto["pvc"]["title"] = exp.label()
        self._auto["pvc"]["xlabel"] = "Cycle"
        if len(units) > 2:
            self._auto["pvc"]["ylabel"] = ("Value" if norm[0] != "relative" else
                                           f"Δ mV (potentials) / % (others) vs cycles {norm[1][0]}-{norm[1][1]}")
        else:
            self._auto["pvc"]["ylabel"] = self._evc_axis_label(left, units[0], norm) if left else ""
        self._auto["pvc"]["ylabel2"] = (self._evc_axis_label(right, units[1], norm)
                                        if right and self.pvc_ax2 is not None else "")

        handles, labels = self.pvc_ax.get_legend_handles_labels()
        if self.pvc_ax2 is not None:
            h2, l2 = self.pvc_ax2.get_legend_handles_labels()
            handles, labels = handles + h2, labels + l2
        self._pvc_legend_hl = (handles, labels)
        self.pvc_ax.grid(True, alpha=0.25)
        
        self.pvc_canvas.draw_idle()

        self._apply_styles_all()

    def _evc_auto_title(self, anions, types, param: str) -> str:
        """Anion name(s) + experiment-type wording, e.g. "Carbonate - activation without urea".
        The type comes from the 'Filter: Experiment type' box; if that is 'All', from the
        experiments being plotted."""
        names = sorted({a for a in anions if a and a != "Unknown"})
        flt = self.filter_type.get()
        if flt and flt != "All":
            type_list = [flt]
        else:
            type_list = sorted({t for t in types if t and t != "Unknown"})
        descs = []
        for t in type_list:
            d = describe_experiment_type(t)
            if d and d not in descs:
                descs.append(d)
        parts = []
        if names:
            parts.append(", ".join(names))
        if descs:
            parts.append(" / ".join(descs))
        return " - ".join(parts) if parts else f"{param} vs Cycle"

    def _evc_schedule_replot(self, *_):
        """Debounced: many selection events can fire at once (e.g. clicking an anion header)."""
        if self._evc_replot_id is not None:
            try:
                self.after_cancel(self._evc_replot_id)
            except Exception:
                pass
        self._evc_replot_id = self.after(60, self._evc_auto_replot)

    def _evc_auto_replot(self):
        self._evc_replot_id = None
        param = self._evc_current_param()
        stems = self.evc_exp_tree.get_selected_stems() if hasattr(self, "evc_exp_tree") else []
        if not param or not stems:
            # nothing selected -> empty graph (no pop-ups for automatic redraws)
            self._evc_drop_twin()
            self.evc_ax.clear()
            self._evc_legend_hl = None
            self.evc_canvas.draw_idle()
            return
        self.plot_experiments_vs_cycles(silent=True)

    def _evc_global_ylim(self, param: str, exp_types=None, pad_frac: float = 0.05, norm=None):
        """(ymin, ymax) of `param` over all loaded experiments whose experiment type is in
        `exp_types` (None = every experiment), independent of the anion filter and of the
        current selection, plus a small margin. Returns None if there are no finite values.
        Restricting to one experiment type keeps different measurement types from stretching each other's axis."""
        lo, hi = np.inf, -np.inf
        for exp in self.experiments.values():
            if exp_types is not None and exp.experimenttype not in exp_types:
                continue
            if param not in exp.df.columns:
                continue
            y = pd.to_numeric(exp.df[param], errors="coerce").to_numpy(dtype=float)
            if norm is not None:
                y = self._transform(param, exp.df["cycle"].to_numpy(), y, *norm)
            y = y[np.isfinite(y)]
            if y.size == 0:
                continue
            lo = min(lo, float(y.min()))
            hi = max(hi, float(y.max()))
        if not (np.isfinite(lo) and np.isfinite(hi)):
            return None
        span = hi - lo
        pad = span * pad_frac if span > 0 else (abs(hi) * 0.05 or 1.0)
        return lo - pad, hi + pad

    def _drop_twin(self, key):
        """Remove the right-hand axis of a tab ('pvc' / 'evc'), if there is one."""
        ax2 = getattr(self, f"{key}_ax2", None)
        if ax2 is not None:
            try:
                ax2.remove()
            except Exception:
                pass
        setattr(self, f"{key}_ax2", None)

    def _evc_drop_twin(self):
        self._drop_twin("evc")

    def _evc_unit(self, param, norm):
        if norm[0] == "relative":
            return "mV" if self._is_potential(param) else "%"
        return infer_unit(param) or ""

    def _evc_axis_label(self, params, unit, norm):
        if len(params) == 1:
            return self._norm_ylabel(params[0], *norm)
        names = " · ".join(pn.name(p) for p in params)
        if norm[0] == "relative":
            ref = norm[1]
            u = (f"Δ mV vs cycles {ref[0]}-{ref[1]}" if unit == "mV"
                 else f"% of cycles {ref[0]}-{ref[1]}")
            return f"{names} [{u}]"
        return f"{names} [{unit}]" if unit else names

    def plot_experiments_vs_cycles(self, silent: bool = False):
        params = self._evc_current_params()
        if not params:
            if not silent:
                messagebox.showwarning("No parameter", "Select a parameter.")
            return

        stems = self.evc_exp_tree.get_selected_stems() if hasattr(self, "evc_exp_tree") else []
        if not stems:
            if not silent:
                messagebox.showwarning("No experiments", "Select one or more experiments.")
            return

        self._evc_drop_twin()
        self.evc_ax.clear()

        anions = []
        for stem in stems:
            exp = self.experiments.get(stem)
            if exp is not None:
                anions.append(getattr(exp, "anion", ""))
        color_map = group_color_map(anions)

        norm = self._norm_settings("evc")
        by_anion = bool(getattr(self, "evc_anion_mean_var", None) and self.evc_anion_mean_var.get())
        multi = len(params) > 1

        # one axis per unit: the first unit on the left, a second on the right;
        # with three or more units everything shares the left axis
        units = []
        for p in params:
            u = self._evc_unit(p, norm)
            if u not in units:
                units.append(u)
        if len(units) == 2:
            self.evc_ax2 = self.evc_ax.twinx()
        ax_of = {p: (self.evc_ax2 if self.evc_ax2 is not None and self._evc_unit(p, norm) == units[1]
                     else self.evc_ax) for p in params}

        plotted = 0
        plotted_anions = []
        plotted_types = set()
        drawn_params = []
        for k, param in enumerate(params):
            ls, mk = self.EVC_STYLES[k % len(self.EVC_STYLES)]
            ax = ax_of[param]
            tag = f" · {pn.name(param)}" if multi else ""
            series = {}            # anion -> [pd.Series indexed by cycle]
            for stem in stems:
                exp = self.experiments.get(stem)
                if exp is None:
                    continue
                df = exp.df
                if param not in df.columns:
                    continue

                x = df["cycle"].values.astype(int)
                y = pd.to_numeric(df[param], errors="coerce").values.astype(float)
                if self.evc_hide_flagged_var.get():
                    y[exp.flagged_mask(param, x)] = np.nan
                y = self._transform(param, x, y, *norm)
                m = ~np.isnan(y)
                if not np.any(m):
                    continue

                anion = getattr(exp, "anion", "")
                c = color_map.get(anion, None)
                label = (f"{anion} | {stem}" if anion else stem) + tag

                if by_anion:
                    series.setdefault(anion, []).append(
                        pd.Series(y[m], index=x[m]).groupby(level=0).mean())
                else:
                    ax.plot(x[m], y[m], label=label, color=c, alpha=0.95, ls=ls, marker=mk,
                            ms=3, markevery=max(1, int(m.sum()) // 25) if mk else None)
                plotted += 1
                if param not in drawn_params:
                    drawn_params.append(param)
                if anion not in plotted_anions:
                    plotted_anions.append(anion)
                plotted_types.add(getattr(exp, "experimenttype", ""))

            if by_anion:
                for anion, lst in sorted(series.items()):
                    # sort: experiments starting at different cycles would otherwise
                    # put the extra cycles at the end and draw a line back to them
                    tab = pd.concat(lst, axis=1).sort_index()
                    # median and interquartile band: with 2-6 experiments per anion
                    # one odd electrode must not carry the whole line
                    mid = tab.median(axis=1, skipna=True)
                    lo = tab.quantile(0.25, axis=1)
                    hi = tab.quantile(0.75, axis=1)
                    c = color_map.get(anion, None)
                    ax.plot(mid.index, mid.values, color=c, lw=1.8, ls=ls, marker=mk, ms=3,
                            markevery=max(1, len(mid) // 25) if mk else None,
                            label=f"{anion or 'Unknown'} (n={len(lst)}){tag}")
                    if len(lst) > 1:
                        ax.fill_between(mid.index, lo.values, hi.values,
                                        color=c, alpha=0.18, lw=0)

        if plotted == 0:
            self._evc_drop_twin()
            if not silent:
                messagebox.showinfo("Nothing to plot", "Selected parameter not found in the selected experiments.")
            self.evc_canvas.draw_idle()
            return

        # Default title = anion(s) + wording for the experiment type (see EXPERIMENT_TYPE_DESCRIPTIONS)
        auto_title = self._evc_auto_title(plotted_anions, plotted_types,
                                          ", ".join(pn.name(p) for p in drawn_params))
        self._auto["evc"]["title"] = auto_title
        self._auto["evc"]["xlabel"] = "Cycle"
        left = [p for p in drawn_params if ax_of[p] is self.evc_ax]
        right = [p for p in drawn_params if ax_of[p] is not self.evc_ax]
        if len(units) > 2:
            self._auto["evc"]["ylabel"] = ("Value" if norm[0] != "relative" else
                                           f"Δ mV (potentials) / % (others) vs cycles {norm[1][0]}-{norm[1][1]}")
        else:
            self._auto["evc"]["ylabel"] = self._evc_axis_label(left, units[0], norm) if left else ""
        self._auto["evc"]["ylabel2"] = (self._evc_axis_label(right, units[1], norm)
                                        if right and self.evc_ax2 is not None else "")
        if self.evc_ax2 is not None and not right:
            self._evc_drop_twin()

        if bool(self.evc_fixed_y_var.get()):
            for ax in (self.evc_ax, self.evc_ax2):
                if ax is None:
                    continue
                lims = [self._evc_global_ylim(p, plotted_types,
                                              norm=norm if norm[0] == "relative" else None)
                        for p in drawn_params if ax_of[p] is ax]
                lims = [l for l in lims if l is not None]
                if lims:
                    ax.set_ylim(min(l[0] for l in lims), max(l[1] for l in lims))

        # Legend: one entry per anion (merged), or one entry per line
        axes = [a for a in (self.evc_ax, self.evc_ax2) if a is not None]
        if by_anion or not bool(self.evc_legend_by_anion_var.get()):
            handles, labels = [], []
            for a in axes:
                h, l = a.get_legend_handles_labels()
                handles += h
                labels += l
        else:
            handles = [
                Line2D([0], [0], color=color_map.get(a, "C0"), label=(a if a else "Unknown"))
                for a in sorted(plotted_anions)
            ]
            if multi:
                for k, p in enumerate(params):
                    if p not in drawn_params:
                        continue
                    ls, mk = self.EVC_STYLES[k % len(self.EVC_STYLES)]
                    side = " (right axis)" if ax_of[p] is not self.evc_ax else ""
                    handles.append(Line2D([0], [0], color="0.3", ls=ls, marker=mk, ms=4,
                                          label=pn.name(p) + side))
            labels = [h.get_label() for h in handles]

        self._evc_legend_hl = (handles, labels)

        # Put the auto title into the Title textbox so it is visible and editable. If the user
        # typed their own text, keep it; if the box is empty or still holds the previous auto
        # title, refresh it for the new plot.
        cur_title = self.evc_title_var.get().strip()
        if cur_title == "" or cur_title == self._evc_last_auto_title:
            self.evc_title_var.set(auto_title)
        self._evc_last_auto_title = auto_title

        self.evc_ax.grid(True, alpha=0.25)

        self.evc_canvas.draw_idle()

        self._apply_styles_all()

    def plot_scatter(self):
        x_param = pn.cb_get(self.sc_x_cb)
        y_param = pn.cb_get(self.sc_y_cb)
        if not x_param or not y_param:
            self._note("showwarning", "Select parameters", "Choose X and Y parameters.")
            return
    
        stems = self.sc_exp_tree.get_selected_stems() if hasattr(self, "sc_exp_tree") else []
        if not stems:
            self._note("showwarning", "No experiments", "Select one or more experiments.")
            return
    
        mode = self.sc_mode.get()
        color_by = self.sc_color_by.get()
        norm = self._norm_settings("sc")
    
        self.sc_ax.clear()
    
        # Remove existing colorbar if you previously added one (optional safety)
        if getattr(self, "_sc_cbar", None) is not None:
            try:
                self._sc_cbar.remove()
            except Exception:
                pass
            self._sc_cbar = None
    
        def group_key(exp: Experiment) -> str:
            if color_by == "Anion":
                return exp.anion
            if color_by == "Experiment type":
                return exp.experimenttype
            return exp.stem
    
        # key -> list of (xs, ys, cycles_or_none)
        groups = {}
    
        for stem in stems:
            exp = self.experiments.get(stem)
            if exp is None:
                continue
            df = exp.df
            if x_param not in df.columns or y_param not in df.columns:
                continue
    
            cyc_a = df["cycle"].to_numpy(dtype=float)
            vals = []
            for prm in (x_param, y_param):
                v = pd.to_numeric(df[prm], errors="coerce").to_numpy(dtype=float)
                if self.sc_hide_flagged_var.get():
                    v[exp.flagged_mask(prm, cyc_a)] = np.nan
                vals.append(pd.Series(self._transform(prm, cyc_a, v, *norm)))
            x, y = vals
            cyc = pd.Series(cyc_a)
    
            if mode == "Per cycle points":
                m = x.notna() & y.notna()
                if not m.any():
                    continue
                xs = x[m].to_numpy()
                ys = y[m].to_numpy()
                cs = cyc[m].to_numpy().astype(float)  # cycles for alpha gradient
                ids = [int(c) for c in cs]
    
            elif mode == "One point per experiment (mean)":
                xs = np.array([x.mean(skipna=True)])
                ys = np.array([y.mean(skipna=True)])
                cs = None
                ids = ["mean"]
    
            else:  # "One point per experiment (last cycle)"
                m = x.notna() & y.notna()
                if not m.any():
                    continue
                last_idx = np.where(m.to_numpy())[0][-1]
                xs = np.array([x.iloc[last_idx]])
                ys = np.array([y.iloc[last_idx]])
                cs = None
                ids = [int(cyc.iloc[last_idx])]

            key = group_key(exp)
            excl = np.array([(x_param, y_param, mode, stem, c) in self._sc_excluded for c in ids],
                            dtype=bool)
            keys = [(x_param, y_param, mode, stem, c) for c in ids]
            groups.setdefault(key, []).append((xs, ys, cs, excl, keys))
    
        if not groups:
            self._sc_points = []
            self._sc_update_excluded_label()
            self._note("showinfo", "Nothing to plot", "No matching data for the chosen parameters.")
            return

        # Group colors (keep existing logic)
        color_map = group_color_map(list(groups.keys()))

        # Dot size / alpha (fallbacks if not implemented)
        dot_size = float(self.dot_size.get()) if hasattr(self, "dot_size") else 18.0
        alpha_max = float(self.dot_alpha.get()) if hasattr(self, "dot_alpha") else 0.9
        alpha_min = 0.15  # first cycles more transparent
        hide_exc = bool(self.sc_hide_exc_var.get())

        self._sc_points = []
        fit_data = {}           # group -> (x, y) of the points kept
        ex_x, ex_y = [], []
        for key, series_list in groups.items():
            xs_all = np.concatenate([t[0] for t in series_list])
            ys_all = np.concatenate([t[1] for t in series_list])
            ex_all = np.concatenate([t[3] for t in series_list])
            keys_all = [k for t in series_list for k in t[4]]
            keep = ~ex_all
            for xv, yv, kk, e in zip(xs_all, ys_all, keys_all, ex_all):
                if np.isfinite(xv) and np.isfinite(yv) and not (e and hide_exc):
                    self._sc_points.append((float(xv), float(yv), kk))
            ex_x += list(xs_all[ex_all]); ex_y += list(ys_all[ex_all])
            fit_data[key] = (xs_all[keep], ys_all[keep])

            base = color_map.get(key, "C0")
            r, g, b, _ = mcolors.to_rgba(base)

            if mode == "Per cycle points":
                cs_all = np.concatenate([t[2] for t in series_list]).astype(float)

                cmin = np.nanmin(cs_all)
                cmax = np.nanmax(cs_all)
                if not np.isfinite(cmin) or not np.isfinite(cmax) or cmax == cmin:
                    tnorm = np.ones_like(cs_all)
                else:
                    tnorm = (cs_all - cmin) / (cmax - cmin)

                alphas = alpha_min + tnorm * (alpha_max - alpha_min)

                colors = np.column_stack([
                    np.full_like(alphas, r),
                    np.full_like(alphas, g),
                    np.full_like(alphas, b),
                    alphas
                ])
                if keep.any():
                    self.sc_ax.scatter(xs_all[keep], ys_all[keep], c=colors[keep], s=dot_size, label=key)

            elif keep.any():
                self.sc_ax.scatter(xs_all[keep], ys_all[keep], color=base, s=dot_size,
                                   alpha=alpha_max, label=key)

        if ex_x and not hide_exc:
            self.sc_ax.scatter(ex_x, ex_y, marker="x", color="#9a9a9a", s=max(dot_size, 20),
                               linewidths=1.0, zorder=1)

        # Titles/labels via your auto system
        self._auto["sc"]["title"] = f"{pn.name(y_param)} vs {pn.name(x_param)}"
        self._auto["sc"]["xlabel"] = self._norm_ylabel(x_param, *norm)
        self._auto["sc"]["ylabel"] = self._norm_ylabel(y_param, *norm)

        handles = []
        labels = []
        for key in groups.keys():
            base = color_map.get(key, "C0")
            handles.append(
                Line2D(
                    [0], [0],
                    marker="o",
                    linestyle="None",
                    markersize=max(4.0, (dot_size ** 0.5)),  # rough mapping from scatter area->legend marker size
                    markerfacecolor=base,
                    markeredgecolor=base,
                    alpha=1.0
                )
            )
            labels.append(key)
        if ex_x and not hide_exc:
            handles.append(Line2D([0], [0], marker="x", linestyle="None", color="#9a9a9a"))
            labels.append(f"excluded ({len(ex_x)})")

        # linear regression on the points kept
        fit_mode = self.sc_fit.get() if hasattr(self, "sc_fit") else "No fit"
        fit_lines = []
        if fit_mode == "One line, all points":
            xa = np.concatenate([v[0] for v in fit_data.values()])
            ya = np.concatenate([v[1] for v in fit_data.values()])
            fit_lines.append(("all points", xa, ya, "#222222"))
        elif fit_mode == "One line per colour group":
            for key, (xa, ya) in fit_data.items():
                fit_lines.append((str(key), xa, ya, color_map.get(key, "C0")))
        report = []
        for name, xa, ya, col in fit_lines:
            fr = linear_fit(xa, ya)
            if fr is None:
                report.append(f"{name}: fewer than 3 points, no fit")
                continue
            xx = np.array([np.min(xa[np.isfinite(xa) & np.isfinite(ya)]),
                           np.max(xa[np.isfinite(xa) & np.isfinite(ya)])])
            self.sc_ax.plot(xx, fr["slope"] * xx + fr["intercept"], color=col, lw=1.4, ls="--")
            txt = (f"y = {fr['slope']:.4g}·x {'+' if fr['intercept'] >= 0 else '-'} "
                   f"{abs(fr['intercept']):.4g}, R² = {fr['r2']:.3f}, p = {fmt_p(fr['p'])}, "
                   f"n = {fr['n']}")
            sp = f"Spearman ρ = {fr['rho']:.3f}, p = {fmt_p(fr['p_rho'])}"
            handles.append(Line2D([0], [0], color=col, lw=1.4, ls="--"))
            labels.append(f"fit {name}: R² {fr['r2']:.3f}, p {fmt_p(fr['p'])}, ρ {fr['rho']:.2f}"
                          if fit_mode != "One line, all points" else f"fit: {txt}\n{sp}")
            report.append(f"{name}: {txt}; {sp}")
        if report and mode == "Per cycle points":
            report.append("(p treats every point as independent; the cycles of one experiment "
                          "are not, so with per-cycle points p is too small. One point per "
                          "experiment gives an honest p.)")
        if hasattr(self, "sc_fit_lbl"):
            self.sc_fit_lbl.config(text="\n".join(report))
        self._sc_update_excluded_label()

        self._sc_legend_hl = (handles, labels)

        self.sc_ax.grid(True, alpha=0.25)
    
        self.sc_canvas.draw_idle()
        self._apply_styles_all()


    def _sc_click(self, event):
        """Click on the scatter plot: exclude the nearest point, or bring it back."""
        tb = getattr(self.sc_canvas, "toolbar", None)
        if (event.button != 1 or event.inaxes is not self.sc_ax or (tb is not None and tb.mode)
                or not self._sc_points):
            return
        xy = np.array([(p[0], p[1]) for p in self._sc_points])
        disp = self.sc_ax.transData.transform(xy)
        d = np.hypot(disp[:, 0] - event.x, disp[:, 1] - event.y)
        k = int(np.argmin(d))
        if d[k] > 8:
            return
        self._sc_excluded.symmetric_difference_update({self._sc_points[k][2]})
        self._schedule_plot("sc")

    def _sc_clear_excluded(self):
        pair = (pn.cb_get(self.sc_x_cb), pn.cb_get(self.sc_y_cb), self.sc_mode.get())
        self._sc_excluded = {k for k in self._sc_excluded if k[:3] != pair}
        self._schedule_plot("sc")

    def _sc_update_excluded_label(self):
        if not hasattr(self, "sc_exc_lbl"):
            return
        pair = (pn.cb_get(self.sc_x_cb), pn.cb_get(self.sc_y_cb), self.sc_mode.get())
        n = sum(1 for k in self._sc_excluded if k[:3] == pair)
        self.sc_exc_lbl.config(text=f"{n} excluded" if n else "none")

    # ========== SECTION 13: CORRELATION MATRIX ==========
    def _corr_on_filter_change(self):
        low = float(self.corr_low_var.get())
        high = float(self.corr_high_var.get())
        if low > high:
            self.corr_high_var.set(low)
            high = low

        use_abs = bool(self.corr_abs_var.get())

        if use_abs:
            self.corr_low_scale.config(from_=0.0, to=1.0)
            self.corr_high_scale.config(from_=0.0, to=1.0)
            low = max(0.0, min(1.0, low))
            high = max(0.0, min(1.0, high))
            self.corr_low_var.set(low)
            self.corr_high_var.set(high)
            if hasattr(self, "corr_range_lbl"):
                self.corr_range_lbl.config(text=f"Showing: |r| in [{low:.2f}, {high:.2f}]")
        else:
            self.corr_low_scale.config(from_=-1.0, to=1.0)
            self.corr_high_scale.config(from_=-1.0, to=1.0)
            low = max(-1.0, min(1.0, low))
            high = max(-1.0, min(1.0, high))
            self.corr_low_var.set(low)
            self.corr_high_var.set(high)
            if hasattr(self, "corr_range_lbl"):
                self.corr_range_lbl.config(text=f"Showing: r in [{low:.2f}, {high:.2f}]")

        self._corr_render_last()

    def _corr_render_last(self):
        if self._corr_last_raw is None:
            return

        corr_raw = self._corr_last_raw.copy()
        use_abs = bool(self.corr_abs_var.get())
        low = float(self.corr_low_var.get())
        high = float(self.corr_high_var.get())

        corr_for_filter = corr_raw.abs() if use_abs else corr_raw

        vals = corr_raw.values.astype(float)
        filt_vals = corr_for_filter.values.astype(float)

        n = vals.shape[0]
        mask = np.zeros((n, n), dtype=bool)
        mask |= np.isnan(vals) | np.isnan(filt_vals)
        mask |= (filt_vals < low) | (filt_vals > high)
        mask |= np.eye(n, dtype=bool)

        display_vals = corr_raw.abs().values if use_abs else corr_raw.values
        mvals = np.ma.array(display_vals, mask=mask)

        self.corr_ax.clear()

        if getattr(self, "_corr_cbar", None) is not None:
            try:
                self._corr_cbar.remove()
            except Exception:
                pass
            self._corr_cbar = None

        # matplotlib.cm.get_cmap was removed in matplotlib 3.9
        try:
            cmap = matplotlib.colormaps["viridis"].copy()
        except AttributeError:  # matplotlib < 3.5
            cmap = matplotlib.cm.get_cmap("viridis").copy()
        cmap.set_bad(alpha=0.0)

        if use_abs:
            im = self.corr_ax.imshow(mvals, aspect="auto", vmin=0, vmax=1, cmap=cmap)
        else:
            im = self.corr_ax.imshow(mvals, aspect="auto", vmin=-1, vmax=1, cmap=cmap)

        self._corr_cbar = self.corr_fig.colorbar(im, ax=self.corr_ax, fraction=0.046, pad=0.04)

        cols = list(corr_raw.columns)
        self.corr_ax.set_xticks(range(len(cols)))
        self.corr_ax.set_yticks(range(len(cols)))
        self.corr_ax.set_xticklabels([pn.name(c) for c in cols], rotation=90, fontsize=7)
        self.corr_ax.set_yticklabels([pn.name(c) for c in cols], fontsize=7)

        self._auto["corr"]["title"] = (self._corr_last_title or "Correlation Matrix")
        self._auto["corr"]["xlabel"] = ""
        self._auto["corr"]["ylabel"] = ""

        
        self.corr_canvas.draw_idle()

        if hasattr(self, "corr_pairs_lb"):
            self.corr_pairs_lb.delete(0, tk.END)

            pairs = []
            for i in range(n):
                for j in range(i + 1, n):
                    r = corr_raw.iat[i, j]
                    if pd.isna(r):
                        continue
                    key = abs(r) if use_abs else r
                    if low <= key <= high:
                        pairs.append((abs(r), r, cols[i], cols[j]))

            pairs.sort(key=lambda t: t[0], reverse=True)

            for absr, r, a, b in pairs[:500]:
                if use_abs:
                    self.corr_pairs_lb.insert(tk.END, f"{pn.name(a)} ↔ {pn.name(b)}   r={r:+.3f}  |r|={absr:.3f}")
                else:
                    self.corr_pairs_lb.insert(tk.END, f"{pn.name(a)} ↔ {pn.name(b)}   r={r:+.3f}")

        self._apply_styles_all()

    def plot_correlation_matrix(self):
        mode = self.corr_mode.get()
        agg = self.corr_agg.get()
        method = self.corr_method.get()

        params = self.corr_param_tree.get_selected_params() if hasattr(self, "corr_param_tree") else []
        if not params:
            self._note("showwarning", "No parameters", "Select one or more parameters.")
            return

        stems = self._get_filtered_experiment_stems()
        if len(stems) < 1:
            self._note("showwarning", "No experiments", "Load and select at least 1 experiment (after filtering).")
            return

        if mode == "Across experiments (aggregate cycles)":
            if len(stems) < 2:
                self._note("showwarning", 
                    "Need more experiments",
                    "This mode correlates across experiments (one row per experiment), so you need at least 2 experiments."
                )
                return

            rows = []
            row_labels = []
            for stem in stems:
                exp = self.experiments[stem]
                df = exp.df
                row = {}
                for p in params:
                    if p not in df.columns:
                        row[p] = np.nan
                        continue
                    s = pd.to_numeric(df[p], errors="coerce")
                    if agg == "median":
                        row[p] = s.median(skipna=True)
                    elif agg == "last":
                        s2 = s.dropna()
                        row[p] = float(s2.iloc[-1]) if len(s2) else np.nan
                    else:
                        row[p] = s.mean(skipna=True)
                rows.append(row)
                row_labels.append(exp.stem)

            mat = pd.DataFrame(rows, index=row_labels)

        else:
            stack = []
            for stem in stems:
                exp = self.experiments[stem]
                df = exp.df
                cols = [p for p in params if p in df.columns]
                if not cols:
                    continue
                sub = df[cols].copy()
                stack.append(sub)

            if not stack:
                self._note("showwarning", "No data", "None of the selected parameters exist in the filtered experiments.")
                return

            mat = pd.concat(stack, axis=0, ignore_index=True)

        mat = mat.apply(pd.to_numeric, errors="coerce")
        mat = mat.dropna(axis=0, how="all").dropna(axis=1, how="all")

        if mat.shape[0] < 2:
            self._note("showwarning", "Not enough data", "Need at least 2 observations (rows/cycles) to compute correlation.")
            return

        corr = mat.corr(method=method, min_periods=2)

        if corr.size == 0 or np.isnan(corr.values).all():
            self._note("showwarning", 
                "Correlation undefined",
                "Correlation is all NaN (not enough valid paired data, or parameters are constant / missing)."
            )
            return

        self._corr_last_raw = corr
        self._corr_last_title = f"Correlation ({method}) | {mode}"
        self._corr_on_filter_change()

    # ========== SECTION 14: TARGET CORRELATIONS ==========
    def plot_target_correlations(self):
        target = pn.cb_get(self.tcorr_target_cb).strip() if hasattr(self, "tcorr_target_cb") else ""
        if not target:
            self._note("showwarning", "No target", "Choose a target parameter.")
            return

        stems = self._get_filtered_experiment_stems()
        if len(stems) < 1:
            self._note("showwarning", "No experiments", "Load and select at least 1 experiment (after filtering).")
            return

        mode = self.tcorr_mode.get()
        agg = self.tcorr_agg.get()
        method = self.tcorr_method.get()

        all_params = self._all_numeric_params(stems)
        if target not in all_params:
            self._note("showwarning", "Target not available", f"Target parameter '{target}' is not available in the current filtered set.")
            return

        if mode == "Across experiments (aggregate cycles)":
            if len(stems) < 2:
                self._note("showwarning", 
                    "Need more experiments",
                    "This mode correlates across experiments (one row per experiment), so you need at least 2 experiments."
                )
                return

            rows = []
            for stem in stems:
                exp = self.experiments[stem]
                df = exp.df
                row = {}
                for p in exp.numeric_cols:
                    s = pd.to_numeric(df[p], errors="coerce")
                    if agg == "median":
                        row[p] = s.median(skipna=True)
                    elif agg == "last":
                        s2 = s.dropna()
                        row[p] = float(s2.iloc[-1]) if len(s2) else np.nan
                    else:
                        row[p] = s.mean(skipna=True)
                rows.append(row)

            mat = pd.DataFrame(rows)
        else:
            stack = []
            for stem in stems:
                exp = self.experiments[stem]
                df = exp.df
                cols = [c for c in exp.numeric_cols if c != "cycle"]
                if cols:
                    stack.append(df[cols].copy())
            if not stack:
                self._note("showwarning", "No data", "No numeric parameters found in the filtered experiments.")
                return
            mat = pd.concat(stack, axis=0, ignore_index=True)

        mat = mat.apply(pd.to_numeric, errors="coerce")
        mat = mat.dropna(axis=0, how="all")

        if target not in mat.columns:
            self._note("showwarning", 
                "Target missing after stacking",
                f"Target '{target}' was not found as a numeric column after building the matrix."
            )
            return

        if mat.shape[0] < 2:
            self._note("showwarning", "Not enough data", "Need at least 2 observations to compute correlations.")
            return

        tgt = mat[target]
        out = {}
        for p in mat.columns:
            if p == target:
                continue
            if method == 'spearman':
                # Pearson on the ranks of the paired values: the same number,
                # without SciPy (pandas' Series.corr needs it for Spearman)
                m = tgt.notna() & mat[p].notna()
                r = tgt[m].rank().corr(mat[p][m].rank()) if m.sum() >= 2 else np.nan
            else:
                r = tgt.corr(mat[p], method=method)
            out[p] = r

        s = pd.Series(out).dropna()
        if s.empty:
            self._note("showwarning", "No correlations", "All correlations are NaN (not enough paired data or constant values).")
            return

        self._tcorr_last_series = s
        mode_short = "all cycles" if "all cycles" in mode.lower() else "per experiment"
        self._tcorr_last_title = f"Correlation with {pn.name(target)} ({method}, {mode_short})"
        self._tcorr_render_last()

    def _tcorr_render_last(self):
        if self._tcorr_last_series is None:
            return

        s = self._tcorr_last_series.copy()
        minabs = float(self.tcorr_minabs_var.get())
        topn = int(self.tcorr_topn_var.get())
        sort_abs = bool(self.tcorr_abs_var.get())

        s = s[s.abs() >= minabs]
        if s.empty:
            if hasattr(self, "tcorr_lb"):
                self.tcorr_lb.delete(0, tk.END)
            self.tcorr_ax.clear()
            self._auto["tcorr"]["title"] = "No correlations in range"
            self.tcorr_ax.set_title(self._auto["tcorr"]["title"])
            self.tcorr_canvas.draw_idle()
            self._apply_styles_all()
            return

        if sort_abs:
            s = s.reindex(s.abs().sort_values(ascending=False).index)
        else:
            s = s.sort_values(ascending=False)

        s_plot = s.head(topn)

        if hasattr(self, "tcorr_lb"):
            self.tcorr_lb.delete(0, tk.END)
            for name, r in list(s.items())[:500]:
                self.tcorr_lb.insert(tk.END, f"{pn.name(name)}: r={r:+.3f}  |r|={abs(r):.3f}")

        self.tcorr_ax.clear()
        y = np.arange(len(s_plot))
        self.tcorr_ax.barh(y, s_plot.values)
        self.tcorr_ax.set_yticks(y)
        self.tcorr_ax.set_yticklabels([pn.name(c) for c in s_plot.index], fontsize=8)
        self.tcorr_ax.invert_yaxis()

        self._auto["tcorr"]["title"] = self._tcorr_last_title + (f", |r| ≥ {minabs:.2f}" if minabs > 0 else "")
        self.tcorr_ax.axvline(0, color="0.4", linewidth=0.8)
        self._auto["tcorr"]["xlabel"] = "Correlation r"
        self._auto["tcorr"]["ylabel"] = ""

        
        self.tcorr_canvas.draw_idle()
        self._apply_styles_all()


# ======================================================================
# SECTION 15: APPENDIX PAGE - page composition helpers (no Tk needed)
# ======================================================================
PAGE_SIZES_CM = {
    "A4 portrait": (21.0, 29.7),
    "A4 landscape": (29.7, 21.0),
    "Letter portrait": (21.59, 27.94),
    "Letter landscape": (27.94, 21.59),
}
HEADING_CM = 1.2  # height reserved for the optional page heading

# tab text in the main app -> attribute name of its matplotlib Figure
SOURCE_FIGS = {
    "Params vs Cycles": "pvc_fig",
    "Experiments vs Cycles": "evc_fig",
    "Scatter": "sc_fig",
    "Correlation Matrix": "corr_fig",
    "Target Correlations": "tcorr_fig",
}


def _wrap_title(text, width_in, fontsize):
    """Wrap a title so it fits the panel width (approximation)."""
    n = max(12, int(width_in * 72.0 / (max(float(fontsize), 1.0) * 0.58)))
    lines = []
    for line in str(text).split("\n"):
        lines.extend(textwrap.wrap(line, n, break_long_words=False) or [""])
    return "\n".join(lines)


def fit_axis_label(text, fig, fontsize, share=0.8):
    """A y-axis title broken into lines that fit the figure's height (the
    axis is about `share` of it); the lines the user typed are kept."""
    if not text:
        return text
    n = max(12, int(fig.get_figheight() * share * 72.0 / (max(float(fontsize), 1.0) * 0.58)))
    out = []
    for line in str(text).split("\n"):
        # break between parameters (after a " · ") where possible, and
        # inside a name only when it is longer than a line by itself
        cur = ""
        for part in re.split(r"(?<=·) ", line):
            if cur and len(cur) + 1 + len(part) > n:
                out.append(cur)
                cur = ""
            cand = f"{cur} {part}" if cur else part
            if len(cand) > n:
                pieces = textwrap.wrap(cand, n, break_long_words=False) or [""]
                out.extend(pieces[:-1])
                cur = pieces[-1]
            else:
                cur = cand
        out.append(cur)
    return "\n".join(out)


def _scale_fig_fonts(fig, scale):
    """Multiply every font size in the figure by `scale`."""
    if abs(scale - 1.0) < 1e-9:
        return
    for ax in fig.axes:
        texts = [ax.title, ax.xaxis.label, ax.yaxis.label,
                 ax.xaxis.get_offset_text(), ax.yaxis.get_offset_text()]
        texts += list(ax.texts)
        leg = ax.get_legend()
        if leg is not None:
            texts += list(leg.get_texts())
            try:
                texts.append(leg.get_title())
            except Exception:
                pass
        for t in texts:
            try:
                t.set_fontsize(float(t.get_fontsize()) * scale)
            except Exception:
                pass
        for name, axis in (("x", ax.xaxis), ("y", ax.yaxis)):
            ticks = axis.get_major_ticks()
            if ticks:
                size = float(ticks[0].label1.get_fontsize())
                ax.tick_params(axis=name, which="both", labelsize=size * scale)


def _data_axes(fig):
    """The plotting axes of a figure (not its colour bars), in order."""
    return [a for a in fig.axes if a.get_label() != "<colorbar>"]


def axes_info(fig):
    """[{"x", "y" (labels), "xlim", "ylim"}] of the plotting axes."""
    return [{"x": a.get_xlabel(), "y": a.get_ylabel(),
             "xlim": tuple(a.get_xlim()), "ylim": tuple(a.get_ylim())} for a in _data_axes(fig)]


# graphs whose axes can be lined up (numbers on both axes)
ALIGN_SOURCES = ("Params vs Cycles", "Experiments vs Cycles", "Scatter")
ALIGN_MODES = ("Off", "Same Y range", "Same X and Y range")


def aligned_limits(panels, mode):
    """For every panel: [(xlim or None, ylim or None)] per plotting axes, or
    None. Graphs from the same tab whose axis has the same label (the same
    quantity) get one range: from the lowest to the highest of theirs."""
    if mode not in ALIGN_MODES[1:]:
        return [None] * len(panels)
    groups = {}
    for p in panels:
        if p.get("source") not in ALIGN_SOURCES:
            continue
        for k, a in enumerate(p.get("axes") or []):
            groups.setdefault(("y", p["source"], k, a["y"]), []).append(a["ylim"])
            groups.setdefault(("x", p["source"], k, a["x"]), []).append(a["xlim"])

    def span(key):
        ls = groups[key]
        return (min(min(l) for l in ls), max(max(l) for l in ls))

    out = []
    for p in panels:
        if p.get("source") not in ALIGN_SOURCES or not p.get("axes"):
            out.append(None)
            continue
        out.append([(span(("x", p["source"], k, a["x"])) if mode == ALIGN_MODES[2] else None,
                     span(("y", p["source"], k, a["y"])))
                    for k, a in enumerate(p["axes"])])
    return out


def render_panel_image(fig_bytes, title, w_px, h_px, dpi, font_scale, lims=None):
    """Un-pickle a stored figure, resize it to the panel size, return RGB array.
    lims: [(xlim or None, ylim or None)] for its plotting axes (same axes)."""
    fig = pickle.loads(fig_bytes)
    for ax, (xl, yl) in zip(_data_axes(fig), lims or []):
        if xl is not None:
            ax.set_xlim(*xl)
        if yl is not None:
            ax.set_ylim(*yl)
    fig.set_dpi(dpi)
    fig.set_size_inches(w_px / dpi, h_px / dpi)
    fig.set_facecolor("white")

    _scale_fig_fonts(fig, font_scale)
    for ax in _data_axes(fig):           # y titles wrapped again to the panel height
        lab = ax.yaxis.label
        if lab.get_text():
            lab.set_text(fit_axis_label(lab.get_text().replace("\n", " "), fig, lab.get_fontsize()))

    if fig.axes:
        main = fig.axes[0]
        txt = (title or "").strip("\n")
        if txt.strip():
            fs = main.title.get_fontsize()
            main.title.set_text(_wrap_title(txt, w_px / dpi, fs))
        else:
            main.title.set_text("")

    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())[:, :, :3].copy()


def _render_heading(text, w_px, h_px, dpi):
    fig = Figure(figsize=(w_px / dpi, h_px / dpi), dpi=dpi)
    fig.set_facecolor("white")
    fig.text(0.5, 0.45, text, ha="center", va="center", fontsize=13, fontweight="bold")
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())[:, :, :3].copy()


def _paste(page, img, x, y, max_w, max_h):
    h = min(img.shape[0], max_h, page.shape[0] - y)
    w = min(img.shape[1], max_w, page.shape[1] - x)
    if h > 0 and w > 0:
        page[y:y + h, x:x + w] = img[:h, :w]


def compose_page(panels, cfg, dpi):
    """
    panels: list of dicts {"fig": bytes, "title": str}  (at most rows*cols are used)
    cfg: dict(page, rows, cols, margin_cm, gap_cm, font_scale, heading)
    Returns a PIL RGB image of the full page at `dpi`.
    """
    pw_cm, ph_cm = PAGE_SIZES_CM[cfg["page"]]

    def px(cm):
        return int(round(cm / 2.54 * dpi))

    W, H = px(pw_cm), px(ph_cm)
    page = np.full((H, W, 3), 255, dtype=np.uint8)

    m, g = px(cfg["margin_cm"]), px(cfg["gap_cm"])
    rows, cols = cfg["rows"], cfg["cols"]
    header = px(HEADING_CM) if cfg["heading"] else 0

    area_w = W - 2 * m
    area_h = H - 2 * m - header
    cw = (area_w - g * (cols - 1)) // cols
    ch = (area_h - g * (rows - 1)) // rows
    if cw < 40 or ch < 40:
        raise ValueError("The graphs do not fit on the page - reduce the margin / gap "
                         "or the number of rows / columns.")

    if header:
        strip = _render_heading(cfg["heading"], area_w, header, dpi)
        _paste(page, strip, m, m, area_w, header)

    for k, p in enumerate(panels[:rows * cols]):
        r, c = divmod(k, cols)
        x = m + c * (cw + g)
        y = m + header + r * (ch + g)
        img = render_panel_image(p["fig"], p["title"], cw, ch, dpi, cfg["font_scale"],
                                 lims=p.get("lims"))
        _paste(page, img, x, y, cw, ch)

    return Image.fromarray(page)


def save_page_images(pages, path, dpi):
    """Save PIL pages. PDF -> one multi-page file; other formats -> one file per page."""
    base, ext = os.path.splitext(path)
    if not ext:
        ext = ".png"
        path = base + ext
    ext_l = ext.lower()
    if ext_l == ".pdf":
        pages[0].save(path, "PDF", resolution=float(dpi), save_all=True,
                      append_images=list(pages[1:]))
        return [path]
    written = []
    for i, pg in enumerate(pages):
        p = path if len(pages) == 1 else f"{base}_page{i + 1}{ext}"
        kw = {"dpi": (dpi, dpi)}
        if ext_l in (".jpg", ".jpeg"):
            kw["quality"] = 95
        pg.save(p, **kw)
        written.append(p)
    return written


# ======================================================================
# The Tk tab
# ======================================================================
class AppendixPage:
    TAB_TEXT = "Appendix Page"

    def __init__(self, app):
        self.app = app
        self.panels = []          # list of {"fig": bytes, "title": str, "orig": str}
        self.page_idx = 0
        self._loading = False
        self._after_id = None

        self.v_page = tk.StringVar(master=app, value="A4 portrait")
        self.v_rows = tk.IntVar(master=app, value=3)
        self.v_cols = tk.IntVar(master=app, value=2)
        self.v_margin = tk.DoubleVar(master=app, value=2.0)
        self.v_gap = tk.DoubleVar(master=app, value=0.5)
        self.v_fscale = tk.DoubleVar(master=app, value=0.75)
        self.v_heading = tk.StringVar(master=app, value="")
        self.v_dpi = tk.IntVar(master=app, value=300)
        self.v_title = tk.StringVar(master=app, value="")
        self.v_align = tk.StringVar(master=app, value=ALIGN_MODES[0])

        self._build_tab()
        self._install_topbar_button()

        for v in (self.v_page, self.v_rows, self.v_cols, self.v_margin, self.v_gap,
                  self.v_fscale, self.v_heading, self.v_align):
            v.trace_add("write", self._schedule_preview)
        self.v_title.trace_add("write", self._on_title_edit)

        app.after(150, self._render_preview)

    # ---------- settings ----------
    def _cfg(self):
        def num(var, default, lo, hi):
            try:
                v = float(var.get())
            except Exception:
                v = default
            return max(lo, min(hi, v))

        page = self.v_page.get()
        if page not in PAGE_SIZES_CM:
            page = "A4 portrait"
        return {
            "page": page,
            "rows": int(num(self.v_rows, 3, 1, 6)),
            "cols": int(num(self.v_cols, 2, 1, 4)),
            "margin_cm": num(self.v_margin, 2.0, 0.0, 6.0),
            "gap_cm": num(self.v_gap, 0.5, 0.0, 3.0),
            "font_scale": num(self.v_fscale, 0.75, 0.2, 2.5),
            "heading": self.v_heading.get().strip(),
            "dpi": int(num(self.v_dpi, 300, 72, 1200)),
        }

    @staticmethod
    def _capacity(cfg):
        return cfg["rows"] * cfg["cols"]

    def _panels_to_draw(self):
        """The panels, each with the axis ranges of the 'Same axes' setting."""
        lims = aligned_limits(self.panels, self.v_align.get())
        return [dict(p, lims=l) for p, l in zip(self.panels, lims)]

    def _num_pages(self, cfg=None):
        cfg = cfg or self._cfg()
        cap = self._capacity(cfg)
        return max(1, -(-len(self.panels) // cap))

    # ---------- UI ----------
    def _build_tab(self):
        app = self.app
        root = ttk.Frame(app.nb)
        self.tab = root
        left_container, left = app._make_scrollable_left(root)
        right = ttk.Frame(root)
        left_container.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        ttk.Label(
            left, wraplength=300, foreground="#555",
            text="Show a graph in any tab, then press “→ Appendix page” in the top bar "
                 "to send it here."
        ).pack(anchor="w", pady=(0, 6))

        # --- graph list ---
        box = ttk.LabelFrame(left, text="Graphs (page order)")
        box.pack(fill=tk.X, pady=(0, 6))
        row = ttk.Frame(box)
        row.pack(fill=tk.X, padx=6, pady=(4, 2))
        self.lb = tk.Listbox(row, width=38, height=9, exportselection=False)
        self.lb.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb = ttk.Scrollbar(row, orient="vertical", command=self.lb.yview)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self.lb.config(yscrollcommand=sb.set)
        self.lb.bind("<<ListboxSelect>>", self._on_select)

        b1 = ttk.Frame(box)
        b1.pack(fill=tk.X, padx=6, pady=(2, 6))
        ttk.Button(b1, text="▲", width=3, command=lambda: self._move(-1)).pack(side=tk.LEFT)
        ttk.Button(b1, text="▼", width=3, command=lambda: self._move(+1)).pack(side=tk.LEFT, padx=(4, 0))
        ttk.Button(b1, text="Remove", command=self._remove).pack(side=tk.LEFT, padx=(8, 0))
        ttk.Button(b1, text="Clear all", command=self._clear).pack(side=tk.LEFT, padx=(4, 0))

        # --- title of selected graph ---
        tb = ttk.LabelFrame(left, text="Title of selected graph (empty = no title)")
        tb.pack(fill=tk.X, pady=(0, 6))
        ttk.Entry(tb, textvariable=self.v_title).pack(fill=tk.X, padx=6, pady=(4, 2))
        ttk.Button(tb, text="↺ Original title", command=self._reset_title).pack(anchor="w", padx=6, pady=(0, 6))

        # --- page layout ---
        sbx = ttk.LabelFrame(left, text="Page layout")
        sbx.pack(fill=tk.X, pady=(0, 6))

        def add_row(r, label, widget):
            ttk.Label(sbx, text=label).grid(row=r, column=0, sticky="w", padx=6, pady=2)
            widget.grid(row=r, column=1, sticky="w", padx=6, pady=2)

        add_row(0, "Page", ttk.Combobox(sbx, state="readonly", width=16,
                                        values=list(PAGE_SIZES_CM), textvariable=self.v_page))
        add_row(1, "Rows", ttk.Spinbox(sbx, from_=1, to=6, width=7, textvariable=self.v_rows))
        add_row(2, "Columns", ttk.Spinbox(sbx, from_=1, to=4, width=7, textvariable=self.v_cols))
        add_row(3, "Margin (cm)", ttk.Spinbox(sbx, from_=0, to=6, increment=0.25, format="%.2f",
                                              width=7, textvariable=self.v_margin))
        add_row(4, "Gap (cm)", ttk.Spinbox(sbx, from_=0, to=3, increment=0.1, format="%.2f",
                                           width=7, textvariable=self.v_gap))
        add_row(5, "Font scale", ttk.Spinbox(sbx, from_=0.3, to=2.5, increment=0.05, format="%.2f",
                                             width=7, textvariable=self.v_fscale))
        add_row(6, "Page heading", ttk.Entry(sbx, width=22, textvariable=self.v_heading))
        add_row(7, "Save DPI", ttk.Spinbox(sbx, from_=100, to=1200, increment=50,
                                           width=7, textvariable=self.v_dpi))
        add_row(8, "Same axes", ttk.Combobox(sbx, state="readonly", width=20,
                                             values=list(ALIGN_MODES), textvariable=self.v_align))
        ttk.Label(
            sbx, wraplength=280, foreground="#555",
            text="Graphs from the same tab with the same axis title (the same parameter) get "
                 "one range, on every page: from Params vs Cycles, Experiments vs Cycles and "
                 "Scatter."
        ).grid(row=9, column=0, columnspan=2, sticky="w", padx=6, pady=(0, 4))

        ttk.Label(
            left, wraplength=300, foreground="#555",
            text="Font scale multiplies the font sizes of the graphs "
                 "(set in the other tabs) when they are shrunk onto the page."
        ).pack(anchor="w", pady=(0, 6))

        ttk.Button(left, text="Save page(s) as image…", command=self.save_pages).pack(anchor="w", pady=(2, 6))

        # --- preview ---
        nav = ttk.Frame(right)
        nav.pack(side=tk.TOP, fill=tk.X, pady=(0, 4))
        ttk.Button(nav, text="◀", width=3, command=lambda: self._goto(-1)).pack(side=tk.LEFT)
        self.page_lbl = ttk.Label(nav, text="Page 1 / 1", width=14, anchor="center")
        self.page_lbl.pack(side=tk.LEFT, padx=6)
        ttk.Button(nav, text="▶", width=3, command=lambda: self._goto(+1)).pack(side=tk.LEFT)
        ttk.Label(nav, text="(preview - the saved file uses the full DPI)",
                  foreground="#666").pack(side=tk.LEFT, padx=12)

        self.fig = Figure(figsize=(6, 8), dpi=100)
        self.fig.patch.set_facecolor("#dcdcdc")
        self.ax = self.fig.add_axes([0.01, 0.01, 0.98, 0.98])
        self.ax.axis("off")
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        toolbar = NavigationToolbar2Tk(self.canvas, right)
        toolbar.update()
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        app.nb.add(root, text=self.TAB_TEXT)

    def _install_topbar_button(self):
        app = self.app
        save_btn = None
        for child in app.winfo_children():
            for w in child.winfo_children():
                try:
                    if isinstance(w, ttk.Button) and str(w.cget("text")).startswith("Save (tight)"):
                        save_btn = w
                        break
                except tk.TclError:
                    pass
            if save_btn is not None:
                break

        orig_save = app.save_current_figure

        def save_dispatch():
            if app.nb.select() == str(self.tab):
                self.save_pages()
            else:
                orig_save()

        if save_btn is not None:
            save_btn.configure(command=save_dispatch)
            ttk.Button(save_btn.master, text="→ Appendix page",
                       command=self.send_current).pack(side=tk.LEFT, padx=(8, 0), after=save_btn)
        else:  # fallback: own thin bar above the notebook
            bar = ttk.Frame(app)
            bar.pack(side=tk.TOP, fill=tk.X, padx=10, before=app.nb)
            ttk.Button(bar, text="→ Appendix page", command=self.send_current).pack(side=tk.LEFT)

    # ---------- list handling ----------
    def _refresh_list(self, select=None):
        cfg = self._cfg()
        cap = self._capacity(cfg)
        self.lb.delete(0, tk.END)
        for i, p in enumerate(self.panels):
            pg, pos = divmod(i, cap)
            t = (p["title"] or "").replace("\n", " ").strip() or "(no title)"
            self.lb.insert(tk.END, f"p{pg + 1}·{pos + 1}   {t}")
        if select is not None and 0 <= select < len(self.panels):
            self.lb.selection_clear(0, tk.END)
            self.lb.selection_set(select)
            self.lb.see(select)
        n = len(self.panels)
        try:
            self.app.nb.tab(self.tab, text=f"{self.TAB_TEXT} ({n})" if n else self.TAB_TEXT)
        except tk.TclError:
            pass

    def _selected(self):
        sel = self.lb.curselection()
        return sel[0] if sel else None

    def _on_select(self, _event=None):
        i = self._selected()
        self._loading = True
        try:
            self.v_title.set(self.panels[i]["title"] if i is not None else "")
        finally:
            self._loading = False
        if i is not None:
            self.page_idx = i // self._capacity(self._cfg())
            self._schedule_preview()

    def _on_title_edit(self, *_):
        if self._loading:
            return
        i = self._selected()
        if i is None:
            return
        self.panels[i]["title"] = self.v_title.get()
        self._refresh_list(select=i)
        self._schedule_preview()

    def _reset_title(self):
        i = self._selected()
        if i is None:
            return
        self.v_title.set(self.panels[i]["orig"])

    def _move(self, delta):
        i = self._selected()
        if i is None:
            return
        j = i + delta
        if not (0 <= j < len(self.panels)):
            return
        self.panels[i], self.panels[j] = self.panels[j], self.panels[i]
        self.page_idx = j // self._capacity(self._cfg())
        self._refresh_list(select=j)
        self._schedule_preview()

    def _remove(self):
        i = self._selected()
        if i is None:
            return
        del self.panels[i]
        self._loading = True
        self.v_title.set("")
        self._loading = False
        self._refresh_list(select=min(i, len(self.panels) - 1) if self.panels else None)
        self._on_select()
        self._schedule_preview()

    def _clear(self):
        if not self.panels:
            return
        if not messagebox.askyesno("Clear all", "Remove all graphs from the appendix page?"):
            return
        self.panels.clear()
        self.page_idx = 0
        self._loading = True
        self.v_title.set("")
        self._loading = False
        self._refresh_list()
        self._schedule_preview()

    # ---------- sending ----------
    def send_current(self):
        app = self.app
        if app.nb.select() == str(self.tab):
            messagebox.showinfo("Appendix page",
                                "Switch to a plotting tab and send the graph from there.")
            return
        tab_text = app.nb.tab(app.nb.select(), "text")
        fig = getattr(app, SOURCE_FIGS.get(tab_text, ""), None)
        ax = fig.axes[0] if (fig is not None and fig.axes) else None
        if ax is None or not (ax.lines or ax.collections or ax.images or ax.patches):
            messagebox.showwarning("Nothing to send", "Plot a graph in this tab first.")
            return
        try:
            data = pickle.dumps(fig)
        except Exception as e:
            messagebox.showerror("Could not copy the graph", f"{type(e).__name__}: {e}")
            return

        title = ax.get_title() or ""
        self.panels.append({"fig": data, "title": title, "orig": title,
                            "source": tab_text, "axes": axes_info(fig)})
        i = len(self.panels) - 1
        self.page_idx = i // self._capacity(self._cfg())
        self._refresh_list(select=i)
        self._on_select()
        self._schedule_preview()
        app.status_var.set(f"Sent to Appendix page ({len(self.panels)} graph(s) so far).")

    # ---------- preview ----------
    def _goto(self, delta):
        n = self._num_pages()
        self.page_idx = max(0, min(self.page_idx + delta, n - 1))
        self._render_preview()

    def _schedule_preview(self, *_):
        if self._after_id is not None:
            try:
                self.app.after_cancel(self._after_id)
            except Exception:
                pass
        self._after_id = self.app.after(300, self._render_preview)

    def _render_preview(self):
        self._after_id = None
        ax = self.ax
        ax.clear()
        ax.axis("off")
        cfg = self._cfg()
        cap = self._capacity(cfg)
        npages = self._num_pages(cfg)
        self.page_idx = max(0, min(self.page_idx, npages - 1))
        self.page_lbl.config(text=f"Page {self.page_idx + 1} / {npages}")

        if not self.panels:
            ax.text(0.5, 0.5, "No graphs yet.\nPlot something in another tab,\n"
                              "then press “→ Appendix page”.",
                    ha="center", va="center", fontsize=12, color="#555")
            self.canvas.draw_idle()
            return

        chunk = self._panels_to_draw()[self.page_idx * cap:(self.page_idx + 1) * cap]
        try:
            img = compose_page(chunk, cfg, dpi=100)
        except Exception as e:
            ax.text(0.5, 0.5, f"{e}", ha="center", va="center", fontsize=11,
                    color="#a00", wrap=True)
            self.canvas.draw_idle()
            return
        ax.imshow(np.asarray(img))
        ax.axis("off")
        self.canvas.draw_idle()
        self._refresh_list(select=self._selected())

    # ---------- saving ----------
    def save_pages(self):
        if not self.panels:
            messagebox.showinfo("Nothing to save", "Send at least one graph to the appendix page first.")
            return
        folder = load_config().get("last_save_folder")
        folder = folder if folder and os.path.isdir(folder) else None
        path = filedialog.asksaveasfilename(
            defaultextension=".png", initialdir=folder,
            initialfile=unique_file_name(
                folder, f"Appendix_{len(self.panels)}graphs_{datetime.date.today().isoformat()}", ".png"),
            filetypes=[("PNG", "*.png"), ("PDF (all pages in one file)", "*.pdf"),
                       ("JPEG", "*.jpg"), ("TIFF", "*.tif"), ("All files", "*.*")]
        )
        if not path:
            return
        cfg = self._cfg()
        cap = self._capacity(cfg)
        dpi = cfg["dpi"]
        self.app.config(cursor="watch")
        self.app.update_idletasks()
        try:
            panels = self._panels_to_draw()
            pages = [compose_page(panels[i:i + cap], cfg, dpi)
                     for i in range(0, len(panels), cap)]
            written = save_page_images(pages, path, dpi)
        except Exception as e:
            messagebox.showerror("Save failed", f"{type(e).__name__}: {e}")
            return
        finally:
            self.app.config(cursor="")
        self.app.status_var.set("Saved: " + ", ".join(os.path.basename(p) for p in written))


def install_appendix_tab(app):
    """Attach the Appendix Page tab + '→ Appendix page' button to a CVExplorer window."""
    inst = AppendixPage(app)
    app.appendix = inst
    return inst


if __name__ == "__main__":
    import sys
    # python cv_metrics_explorer.py [CSV file or folder ...]
    app = CVExplorer(paths=[os.path.abspath(a) for a in sys.argv[1:]])
    try:
        from screening_tab import install_screening_tab
        install_screening_tab(app)  # "Screening": target vs every parameter, across experiments
    except Exception as e:          # the rest of the Explorer works without it
        print(f"[WARN] Screening tab not available: {e}")
    install_appendix_tab(app)  # adds the "Appendix Page" tab + "→ Appendix page" button
    app.mainloop()