"""
The names the Explorer shows for the CSV columns.

The CSV columns keep their names (anodic_E_raw, raw_I_fwd_1p375, ...); in the
parameter lists and on the plots the Explorer shows a readable name with its
unit instead:

    anodic_E_raw      ->  Anodic peak potential (raw) [V]
    raw_I_fwd_1p375   ->  Current at 1.375 V, forward (raw) [mA]

The built-in names come from param_catalog.display_name. A user can rename
any column (right-click it in a parameter list); those names are saved on this
computer in cv_explorer_param_names.json and win over the built-in ones.
"Show column names" switches every list and plot back to the column names.
"""

import json
import os

try:
    import param_catalog as _pc
except Exception:          # run from another folder
    _pc = None

CUSTOM = {}                 # column -> the user's name
STATE = {'columns': False}  # True: show the column names themselves
_PATH = [None]
FAV_MARK = "★ "


def load(app_dir):
    _PATH[0] = os.path.join(app_dir, "cv_explorer_param_names.json")
    CUSTOM.clear()
    try:
        with open(_PATH[0], encoding="utf-8") as fh:
            data = json.load(fh)
        CUSTOM.update({str(k): str(v) for k, v in data.items() if str(v).strip()})
    except Exception:
        pass


def _save():
    if not _PATH[0]:
        return
    try:
        with open(_PATH[0], "w", encoding="utf-8") as fh:
            json.dump(dict(sorted(CUSTOM.items())), fh, ensure_ascii=False, indent=2)
    except Exception:
        pass


def default_name(col):
    return _pc.display_name(col) if _pc is not None else col


def rename(col, new):
    """Give a column the user's name; empty or the built-in name: back to it."""
    new = (new or "").strip()
    if not new or new == default_name(col) or new == col:
        CUSTOM.pop(col, None)
    else:
        CUSTOM[col] = new
    _save()


def name(col):
    """What the Explorer shows for a column (no unit)."""
    if STATE['columns'] or not col:
        return col
    return CUSTOM.get(col) or default_name(col)


def unit(col):
    """Unit of a column for display ('' if none or unknown)."""
    if _pc is None or _pc.classify(col) is None:
        return ""
    return _pc.pretty_unit(_pc.unit_of(col))


def label(col, u=None):
    """'name [unit]', for an axis or a legend; u overrides the unit."""
    u = unit(col) if u is None else u
    return f"{name(col)} [{u}]" if u else name(col)


def unique(cols):
    """{column: shown text}, distinct for every column (a name two columns
    share gets the column name added)."""
    out = {c: name(c) for c in cols}
    seen = {}
    for c, t in out.items():
        seen.setdefault(t, []).append(c)
    for t, cs in seen.items():
        if len(cs) > 1:
            for c in cs:
                out[c] = f"{t} ‹{c}›"
    return out


def set_combobox(cb, cols, keep=None, favorites=None):
    """Fill a readonly combobox with the shown names of these columns
    (favorites first, starred, when given) and keep the column `keep`
    selected if it is still there. cb_get gives back the column."""
    cols = list(cols)
    shown = unique(cols)
    if favorites is not None:
        favs = [c for c in cols if c in favorites]
        rest = [c for c in cols if c not in favorites]
        key = lambda c: shown[c].lower()
        order = sorted(favs, key=key) + sorted(rest, key=key)
        text = {c: (FAV_MARK + shown[c] if c in favorites else shown[c]) for c in order}
    else:
        order, text = cols, shown
    cb._col_of = {t: c for c, t in text.items()}
    cb._text_of = text
    cb["values"] = [text[c] for c in order]
    if keep in text:
        cb.set(text[keep])
    elif cb.get() not in cb._col_of:
        cb.set("")


def cb_get(cb):
    """The column chosen in a combobox filled by set_combobox."""
    t = cb.get()
    col = getattr(cb, "_col_of", {}).get(t)
    if col is not None:
        return col
    return t[len(FAV_MARK):] if t.startswith(FAV_MARK) else t


def cb_set(cb, col):
    text = getattr(cb, "_text_of", {}).get(col)
    cb.set(text if text is not None else col)
