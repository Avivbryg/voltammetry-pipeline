"""
Where every CV Analyzer column belongs, and its unit.

The export columns are named in fixed patterns (see
docs/metric_families_spec.md), so the Explorer can build its parameter tree
from the columns of the loaded files instead of a hand-written list:

    curve (Raw / Corr / Scan & quality)  ->  family  ->  group  ->  column

classify(column) returns that place and the unit; columns that match no
pattern return None and are listed under "Other columns".
"""

import re

# family display order
FAMILIES = ['Peaks', 'Charge', 'Onset', 'Currents at fixed potentials',
            'Peak tracking at set potentials', 'Junction',
            'Capacitive current', 'Peak integration', 'OER / UOR activity',
            'Quality flags', 'Scan information']
CURVES = ['Raw', 'Corr', 'Scan & quality']


def _curve(col):
    if col.endswith('_corr') or col.startswith('onset_corr_'):
        return 'Corr'
    return 'Raw'


# (regex, family, group, unit). First match wins; the curve comes from the name.
RULES = [
    (r'^(anodic|cathodic)_E_', 'Peaks', 'Peak potential', 'V'),
    (r'^(anodic|cathodic)_I_', 'Peaks', 'Peak current', 'mA'),
    (r'^I_ratio_', 'Peaks', 'Current ratio Ia/|Ic|', ''),
    (r'^dEp_', 'Peaks', 'Peak separation dEp', 'V'),
    (r'^Ehalf_', 'Peaks', 'Half-wave potential E1/2', 'V'),
    (r'^FWHM_', 'Peaks', 'Peak width (FWHM)', 'V'),
    (r'^Q_end_', 'Charge', 'Net charge', 'mA*s'),
    (r'^onset_(raw|corr)_E_p', 'Onset', 'Percentile of I range', 'V'),
    (r'^onset_(raw|corr)_E_k', 'Onset', 'Curvature k*sigma', 'V'),
    (r'^onset_abs', 'Onset', 'Absolute current threshold', 'V'),
    (r'^onset_base', 'Onset', 'Threshold above baseline', 'V'),
    (r'^onset_cap', 'Onset', 'Above the capacitive line', 'V'),
    (r'^onset_tangent', 'Onset', 'Tangent intersection', 'V'),
    (r'^onset_d2?Imax', 'Onset', 'Derivative maximum', 'V'),
    (r'^(raw|corr)_I_fwd_', 'Currents at fixed potentials', 'Forward', 'mA'),
    (r'^(raw|corr)_I_bwd_', 'Currents at fixed potentials', 'Backward', 'mA'),
    (r'^(raw|corr)_I_for_back_', 'Currents at fixed potentials', 'Forward - backward', 'mA'),
    (r'^track_E_(gamma|beta)_', 'Peak tracking at set potentials', 'Learned cathodic potentials (gamma / beta)', 'V'),
    (r'^track_Ic_(gamma|beta)_', 'Peak tracking at set potentials', 'Cathodic current at gamma / beta', 'mA'),
    (r'^track_fix_Ic_', 'Peak tracking at set potentials', 'Cathodic current at set gamma / beta', 'mA'),
    (r'^(raw|corr)_junction_E', 'Junction', 'Junction potential', 'V'),
    (r'^(raw|corr)_junction_', 'Junction', 'Junction currents', 'mA'),
    (r'^cap_Cdl_mF_', 'Capacitive current', 'Cdl', 'mF'),
    (r'^cap_I', 'Capacitive current', 'Mean currents', 'mA'),
    (r'^QcQa_(\w+?)_', 'Peak integration', 'QcQa ({0} baseline)', ''),
    (r'^Q[ac]_(\w+?)_', 'Peak integration', 'Peak charge ({0} baseline)', 'mA*s'),
    (r'^act_E_at_', 'OER / UOR activity', 'Potential at a set current', 'V'),
    (r'^act_tafel_\w+_mVdec_', 'OER / UOR activity', 'Tafel slope', 'mV/dec'),
    (r'^act_tafel_\w+_R2_', 'OER / UOR activity', 'Tafel R^2', ''),
    (r'^act_tafel_\w+?_eta_', 'OER / UOR activity', 'Tafel overpotential', 'mV'),
    (r'^act_tafel_\w+?_log_i0_', 'OER / UOR activity', 'Exchange current log10(i0 / mA)', ''),
    (r'^act_I_top_', 'OER / UOR activity', 'Top of the scan', 'mA'),
    (r'^act_E_top_', 'OER / UOR activity', 'Top of the scan', 'V'),
]
SCAN_RULES = [
    (r'^flag_', 'Quality flags', 'Flags (1 = warning)', ''),
    (r'^scan_rate_mVs$', 'Scan information', 'Scan', 'mV/s'),
    (r'^E_(min|max)$', 'Scan information', 'Scan', 'V'),
    (r'^n_points$', 'Scan information', 'Scan', 'points'),
]
_BASELINE = {'cap': 'capacitive', 'lin': 'linear', 'none': 'no'}


def classify(col):
    """(curve, family, group, unit) for a column, or None if unknown."""
    for rx, fam, group, unit in SCAN_RULES:
        if re.match(rx, col):
            return 'Scan & quality', fam, group, unit
    for rx, fam, group, unit in RULES:
        m = re.match(rx, col)
        if m:
            if '{0}' in group:
                group = group.format(_BASELINE.get(m.group(1), m.group(1)))
            return _curve(col), fam, group, unit
    return None


def unit_of(col):
    """Unit of a column ('' if unitless or unknown)."""
    c = classify(col)
    return c[3] if c else ''


def _num_key(col):
    """Sort columns naturally: p5 < p10, 1p375 < 1p4, k2 < k20."""
    def conv(tok):
        if re.fullmatch(r'm?\d+(p\d+)?', tok):
            return (0, float(tok.replace('m', '-').replace('p', '.')), '')
        return (1, 0.0, tok)
    return [conv(t) for t in re.split(r'(m?\d+(?:p\d+)?)', col) if t]


def build_tree(columns):
    """{curve: {family: {group: [columns]}}} in display order, plus the list
    of columns that match no pattern."""
    tree, other = {}, []
    for col in columns:
        c = classify(col)
        if c is None:
            other.append(col)
            continue
        curve, fam, group, _ = c
        tree.setdefault(curve, {}).setdefault(fam, {}).setdefault(group, []).append(col)
    ordered = {}
    for curve in CURVES:
        if curve not in tree:
            continue
        ordered[curve] = {}
        for fam in FAMILIES:
            if fam in tree[curve]:
                ordered[curve][fam] = {g: sorted(cols, key=_num_key)
                                       for g, cols in sorted(tree[curve][fam].items())}
    return ordered, sorted(other)


# ---------------------------------------------------------------------------
# Readable names
# ---------------------------------------------------------------------------
# The column names stay as they are in the CSV files; these are the names
# the Explorer shows in its parameter lists and on its plots. A user can
# rename any column (saved on this computer, see the Explorer); display_name
# gives the built-in name when there is none.

def _num(tok):
    """'1p375' -> '1.375', 'm0p2' -> '-0.2'."""
    return tok.replace('m', '-', 1) if tok.startswith('m') else tok.replace('p', '.')


_BR = {'fwd': 'forward', 'bwd': 'backward'}
_PH = {'gamma': 'γ', 'beta': 'β'}
_SIDE = {'a': 'Anodic', 'c': 'Cathodic', 'an': 'Anodic', 'cath': 'Cathodic'}

# (regex on the column without its _raw / _corr ending, name or function of the match)
NAME_RULES = [
    (r'(anodic|cathodic)_E', lambda m: f"{m[1].capitalize()} peak potential"),
    (r'(anodic|cathodic)_I', lambda m: f"{m[1].capitalize()} peak current"),
    (r'I_ratio', "Peak current ratio Ia/|Ic|"),
    (r'dEp', "Peak separation ΔEp"),
    (r'Ehalf', "Half-wave potential E½"),
    (r'FWHM_(an|cath)', lambda m: f"{_SIDE[m[1]]} peak width FWHM"),
    (r'Q_end', "Net charge of the cycle"),
    (r'onset_E_p(\d+)', lambda m: f"Onset, {m[1]} % of the current range"),
    (r'onset_E_k(\d+)', lambda m: f"Onset, curvature {m[1]}σ"),
    (r'onset_abs(\w+)mA', lambda m: f"Onset at I = {_num(m[1])} mA"),
    (r'onset_base(\d+)sd', lambda m: f"Onset, baseline + {m[1]}σ"),
    (r'onset_cap(\w+)mA', lambda m: f"Onset, {_num(m[1])} mA above the capacitive line"),
    (r'onset_tangent', "Onset, tangent intersection"),
    (r'onset_dImax', "Onset, steepest rise (max dI/dE)"),
    (r'onset_d2Imax', "Onset, sharpest bend (max d²I/dE²)"),
    (r'I_fwd_(m?\d+(?:p\d+)?)', lambda m: f"Current at {_num(m[1])} V, forward"),
    (r'I_bwd_(m?\d+(?:p\d+)?)', lambda m: f"Current at {_num(m[1])} V, backward"),
    (r'I_for_back_(m?\d+(?:p\d+)?)', lambda m: f"Current at {_num(m[1])} V, forward − backward"),
    (r'track_fix_Ic_(gamma|beta)', lambda m: f"Cathodic current at the set {_PH[m[1]]} potential"),
    (r'track_E_(gamma|beta)', lambda m: f"Learned {_PH[m[1]]} peak potential"),
    (r'track_Ic_(gamma|beta)', lambda m: f"Cathodic current at the learned {_PH[m[1]]} potential"),
    (r'junction_E', "Junction potential"),
    (r'junction_I_(fwd|bwd)', lambda m: f"Junction current, {_BR[m[1]]}"),
    (r'junction_for_back', "Junction current, forward − backward"),
    (r'cap_I(fwd|bwd)', lambda m: f"Capacitive current, {_BR[m[1]]}"),
    (r'cap_Ihalf', "Double-layer charging current (half difference)"),
    (r'cap_Cdl_mF', "Double-layer capacitance Cdl"),
    (r'QcQa_(\w+)', lambda m: f"Charge ratio |Qc|/Qa ({_BASELINE.get(m[1], m[1])} baseline)"),
    (r'Q([ac])_(\w+)', lambda m: f"{_SIDE[m[1]]} peak charge ({_BASELINE.get(m[2], m[2])} baseline)"),
    (r'act_E_at_(\w+?)mA(?:_(fwd|bwd))?',
     lambda m: f"Potential at {_num(m[1])} mA" + (f", {_BR[m[2]]}" if m[2] else "")),
    (r'act_tafel_(fwd|bwd)_mVdec', lambda m: f"Tafel slope, {_BR[m[1]]}"),
    (r'act_tafel_(fwd|bwd)_R2', lambda m: f"Tafel fit R², {_BR[m[1]]}"),
    (r'act_tafel_(fwd|bwd)_eta_(\w+?)mA_mV',
     lambda m: f"Overpotential at {_num(m[2])} mA (Tafel, {_BR[m[1]]})"),
    (r'act_tafel_(fwd|bwd)_log_i0', lambda m: f"Exchange current log10(i0/mA), {_BR[m[1]]}"),
    (r'act_I_top', "Current at the top of the scan"),
    (r'act_E_top', "Potential at the top of the scan"),
    (r'flag_count', "Number of quality warnings"),
    (r'flag_(\w+)', lambda m: f"Warning: {m[1].replace('_', ' ')}"),
    (r'scan_rate_mVs', "Scan rate"),
    (r'E_min', "Lowest potential reached"),
    (r'E_max', "Highest potential reached"),
    (r'n_points', "Points in the cycle"),
]
_CURVE_TAG = {'raw': 'raw', 'corr': 'OER-corrected'}


def _split_curve(col):
    """(column without its curve marker, 'raw' / 'corr' / None)."""
    m = re.match(r'^(raw|corr)_(.*)$', col)
    if m:
        return m[2], m[1]
    m = re.match(r'^onset_(raw|corr)_(.*)$', col)
    if m:
        return 'onset_' + m[2], m[1]
    m = re.match(r'^(.*)_(raw|corr)$', col)
    if m:
        return m[1], m[2]
    return col, None


def display_name(col):
    """Readable built-in name of a column, without its unit, e.g.
    'anodic_E_corr' -> 'Anodic peak potential (OER-corrected)'.
    A column no rule knows keeps its own name."""
    base, curve = _split_curve(col)
    for rx, name in NAME_RULES:
        m = re.fullmatch(rx, base)
        if m:
            text = name(m) if callable(name) else name
            return f"{text} ({_CURVE_TAG[curve]})" if curve else text
    return col


def pretty_unit(unit):
    return unit.replace('*', '·') if unit else unit
