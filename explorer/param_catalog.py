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
    (r'^track_Ia_', 'Peak tracking at set potentials', 'Anodic (forward current)', 'mA'),
    (r'^track_Ic_', 'Peak tracking at set potentials', 'Cathodic (backward current)', 'mA'),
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
