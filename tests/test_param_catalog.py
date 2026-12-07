"""
Every column CV Analyzer can export has a place and a unit in the Explorer's
parameter tree (explorer/param_catalog.py).

    python tests/test_param_catalog.py      # or: python -m pytest tests
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'explorer'))
sys.path.insert(0, os.path.join(HERE, '..', 'analyzer'))
import param_catalog as pc     # noqa: E402
import metric_families as mf   # noqa: E402


def test_every_exportable_column_is_classified():
    cols = mf.selection_columns(mf.builtin_preset('Everything'))[2:]
    # the other sweep and curve variants too
    sel = mf.builtin_preset('Everything')
    v = sel['families']['activity']['variants']
    v['tafel']['params']['branch'] = 'forward'
    v['E_at_I']['params']['branch'] = 'backward'
    cols += mf.selection_columns(sel)[2:]
    missing = [c for c in cols if pc.classify(c) is None]
    assert not missing, missing


def test_units():
    expect = {'cathodic_E_raw': 'V', 'anodic_I_corr': 'mA', 'onset_tangent_raw': 'V',
              'onset_raw_E_k5': 'V', 'raw_I_fwd_1p45': 'mA', 'raw_junction_E': 'V',
              'raw_junction_I_fwd': 'mA', 'cap_Cdl_mF_raw': 'mF', 'Qc_lin_raw': 'mA*s',
              'QcQa_cap_corr': '', 'act_tafel_bwd_mVdec_raw': 'mV/dec',
              'act_tafel_fwd_R2_raw': '', 'act_E_at_0p01mA_fwd_raw': 'V',
              'act_I_top_raw': 'mA', 'FWHM_cath_raw': 'V', 'Q_end_corr': 'mA*s',
              'flag_peak_edge': '', 'scan_rate_mVs': 'mV/s'}
    got = {c: pc.unit_of(c) for c in expect}
    assert got == expect, {c: (got[c], expect[c]) for c in expect if got[c] != expect[c]}


def test_tree_structure_and_order():
    cols = ['onset_raw_E_p25', 'onset_raw_E_p5', 'onset_raw_E_p10', 'raw_I_fwd_1p4',
            'raw_I_fwd_1p375', 'raw_I_fwd_1', 'cathodic_E_corr', 'flag_count',
            'Qa_cap_raw', 'Qc_lin_raw', 'mystery_column']
    tree, other = pc.build_tree(cols)
    assert list(tree) == ['Raw', 'Corr', 'Scan & quality']
    assert tree['Raw']['Onset']['Percentile of I range'] == \
        ['onset_raw_E_p5', 'onset_raw_E_p10', 'onset_raw_E_p25']
    assert tree['Raw']['Currents at fixed potentials']['Forward'] == \
        ['raw_I_fwd_1', 'raw_I_fwd_1p375', 'raw_I_fwd_1p4']
    assert tree['Raw']['Peak integration'] == {'Peak charge (capacitive baseline)': ['Qa_cap_raw'],
                                              'Peak charge (linear baseline)': ['Qc_lin_raw']}
    assert tree['Corr']['Peaks']['Peak potential'] == ['cathodic_E_corr']
    assert other == ['mystery_column']
    # families in display order
    assert list(tree['Raw']) == [f for f in pc.FAMILIES if f in tree['Raw']]


def _all_columns():
    sel = mf.builtin_preset('Everything')
    cols = mf.selection_columns(sel)[2:]
    v = sel['families']['activity']['variants']
    v['tafel']['params']['branch'] = 'forward'
    v['tafel']['params']['eta_currents_mA'] = [1, 10]
    v['E_at_I']['params']['branch'] = 'backward'
    return cols + [c for c in mf.selection_columns(sel)[2:] if c not in cols]


def test_every_column_has_a_readable_name():
    cols = _all_columns()
    names = {c: pc.display_name(c) for c in cols}
    assert not [c for c, n in names.items() if n == c], 'columns without a name'
    seen = {}
    for c, n in names.items():
        seen.setdefault(n, []).append(c)
    assert not {n: cs for n, cs in seen.items() if len(cs) > 1}, 'two columns, one name'


def test_readable_names():
    expect = {
        'anodic_E_raw': 'Anodic peak potential (raw)',
        'cathodic_I_corr': 'Cathodic peak current (OER-corrected)',
        'onset_corr_E_p10': 'Onset, 10 % of the current range (OER-corrected)',
        'onset_cap0p01mA_raw': 'Onset, 0.01 mA above the capacitive line (raw)',
        'raw_I_fwd_1p375': 'Current at 1.375 V, forward (raw)',
        'corr_I_for_back_1p4': 'Current at 1.4 V, forward − backward (OER-corrected)',
        'track_Ic_gamma_raw': 'Cathodic current at the learned γ potential (raw)',
        'Qc_lin_raw': 'Cathodic peak charge (linear baseline) (raw)',
        'act_E_at_0p01mA_bwd_raw': 'Potential at 0.01 mA, backward (raw)',
        'act_tafel_fwd_eta_10mA_mV_raw': 'Overpotential at 10 mA (Tafel, forward) (raw)',
        'flag_count': 'Number of quality warnings',
        'scan_rate_mVs': 'Scan rate',
        'mystery_column': 'mystery_column',
    }
    got = {c: pc.display_name(c) for c in expect}
    assert got == expect, {c: got[c] for c in expect if got[c] != expect[c]}


if __name__ == '__main__':
    tests = [f for n, f in sorted(globals().items()) if n.startswith('test_')]
    for f in tests:
        f()
        print(f"ok  {f.__name__}")
    print(f"{len(tests)} passed")
