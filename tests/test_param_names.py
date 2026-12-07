"""
The names the Explorer shows for the columns (explorer/param_names.py):
built-in names, the user's names, the column-names switch, and the
comboboxes that show names but give back columns.

    python tests/test_param_names.py      # or: python -m pytest tests
"""

import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'explorer'))
import param_names as pn     # noqa: E402


class FakeCombobox(dict):
    """The part of ttk.Combobox that set_combobox uses."""
    def __init__(self):
        super().__init__()
        self.text = ''

    def get(self):
        return self.text

    def set(self, t):
        self.text = t


def _fresh(tmp):
    pn.load(tmp)
    pn.STATE['columns'] = False


def test_names_units_and_renaming():
    with tempfile.TemporaryDirectory() as tmp:
        _fresh(tmp)
        assert pn.label('anodic_E_raw') == 'Anodic peak potential (raw) [V]'
        assert pn.label('Qa_cap_raw') == 'Anodic peak charge (capacitive baseline) (raw) [mA·s]'
        pn.rename('anodic_E_raw', 'Ni oxidation peak')
        assert pn.name('anodic_E_raw') == 'Ni oxidation peak'
        _fresh(tmp)                              # saved on this computer
        assert pn.name('anodic_E_raw') == 'Ni oxidation peak'
        pn.STATE['columns'] = True
        assert pn.name('anodic_E_raw') == 'anodic_E_raw'
        pn.STATE['columns'] = False
        pn.rename('anodic_E_raw', '')            # back to the built-in name
        assert pn.name('anodic_E_raw') == 'Anodic peak potential (raw)'
        assert 'anodic_E_raw' not in pn.CUSTOM


def test_combobox_shows_names_and_gives_columns():
    with tempfile.TemporaryDirectory() as tmp:
        _fresh(tmp)
        pn.rename('cathodic_E_raw', 'Same')
        pn.rename('anodic_E_raw', 'Same')        # two columns, one name: told apart
        cb = FakeCombobox()
        cols = ['anodic_E_raw', 'cathodic_E_raw', 'dEp_raw']
        pn.set_combobox(cb, cols, keep='dEp_raw', favorites={'cathodic_E_raw'})
        vals = cb['values']
        assert vals[0] == '★ Same ‹cathodic_E_raw›', vals
        assert 'Same ‹anodic_E_raw›' in vals
        assert pn.cb_get(cb) == 'dEp_raw'
        for c in cols:
            pn.cb_set(cb, c)
            assert pn.cb_get(cb) == c
        pn.set_combobox(cb, ['anodic_E_raw'])    # the kept column is gone
        assert cb.get() == '' and pn.cb_get(cb) == ''
        pn.rename('cathodic_E_raw', '')
        pn.rename('anodic_E_raw', '')


if __name__ == '__main__':
    tests = [f for n, f in sorted(globals().items()) if n.startswith('test_')]
    for f in tests:
        f()
        print(f"ok  {f.__name__}")
    print(f"{len(tests)} passed")
