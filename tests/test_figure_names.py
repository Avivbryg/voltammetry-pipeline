"""
The file name CV Explorer offers when a figure is saved: safe on Windows,
and not the name of a file already in the folder.

    python tests/test_figure_names.py      # or: python -m pytest tests
"""

import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'explorer'))
import cv_metrics_explorer as m     # noqa: E402


def test_safe_file_name():
    assert m.safe_file_name('a/b: c*d?  e') == 'a-b_c-d_e'
    assert m.safe_file_name('EvC_anodic_E_raw+cathodic_E_raw_Nitrate-Carbonate') == \
        'EvC_anodic_E_raw+cathodic_E_raw_Nitrate-Carbonate'
    assert m.safe_file_name('???') == 'figure'
    assert len(m.safe_file_name('x' * 400)) == 150


def test_unique_file_name():
    with tempfile.TemporaryDirectory() as d:
        assert m.unique_file_name(d, 'fig', '.png') == 'fig.png'
        open(os.path.join(d, 'fig.png'), 'w').close()
        open(os.path.join(d, 'fig_2.png'), 'w').close()
        assert m.unique_file_name(d, 'fig', '.png') == 'fig_3.png'
    assert m.unique_file_name(None, 'fig', '.png') == 'fig.png'


if __name__ == '__main__':
    tests = [f for n, f in sorted(globals().items()) if n.startswith('test_')]
    for f in tests:
        f()
        print(f"ok  {f.__name__}")
    print(f"{len(tests)} passed")
