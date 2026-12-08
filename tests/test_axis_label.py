"""
Long y-axis titles of the Explorer's cycle plots are broken into lines that
fit the figure: between parameters where possible, never inside a short name.

    python tests/test_axis_label.py      # or: python -m pytest tests
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'explorer'))
import cv_metrics_explorer as m     # noqa: E402
from matplotlib.figure import Figure  # noqa: E402


def test_fit_axis_label():
    fig = Figure(figsize=(6, 4))
    short = 'Anodic peak potential (raw) [V]'
    assert m.fit_axis_label(short, fig, 11) == short
    long = ('Anodic peak current (raw) · Current at 1.4 V, backward (raw) · '
            'Current at 1.4 V, forward (raw) [mA]')
    lines = m.fit_axis_label(long, fig, 11).split('\n')
    assert lines == ['Anodic peak current (raw) ·', 'Current at 1.4 V, backward (raw) ·',
                     'Current at 1.4 V, forward (raw) [mA]'], lines
    assert ' '.join(lines) == long
    # a taller figure holds more on a line
    assert len(m.fit_axis_label(long, Figure(figsize=(6, 12)), 11).split('\n')) < len(lines)
    # the user's own line breaks stay
    assert m.fit_axis_label('a\nb', fig, 11) == 'a\nb'
    assert m.fit_axis_label('', fig, 11) == ''


if __name__ == '__main__':
    tests = [f for n, f in sorted(globals().items()) if n.startswith('test_')]
    for f in tests:
        f()
        print(f"ok  {f.__name__}")
    print(f"{len(tests)} passed")
