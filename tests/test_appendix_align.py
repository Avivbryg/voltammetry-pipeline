"""
"Same axes" on the Explorer's Appendix page: graphs from the same tab whose
axis shows the same quantity get one range; other graphs are left alone.

    python tests/test_appendix_align.py      # or: python -m pytest tests
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'explorer'))
import cv_metrics_explorer as m     # noqa: E402


def _panel(source, ylabel, xlim, ylim):
    return {"source": source, "axes": [{"x": "Cycle", "y": ylabel, "xlim": xlim, "ylim": ylim}]}


def test_same_axes():
    panels = [_panel("Params vs Cycles", "I [mA]", (0, 100), (1, 2)),
              _panel("Params vs Cycles", "I [mA]", (0, 300), (0.5, 1.5)),
              _panel("Params vs Cycles", "E [V]", (0, 300), (1.3, 1.4)),
              _panel("Experiments vs Cycles", "I [mA]", (0, 50), (5, 6)),
              _panel("Correlation Matrix", "", (0, 1), (0, 1))]
    assert m.aligned_limits(panels, "Off") == [None] * 5
    y = m.aligned_limits(panels, "Same Y range")
    assert y[0] == y[1] == [(None, (0.5, 2))]
    assert y[2] == [(None, (1.3, 1.4))]          # another quantity
    assert y[3] == [(None, (5, 6))]              # another tab
    assert y[4] is None                           # not a numeric graph
    xy = m.aligned_limits(panels, "Same X and Y range")
    assert xy[0] == xy[1] == [((0, 300), (0.5, 2))]


if __name__ == '__main__':
    tests = [f for n, f in sorted(globals().items()) if n.startswith('test_')]
    for f in tests:
        f()
        print(f"ok  {f.__name__}")
    print(f"{len(tests)} passed")
