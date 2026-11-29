"""
Unit checks for the batch runner's helpers (analyzer/cv_batch.py, cv_core).
The full comparison with the program is tests/compare_batch.py.

    python tests/test_batch.py      # or: python -m pytest tests
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'analyzer'))
import cv_batch   # noqa: E402
import cv_core    # noqa: E402


def test_parse_cycle_list():
    assert cv_core.parse_cycle_list('') is None
    assert cv_core.parse_cycle_list('10, 100') == [10, 100]
    assert cv_core.parse_cycle_list('10, 100', plus_minus=2) == [8, 9, 10, 11, 12, 98, 99, 100, 101, 102]
    assert cv_core.parse_cycle_list('1-3; 2', plus_minus=1) == [0, 1, 2, 3, 4]


def test_format_cycle_list():
    assert cv_core.format_cycle_list([3, 1, 2, 7, 9, 10]) == '1-3, 7, 9-10'
    assert cv_core.format_cycle_list([]) == ''


def test_clean_name_field():
    assert cv_batch._clean('UOS - A - 94') == 'UOS-A-94'
    assert cv_batch._clean('UOR_CV') == 'UOR-CV'          # '_' separates the fields
    assert cv_batch._clean('Acetate (23.12.25) (E)') == 'Acetate-23.12.25-E'
    assert cv_batch._clean('') == 'NA'


def test_output_names_are_unique():
    root = os.path.join('data')
    paths = [os.path.join(root, 'Acetate (E)', 'UOS - A - 94', 'UOR_CV.mpt'),
             os.path.join(root, 'Acetate (E)', 'UOS - A - 94', 'UOR_CV_slow.mpt'),
             os.path.join(root, 'Acetate (F)', 'UOS - A - 94', 'UOR_CV.mpt')]
    names = cv_batch.output_names(paths, root)
    got = [names[p][0] for p in paths]
    assert len(set(n.lower() for n in got)) == 3, got
    assert all(n.count('_') == 4 for n in got), got       # CV Explorer's 5 fields
    assert names[paths[0]][1]['anion'] == 'Acetate'


if __name__ == '__main__':
    tests = [f for n, f in sorted(globals().items()) if n.startswith('test_')]
    for f in tests:
        f()
        print(f"ok  {f.__name__}")
    print(f"{len(tests)} passed")
