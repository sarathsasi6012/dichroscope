"""Runs the validated test suite of the original XMCD_paper pipeline (legacy_test_pipeline.py) under pytest."""
import pytest

import legacy_test_pipeline as L

TESTS = [L.t1_t2_t3, L.t4_t5, L.t7_t8, L.t9, L.t10, L.t11, L.t12, L.t13, L.t14, L.t15, L.t16, L.t6]


@pytest.mark.parametrize("fn", TESTS, ids=[f.__name__ for f in TESTS])
def test_legacy(fn):
    from dichroscope import pipeline, steps
    saved = (pipeline.load_scans, steps._ROOT, steps._INDEX, steps._OUT)
    n0 = len(L.RESULTS)
    try:
        fn()                                   # T9 monkeypatches pipeline.load_scans: restored below
    finally:
        pipeline.load_scans, steps._ROOT, steps._INDEX, steps._OUT = saved
    failed = [name for name, ok in L.RESULTS[n0:] if not ok]
    assert not failed, failed
