"""Desktop application (PyQt6, offscreen): detector switch, curve export, Compare tab, batch progress and Cancel.
Skipped when PyQt6 cannot be imported (also when its DLLs are not found because the conda env is not activated).

    conda run -n xmcd python -m pytest tests/test_gui.py
"""
import os
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PyQt6.QtWidgets", exc_type=ImportError)

from PyQt6.QtCore import Qt  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from dichroscope.testing import make_demo_project  # noqa: E402


@pytest.fixture(scope="module")
def win(tmp_path_factory):
    app = QApplication.instance() or QApplication([])
    from dichroscope.gui.app import MainWindow
    proj = make_demo_project(str(tmp_path_factory.mktemp("gui")), fmt="text")
    rows = proj.rows()
    proj.write_rows(rows + [dict(r, id=f"{r['id']}_c{k}") for k in range(4) for r in rows if r["kind"] == "XMCD"])
    w = MainWindow(proj.root)
    w._app = app
    yield w
    w.close()


def _wait(w, t=300):
    t0 = time.time()
    while (w._pending or w._queue) and time.time() - t0 < t:
        w._app.processEvents()
        time.sleep(0.01)
    w._app.processEvents()


def _process(w, did, exclude=None):
    row = next(r for r in w.session.rows() if r["id"] == did)
    w.process_row(row, exclude)
    _wait(w)
    return w.result


def test_detector_switch_reprocesses_with_the_previewed_selection(win):
    r = _process(win, "DEMO_XMCD_Ni_p14T", exclude=["i10-100.dat"])
    assert r.detector == "TEY" and r.out["row"]["n_scans"] == 7
    win.det.setCurrentText("TFY")
    _wait(win)
    assert win.result.detector == "TFY" and win.result.out["excluded"] == ["i10-100.dat"]
    win.det.setCurrentText("TEY")
    _wait(win)
    assert "m_orb" in win.result.out["row"]


def test_save_shown_curves(win, tmp_path):
    _process(win, "DEMO_XMCD_Ni_p14T")
    p = win.save_curves(str(tmp_path / "c.csv"))
    head = [ln for ln in open(p, encoding="utf-8") if ln.startswith("#")]
    cols = head[-1].lstrip("# ").strip().split(",")
    a = np.loadtxt(p, delimiter=",")
    assert cols[:3] == ["E_eV", "PC", "NC"] and "XMCD" in cols and "XMCD_err" in cols and a.shape[1] == len(cols)
    assert "DEMO_XMCD_Ni_p14T" in head[0]
    for cb in win._checks.values():
        cb.setChecked(False)
    with pytest.raises(ValueError):
        win.save_curves(str(tmp_path / "none.csv"))
    for cb in win._checks.values():
        cb.setChecked(True)


def test_compare_tab(win):
    win.clear_compare()
    for did in ("DEMO_XMCD_Ni_p14T", "DEMO_XMCD_Ni_m14T", "DEMO_XMLD_Ni_B0"):
        _process(win, did)
        win.add_to_compare()
    win.add_to_compare()                             # same dataset again: replaced
    assert len(win._compare) == 3
    win.cmp_scale.setChecked(True)
    ys = [ln.get_ydata() for ln in win.cmp_panel.canvas.figure.axes[1].lines if np.size(ln.get_xdata()) > 2]
    assert len(ys) == 3 and all(abs(np.nanmax(np.abs(y)) - 1) < 1e-9 for y in ys)
    win.cmp_list.item(0).setCheckState(Qt.CheckState.Unchecked)
    assert len(win.compared()) == 2 and len(win.cmp_panel.canvas.figure.axes[0].lines) == 2
    win.cmp_list.setCurrentRow(0)
    win.remove_compare()
    assert len(win._compare) == 2
    win.clear_compare()
    assert not win._compare


def test_batch_progress_and_cancel(win):
    n = sum(1 for r in win.session.rows() if r["kind"] in ("XMCD", "XMLD", "XAS"))
    win.run_all()
    _wait(win, 600)
    assert win._logger.n == n and win.progress.maximum() == n and not win.progress.isVisible()
    assert "run all: done" in win.log.toPlainText()
    summary = os.path.join(win.session.project.processed_dir("TFY"), "summary.csv")
    win.det.setCurrentText("TFY")
    _wait(win)
    win.run_all()
    win.cancel_batch()                               # stops after the first dataset
    _wait(win, 600)
    assert "cancelled after 1 dataset" in win.log.toPlainText() and not os.path.exists(summary)
    win.det.setCurrentText("TEY")
    _wait(win)
    assert not _process(win, "DEMO_XMLD_Ni_B0").error          # the window keeps working after Cancel
