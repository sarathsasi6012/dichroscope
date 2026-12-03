"""Dichroscope Studio: the desktop application of dichroscope (PyQt6 + matplotlib).

    dichroscope gui [project folder]

Left: the datasets of the index (datasets.csv) and the raw files of each beamtime (with an inventory of
polarisation, field, temperature, angle, energy range and the detectors present).
Right: spectra, every processing step, the per-scan table (tick boxes = scans used), sum rules, QC figure,
hysteresis loops, log. All numbers come from dichroscope.pipeline, i.e. they are identical to the batch run
(`dichroscope run`) and the notebooks.
"""
from __future__ import annotations

import functools
import os
import sys
import threading
import traceback

import numpy as np
from PyQt6.QtCore import QObject, QThread, Qt, pyqtSignal
from PyQt6.QtGui import QAction, QKeySequence
from PyQt6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                             QFileDialog, QFormLayout, QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit,
                             QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar,
                             QPushButton, QScrollArea, QSplitter,
                             QTableWidget, QTableWidgetItem, QTabWidget, QToolBar, QVBoxLayout, QWidget)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure

from .. import __version__
from ..edges import EDGES
from ..project import Project, init_project
from .model import Session

def _serialise_mathtext():
    """matplotlib's mathtext parser (pyparsing) keeps shared state and is not thread-safe: the window redrawing a
    figure while the worker thread lays out the next one fails with "ParseException" on labels like
    $\\mu$ = signal / I$_0$. Parsing takes microseconds, so one lock around it costs nothing."""
    from matplotlib import mathtext
    parse = mathtext.MathTextParser.parse
    if getattr(parse, "_dichroscope_lock", False):
        return
    lock = threading.RLock()

    @functools.wraps(parse)
    def locked_parse(self, *args, **kwargs):
        with lock:
            return parse(self, *args, **kwargs)
    locked_parse._dichroscope_lock = True
    mathtext.MathTextParser.parse = locked_parse


_serialise_mathtext()

KINDS = ["XMCD", "XMLD", "XAS", "HYST", "SKIP"]
COLORS = ["#2a78d6", "#eb6834", "#1b1b1b", "#2e7d32", "#7b3fa0", "#8a6d00"]


def _fmt(v, d=2):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return ""
    return f"{v:.{d}f}" if isinstance(v, (float, int, np.floating)) else str(v)


def _item(text, editable=False):
    it = QTableWidgetItem("" if text is None else str(text))
    if not editable:
        it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
    return it


# ------------------------------------------------------------------------------------------- worker thread
class Worker(QObject):
    done = pyqtSignal(object)
    log = pyqtSignal(str)

    def __init__(self, fn, *args, **kwargs):
        super().__init__()
        self.fn, self.args, self.kwargs = fn, args, kwargs

    def run(self):
        try:
            res = self.fn(*self.args, **self.kwargs)
        except BatchCancelled as e:          # Cancel button: not an error, no traceback
            res = e
        except Exception as e:
            res = e
            self.log.emit(traceback.format_exc())
        self.done.emit(res)


class BatchCancelled(Exception):
    """Raised from the batch log callback after the Cancel button: the batch stops after the current dataset."""


class FigurePanel(QWidget):
    """A matplotlib Figure with the navigation toolbar (zoom, pan, save)."""

    def __init__(self, fig=None, parent=None, min_height=0):
        super().__init__(parent)
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(0, 0, 0, 0)
        self.canvas = self.toolbar = None
        self.min_height = min_height
        self.set_figure(fig or Figure())

    def set_figure(self, fig):
        if self.canvas is not None:
            self.lay.removeWidget(self.toolbar)
            self.lay.removeWidget(self.canvas)
            self.toolbar.deleteLater()
            self.canvas.deleteLater()
        self.canvas = FigureCanvasQTAgg(fig)
        if self.min_height:
            self.canvas.setMinimumHeight(self.min_height)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self.lay.addWidget(self.toolbar)
        self.lay.addWidget(self.canvas)
        self.canvas.draw_idle()


# ------------------------------------------------------------------------------------------- dataset dialog
class RowDialog(QDialog):
    def __init__(self, row, beamtimes, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Dataset")
        f = QFormLayout(self)
        self.w = {}
        for k in ("id", "sample", "first_scan", "last_scan", "files", "field_T", "temp_K", "polar_deg", "exclude",
                  "note"):
            self.w[k] = QLineEdit(str(row.get(k, "") or ""))
        self.w["beamtime"] = QComboBox()
        self.w["beamtime"].addItems(beamtimes)
        self.w["beamtime"].setEditable(True)
        self.w["beamtime"].setCurrentText(row.get("beamtime", beamtimes[0] if beamtimes else ""))
        self.w["edge"] = QComboBox()
        self.w["edge"].addItems(list(EDGES) + ["O", "I", ""])
        self.w["edge"].setEditable(True)
        self.w["edge"].setCurrentText(row.get("edge", ""))
        self.w["kind"] = QComboBox()
        self.w["kind"].addItems(KINDS)
        self.w["kind"].setCurrentText(row.get("kind", "XMCD"))
        labels = dict(id="id", beamtime="beamtime", sample="sample", edge="edge (element)", kind="kind",
                      first_scan="first scan", last_scan="last scan", files="files (';', globs; replaces range)",
                      field_T="field (T, logbook)", temp_K="temperature (K, logbook)",
                      polar_deg="angle (deg, logbook)", exclude="excluded files (';')", note="note")
        for k in labels:
            f.addRow(labels[k], self.w[k])
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)
        self.resize(520, 0)

    def row(self):
        return {k: (w.currentText() if isinstance(w, QComboBox) else w.text()).strip() for k, w in self.w.items()}


# ------------------------------------------------------------------------------------------- main window
class MainWindow(QMainWindow):
    def __init__(self, project=None):
        super().__init__()
        self.session = None
        self.result = None
        self._pending = {}
        self._queue = []                 # jobs waiting for the running one (processing is not thread-safe)
        self.setWindowTitle(f"Dichroscope Studio {__version__}")
        self.resize(1500, 900)
        self._build()
        if project:
            self.open_project(project)

    # ---------------------------------------------------------------- layout
    def _build(self):
        tb = QToolBar("main")
        self.addToolBar(tb)

        def act(text, slot, key=None, tip=""):
            a = QAction(text, self)
            a.triggered.connect(lambda _=False, f=slot: f())
            if key:
                a.setShortcut(QKeySequence(key))
            a.setToolTip(tip or text)
            tb.addAction(a)
            return a
        act("Open project", self.ask_open_project, "Ctrl+O", "project folder (project.toml) or XMCD_paper folder")
        act("Open data folder", self.ask_open_folder, None, "a folder of raw files: creates project.toml there")
        tb.addSeparator()
        tb.addWidget(QLabel(" detector "))
        self.det = QComboBox()
        self.det.setToolTip("TEY = electron yield; TFY = front photodiode; TFY2 = side photodiode")
        self.det.currentTextChanged.connect(self._detector_changed)
        tb.addWidget(self.det)
        act("Process", self.process_current, "F5", "process the selected dataset")
        act("Write outputs", self.write_outputs, "Ctrl+S", "processed text file, QC and sum-rule figures")
        act("Export fit target", self.export_target, None, "Quanty / QuaXSS target file (.dat + .png)")
        tb.addSeparator()
        act("Run all", self.run_all, None, "batch: every dataset, selected detector")
        act("Hysteresis all", self.run_hyst_all)
        act("Export all", self.export_all)

        # left: datasets / files
        left = QTabWidget()
        dsw = QWidget()
        v = QVBoxLayout(dsw)
        self.filter = QLineEdit()
        self.filter.setPlaceholderText("filter (id, sample, edge, kind)")
        self.filter.textChanged.connect(lambda _="": self.fill_datasets())
        v.addWidget(self.filter)
        self.ds = QTableWidget(0, 9)
        self.ds.setHorizontalHeaderLabels(["id", "kind", "sample", "edge", "bt", "scans", "B (T)", "T (K)",
                                           "angle"])
        self.ds.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.ds.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.ds.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.ds.itemDoubleClicked.connect(lambda *_: self.process_current())
        v.addWidget(self.ds)
        h = QHBoxLayout()
        for text, slot in (("New", self.new_row), ("Edit", self.edit_row), ("Delete", self.delete_row)):
            b = QPushButton(text)
            b.clicked.connect(lambda _=False, f=slot: f())
            h.addWidget(b)
        v.addLayout(h)
        left.addTab(dsw, "Datasets")

        fw = QWidget()
        v = QVBoxLayout(fw)
        h = QHBoxLayout()
        self.bt = QComboBox()
        h.addWidget(QLabel("beamtime"))
        h.addWidget(self.bt, 1)
        b = QPushButton("Read folder")
        b.clicked.connect(lambda _=False, f=self.fill_files: f())
        h.addWidget(b)
        v.addLayout(h)
        self.files = QTableWidget(0, 9)
        self.files.setHorizontalHeaderLabels(["file", "kind", "pol", "B (T)", "T (K)", "angle", "E range (eV)",
                                              "n", "detectors"])
        self.files.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.files.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.files.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        v.addWidget(self.files)
        h = QHBoxLayout()
        b = QPushButton("Dataset from selection")
        b.clicked.connect(lambda _=False, f=self.row_from_selection: f())
        h.addWidget(b)
        b = QPushButton("Preview selection")
        b.clicked.connect(lambda _=False, f=self.preview_selection: f())
        h.addWidget(b)
        b = QPushButton("Auto-group")
        b.clicked.connect(lambda _=False, f=self.auto_group: f())
        h.addWidget(b)
        v.addLayout(h)
        left.addTab(fw, "Files")

        # right: result tabs
        self.tabs = QTabWidget()
        sp = QWidget()
        v = QVBoxLayout(sp)
        self.curve_box = QHBoxLayout()
        v.addLayout(self.curve_box)
        self.spectra = FigurePanel()
        v.addWidget(self.spectra)
        h = QHBoxLayout()
        b = QPushButton("Save shown curves (CSV) ...")
        b.setToolTip("the ticked curves with their errors, one column each, on the common energy grid")
        b.clicked.connect(lambda _=False, f=self.ask_save_curves: f())
        h.addWidget(b)
        b = QPushButton("Add to comparison")
        b.setToolTip("overlay this dataset with others in the Compare tab")
        b.clicked.connect(lambda _=False, f=self.add_to_compare: f())
        h.addWidget(b)
        h.addStretch(1)
        v.addLayout(h)
        self.tabs.addTab(sp, "Spectra")
        self.steps_area = QScrollArea()
        self.steps_area.setWidgetResizable(True)
        self.tabs.addTab(self.steps_area, "Steps")
        sw = QWidget()
        v = QVBoxLayout(sw)
        self.scans = QTableWidget(0, 6)
        self.scans.setHorizontalHeaderLabels(["use", "file", "pol", "gain", "post-edge", "rms / median"])
        self.scans.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        v.addWidget(self.scans)
        v.addWidget(QLabel("gain = pre-edge level relative to the matched reference; post-edge = normalised level in "
                           "the post-edge window (~1); rms / median > 3 = outlier. Untick scans, then:"))
        h = QHBoxLayout()
        b = QPushButton("Reprocess with this selection (preview)")
        b.clicked.connect(lambda _=False: self.process_current(exclude=self.unticked()))
        h.addWidget(b)
        b = QPushButton("Save exclusions to the index")
        b.clicked.connect(lambda _=False, f=self.save_exclusions: f())
        h.addWidget(b)
        v.addLayout(h)
        self.tabs.addTab(sw, "Scans")
        self.sr_panel = FigurePanel()
        self.tabs.addTab(self.sr_panel, "Sum rules")
        self.qc_panel = FigurePanel()
        self.tabs.addTab(self.qc_panel, "QC")
        self.hy_panel = FigurePanel()
        self.tabs.addTab(self.hy_panel, "Hysteresis")
        cw = QWidget()
        v = QVBoxLayout(cw)
        h = QHBoxLayout()
        self.cmp_list = QListWidget()
        self.cmp_list.setMaximumHeight(110)
        self.cmp_list.itemChanged.connect(lambda *_: self._draw_compare())
        h.addWidget(self.cmp_list, 1)
        bv = QVBoxLayout()
        for text, slot in (("Add current dataset", self.add_to_compare), ("Remove selected", self.remove_compare),
                           ("Clear", self.clear_compare)):
            b = QPushButton(text)
            b.clicked.connect(lambda _=False, f=slot: f())
            bv.addWidget(b)
        self.cmp_scale = QCheckBox("scale dichroism to its L3 extremum")
        self.cmp_scale.setToolTip("compare line shapes: each XMCD / XLD divided by its largest |value| near L3")
        self.cmp_scale.stateChanged.connect(lambda *_: self._draw_compare())
        bv.addWidget(self.cmp_scale)
        bv.addStretch(1)
        h.addLayout(bv)
        v.addLayout(h)
        self.cmp_panel = FigurePanel()
        v.addWidget(self.cmp_panel, 1)
        self.tabs.addTab(cw, "Compare")
        self._compare = []                  # dict(label, E, xas, dich, dich_label, kind, edge)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.tabs.addTab(self.log, "Log")
        # batch progress (status bar): datasets done / total, Cancel stops after the current dataset
        self.progress = QProgressBar()
        self.progress.setMaximumWidth(220)
        self.progress.setFormat("%v / %m")
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setToolTip("stop the batch after the dataset being processed")
        self.cancel_btn.clicked.connect(lambda _=False: self.cancel_batch())
        self.statusBar().addPermanentWidget(self.progress)
        self.statusBar().addPermanentWidget(self.cancel_btn)
        self.progress.hide()
        self.cancel_btn.hide()

        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(left)
        split.addWidget(self.tabs)
        split.setSizes([520, 980])
        self.setCentralWidget(split)
        self.statusBar().showMessage("open a project (Ctrl+O) or a folder of raw files")

    # ---------------------------------------------------------------- helpers
    def say(self, text):
        self.log.appendPlainText(text.rstrip())

    def busy(self, text):
        self.statusBar().showMessage(text)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)

    def idle(self, text=""):
        QApplication.restoreOverrideCursor()
        self.statusBar().showMessage(text)

    def in_thread(self, fn, done, *args, label="working ...", job=None, **kwargs):
        """Run fn(*args, **kwargs) in a worker thread; done(result) runs in the GUI thread (queued signal to a
        bound method of this window). One job at a time: the processing code uses module-level state, stdout
        redirection and matplotlib text rendering, none of which is thread-safe, so a request made while a job
        runs is queued. job: a queued job with the same name is replaced (e.g. only the last dataset clicked
        is processed)."""
        if self._pending:
            if job is not None:
                self._queue = [q for q in self._queue if q[0] != job]
            self._queue.append((job, fn, done, args, kwargs, label))
            self.statusBar().showMessage(f"queued: {label} (waiting for the running job)")
            return
        self.busy(label)
        th, wk = QThread(), Worker(fn, *args, **kwargs)
        wk.moveToThread(th)
        key = id(wk)
        self._pending[key] = (th, wk, done)
        th.started.connect(wk.run)
        wk.log.connect(self.say)
        wk.done.connect(self._worker_done)
        wk.key = key
        th.start()

    def _worker_done(self, res):
        wk = self.sender()
        th, _, done = self._pending.pop(getattr(wk, "key", None), (None, None, None))
        if th is not None:
            th.quit()
            th.wait(2000)
        self.idle()
        if done is not None:
            try:
                done(res)
            except Exception:
                self.say(traceback.format_exc())
        if self._queue and not self._pending:
            job, fn, done, args, kwargs, label = self._queue.pop(0)
            self.in_thread(fn, done, *args, label=label, job=job, **kwargs)

    def closeEvent(self, event):
        # a QThread destroyed while running aborts the application
        if self._pending:
            QMessageBox.information(self, "Dichroscope Studio", "A job is still running - close the window when it is done.")
            self._queue.clear()
            event.ignore()
            return
        super().closeEvent(event)

    def need_session(self):
        if self.session is None:
            QMessageBox.information(self, "Dichroscope Studio", "Open a project first.")
            return False
        return True

    # ---------------------------------------------------------------- project
    def ask_open_project(self):
        d = QFileDialog.getExistingDirectory(self, "Project folder (project.toml or XMCD_paper layout)")
        if d:
            self.open_project(d)

    def ask_open_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Folder with raw data files")
        if not d:
            return
        if os.path.exists(os.path.join(d, "project.toml")):
            return self.open_project(d)
        pr, ok = QFileDialog.getExistingDirectory(self, "Where to create the project (project.toml)?", d), True
        if not pr:
            return
        bl, ok = QInputDialog.getText(self, "Beamline", "beamline (built-in name or .toml path):", text="i10")
        if not ok:
            return
        raw = os.path.relpath(d, pr) if os.path.splitdrive(d)[0] == os.path.splitdrive(pr)[0] else d
        init_project(pr, beamline=bl.strip() or "i10", raw=raw)
        self.say(f"created {os.path.join(pr, 'project.toml')} (raw = {d})")
        self.open_project(pr)

    def open_project(self, path):
        try:
            self.session = Session(Project.open(path))
        except Exception as e:
            QMessageBox.warning(self, "Dichroscope Studio", f"Cannot open {path}:\n{e}")
            return
        p = self.session.project
        self.setWindowTitle(f"Dichroscope Studio {__version__} - {p.name} ({p.beamline.name})")
        self.det.blockSignals(True)
        self.det.clear()
        self.det.addItems(self.session.detectors())
        self.det.blockSignals(False)
        self.session.detector = self.det.currentText()
        self.bt.clear()
        self.bt.addItems(self.session.beamtimes())
        self.fill_datasets()
        self.say(f"project {p.name}: index {p.index}; outputs {p.processed}")
        self.statusBar().showMessage(f"{len(self.session.rows())} datasets")

    def fill_datasets(self):
        if not self.session:
            return
        flt = self.filter.text().lower().strip()
        rows = [r for r in self.session.rows()
                if not flt or flt in " ".join(str(r.get(k, "")) for k in ("id", "sample", "edge", "kind")).lower()]
        self.ds.setRowCount(len(rows))
        for i, r in enumerate(rows):
            scans = r.get("files") or f"{r.get('first_scan', '')}-{r.get('last_scan', '')}"
            vals = [r["id"], r.get("kind"), r.get("sample"), r.get("edge"), r.get("beamtime"), scans,
                    r.get("field_T"), r.get("temp_K"), r.get("polar_deg")]
            for j, x in enumerate(vals):
                self.ds.setItem(i, j, _item(x))
            if r.get("exclude"):
                self.ds.item(i, 0).setToolTip("excluded: " + r["exclude"])

    def current_row(self):
        i = self.ds.currentRow()
        if i < 0 or self.ds.item(i, 0) is None:
            return None
        did = self.ds.item(i, 0).text()
        return next((r for r in self.session.rows() if r["id"] == did), None)

    def new_row(self, row=None):
        if not self.need_session():
            return
        dlg = RowDialog(row or dict(kind="XMCD"), self.session.beamtimes(), self)
        if dlg.exec():
            r = dlg.row()
            if not r["id"]:
                return QMessageBox.warning(self, "Dichroscope Studio", "id is required")
            try:
                self.session.save_row(r)
            except (ValueError, OSError) as e:
                return QMessageBox.warning(self, "Dichroscope Studio", str(e))
            self.fill_datasets()

    def edit_row(self):
        r = self.current_row()
        if r:
            self.new_row(r)

    def delete_row(self):
        r = self.current_row()
        if r and QMessageBox.question(self, "Dichroscope Studio", f"Remove {r['id']} from the index?") == \
                QMessageBox.StandardButton.Yes:
            self.session.delete_row(r["id"])
            self.fill_datasets()

    # ---------------------------------------------------------------- files
    def fill_files(self):
        if not self.need_session():
            return
        bt = self.bt.currentText()
        paths = self.session.files(bt)

        def work():
            return [self.session.file_info(p, bt) for p in paths]

        def done(infos):
            if isinstance(infos, Exception):
                return QMessageBox.warning(self, "Dichroscope Studio", str(infos))
            self.files.setRowCount(len(infos))
            for i, s in enumerate(infos):
                dets = s.get("detectors") or {}
                dtxt = " ".join(k + ("(empty)" if v.get("empty") else "") for k, v in dets.items())
                er = f"{_fmt(s.get('e_min'), 1)}-{_fmt(s.get('e_max'), 1)}" if s.get("e_min") is not None else ""
                for j, x in enumerate([s["file"], s.get("kind"), s.get("pol"), _fmt(s.get("field"), 3),
                                       _fmt(s.get("temp"), 1), _fmt(s.get("pitch"), 1), er, s.get("n"), dtxt]):
                    self.files.setItem(i, j, _item(x))
                if s.get("command"):
                    self.files.item(i, 0).setToolTip(s["command"])
            self.say(f"{bt}: {len(infos)} files in {self.session.project.raw_dir(bt)}")
        self.in_thread(work, done, label=f"reading {len(paths)} files ...")

    def selected_files(self):
        rows = sorted({i.row() for i in self.files.selectedIndexes()})
        return [self.files.item(r, 0).text() for r in rows]

    def _adhoc_row(self, dataset_id="preview"):
        files = self.selected_files()
        if not files:
            QMessageBox.information(self, "Dichroscope Studio", "Select files in the table first.")
            return None
        info = [self.session.file_info(os.path.join(self.session.project.raw_dir(self.bt.currentText()), f),
                                       self.bt.currentText()) for f in files]
        pols = {i.get("pol") for i in info}
        kind = "XMCD" if pols >= {"pc", "nc"} else "XMLD" if pols >= {"lh", "lv"} else "XAS"
        from ..inventory import guess_edge
        edge = guess_edge(info[0].get("e_min"), info[0].get("e_max"))
        return self.session.row_from_files(self.bt.currentText(), files, dataset_id,
                                           info[0].get("sample_name") or "", edge, kind)

    def preview_selection(self):
        r = self._adhoc_row()
        if r:
            self.process_row(r)

    def row_from_selection(self):
        r = self._adhoc_row(dataset_id="")
        if r:
            self.new_row(r)

    def auto_group(self):
        if not self.need_session():
            return
        bt = self.bt.currentText()
        sample, ok = QInputDialog.getText(self, "Auto-group", "sample name (empty: from the files):")
        if not ok:
            return
        rows = self.session.suggest(bt, sample.strip())
        txt = "\n".join(f"{r['id']}: {r['kind']} {r['edge']} {r['first_scan']}-{r['last_scan']} ({r['note']})"
                        for r in rows)
        if not rows:
            return QMessageBox.information(self, "Dichroscope Studio", "No groups of energy scans found.")
        if QMessageBox.question(self, "Auto-group", f"Add {len(rows)} datasets to the index?\n\n{txt[:3000]}") == \
                QMessageBox.StandardButton.Yes:
            have = {r["id"] for r in self.session.rows()}
            self.session.project.write_rows(self.session.rows() + [r for r in rows if r["id"] not in have])
            self.fill_datasets()

    # ---------------------------------------------------------------- processing
    def process_current(self, exclude=None):
        if not self.need_session():
            return
        r = self.current_row()
        if r is None:
            return QMessageBox.information(self, "Dichroscope Studio", "Select a dataset.")
        self.process_row(r, exclude)

    def _detector_changed(self, det):
        """Show the dataset on screen with the new detector at once (same scans, incl. a previewed selection)."""
        if not self.session:
            return
        self.session.detector = det
        r = self.result
        if r is None or not det or r.detector == det:
            return
        exclude = list(r.out.get("excluded") or []) if r.out is not None else None
        self.process_row(r.row, exclude)

    def process_row(self, row, exclude=None):
        det = self.det.currentText()
        self.in_thread(self.session.process, self.show_result, row, det, exclude,
                       label=f"processing {row['id']} ({det}) ...", job="process")

    def show_result(self, r):
        if isinstance(r, Exception):
            return
        self.result = r
        if r.error:
            self.say(f"[{r.row['id']}] {r.error}")
            self.tabs.setCurrentWidget(self.log)
            return
        if r.text:
            self.say(f"--- {r.row['id']} ({r.detector})\n{r.text}")
        if r.row.get("kind") == "HYST":
            if r.hyst_fig is not None:
                self.hy_panel.set_figure(r.hyst_fig)
            self.tabs.setCurrentWidget(self.hy_panel)
            self._fill_scans(r)
            return
        self._show_spectra(r)
        w = QWidget()
        v = QVBoxLayout(w)
        for fig in r.step_figs:
            v.addWidget(FigurePanel(fig, min_height=int(fig.get_figheight() * 90)))
        self.steps_area.setWidget(w)
        if r.qc_fig is not None:
            self.qc_panel.set_figure(r.qc_fig)
        if r.sumrule_fig is not None:
            self.sr_panel.set_figure(r.sumrule_fig)
        self._fill_scans(r)
        res, row = r.out["res"], r.out["row"]
        msg = (f"{row['id']} ({r.detector}): {row['n_scans']} scans, norm {res['norm_mode']}, "
               f"B {_fmt(res['meta']['field'])} T, T {_fmt(res['meta']['temp'], 1)} K")
        if row.get("ratio") is not None:
            msg += f", m_orb/m_spin,eff = {row['ratio']:+.3f} +- {row.get('ratio_err', 0):.3f}"
        if res["flags"]:
            msg += f"  |  {len(res['flags'])} QC flag(s), see Log"
            self.say("QC: " + "\n    ".join(res["flags"]))
        self.statusBar().showMessage(msg)

    def _show_spectra(self, r):
        while self.curve_box.count():
            w = self.curve_box.takeAt(0).widget()
            if w:
                w.deleteLater()
        cur = self.session.spectra_columns(r)
        self._curves, self._checks = cur, {}
        for k, name in enumerate(cur):
            cb = QCheckBox(name)
            cb.setChecked(k < 2 or "XMCD mu" in name or "XLD" in name or name == "XAS")
            cb.stateChanged.connect(lambda _=0: self._draw_spectra())
            self.curve_box.addWidget(cb)
            self._checks[name] = cb
        self.curve_box.addStretch(1)
        self._draw_spectra()

    def _draw_spectra(self):
        fig = Figure(figsize=(8, 6))
        ax, ax2 = fig.subplots(2, 1, sharex=True, gridspec_kw=dict(height_ratios=[2, 1], hspace=0.06))
        k = 0
        for name, (E, y, e) in self._curves.items():
            if not self._checks[name].isChecked():
                continue
            a = ax2 if ("XMCD" in name or "XLD" in name) else ax
            c = COLORS[k % len(COLORS)]
            a.plot(E, y, lw=1.3, color=c, label=name)
            if e is not None:
                a.fill_between(E, y - e, y + e, color=c, alpha=0.2, lw=0)
            k += 1
        ax2.axhline(0, color="0.6", lw=0.6)
        res = self.result.out["res"]
        for w in (res["pre"], res["post"]):
            ax.axvspan(*w, color="#c3c2b7", alpha=0.25, lw=0)
        ax.set_ylabel("normalised intensity")
        ax2.set_ylabel("dichroism")
        ax2.set_xlabel("photon energy (eV)")
        for a in (ax, ax2):
            a.spines[["top", "right"]].set_visible(False)
            if any(not ln.get_label().startswith("_") for ln in a.lines):    # the zero line has no label
                a.legend(frameon=False, fontsize=8)
        ax.set_title(f"{self.result.row['id']} ({self.result.detector})", fontsize=10)
        self.spectra.set_figure(fig)

    def _fill_scans(self, r):
        excl = set(x for x in (r.row.get("exclude") or "").split(";") if x)
        if r.out is not None:
            excl |= set(r.out.get("excluded") or [])
        self.scans.setRowCount(len(r.scans))
        for i, (f, pol, g, pe, rr, st) in enumerate(r.scans):
            cb = QTableWidgetItem()
            cb.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
            cb.setCheckState(Qt.CheckState.Unchecked if (f in excl or st == "EXCLUDED") else Qt.CheckState.Checked)
            cb.setToolTip(st)
            self.scans.setItem(i, 0, cb)
            for j, x in enumerate([f, pol, _fmt(g, 3), _fmt(pe, 3), _fmt(rr, 2)]):
                it = _item(x)
                if j == 4 and isinstance(rr, float) and np.isfinite(rr) and rr > 3:
                    it.setForeground(Qt.GlobalColor.red)
                self.scans.setItem(i, j + 1, it)

    def unticked(self):
        return [self.scans.item(i, 1).text() for i in range(self.scans.rowCount())
                if self.scans.item(i, 0).checkState() != Qt.CheckState.Checked]

    def save_exclusions(self):
        if not self.result or self.result.row.get("id") in ("", "preview"):
            return QMessageBox.information(self, "Dichroscope Studio", "Process a dataset of the index first.")
        note, ok = QInputDialog.getText(self, "Exclusions", "reason (appended to the note):")
        if not ok:
            return
        ex = self.session.save_exclusions(self.result.row["id"], self.unticked(), note.strip() or None)
        self.say(f"{self.result.row['id']}: exclude = {ex or '(none)'}")
        self.fill_datasets()

    def write_outputs(self):
        if not self.result or self.result.out is None:
            return
        try:
            p = self.session.write_outputs(self.result)
        except (ValueError, OSError) as e:          # e.g. an id that is not a valid file name
            return QMessageBox.warning(self, "Dichroscope Studio", str(e))
        self.say(f"written {p} (+ QC / sum-rule figures)")

    def export_target(self):
        if not self.result or self.result.out is None:
            return
        try:
            info = self.session.export_target(self.result)
        except (ValueError, OSError) as e:
            return QMessageBox.warning(self, "Dichroscope Studio", str(e))
        self.say(f"fit target -> {info['file']}  ({info['recommended_use']})")

    # ---------------------------------------------------------------- curves to CSV
    def shown_curves(self):
        """The ticked curves of the Spectra tab: {label: (E, y, err)}."""
        if not self.result or self.result.out is None or not getattr(self, "_curves", None):
            return {}
        return {k: v for k, v in self._curves.items() if self._checks[k].isChecked()}

    def save_curves(self, path):
        """Write the ticked curves (and their errors) as CSV: E_eV, <curve>, <curve>_err, ..."""
        cur = self.shown_curves()
        if not cur:
            raise ValueError("no curves ticked")
        E = next(iter(cur.values()))[0]
        cols, data = ["E_eV"], [E]
        names = {"XAS (PC+NC)/2": "XAS", "XAS (LH+LV)/2": "XAS", "XMCD mu+ - mu-": "XMCD",
                 "XMCD (baseline corr.)": "XMCD_blc", "XLD LV - LH": "XLD"}
        for name, (_, y, e) in cur.items():
            key = names.get(name) or "".join(c if c.isalnum() else "_" for c in name).strip("_")
            cols.append(key)
            data.append(y)
            if e is not None:
                cols.append(key + "_err")
                data.append(e)
        r, res = self.result, self.result.out["res"]
        hdr = [f"dataset: {r.row['id']}   detector: {r.detector}   sample: {r.row.get('sample')}   "
               f"edge: {r.row.get('edge')}   kind: {res['kind']}",
               f"normalisation: {res['norm_mode']}; excluded scans: {', '.join(r.out.get('excluded') or []) or '-'}",
               "errors: scan-to-scan standard error of the mean (NaN with one scan per polarisation)",
               ",".join(cols)]
        np.savetxt(path, np.column_stack(data), delimiter=",", fmt="%.6g", header="\n".join(hdr), comments="# ",
                   encoding="utf-8")
        return path

    def ask_save_curves(self):
        if not self.shown_curves():
            return QMessageBox.information(self, "Dichroscope Studio", "Process a dataset and tick the curves to save.")
        r = self.result
        start = os.path.join(self.session.project.processed_dir(r.detector) if self.session else "",
                             f"{r.row['id']}_{r.detector}_curves.csv")
        path, _ = QFileDialog.getSaveFileName(self, "Save shown curves", start, "CSV (*.csv)")
        if path:
            try:
                self.say(f"curves -> {self.save_curves(path)}")
            except (OSError, ValueError) as e:
                QMessageBox.warning(self, "Dichroscope Studio", str(e))

    # ---------------------------------------------------------------- compare
    def add_to_compare(self):
        r = self.result
        if not r or r.out is None:
            return QMessageBox.information(self, "Dichroscope Studio", "Process an XMCD, XMLD or XAS dataset first.")
        res = r.out["res"]
        if res["kind"] == "XMCD":
            dich, dlab = res["xmcd_blc"], "XMCD μ+ − μ−"
        elif res["kind"] == "XMLD":
            dich, dlab = res["xmld"], "XLD LV − LH"
        else:
            dich, dlab = None, ""
        label = f"{r.row['id']} ({r.detector})" + (" [preview]" if r.out.get("excluded") and
                                                   r.out["excluded"] != [x for x in (r.row.get("exclude") or "")
                                                                         .split(";") if x] else "")
        self._compare = [c for c in self._compare if c["label"] != label]
        self._compare.append(dict(label=label, E=res["E"], xas=res["xas"], dich=dich, dich_label=dlab,
                                  kind=res["kind"], edge=r.row.get("edge"), steps=res.get("steps")))
        self._fill_compare()
        self.tabs.setCurrentIndex(self.tabs.indexOf(self.cmp_panel.parentWidget()))

    def remove_compare(self):
        rows = sorted({i.row() for i in self.cmp_list.selectedIndexes()}, reverse=True)
        for i in rows:
            del self._compare[i]
        self._fill_compare()

    def clear_compare(self):
        self._compare = []
        self._fill_compare()

    def _fill_compare(self):
        self.cmp_list.blockSignals(True)
        self.cmp_list.clear()
        for c in self._compare:
            it = QListWidgetItem(c["label"])
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Checked)
            self.cmp_list.addItem(it)
        self.cmp_list.blockSignals(False)
        self._draw_compare()

    def compared(self):
        """Entries ticked in the Compare list."""
        return [c for i, c in enumerate(self._compare)
                if self.cmp_list.item(i) is not None and self.cmp_list.item(i).checkState() == Qt.CheckState.Checked]

    def _draw_compare(self):
        fig = Figure(figsize=(8, 6))
        ax, ax2 = fig.subplots(2, 1, sharex=True, gridspec_kw=dict(height_ratios=[1.4, 1], hspace=0.06))
        scale = self.cmp_scale.isChecked()
        edges = set()
        for k, c in enumerate(self.compared()):
            col = COLORS[k % len(COLORS)]
            edges.add(c["edge"])
            ax.plot(c["E"], c["xas"], lw=1.2, color=col, label=c["label"])
            if c["dich"] is not None:
                y = c["dich"]
                if scale:
                    l3 = c["steps"][0] if c.get("steps") else c["E"][np.nanargmax(np.abs(y))]
                    m = np.abs(c["E"] - l3) < 3.0
                    ext = np.nanmax(np.abs(y[m])) if m.any() else np.nanmax(np.abs(y))
                    y = y / ext if ext else y
                ax2.plot(c["E"], y, lw=1.2, color=col, label=c["dich_label"] if k == 0 else None)
        ax2.axhline(0, color="0.6", lw=0.6)
        ax.set_ylabel("normalised XAS")
        ax2.set_ylabel("dichroism" + (" / |L3 extremum|" if scale else ""))
        ax2.set_xlabel("photon energy (eV)")
        for a in (ax, ax2):
            a.spines[["top", "right"]].set_visible(False)
        if ax.lines:
            ax.legend(frameon=False, fontsize=7)
        if len(edges) > 1:
            ax.set_title(f"different edges in one plot: {', '.join(sorted(str(e) for e in edges))}", fontsize=9,
                         color="#b3261e")
        self.cmp_panel.set_figure(fig)

    # ---------------------------------------------------------------- batch
    def _batch(self, fn, label, *args, total=0, **kwargs):
        if not self.need_session():
            return
        self.tabs.setCurrentWidget(self.log)
        logger = _ThreadLog()
        logger.line.connect(self.say)
        logger.step.connect(self._batch_step)
        logger.started.connect(self._batch_started)    # bound methods: delivered in the GUI thread
        logger.total = total
        self._logger = logger                          # Cancel applies to the batch requested last

        def done(res):
            self.progress.hide()
            self.cancel_btn.hide()
            if isinstance(res, BatchCancelled):
                self.say(f"{label}: cancelled after {logger.n} dataset(s) - summary files of this run not written")
            elif isinstance(res, Exception):
                self.say(f"{label}: failed ({res})")
            else:
                self.say(f"{label}: done")
        self.in_thread(_run_logged, done, logger, fn, *args, log=logger.emit_line, label=label, **kwargs)

    def _batch_started(self):
        """The batch really starts (it may have waited in the queue): show progress and Cancel for it."""
        logger = self.sender()
        self._logger = logger
        self.progress.setRange(0, max(getattr(logger, "total", 0), 1))
        self.progress.setValue(0)
        self.progress.show()
        self.cancel_btn.setEnabled(True)
        self.cancel_btn.show()

    def _batch_step(self, n):
        if self.progress.isVisible():
            self.progress.setValue(min(n, self.progress.maximum()))

    def cancel_batch(self):
        if getattr(self, "_logger", None) is not None:
            self._logger.cancelled = True
            self.cancel_btn.setEnabled(False)
            self.statusBar().showMessage("cancelling after the current dataset ...")

    def _n_rows(self, kinds):
        return sum(1 for r in self.session.rows() if r.get("kind") in kinds)

    def run_all(self):
        from ..pipeline import run_project
        self._batch(run_project, "run all", self.session.project, self.det.currentText(),
                    total=self._n_rows(("XMCD", "XMLD", "XAS")) if self.session else 0)

    def run_hyst_all(self):
        from ..hystrun import run_project
        self._batch(run_project, "hysteresis", self.session.project, self.det.currentText(),
                    total=self._n_rows(("HYST",)) if self.session else 0)

    def export_all(self):
        from ..export import export_project
        dets = tuple(d for d in self.session.detectors())
        self._batch(export_project, "export fit targets", self.session.project, dets,
                    total=self._n_rows(("XMCD", "XMLD", "XAS")) * len(dets) if self.session else 0)


def _run_logged(logger, fn, *args, **kwargs):
    logger.started.emit()
    return fn(*args, **kwargs)


class _ThreadLog(QObject):
    """Log callback of a batch run in the worker thread: forwards the lines to the GUI, counts finished datasets
    (lines starting with [ok] / [FAIL] / [skip] / [bad]) and raises BatchCancelled after Cancel."""
    line = pyqtSignal(str)
    step = pyqtSignal(int)
    started = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.cancelled = False
        self.n = 0
        self._ids = set()

    def emit_line(self, *parts):
        text = " ".join(str(p) for p in parts)
        self.line.emit(text)
        s = text.lstrip()
        if s.startswith(("[ok]", "[FAIL]", "[skip]", "[bad]")):
            words = s.split()
            key = " ".join(words[1:3]) if len(words) > 2 else s     # one count per dataset (x detector)
            if key not in self._ids:
                self._ids.add(key)
                self.n += 1
                self.step.emit(self.n)
            if self.cancelled:
                raise BatchCancelled()


def run(project=None):
    app = QApplication.instance() or QApplication(sys.argv)
    w = MainWindow(project)
    w.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(run(sys.argv[1] if len(sys.argv) > 1 else None))
