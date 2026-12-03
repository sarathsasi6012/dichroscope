"""Qt-free logic of the desktop application (tested without a display).

Everything the GUI shows is produced here with the same functions as the batch run and the notebooks
(pipeline.run_dataset, steps.figures, sumrule_plot.plot, output.qc_plot, hysteresis.analyse_files)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

from .. import io, output, pipeline, steps, sumrule_plot
from ..inventory import suggest_datasets
from ..project import Project, as_project


@dataclass
class DatasetResult:
    row: dict
    detector: str
    out: dict = None                    # pipeline.run_dataset result
    step_figs: list = field(default_factory=list)
    text: str = ""
    qc_fig: object = None
    sumrule_fig: object = None
    scans: list = field(default_factory=list)      # (file, pol, gain, post-edge, rms/med, status)
    loops: list = None                  # hysteresis
    hyst_fig: object = None
    error: str = ""


class Session:
    """One open project (or one data folder opened as a project)."""

    def __init__(self, project):
        self.project = as_project(project) if not isinstance(project, Project) else project
        self.detector = "TEY"
        self._info_cache = {}

    # ------------------------------------------------------------------ project data
    @property
    def beamline(self):
        return self.project.beamline

    def detectors(self):
        return self.beamline.detectors()

    def rows(self):
        return self.project.rows()

    def beamtimes(self):
        return list(self.project.beamtimes)

    def files(self, beamtime):
        raw = self.project.raw_dir(beamtime)
        return io.list_files(raw) if os.path.isdir(raw) else []

    def file_info(self, path, beamtime=None):
        st = os.stat(path)
        key = (path, st.st_mtime)
        if key not in self._info_cache:
            bl = self.project.beamline_for(beamtime) if beamtime else self.beamline
            self._info_cache[key] = io.scan_info(path, beamline=bl)
        return self._info_cache[key]

    def suggest(self, beamtime, sample=""):
        infos = [self.file_info(p, beamtime) for p in self.files(beamtime)]
        return suggest_datasets(infos, beamtime, sample)

    def row_from_files(self, beamtime, files, dataset_id, sample, edge, kind, note=""):
        """A dataset row from a list of file names (stored in the optional 'files' column)."""
        infos = [self.file_info(os.path.join(self.project.raw_dir(beamtime), f), beamtime) for f in files]
        mean = lambda k: (np.mean([i[k] for i in infos if isinstance(i.get(k), (int, float))])
                          if any(isinstance(i.get(k), (int, float)) for i in infos) else None)
        f = lambda v, d: "" if v is None else f"{v:.{d}f}"
        return dict(id=dataset_id, beamtime=beamtime, sample=sample, edge=edge, kind=kind, first_scan="",
                    last_scan="", field_T=f(mean("field"), 3), temp_K=f(mean("temp"), 1),
                    polar_deg=f(mean("pitch"), 1), exclude="", note=note, files=";".join(files))

    def save_row(self, row):
        self.project.upsert_row(row)

    def delete_row(self, dataset_id):
        self.project.write_rows([r for r in self.rows() if r["id"] != dataset_id])

    def save_exclusions(self, dataset_id, files, note=None):
        return self.project.set_exclude(dataset_id, list(files), note)

    # ------------------------------------------------------------------ processing
    def process(self, row, detector=None, exclude=None):
        """Full processing of one dataset with every figure. exclude=None: the exclusions of the index."""
        det = detector or self.detector
        r = DatasetResult(row=dict(row), detector=det)
        try:
            if row.get("kind") == "HYST":
                return self._hyst(r)
            out, figs, text = steps.figures(dict(row), det, exclude=exclude, project=self.project)
            r.out, r.step_figs, r.text = out, figs, text
            used = [f for v in (out["res"].get("files") or {}).values() for f in v]
            r.qc_fig = output.qc_plot(out["res"], out["scans"], None,
                                      title=f"{row['id']}  ({row.get('sample')}, {det})\n"
                                            f"scans {output.scan_label(used)}")
            if out.get("sumrules"):
                res = out["res"]
                r.sumrule_fig = sumrule_plot.plot(out["sumrules"], None, title=f"{row['id']} ({det})",
                                                  norm_mode=res["norm_mode"], row=out["row"])
            r.scans = steps.scan_rows(out)
        except Exception as e:                       # shown in the GUI, never crashes it
            import traceback
            r.error = f"{type(e).__name__}: {e}\n\n{traceback.format_exc()}"
        return r

    def _hyst(self, r):
        from .. import hysteresis as hy
        proj, row = self.project, r.row
        bl = proj.beamline_for(row.get("beamtime", "*"))
        excl = set(pipeline.index_exclusions(row))
        recs, bad = [], []
        for p in proj.scan_paths(row):
            if os.path.basename(p) in excl:
                continue
            try:
                recs.append(hy.read_fixed(p, r.detector, beamline=bl))
            except Exception as e:
                bad.append(f"{os.path.basename(p)}: {e}")
        if not recs:
            r.error = "no readable field sweeps\n" + "\n".join(bad)
            return r
        r.loops = hy.analyse_files(recs)
        if r.loops:
            r.hyst_fig = hy.plot_loops(r.loops, None, title=f"{row['id']} ({row.get('sample')}, {r.detector})")
            r.text = "\n".join("; ".join(hy.metrics_text(lp["metrics"])) for lp in r.loops)
        if bad:
            r.text += "\nnot read: " + "; ".join(bad)
        r.scans = [(x["file"], x["pol"] if isinstance(x["pol"], str) else "/".join(x["pol"]), np.nan, np.nan,
                    np.nan, x["kind"]) for x in recs]
        return r

    def write_outputs(self, result):
        if result.out is None:
            raise ValueError("nothing to write")
        return pipeline.write_outputs(result.out, self.project, result.detector)

    def export_target(self, result, out_dir=None):
        from ..export import write_target
        row, res = result.row, result.out["res"]
        from ..project import safe_name
        d = out_dir or os.path.join(self.project.targets, safe_name(row.get("sample")), result.detector)
        return write_target(row, result.detector, res, d,
                            beamline=self.project.beamline_for(row.get("beamtime", "*")))

    def spectra_columns(self, result):
        """Averaged curves for the interactive spectra view: {label: (E, y, err)}."""
        res = result.out["res"]
        E = res["E"]
        cur = {}
        if res["kind"] == "XMCD":
            cur["PC"] = (E, res["pc"], None)
            cur["NC"] = (E, res["nc"], None)
            cur["XAS (PC+NC)/2"] = (E, res["xas"], res["xas_err"])
            cur["XMCD mu+ - mu-"] = (E, res["xmcd"], res["xmcd_err"])
            cur["XMCD (baseline corr.)"] = (E, res["xmcd_blc"], res["xmcd_err"])
        elif res["kind"] == "XMLD":
            cur["LH"] = (E, res["lh"], None)
            cur["LV"] = (E, res["lv"], None)
            cur["XAS (LH+LV)/2"] = (E, res["xas"], None)
            cur["XLD LV - LH"] = (E, res["xmld"], res["xmld_err"])
        else:
            cur["XAS"] = (E, res["xas"], res["xas_err"])
        return cur


def open_session(path):
    """A project folder, a project.toml, a datasets.csv or an XMCD_paper-layout folder."""
    return Session(Project.open(path))
