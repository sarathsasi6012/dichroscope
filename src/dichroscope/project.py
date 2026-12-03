"""A measurement project: raw-data folders, the dataset index (datasets.csv) and the output folders.

project.toml (created by ``dichroscope init``):

    [project]
    name = "MI2_rGO"
    beamline = "i10"               # built-in name or path to a beamline .toml
    index = "datasets.csv"

    [output]
    processed = "processed"        # <processed>/<detector>/<id>.txt + summary.csv
    figures = "figures"            # <figures>/qc/<detector>/<id>.png, <figures>/sumrules/<id>.png
    targets = "processed/fit_targets"

    [beamtimes.BT1]
    raw = "raw/BT1"
    pattern = "i10-{scan:d}.nxs"   # scan number -> file name

datasets.csv: one row per dataset (a group of scans averaged together)
    id, beamtime, sample, edge, kind (XMCD | XMLD | XAS | HYST | SKIP), first_scan, last_scan,
    field_T, temp_K, polar_deg, exclude (';'-separated file names), note
    optional: files (';'-separated file names or glob patterns; replaces first_scan/last_scan)

A folder with the XMCD_paper layout (03_analysis/datasets.csv, 01_raw/BT1_mm33279_14T, ...) is opened as
a 'legacy' project with the original output folders, so old scripts keep working unchanged.
"""
from __future__ import annotations

import csv
import glob
import os
import warnings
from dataclasses import dataclass, field

from .config import _read_toml, load_beamline

INDEX_COLUMNS = ["id", "beamtime", "sample", "edge", "kind", "first_scan", "last_scan", "field_T", "temp_K",
                 "polar_deg", "exclude", "note", "files"]
LEGACY_RAW = {"BT1": os.path.join("01_raw", "BT1_mm33279_14T"),
              "BT2": os.path.join("01_raw", "BT2_mm41464_1p5T")}
LEGACY_PATTERN = {"BT1": "i10-{scan:d}.nxs", "BT2": "i10-1-{scan:d}.nxs"}


@dataclass
class Project:
    root: str
    index: str
    beamline: object = None
    name: str = ""
    beamtimes: dict = field(default_factory=dict)
    processed: str = ""
    figures: str = ""
    targets: str = ""
    legacy: bool = False

    # ----------------------------------------------------------------------------- construction
    @classmethod
    def open(cls, path):
        """path: a project folder (project.toml or the XMCD_paper layout), a project.toml, or a datasets.csv."""
        path = os.path.abspath(path)
        if os.path.isfile(path) and path.endswith(".toml"):
            return cls._from_toml(path)
        if os.path.isfile(path) and path.endswith(".csv"):
            return cls.from_index(path)
        if os.path.isfile(os.path.join(path, "project.toml")):
            return cls._from_toml(os.path.join(path, "project.toml"))
        if os.path.isfile(os.path.join(path, "03_analysis", "datasets.csv")) or os.path.isdir(
                os.path.join(path, "03_analysis")):
            return cls.legacy_layout(path)
        raise FileNotFoundError(f"{path}: no project.toml (run 'dichroscope init {path}') and no XMCD_paper layout")

    @classmethod
    def _from_toml(cls, path):
        d = _read_toml(path)
        root = os.path.dirname(os.path.abspath(path))
        pj, out = d.get("project", {}), d.get("output", {})
        ab = lambda p: p if os.path.isabs(p) else os.path.join(root, p)
        bl = pj.get("beamline", "i10")
        if isinstance(bl, str) and bl.endswith(".toml"):
            bl = ab(bl)
        if d.get("edges"):
            from .edges import update_edges
            update_edges(d["edges"])
        bts = {}
        for name, b in d.get("beamtimes", {}).items():
            bts[name] = dict(b, raw=ab(b.get("raw", ".")))
        return cls(root=root, index=ab(pj.get("index", "datasets.csv")), beamline=load_beamline(bl),
                   name=pj.get("name", os.path.basename(root)), beamtimes=bts,
                   processed=ab(out.get("processed", "processed")), figures=ab(out.get("figures", "figures")),
                   targets=ab(out.get("targets", os.path.join("processed", "fit_targets"))))

    @classmethod
    def legacy_layout(cls, root, index=None, out_base=None):
        root = os.path.abspath(root)
        bts = {k: dict(raw=os.path.join(root, v), pattern=LEGACY_PATTERN[k]) for k, v in LEGACY_RAW.items()}
        p = cls(root=root, index=os.path.abspath(index) if index else os.path.join(root, "03_analysis", "datasets.csv"),
                beamline=load_beamline("i10"), name=os.path.basename(root), beamtimes=bts, legacy=True,
                processed=os.path.join(root, "04_processed", "v2"), figures=os.path.join(root, "07_figures"),
                targets=os.path.join(root, "04_processed", "quanty_targets"))
        if out_base:
            p.processed = os.path.join(out_base, "processed")
            p.figures = os.path.abspath(out_base)
        p._out_base = out_base
        return p

    @classmethod
    def from_index(cls, csv_path, raw=None, beamline="i10", out=None):
        """A project from a bare datasets.csv: raw files next to it (or in ``raw``), outputs in ``out``."""
        d = os.path.dirname(os.path.abspath(csv_path))
        raw = os.path.abspath(raw or d)
        old = os.path.join(d, "xmcdtools_output")        # output folder of the old name is reused
        out = os.path.abspath(out or (old if os.path.isdir(old) else os.path.join(d, "dichroscope_output")))
        return cls(root=d, index=os.path.abspath(csv_path), beamline=load_beamline(beamline), name=os.path.basename(d),
                   beamtimes={"*": dict(raw=raw)}, processed=os.path.join(out, "processed"),
                   figures=os.path.join(out, "figures"), targets=os.path.join(out, "fit_targets"))

    # ----------------------------------------------------------------------------- folders
    def processed_dir(self, detector):
        return os.path.join(self.processed, detector)

    def qc_dir(self, detector):
        if self.legacy and getattr(self, "_out_base", None):
            return os.path.join(self._out_base, "qc", detector)
        return os.path.join(self.figures, "qc", detector)

    def sumrules_dir(self):
        return os.path.join(self.figures, "sumrules")

    def hyst_dir(self, detector="TEY"):
        return os.path.join(self.processed, "hyst", detector)

    def beamtime(self, name):
        if name in self.beamtimes:
            return self.beamtimes[name]
        if "*" in self.beamtimes:
            return self.beamtimes["*"]
        raise KeyError(f"beamtime '{name}' not in project (have {list(self.beamtimes)})")

    def raw_dir(self, beamtime):
        return self.beamtime(beamtime)["raw"]

    def beamline_for(self, beamtime):
        b = self.beamtime(beamtime)
        return load_beamline(b["beamline"]) if b.get("beamline") else self.beamline

    # ----------------------------------------------------------------------------- dataset index
    def _read_index(self):
        """(header, rows) of datasets.csv. Accepts UTF-8 (with or without BOM) and, as saved by Excel,
        cp1252 and ';' as delimiter. Cells beyond the header are dropped with a warning."""
        if not os.path.exists(self.index):
            return [], []
        try:
            with open(self.index, newline="", encoding="utf-8-sig") as f:
                text = f.read()
        except UnicodeDecodeError:
            with open(self.index, newline="", encoding="cp1252") as f:
                text = f.read()
        first = text.split("\n", 1)[0]
        delim = ";" if ("id" not in [c.strip() for c in first.split(",")] and
                        "id" in [c.strip() for c in first.split(";")]) else ","
        reader = csv.DictReader(text.splitlines(), delimiter=delim)
        rows = []
        for r in reader:
            extra = r.pop(None, None)
            if extra and any(str(x).strip() for x in extra):
                warnings.warn(f"{os.path.basename(self.index)}, dataset {r.get('id')!r}: "
                              f"{len(extra)} cell(s) beyond the header ignored: {extra}")
            rows.append({k: ("" if v is None else v) for k, v in r.items()})
        bad = [r.get("id") for r in rows if r.get("id") and (set(r["id"]) & _BAD_ID or r["id"] != r["id"].strip())]
        if bad:
            warnings.warn(f"{os.path.basename(self.index)}: dataset id(s) {bad} contain characters not allowed in "
                          f"file names ({' '.join(sorted(_BAD_ID))}); writing their outputs will fail - rename them")
        return list(reader.fieldnames or []), rows

    def rows(self):
        return self._read_index()[1]

    def get_row(self, dataset_id):
        for r in self.rows():
            if r["id"] == dataset_id:
                return r
        raise KeyError(f"{dataset_id} not in {os.path.basename(self.index)}")

    def write_rows(self, rows):
        """Write the index. Columns keep their order in the existing file (custom columns are kept, also
        when ``rows`` is empty); the file is replaced in one step, so a crash cannot leave half a file."""
        fields = [k for k in self._read_index()[0] if k]
        for r in rows:
            fields += [k for k in r if k is not None and k not in fields]
        for k in INDEX_COLUMNS[:12]:
            if k not in fields:
                fields.append(k)
        os.makedirs(os.path.dirname(self.index) or ".", exist_ok=True)
        tmp = self.index + ".tmp"
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows([{k: v for k, v in r.items() if k is not None} for r in rows])
        os.replace(tmp, self.index)

    def upsert_row(self, row):
        check_id(row.get("id", ""))
        rows = self.rows()
        for i, r in enumerate(rows):
            if r["id"] == row["id"]:
                rows[i] = {**r, **row}
                break
        else:
            rows.append(row)
        self.write_rows(rows)

    def set_exclude(self, dataset_id, files, note=None):
        rows, hit = self.rows(), False
        for r in rows:
            if r["id"] == dataset_id:
                r["exclude"] = ";".join(files)
                if note:
                    r["note"] = (r.get("note") or "").rstrip() + ("; " if r.get("note") else "") + note
                hit = True
        if not hit:
            raise KeyError(f"{dataset_id} not in {os.path.basename(self.index)}")
        self.write_rows(rows)
        return ";".join(files)

    def scan_paths(self, row):
        """Raw files of one dataset: the 'files' column (names / globs) if given, else first_scan..last_scan."""
        raw = self.raw_dir(row.get("beamtime", "*"))
        files = [x.strip() for x in (row.get("files") or "").split(";") if x.strip()]
        if files:
            out = []
            for f in files:
                p = f if os.path.isabs(f) else os.path.join(raw, f)
                # escape the folder part: a raw folder like "raw [2024]" must not act as a glob pattern
                pat = f if os.path.isabs(f) else os.path.join(glob.escape(raw), f)
                hits = sorted(glob.glob(pat)) if any(c in f for c in "*?[") else ([p] if os.path.exists(p) else [])
                out += [h for h in hits if h not in out]
            return out
        bt = self.beamtime(row.get("beamtime", "*"))
        pattern = bt.get("pattern") or self.beamline_for(row.get("beamtime", "*")).get("files", "pattern")
        try:            # "100.0" after Excel reformatting is accepted
            first, last = int(float(row["first_scan"])), int(float(row["last_scan"]))
        except (TypeError, ValueError, KeyError):
            raise ValueError(f"{row.get('id')}: first_scan/last_scan not numbers "
                             f"({row.get('first_scan')!r}, {row.get('last_scan')!r}) and no 'files' column") from None
        paths = [os.path.join(raw, pattern.format(scan=n)) for n in range(first, last + 1)]
        return [p for p in paths if os.path.exists(p)]


_BAD_ID = set('<>:"/\\|?*;')


def check_id(dataset_id):
    """Dataset ids become file names (processed/<detector>/<id>.txt, fit targets): reject characters that
    Windows cannot store in a file name (':' would even write into a hidden NTFS stream)."""
    s = str(dataset_id or "")
    bad = sorted(set(s) & _BAD_ID)
    if not s.strip() or bad or s != s.strip() or s.endswith("."):
        raise ValueError(f"invalid dataset id {s!r}: must be non-empty, without leading/trailing spaces or "
                         f"a final '.', and without the characters {' '.join(sorted(_BAD_ID))}"
                         + (f" (found {' '.join(bad)})" if bad else ""))
    return s


def safe_name(s, default="sample"):
    """A file/folder-name-safe version of a free-text label (sample names used as export folders)."""
    out = "".join("_" if c in _BAD_ID else c for c in str(s or "")).strip().rstrip(".")
    return out or default


def as_project(root, index=None, out_base=None):
    """Project, project folder, project.toml, datasets.csv or XMCD_paper-layout folder -> Project.
    index / out_base override the index file and the output folders."""
    if isinstance(root, Project):
        if not index and not out_base:
            return root
        p = Project(**{k: getattr(root, k) for k in Project.__dataclass_fields__})
        p.__dict__.update({k: v for k, v in root.__dict__.items() if k.startswith("_")})
    elif (index or out_base) and not os.path.isfile(os.path.join(str(root), "project.toml")) \
            and os.path.isdir(str(root)) and not str(root).endswith((".toml", ".csv")):
        return Project.legacy_layout(root, index=index, out_base=out_base)
    else:
        p = Project.open(root)
    if index:
        p.index = os.path.abspath(index)
    if out_base:
        if p.legacy:
            p._out_base = out_base
        p.processed = os.path.join(out_base, "processed")
        p.figures = os.path.abspath(out_base)
    return p


def _toml_str(s):
    """A TOML basic string (JSON string escaping is valid TOML), e.g. for Windows paths."""
    import json
    return json.dumps(str(s), ensure_ascii=False)


PROJECT_TOML = """# dichroscope project file (paths relative to this folder)
[project]
name = "{name}"
beamline = "{beamline}"          # built-in: {builtins}; or a path to your own beamline .toml
index = "datasets.csv"

[output]
processed = "processed"
figures = "figures"
targets = "processed/fit_targets"

# one table per beamtime / raw-data folder; 'pattern' turns a scan number into a file name
[beamtimes.BT1]
raw = "raw/BT1"
pattern = "i10-{{scan:d}}.nxs"
"""


def init_project(folder, name=None, beamline="i10", raw=None, pattern=None):
    """Create project.toml, an empty datasets.csv, raw/ and a notebook template in ``folder``."""
    from .config import builtin_names
    folder = os.path.abspath(folder)
    os.makedirs(folder, exist_ok=True)
    toml_path = os.path.join(folder, "project.toml")
    if not os.path.exists(toml_path):
        txt = PROJECT_TOML.format(name="@@NAME@@", beamline="@@BEAMLINE@@", builtins=", ".join(builtin_names()))
        txt = txt.replace('"@@NAME@@"', _toml_str(name or os.path.basename(folder)))
        txt = txt.replace('"@@BEAMLINE@@"', _toml_str(str(beamline).replace(os.sep, "/")))
        if raw:
            txt = txt.replace('raw = "raw/BT1"', f'raw = {_toml_str(raw.replace(os.sep, "/"))}')
        if pattern:
            txt = txt.replace('pattern = "i10-{scan:d}.nxs"', f'pattern = {_toml_str(pattern)}')
        with open(toml_path, "w", encoding="utf-8") as f:
            f.write(txt)
    if not raw:
        os.makedirs(os.path.join(folder, "raw", "BT1"), exist_ok=True)
    idx = os.path.join(folder, "datasets.csv")
    if not os.path.exists(idx):
        with open(idx, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(INDEX_COLUMNS)
    from .templates import write_templates
    write_templates(folder)
    return Project.open(folder)
