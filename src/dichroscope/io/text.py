"""Generic column-text reader: an example parser for data from other beamlines or exported spectra.

File layout (one spectrum per file):

    # pol: pc                 <- metadata lines "# key: value" (pol, field, temp, pitch, sample_name)
    # field: 1.5
    # temp: 20
    energy  I0  TEY  TFY      <- one header line with the column names (tab, comma or whitespace separated)
    700.0   1.02  0.53  0.11
    ...

Column names are matched case-insensitively against the detector names of the beamline configuration and
these defaults: energy = energy|E|E_eV|photon_energy, I0 = I0|i0|mon|monitor. A column named 'mu' is used
as an already normalised signal (I0 = 1). Detector aliases of the configuration (FY -> TFY, ...) apply.
"""
from __future__ import annotations

import os
import re

import numpy as np

from ..config import load_beamline

ENERGY = ("energy", "e", "e_ev", "photon_energy", "energy_ev")
MONITOR = ("i0", "mon", "monitor")


def _split(line):
    line = line.strip()
    if "\t" in line:
        return [x.strip() for x in line.split("\t")]
    if "," in line:
        return [x.strip() for x in line.split(",")]
    return line.split()


def _num(v):
    try:
        return float(v)
    except ValueError:
        return v.strip()


def read_columns(path):
    """Returns (metadata dict, {column: array})."""
    meta, header, rows = {}, None, []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                m = re.match(r"#\s*([A-Za-z_][\w ]*?)\s*[:=]\s*(.+)$", s)
                if m:
                    meta[m.group(1).strip().lower()] = _num(m.group(2))
                continue
            parts = _split(s)
            if header is None:
                try:
                    [float(x) for x in parts]
                    header = [f"col{i}" for i in range(len(parts))]
                    rows.append([float(x) for x in parts])
                except ValueError:
                    header = parts
                continue
            try:
                rows.append([float(x) for x in parts])
            except ValueError:
                continue
    a = np.array(rows, float)
    return meta, {h: a[:, i] for i, h in enumerate(header) if a.ndim == 2 and i < a.shape[1]}


def _meta_num(meta, key):
    """Numeric metadata value: 1.5, "1.5" or "1.5 T" -> 1.5; None if absent or not numeric."""
    v = meta.get(key)
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    m = re.match(r"\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)", str(v or ""))
    return float(m.group(1)) if m else None


def _find(cols, names):
    low = {k.lower(): k for k in cols}
    for n in names:
        if n.lower() in low:
            return low[n.lower()]
    return None


def read_scan(path, detector="TEY", beamline=None):
    cfg = load_beamline(beamline)
    meta, cols = read_columns(path)
    ek = _find(cols, ENERGY)
    if ek is None:
        raise KeyError(f"{os.path.basename(path)}: no energy column (one of {ENERGY})")
    try:
        det = cfg.canonical_detector(detector)
    except KeyError:
        det = detector
    sk = _find(cols, (det, str(detector), "mu"))
    if sk is None:
        raise KeyError(f"{os.path.basename(path)}: no column for detector {detector}; columns: {list(cols)}")
    E, sig = cols[ek], cols[sk]
    mk = _find(cols, MONITOR)
    i0 = cols[mk] if (mk and sk.lower() != "mu") else np.ones_like(E)
    frac = float(cfg.get("i0", "min_fraction", 0.02))
    good = np.isfinite(E) & np.isfinite(sig) & np.isfinite(i0) & (i0 > frac * np.nanmedian(np.abs(i0)))
    E, sig, i0 = E[good], sig[good], i0[good]
    order = np.argsort(E)
    f = lambda k: _meta_num(meta, k)
    return dict(file=os.path.basename(path), path=os.path.abspath(path), energy=E[order],
                i0=i0[order], signal=sig[order], mu=(sig / i0)[order],
                n_bad_i0=int((~good).sum()), pol=cfg.pol_label(str(meta.get("pol", meta.get("polarisation", "")))),
                field=f("field"), temp=f("temp"), temp_cryostat=None, temp_sensor="file header" if f("temp") else None,
                pitch=f("pitch") if f("pitch") is not None else f("angle"),
                sample_name=meta.get("sample_name") if isinstance(meta.get("sample_name"), str) else None,
                meta_all=meta, group="text", detector=det, channel=None)


def scan_info(path, beamline=None):
    try:
        meta, cols = read_columns(path)
        ek = _find(cols, ENERGY)
        E = cols.get(ek) if ek else None
        return dict(file=os.path.basename(path), path=os.path.abspath(path), kind="spectrum" if ek else "other",
                    detectors={c: dict(empty=bool(np.nanstd(v) == 0), shape=v.shape) for c, v in cols.items()
                               if c != ek},
                    pol=load_beamline(beamline).pol_label(str(meta.get("pol", ""))),
                    field=_meta_num(meta, "field"), temp=_meta_num(meta, "temp"),
                    pitch=_meta_num(meta, "pitch") if _meta_num(meta, "pitch") is not None else _meta_num(meta, "angle"),
                    e_min=float(E.min()) if E is not None and E.size else None,
                    e_max=float(E.max()) if E is not None and E.size else None,
                    n=int(E.size) if E is not None else 0, command="", sample_name=meta.get("sample_name"))
    except Exception as e:
        return dict(file=os.path.basename(path), path=path, kind=f"unreadable ({e})", detectors={})


def write_scan(path, energy, columns, meta=None):
    """Write a spectrum in this format (used for tests and as an exchange format)."""
    with open(path, "w", encoding="utf-8") as f:
        for k, v in (meta or {}).items():
            f.write(f"# {k}: {v}\n")
        names = ["energy"] + list(columns)
        f.write("\t".join(names) + "\n")
        np.savetxt(f, np.column_stack([energy] + [columns[k] for k in columns]), delimiter="\t", fmt="%.8g")
