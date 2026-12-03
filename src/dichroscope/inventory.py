"""File inventory and automatic grouping of scans into datasets.

    infos = inventory.scan_folder(folder)          # one dict per file (dichroscope.io.scan_info)
    rows = inventory.suggest_datasets(infos, beamtime="BT1")   # proposed datasets.csv rows

Grouping rule: consecutive energy scans (in scan-number order) belong to one dataset while the energy range
(+-1 eV), the field magnitude and sign (+-2 % / 5 mT), the temperature (+-1 K or 5 %), the sample angle (+-0.5 deg)
and the polarisation type (circular pc/nc or linear lh/lv) stay the same. The edge is guessed from the energy
range (dichroscope.edges). The proposal is a starting point: check it, then save it to datasets.csv.
"""
from __future__ import annotations

import csv
import os
import re


from . import io
from .edges import EDGES, XAS_WINDOWS


def scan_folder(folder, beamline=None, recursive=False, progress=None):
    paths = io.list_files(folder, recursive=recursive)
    out = []
    for i, p in enumerate(paths):
        out.append(io.scan_info(p, beamline=beamline))
        if progress:
            progress(i + 1, len(paths))
    return out


def scan_number(name):
    m = re.search(r"(\d+)\D*$", os.path.basename(name))
    return int(m.group(1)) if m else None


def guess_edge(e_min, e_max):
    if e_min is None or e_max is None:
        return ""
    best, ov = "", 0.0
    for el, d in EDGES.items():
        lo, hi = d["pre"][0], d["post"][1]
        o = max(0.0, min(hi, e_max) - max(lo, e_min)) / (hi - lo)
        if o > ov and e_min <= d["L3"] <= e_max:
            best, ov = el, o
    if best:
        return best
    if e_min <= 543 <= e_max:
        return "O"
    for k in ("I_M45", "I_M32"):
        w = XAS_WINDOWS[k]
        if e_min <= w["pre"][1] and e_max >= w["post"][0]:
            return "I"
    return ""


def _ptype(pol):
    return "circ" if pol in ("pc", "nc") else "lin" if pol in ("lh", "lv") else "other"


def _num(x):
    """A metadata value as float (text headers may give '1.5 T' or '20 K'); None if not numeric."""
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return float(x)
    m = re.match(r"\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)", str(x or ""))
    return float(m.group(1)) if m else None


def _same(a, b):
    def close(x, y, rel, ab):
        x, y = _num(x), _num(y)
        if x is None or y is None:
            return x is None and y is None
        return abs(x - y) <= max(ab, rel * max(abs(x), abs(y)))
    return (close(a["e_min"], b["e_min"], 0, 1.0) and close(a["e_max"], b["e_max"], 0, 1.0)
            and close(a["field"], b["field"], 0.02, 0.005) and close(a["temp"], b["temp"], 0.05, 1.0)
            and close(a["pitch"], b["pitch"], 0, 0.5) and _ptype(a["pol"]) == _ptype(b["pol"])
            and (a.get("sample_name") or "") == (b.get("sample_name") or ""))


def suggest_datasets(infos, beamtime="BT1", sample=""):
    spectra = [i for i in infos if i.get("kind") == "spectrum" and i.get("n", 0) > 10]
    spectra.sort(key=lambda i: scan_number(i["file"]) or 0)
    groups = []
    for s in spectra:
        if groups and _same(groups[-1][-1], s) and (scan_number(s["file"]) or 0) - (
                scan_number(groups[-1][-1]["file"]) or 0) <= 2:
            groups[-1].append(s)
        else:
            groups.append([s])
    rows, used = [], set()
    for g in groups:
        pols = {x["pol"] for x in g}
        kind = "XMCD" if pols >= {"pc", "nc"} else "XMLD" if pols >= {"lh", "lv"} else "XAS"
        edge = guess_edge(g[0]["e_min"], g[0]["e_max"])
        B, T, a = _num(g[0]["field"]), _num(g[0]["temp"]), _num(g[0]["pitch"])
        f = lambda v, d: "" if v is None else f"{v:.{d}f}"
        sm = sample or (g[0].get("sample_name") or "sample")
        base = re.sub(r"\W+", "", f"{beamtime}_{kind}_{edge}_{sm}").strip("_") or "dataset"
        k, rid = 1, base
        while rid in used:
            k += 1
            rid = f"{base}_{k}"
        used.add(rid)
        nums = [scan_number(x["file"]) for x in g]
        n0, n1 = nums[0], nums[-1]
        # a range first..last would also load scans that are not in the group (a sweep, an aborted scan
        # or a file without a number in between): then list the member files explicitly
        exact = None not in nums and n1 - n0 + 1 == len(g)
        rows.append(dict(id=rid, beamtime=beamtime, sample=sm, edge=edge, kind=kind,
                         first_scan="" if n0 is None else n0, last_scan="" if n1 is None else n1,
                         field_T=f(B, 3), temp_K=f(T, 1), polar_deg=f(a, 1), exclude="",
                         note=f"auto: {len(g)} scans, pol {'/'.join(sorted(pols))}, "
                              f"{f(g[0]['e_min'], 1)}-{f(g[0]['e_max'], 1)} eV",
                         files="" if exact else ";".join(x["file"] for x in g)))
    return rows


def write_inventory(infos, path):
    keys = ["file", "kind", "pol", "field", "temp", "pitch", "e_min", "e_max", "n", "sample_name", "detectors",
            "empty_detectors", "command"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for i in infos:
            d = dict(i)
            dets = i.get("detectors") or {}
            d["detectors"] = ";".join(dets)
            d["empty_detectors"] = ";".join(k for k, v in dets.items() if v.get("empty"))
            for k in ("field", "temp", "pitch", "e_min", "e_max"):
                if isinstance(d.get(k), float):
                    d[k] = round(d[k], 4)
            w.writerow(d)
    return path


def project_inventory(root, log=print):
    """Inventory of every beamtime folder of a project -> <root>/inventory_<beamtime>.csv."""
    from .project import as_project
    proj = as_project(root)
    out = {}
    for bt, b in proj.beamtimes.items():
        if not os.path.isdir(b["raw"]):
            log(f"[skip] {bt}: {b['raw']} not found")
            continue
        infos = scan_folder(b["raw"], beamline=proj.beamline_for(bt))
        name = "inventory.csv" if bt == "*" else f"inventory_{bt}.csv"
        out[bt] = write_inventory(infos, os.path.join(proj.root, name))
        n = {}
        for i in infos:
            n[i["kind"]] = n.get(i["kind"], 0) + 1
        log(f"[ok]   {bt}: {len(infos)} files ({', '.join(f'{v} {k}' for k, v in n.items())}) -> {out[bt]}")
    return out
