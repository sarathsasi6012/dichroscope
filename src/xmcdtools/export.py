"""Experimental spectra as fit targets for multiplet / DFT codes (Quanty, QuaXSS, CTM4XAS, ...).

Same processing as the batch run (scan selection and exclusions of the index, outlier check, pre-edge scan
matching, linear background + 2:1 arctan two-step fitted ONCE on the averaged reference so that all
polarisations get the identical transform, edge jump = 1). Nothing is smoothed. Every polarisation keeps its
own scan-to-scan error, the fitted step is a separate column, and the conventions needed to set up the
calculation (helicity, field, geometry) are written in the header.

Columns (normalised to edge jump 1 unless the header says 'normalisation: peak'; errors = scan-to-scan
standard error of the mean; step = the fitted 2:1 two-step, contained in the polarisation columns):
  circular (XMCD datasets):  E  PC  PC_err  NC  NC_err  AVG  AVG_err  PC_minus_NC  PC_minus_NC_err  step
  linear   (XMLD datasets):  E  LH  LH_err  LV  LV_err  AVG  AVG_err  LV_minus_LH  LV_minus_LH_err  step
  single   (XAS datasets):   E  XAS  XAS_err  step
"""
from __future__ import annotations

import csv
import os

import numpy as np

from .normalise import two_step
from .project import as_project, safe_name
from .fileio import save_figure, new_figure

FY_DETECTORS = ("TFY", "TFY2")


def per_pol(res):
    """Mean and scan-to-scan standard error of every polarisation group."""
    groups = {}
    for _, pol, y in res["scans_norm"]:
        groups.setdefault(pol, []).append(y)
    out = {}
    for pol, ys in groups.items():
        Y = np.array(ys)
        err = Y.std(axis=0, ddof=1) / np.sqrt(len(Y)) if len(Y) > 1 else np.full(Y.shape[1], np.nan)
        out[pol] = (Y.mean(axis=0), err, len(Y))
    return out


def step_curve(res):
    """The 2:1 two-step contained in the normalised spectra (height 1 = edge jump in 'edge' mode)."""
    if not res.get("steps"):
        return np.zeros_like(res["E"]), "none (no L3/L2 step model for this edge)"
    s = two_step(res["E"], *res["steps"])
    if res["norm_mode"] == "edge":
        return s, (f"2:1 arctan two-step at L3 = {res['steps'][0]:.2f} eV, L2 = {res['steps'][1]:.2f} eV, "
                   "width 0.5 eV, height 1")
    wl = res.get("white_line_ratio") or np.nan
    return s / wl, (f"2:1 arctan two-step at L3 = {res['steps'][0]:.2f} eV, L2 = {res['steps'][1]:.2f} eV, height "
                    f"1/{wl:.3g} in peak units (edge jump NOT reliable for this dataset)")


def recommendation(det, res, verdict=None):
    """Recommended use as a fit target. verdict: optional dict with '<det>_verdict', '<det>_reason'."""
    try:
        from .config import load_beamline
        det = load_beamline(None).canonical_detector(det)      # "FY", "tfy" -> "TFY"
    except KeyError:
        pass
    v = (verdict or {}).get(f"{det}_verdict", "").strip()
    reason = (verdict or {}).get(f"{det}_reason", "").strip()
    if det in FY_DETECTORS:
        base = ("FY: fit with a fluorescence-yield model (Quanty FY + saturation, QuaXSS fy_* channels), not with "
                "XAS; shape information only")
        if "inverse" in reason.lower() or res.get("norm_mode") == "peak" and (res.get("white_line_ratio") or 1) < 0:
            base = "FY inverse yield (dip): not a fit target for XAS; FY/IPFY model only"
    else:
        base = "TEY: XAS-proportional; quantitative fit target"
    if res["norm_mode"] == "peak":
        base += "; normalised to the L3 peak (edge jump not reliable): fit shapes with a free scale"
    if v == "bad":
        base = "NOT recommended (" + reason + ")"
    return v or "-", reason, base


def target_columns(row, res):
    E = res["E"]
    pp = per_pol(res)
    step, step_txt = step_curve(res)
    kind = row["kind"]
    if kind == "XMCD":
        (pc, epc, npc), (nc, enc, nnc) = pp["pc"], pp["nc"]
        cols = ["E_eV", "PC", "PC_err", "NC", "NC_err", "AVG", "AVG_err", "PC_minus_NC", "PC_minus_NC_err", "step"]
        data = [E, pc, epc, nc, enc, 0.5 * (pc + nc), 0.5 * np.hypot(epc, enc), pc - nc, np.hypot(epc, enc), step]
        counts = f"PC scans {npc}, NC scans {nnc}"
    elif kind == "XMLD":
        (lh, elh, nlh), (lv, elv, nlv) = pp["lh"], pp["lv"]
        cols = ["E_eV", "LH", "LH_err", "LV", "LV_err", "AVG", "AVG_err", "LV_minus_LH", "LV_minus_LH_err", "step"]
        data = [E, lh, elh, lv, elv, 0.5 * (lh + lv), 0.5 * np.hypot(elh, elv), lv - lh, np.hypot(elh, elv), step]
        counts = f"LH scans {nlh}, LV scans {nlv}"
    else:
        _, (x, ex, nx) = next(iter(pp.items()))
        pols = sorted({str(p) for p in res["detail"].get("pols", [])})
        cols = ["E_eV", "XAS", "XAS_err", "step"]
        data = [E, x, ex, step]
        counts = f"{nx} scans (polarisation in the files: {', '.join(pols) or '?'})"
    return cols, data, counts, step_txt


def write_target(row, det, res, out_dir, beamline=None, verdict=None, root_for_index=None, plot=True):
    """Write <out_dir>/<id>.dat (+ .png). Returns an index row."""
    from .config import load_beamline
    from .project import check_id
    check_id(row["id"])                               # the id is the file name
    cfg = load_beamline(beamline)
    try:
        det = cfg.canonical_detector(det)
    except KeyError:
        pass
    os.makedirs(out_dir, exist_ok=True)
    cols, data, counts, step_txt = target_columns(row, res)
    kind, meta = row["kind"], res["meta"]
    B = meta.get("field")
    v, reason, use = recommendation(det, res, verdict)
    angle = row.get("polar_deg") or "0"
    t_cryo = meta.get("temp_cryostat")
    tc = cfg.get("temperature")
    hdr = [
        f"dataset: {row['id']}   sample: {row.get('sample')}   edge: {row.get('edge')} L2,3   "
        f"beamtime: {row.get('beamtime')}   detector: {det}   beamline: {cfg.name}",
        f"kind: {kind}   {counts}   scans: {', '.join(sum(res['files'].values(), []))}",
        f"excluded scans: {row.get('exclude') or '-'}",
        f"field_T (signed, {cfg.get('geometry', 'field_direction', 'along the beam')}): "
        f"{B if B is None else round(B, 4)}   (logbook {row.get('field_T')})",
        f"sample temperature_K: {meta.get('temp') if meta.get('temp') is None else round(meta['temp'], 2)}"
        + (f"   (cryostat sensor in the files: {t_cryo:.2f} K; sample at {tc.get('sample_at_base')} K at base)"
           if t_cryo else ""),
        f"angle between beam and sample normal (deg): {angle}   (stage {cfg.get('geometry', 'angle_name', 'angle')} "
        f"read from the files: {meta.get('pitch') if meta.get('pitch') is None else round(meta['pitch'], 2)})",
        f"normalisation: {res['norm_mode']} (white line / edge jump = {res.get('white_line_ratio')}); "
        f"pre-edge {res['pre']}, post-edge {res['post']}; scan matching '{res.get('match')}'",
        f"step: {step_txt}",
        "smoothing: none; errors: scan-to-scan standard error of the mean",
        f"verdict ({det}): {v} - {reason}",
        f"recommended use: {use}",
    ]
    if kind == "XMCD":
        hdr += ["helicity: " + " ".join(cfg.get("geometry", "helicity_note", "").split()),
                f"paper convention: mu+ - mu- = {res.get('xmcd_sign', -1):+.0f} x (PC - NC)  (Chen et al. 1995)"]
        if res.get("pcnc_post_mismatch") is not None:
            hdr.append(f"PC/NC post-edge mismatch: {100 * res['pcnc_post_mismatch']:+.1f} % "
                       "(a mismatch adds a part proportional to the XAS to PC - NC)")
    if kind == "XMLD":
        hdr.append("linear polarisation: LH = horizontal, LV = vertical. "
                   + " ".join(cfg.get("geometry", "xld_note", "").split()))
    hdr += [f"QC flag: {f}" for f in res["flags"]]
    hdr.append("columns: " + "  ".join(cols))
    path = os.path.join(out_dir, f"{row['id']}.dat")
    np.savetxt(path, np.column_stack(data), fmt="%.6g", header="\n".join(hdr), encoding="utf-8")
    if plot:
        plot_target(path, cols, data, row, det, res, use)
    rel = os.path.relpath(path, root_for_index) if root_for_index else path
    return dict(file=rel, id=row["id"], sample=row.get("sample"), edge=row.get("edge"), beamtime=row.get("beamtime"),
                detector=det, kind=kind, field_T=B, temp_K=meta.get("temp"), angle_deg=angle,
                norm=res["norm_mode"], n_points=len(data[0]), verdict=v, recommended_use=use)


def plot_target(path, cols, data, row, det, res, use=""):
    E = data[0]
    two = row["kind"] in ("XMCD", "XMLD")
    fig, ax = new_figure(2 if two else 1, 1, figsize=(6.4, 6.0 if two else 3.4), sharex=True, squeeze=False)
    a0 = ax[0, 0]
    names = cols[1:-1]
    for i in range(0, len(names) - (2 if two else 0), 2):
        y, e = data[1 + i], data[2 + i]
        a0.plot(E, y, lw=1.0, label=names[i])
        a0.fill_between(E, y - e, y + e, alpha=0.25, lw=0)
    a0.plot(E, data[-1], color="0.5", ls="--", lw=0.8, label="step")
    a0.legend(fontsize=7, frameon=False)
    a0.set_ylabel("normalised intensity")
    if two:
        a1 = ax[1, 0]
        y, e = data[-3], data[-2]
        a1.plot(E, y, "k", lw=1.0, label=names[-2])
        a1.fill_between(E, y - e, y + e, color="0.6", alpha=0.4, lw=0)
        a1.axhline(0, color="0.6", lw=0.6)
        a1.legend(fontsize=7, frameon=False)
        a1.set_xlabel("Photon energy (eV)")
    else:
        a0.set_xlabel("Photon energy (eV)")
    fig.suptitle(f"{row['id']} ({row.get('sample')}, {det}; {res['norm_mode']} norm.)\n{use[:110]}", fontsize=7.5)
    save_figure(fig, path[:-4] + ".png", dpi=130, bbox_inches="tight")


def export_project(root, detectors=("TEY", "TFY"), only="", select=None, verdicts=None, out=None, log=print):
    """Export fit targets of all datasets (kinds XMCD, XMLD, XAS) for the given detectors.
    select: optional function(row) -> bool; verdicts: {dataset id: verdict dict}.
    Output: <targets>/<sample>/<detector>/<id>.dat (+png), <targets>/index.csv."""
    from . import pipeline
    proj = as_project(root)
    out = out or proj.targets
    os.makedirs(out, exist_ok=True)
    index = []
    rows = [r for r in proj.rows() if r.get("kind") in ("XMCD", "XMLD", "XAS")
            and (not only or only in r["id"]) and (select is None or select(r))]
    log(f"{len(rows)} datasets x {len(detectors)} detectors -> {out}")
    for r in rows:
        for det in detectors:
            try:
                bl = proj.beamline_for(r.get("beamtime", "*"))
                det = bl.canonical_detector(det)      # "FY", "tey" -> the configured name (TEY/TFY rules below)
                o = pipeline.run_dataset(r, proj, det, exclude=pipeline.index_exclusions(r))
                d = os.path.join(out, safe_name(r.get("sample")), det)
                info = write_target(r, det, o["res"], d, beamline=bl,
                                    verdict=(verdicts or {}).get(r["id"]), root_for_index=out)
            except Exception as e:                    # one bad dataset must not stop the export (index.csv)
                log(f"[skip] {r['id']} {det}: {str(e)[:120]}")
                index.append(dict(file="", id=r["id"], sample=r.get("sample"), edge=r.get("edge"),
                                  beamtime=r.get("beamtime"), detector=det, kind=r["kind"],
                                  recommended_use=f"no data: {str(e)[:100]}"))
                continue
            index.append(info)
            log(f"[ok]   {r['id']:28s} {det}: {info['norm']:4s} B={info['field_T']} T={info['temp_K']}")
    keys = ["file", "id", "sample", "edge", "beamtime", "detector", "kind", "field_T", "temp_K", "angle_deg", "norm",
            "n_points", "verdict", "recommended_use"]
    with open(os.path.join(out, "index.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(index)
    return index
