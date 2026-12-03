"""Batch processing of fixed-energy field sweeps (hysteresis loops) of a project (kind HYST in the index).
Ported from XMCD_paper/03_analysis/run_hyst.py; numerics in dichroscope.hysteresis."""
import csv
import os

import numpy as np

from . import datasets, hysteresis
from .project import as_project


def find_reference(rows, r, proc_dir, T=None):
    """Processed spectrum of the same sample, edge and beamtime (XMCD preferred, closest temperature) to show
    where the sweep energies sit. Returns dict(E, xas, xmcd, label) or None."""
    def tnum(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return None
    T = T if T is not None else tnum(r.get("temp_K"))
    cands = []
    for q in rows:
        if (q["sample"], q["edge"], q["beamtime"]) != (r["sample"], r["edge"], r["beamtime"]) or \
                q["kind"] not in ("XMCD", "XMLD", "XAS"):
            continue
        p = os.path.join(proc_dir, f"{q['id']}.txt")
        if not os.path.exists(p):
            continue
        want = "XMLD" if "lh" in (r.get("note") or "").lower() or "linear" in (r.get("note") or "").lower() else "XMCD"
        tq = tnum(q.get("temp_K"))
        cands.append(((q["kind"] != want, q["kind"] == "XAS", abs((tq or 0) - (T or 0)) if T is not None else 0), p, q))
    if not cands:                                  # e.g. 'Py/Mn2Au 45deg': use any spectrum of 'Py/Mn2Au'
        base = r["sample"].split()[0]
        for q in rows:
            if q["sample"].split()[0] == base and (q["edge"], q["beamtime"]) == (r["edge"], r["beamtime"]) \
                    and q["kind"] in ("XMCD", "XMLD", "XAS"):
                p = os.path.join(proc_dir, f"{q['id']}.txt")
                if os.path.exists(p):
                    cands.append(((q["kind"] == "XAS", True, 0), p, q))
    for _, p, q in sorted(cands, key=lambda c: c[0]):
        try:
            cols, _ = datasets.load_processed(p)
            E = cols.get("Energy(eV)")
            xas = cols.get("XAS")
            if E is None or xas is None:
                continue
            dich = cols.get("XMCD") if "XMCD" in cols else cols.get("XMLD(LV-LH)")
            return dict(E=E, xas=xas, xmcd=dich, label=f"spectrum: {q['id']}")
        except Exception:
            continue
    return None


def run_project(root, det="TEY", out=None, only="", log=print):
    """Process every HYST dataset of the index: loops, figures, <processed>/hyst/<det>/summary.csv."""
    proj = as_project(root)
    if out:
        txt_dir = fig_dir = os.path.join(out, "hyst", det)
        proc_dir = os.path.join(out, "processed", det)
    else:
        txt_dir = proj.hyst_dir(det)
        fig_dir = os.path.join(proj.figures, "hyst", det)
        proc_dir = proj.processed_dir(det)
    all_rows = proj.rows()
    os.makedirs(txt_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)
    summary = []
    for r in all_rows:
        if r["kind"] != "HYST" or (only and only not in r["id"]):
            continue
        paths = proj.scan_paths(r)
        bl = proj.beamline_for(r.get("beamtime", "*"))
        excl = {x.strip() for x in (r.get("exclude") or "").split(";") if x.strip()}
        recs, bad = [], []
        for p in paths:
            if os.path.basename(p) in excl:
                continue
            try:
                recs.append(hysteresis.read_fixed(p, det, beamline=bl))
            except Exception as e:
                bad.append(f"{os.path.basename(p)}: {str(e)[:80]}")
        if not recs:
            log(f"[FAIL] {r['id']}: no readable sweeps " + "; ".join(bad))
            summary.append(dict(id=r["id"], status="FAIL: no readable sweeps"))
            continue
        try:
            loops = hysteresis.analyse_files(recs)
        except Exception as e:
            log(f"[FAIL] {r['id']}: {e}")
            summary.append(dict(id=r["id"], status=f"FAIL: {e}"))
            continue
        if not loops:
            log(f"[FAIL] {r['id']}: no polarisation pair / two energies found in {len(recs)} file(s)")
            summary.append(dict(id=r["id"], status="FAIL: no pair"))
            continue
        temps = [x["temp"] for x in recs if x["temp"] is not None]
        pitches = [x["pitch"] for x in recs if x["pitch"] is not None]
        T = sum(temps) / len(temps) if temps else None
        P = sum(pitches) / len(pitches) if pitches else None
        cond = (f"T = {T:.1f} K" if T is not None else "T = ?") + (f", angle = {P:.0f}°" if P is not None else "")
        ref = find_reference(all_rows, r, proc_dir, T)
        hysteresis.plot_loops(loops, os.path.join(fig_dir, f"{r['id']}.png"),
                              title=f"{r['id']}  ({r['sample']}, {det}; {cond})", ref=ref)
        hysteresis.plot_loops(loops, os.path.join(fig_dir, "clean", f"{r['id']}.png"),    # masked points not drawn
                              title=f"{r['id']}  ({r['sample']}, {det}; {cond})", ref=ref, show_masked=False)
        for x in recs:                                # what was read: check this in the log on the first run
            pol = x["pol"] if isinstance(x["pol"], str) else "/".join(x["pol"])
            en = (f"{x['energy']:.2f}" if np.ndim(x["energy"]) == 0
                  else "/".join(f"{e:.2f}" for e in np.ravel(x["energy"])))
            fb = np.ravel(np.asarray(x["field"], float))
            log(f"       {x['file']}: {x['kind']} {x.get('shape')}, pol {pol}, E {en} eV, "
                  f"B {fb[0]:+.3g} -> {fb[-1]:+.3g} T")
        if ref is None:
            log(f"       {r['id']}: no processed {det} spectrum of {r['sample']} at the {r['edge']} edge found "
                  f"(run run_all / run_*.py first) - energy panel left out")
        for lp in loops:
            name = r["id"] if len(loops) == 1 else (f"{r['id']}_{lp['range']:g}T"
                                                     + (f"_{lp['repeat']}" if lp.get("repeat") else ""))
            hysteresis.save_loop(lp, os.path.join(txt_dir, name + ".txt"))
            br0 = lp["down"] or lp["up"]
            m = {k: (round(v, 5) if isinstance(v, float) else v) for k, v in lp["metrics"].items() if not k.startswith("_")}
            from .output import scan_label
            fl = (lp["down"] or {}).get("files", []) + (lp["up"] or {}).get("files", [])
            row = dict(id=name, status="ok", sample=r["sample"], edge=r["edge"], files=scan_label(fl),
                       n_files=len(recs), branches="+".join(k for k in ("down", "up") if lp[k] is not None),
                       range_T=lp["range"], pair="/".join(br0["pair"]), E_pre=round(br0["E_pre"], 2),
                       E_main=round(br0["E_main"], 2),
                       E_all="/".join(f"{e:.2f}" for e in sorted({br0["E_pre"], *br0["A_E"]})), temp_K=None if T is None else round(T, 1),
                       angle_deg=None if P is None else round(P, 1), unreadable=len(bad), **m)
            summary.append(row)
            tag = "[ok]  " if lp["metrics"].get("usable", True) else "[bad] "
            log(f"{tag} {name}: {row['branches']}, ±{lp['range']:g} T, {row['pair']} at {row['E_main']} eV, {cond}")
            log("       " + "; ".join(hysteresis.metrics_text(lp["metrics"])))
            for nm in ("down", "up"):
                if lp["metrics"].get(f"masked_{nm}"):
                    log(f"       masked ({nm}): {lp['metrics'][f'masked_{nm}']}")
        if bad:
            log(f"       {r['id']}: not read: " + "; ".join(bad))
    keys = []
    for s in summary:
        keys += [k for k in s if k not in keys]
    if summary:
        with open(os.path.join(txt_dir, "summary.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(summary)
        log(f"\nsummary -> {os.path.join(txt_dir, 'summary.csv')}")
