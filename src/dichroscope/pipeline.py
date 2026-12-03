"""One dataset of the index -> processed result. Used by the CLI batch run, the step-by-step notebooks
and the GUI, so all give identical numbers.

``root`` arguments accept a Project, a project folder (project.toml) or an XMCD_paper-layout folder."""
import os

from . import io, sumrules, output, sumrule_plot
from .process import process
from .project import as_project

SUMRULE_DETECTORS = ("TEY",)    # sum rules only from electron yield (FY is not proportional to absorption)


def index_path(root):
    return as_project(root).index


def get_row(root, dataset_id, index=None):
    return as_project(root, index=index).get_row(dataset_id)


def index_exclusions(row):
    return [x.strip() for x in (row.get("exclude") or "").split(";") if x.strip()]


def set_exclude(root, dataset_id, files, note=None, index=None):
    """Write the excluded scan files of one dataset into the index (the single source of truth).
    files = [] clears the exclusions. The note is appended to the 'note' column."""
    return as_project(root, index=index).set_exclude(dataset_id, files, note)


def load_scans(row, root, detector="TEY"):
    proj = as_project(root)
    paths = proj.scan_paths(row)
    bl = proj.beamline_for(row.get("beamtime", "*"))
    if not paths:
        raise FileNotFoundError(f"{row['id']}: no raw files found")
    scans, skipped = [], []
    for p in paths:
        try:
            scans.append(io.read_scan(p, detector, beamline=bl))
        except (KeyError, OSError) as e:     # e.g. emy alignment scan, or only I0 recorded
            skipped.append(f"{os.path.basename(p)} ({str(e).split(':')[-1].strip()[:60]})")
    if skipped:
        print(f"       {row['id']}: not read (no {detector} energy scan): " + "; ".join(skipped))
    if not scans:
        raise ValueError(f"no readable {detector} energy scans: " + "; ".join(skipped))
    return scans


def sum_rules_row(res, edge, curves=False):
    """Sum rules: pre-edge matching = central value, affine matching = systematic.
    Edge-normalised spectra (norm_mode "edge"): step height fixed to 2 (= mu+ + mu- after edge jump 1).
    Peak-normalised spectra (edge jump not determinable): only m_orb/m_spin_eff = 2q/(9p-6q) is
    meaningful (independent of r and n_h); moments are not reported."""
    kw = dict(sign=res["xmcd_sign"])
    if res["norm_mode"] == "edge":
        kw["step_height"] = 2.0
    s = sumrules.analyse_with_errors(res["E"], res["pc"], res["nc"], edge, **kw)
    kwa = dict(sign=res["aff"]["xmcd_sign"])
    if res["aff"]["norm_mode"] == "edge":
        kwa["step_height"] = 2.0
    sa = sumrules.analyse(res["aff"]["E"], res["aff"]["pc"], res["aff"]["nc"], edge, **kwa)
    tot = lambda k: float((s[k + "_err"] ** 2 + (s[k] - sa[k]) ** 2) ** 0.5)
    row = dict(ratio=round(s["ratio"], 4), ratio_err=round(tot("ratio"), 4), ratio_affine=round(sa["ratio"], 4))
    if res["norm_mode"] == "edge":
        row.update(m_spin_eff=round(s["m_spin_eff"], 4), m_spin_eff_err=round(tot("m_spin_eff"), 4),
                   m_orb=round(s["m_orb"], 4), m_orb_err=round(tot("m_orb"), 4),
                   m_orb_affine=round(sa["m_orb"], 4), n_h=s["n_h"])
        line = (f"sum rules (nominal n_h={s['n_h']}, P_circ=1, no jj correction; errors include "
                f"|pre - affine matching|): m_spin_eff={s['m_spin_eff']:+.3f}+-{tot('m_spin_eff'):.3f}, "
                f"m_orb={s['m_orb']:+.3f}+-{tot('m_orb'):.3f}, ratio={s['ratio']:+.3f}+-{tot('ratio'):.3f}  "
                f"[affine: m_orb={sa['m_orb']:+.3f}, ratio={sa['ratio']:+.3f}]")
    else:
        line = (f"sum rules: edge jump not determinable -> only m_orb/m_spin_eff = {s['ratio']:+.3f}"
                f"+-{tot('ratio'):.3f} [affine {sa['ratio']:+.3f}]")
    if curves:
        row["_curves"] = sumrules.analyse(res["E"], res["pc"], res["nc"], edge, curves=True, **kw)
    return row, line


def run_dataset(row, root, detector="TEY", exclude=None, scans=None, curves=False):
    """Process one dataset. exclude=None -> exclusions from datasets.csv; a list overrides them.
    Returns dict(res, scans, row, extra, excluded)."""
    try:                 # "tey", "FY", "TFY_side" -> the configured name, which the sum-rule rule below checks
        detector = as_project(root).beamline_for(row.get("beamtime", "*")).canonical_detector(detector)
    except KeyError:
        pass
    scans = scans if scans is not None else load_scans(row, root, detector)
    excl = index_exclusions(row) if exclude is None else list(exclude)
    # XMCD: pre-edge gain matching; XMLD: LH/LV differ in flux/harmonics -> gain + offset
    res = process(scans, row["edge"], row["kind"], exclude=excl,
                  match="affine" if row["kind"] == "XMLD" else "pre")
    if row["kind"] == "XMCD":
        res["aff"] = process(scans, row["edge"], "XMCD", exclude=excl, match="affine")
    # BT2 electromagnet end station: the file temperature is the Lakeshore cryostat (cold-head) sensor, not the
    # sample -> the reader maps the cryostat reading at base to the sample temperature (beamline config)
    tc = [s.get("temp_cryostat") for s in scans if s.get("temp_cryostat") is not None]
    if tc:
        res["meta"]["temp_cryostat"] = sum(tc) / len(tc)
    n_used = sum(len(v) for v in res["files"].values())
    names = sorted({s.get("sample_name") for s in scans if s.get("sample_name")})
    temps = {}
    for s in scans:
        for p, v in (s.get("meta_all") or {}).items():
            if isinstance(v, float) and any(k in p for k in ("tsample", "cryostat", "sensor_temp")):
                temps.setdefault(p.split("/instrument/")[-1], []).append(v)
    out = dict(id=row["id"], status="ok", sample=row["sample"], edge=row["edge"], kind=row["kind"],
               n_scans=n_used, excluded=";".join(excl), norm=res["norm_mode"],
               white_line_ratio=None if res["white_line_ratio"] is None else round(res["white_line_ratio"], 2),
               pcnc_post_mismatch=None if res.get("pcnc_post_mismatch") is None
               else round(res["pcnc_post_mismatch"], 3),
               field_T=res["meta"]["field"], temp_K=res["meta"]["temp"], pitch_deg=res["meta"]["pitch"],
               temps_all="; ".join(f"{k}={sum(v) / len(v):.2f}" for k, v in temps.items()),
               sample_name_file=";".join(names), log_field=row.get("field_T"), log_temp=row.get("temp_K"),
               log_polar=row.get("polar_deg"), flags=" | ".join(res["flags"]))
    extra, sr = [], None
    if row["kind"] == "XMCD" and row["edge"] in sumrules.EDGES and detector in SUMRULE_DETECTORS:
        # sum rules only from TEY (fluorescence yield is not proportional to absorption at 3d L edges)
        try:
            sr_row, line = sum_rules_row(res, row["edge"], curves=curves)
            sr = sr_row.pop("_curves", None)
            out.update(sr_row)
            extra.append(line)
        except Exception as e:
            extra.append(f"sum rules failed: {e}")
    return dict(res=res, scans=scans, row=out, extra=extra, excluded=excl, sumrules=sr)


def write_outputs(result, root, detector="TEY", out_base=None):
    """Write <processed>/<detector>/<id>.txt, the QC figure and (TEY XMCD) the sum-rule figure + curves.
    out_base: write into <out_base>/processed, <out_base>/qc, <out_base>/sumrules instead."""
    from .project import check_id
    check_id(result["row"]["id"])     # the id is the file name: same rule on every OS, as in export
    proj = as_project(root, out_base=out_base)
    out_dir = proj.processed_dir(detector)
    qc_dir = proj.qc_dir(detector)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(qc_dir, exist_ok=True)
    r = result["row"]
    output.save(result["res"], os.path.join(out_dir, f"{r['id']}.txt"), header_extra=result["extra"])
    used = [f for v in (result["res"].get("files") or {}).values() for f in v]
    excl = [x.strip() for x in (r.get("exclude") or "").split(";") if x.strip()]
    scans_txt = f"scans {output.scan_label(used)}" + (f"  (excluded {output.scan_label(excl)})" if excl else "")
    output.qc_plot(result["res"], result["scans"], os.path.join(qc_dir, f"{r['id']}.png"),
                   title=f"{r['id']}  ({r['sample']}, {detector})\n{scans_txt}")
    if result.get("sumrules"):                   # Chen-style sum-rule figure + curves (TEY XMCD only)
        sr_dir = proj.sumrules_dir()
        os.makedirs(sr_dir, exist_ok=True)
        res = result["res"]
        fmt = lambda v, u, d: "?" if v is None else f"{v:.{d}f} {u}"
        sumrule_plot.plot(result["sumrules"], os.path.join(sr_dir, f"{r['id']}.png"),
                          title=f"{r['id']}  ({r['sample']}, {detector}; B = {fmt(res['meta']['field'], 'T', 2)}, "
                                f"T = {fmt(res['meta']['temp'], 'K', 1)}); {scans_txt}",
                          norm_mode=res["norm_mode"], row=r)
        sumrule_plot.save_curves(result["sumrules"], os.path.join(sr_dir, f"{r['id']}_curves.txt"))
    return os.path.join(out_dir, f"{r['id']}.txt")


def run_project(root, detector="TEY", only="", exclude=(), write=True, log=print):
    """Process every dataset of the index (kinds XMCD, XMLD, XAS) and write <processed>/<detector>/summary.csv.
    Returns the list of summary rows. ``exclude``: extra file names dropped from every dataset."""
    import csv
    proj = as_project(root)
    try:                                       # output folder and sum-rule rule use the configured name
        detector = proj.beamline.canonical_detector(detector)
    except KeyError:
        pass
    out_dir = proj.processed_dir(detector)
    os.makedirs(out_dir, exist_ok=True)
    summary = []
    for r in proj.rows():
        if (only and only not in r["id"]) or r.get("kind") in ("HYST", "SKIP", ""):
            continue
        try:
            excl = list(exclude) + index_exclusions(r)
            out = run_dataset(r, proj, detector, exclude=excl, curves=True)
            if write:                                  # e.g. an id that is not a valid file name: report, go on
                write_outputs(out, proj, detector)
        except FileNotFoundError as e:
            log(f"[skip] {e}")
            continue
        except Exception as e:                         # keep going, report in summary
            log(f"[FAIL] {r['id']}: {e}")
            summary.append(dict(id=r["id"], status=f"FAIL: {e}"))
            continue
        row, res = out["row"], out["res"]
        summary.append(row)
        fmt = lambda v, d=2: "None" if v is None else f"{v:.{d}f}"
        log(f"[ok]   {r['id']}: {row['n_scans']} scans, B={fmt(res['meta']['field'])} T, "
            f"T={fmt(res['meta']['temp'], 1)} K, pitch={fmt(res['meta']['pitch'], 1)}, norm={res['norm_mode']}"
            + (f"  QC: {len(res['flags'])} flag(s)" if res["flags"] else ""))
    if write and summary:
        keys = []
        for s in summary:
            keys += [k for k in s if k not in keys]
        with open(os.path.join(out_dir, "summary.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(summary)
        log(f"summary -> {os.path.join(out_dir, 'summary.csv')}")
    return summary
