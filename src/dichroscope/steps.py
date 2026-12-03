"""Step-by-step inspection of one dataset, for the notebooks in 03_notebooks/.

    from dichroscope import steps as xs
    xs.show("BT2_XMCD_NI_Ni")                                   # exclusions from datasets.csv
    xs.show("BT2_XMCD_NI_Ni", exclude=["i10-1-44475.nxs"])      # preview another choice
    xs.show("BT2_XMCD_NI_Ni", exclude=[...], save=True, note="why")   # keep it (datasets.csv)
    xs.show(..., write=True)                                    # also write 04_processed + QC png

The numbers are produced by dichroscope.pipeline.run_dataset, i.e. exactly what run_all.py writes.
Figures, one per step:
  1  raw: detector signal, I0, mu = signal/I0 for every scan (excluded scans grey, dashed)
  2  scan matching (gain on the pre-edge) and the background + 2:1 two-step edge-jump fit on the
     helicity-averaged reference (pre/post windows shaded)
  3  normalised scans (edge jump = 1, or L3 extremum = 1 if the edge jump is not determinable) and
     each scan's deviation from the median of its polarisation group -> spot 'too off' scans here
  4  dichroism: PC-NC as measured, the linear baseline through the pre/post windows, the corrected
     XMCD with scan-to-scan error; XLD = LV-LH
  5  sum rules (TEY XMCD): mu+ + mu- with the step background, the integrals r, p, q
plus a per-scan table (gain, post-edge level, rms deviation / group median, status).
"""
import os

import numpy as np
import matplotlib.pyplot as plt

from . import pipeline
from .edges import EDGES  # noqa: F401  (xs.EDGES in notebooks)

COL = {"pc": "#2a78d6", "nc": "#eb6834", "lh": "#2a78d6", "lv": "#eb6834", "": "#1b1b1b", "xas": "#1b1b1b"}
GREY, INK, MUTED, NOTE, SHADE = "#a8a79e", "#1b1b1b", "#6b6b66", "#b3261e", "#eeede8"
_ROOT = None
_INDEX = None          # None: 03_analysis/datasets.csv (paper)
_OUT = None            # None: 04_processed/v2 + 07_figures/qc (paper)


def set_index(path, out_base=None):
    """Use another dataset list (e.g. FeI2_not_in_paper/datasets_FeI2.csv) and output folder."""
    global _INDEX, _OUT
    _INDEX = os.path.abspath(path)
    _OUT = os.path.abspath(out_base) if out_base else None


def set_root(path):
    """Project folder (project.toml) or XMCD_paper-layout folder used by show()/overview()."""
    global _ROOT
    _ROOT = os.path.abspath(path)


set_project = set_root


def root():
    if _ROOT:
        return _ROOT
    d = os.path.abspath(os.getcwd())
    for _ in range(5):
        if os.path.exists(os.path.join(d, "project.toml")) or os.path.exists(
                os.path.join(d, "03_analysis", "datasets.csv")):
            return d
        d = os.path.dirname(d)
    raise FileNotFoundError("project folder not found - call steps.set_root(path)")


# figure sink: None -> pyplot (notebooks); a list -> matplotlib Figures are collected (GUI, reports)
_SINK = None


def _subplots(nrows, ncols, figsize=None, **kw):
    if _SINK is None:
        return plt.subplots(nrows, ncols, figsize=figsize, **kw)
    from matplotlib.figure import Figure
    fig = Figure(figsize=figsize)
    return fig, fig.subplots(nrows, ncols, **kw)


def _emit(fig):
    if _SINK is None:
        plt.show()
    else:
        _SINK.append(fig)


def figures(dataset_id, detector="TEY", exclude=None, xlim=None, project=None):
    """Same as show() but returns (pipeline result, [Figure, ...], printed text) without displaying anything."""
    import contextlib
    import io as _io
    global _SINK, _ROOT
    old_sink, old_root = _SINK, _ROOT
    _SINK = []
    if project is not None:
        _ROOT = project if isinstance(project, str) else project.root
    buf = _io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            out = show(dataset_id, detector, exclude=exclude, xlim=xlim, _project=project)
        figs = _SINK
    finally:
        _SINK, _ROOT = old_sink, old_root
    return out, figs, buf.getvalue()


def overview(beamtime=None, detector="TEY"):
    """Table of the datasets (optionally one beamtime) with the summary of the last run_all.py."""
    import csv
    summ = {}
    from .project import as_project
    p = (os.path.join(_OUT, "processed", detector, "summary.csv") if _OUT else
         os.path.join(as_project(root()).processed_dir(detector), "summary.csv"))
    if os.path.exists(p):
        with open(p, newline="", encoding="utf-8", errors="replace") as f:
            summ = {r["id"]: r for r in csv.DictReader(f)}
    rows = [r for r in as_project(root(), index=_INDEX).rows()
            if (beamtime is None or r.get("beamtime") == beamtime) and r.get("kind") not in ("HYST", "SKIP")]
    print(f"{'id':26s} {'sample':7s} {'scans':13s} {'excluded':28s} {'norm':5s} {'flags':5s} note")
    for r in rows:
        s = summ.get(r["id"], {})
        nfl = len([x for x in (s.get("flags") or "").split(" | ") if x])
        st = (s.get("norm") or "") if (s.get("status") or "ok") == "ok" else "FAIL"
        scans = (f"{r.get('first_scan') or ''}-{(r.get('last_scan') or '')[-2:]}" if r.get("first_scan")
                 else f"{len([x for x in (r.get('files') or '').split(';') if x])} files")
        print(f"{r['id']:26s} {(r.get('sample') or ''):7s} {scans:13s} "
              f"{(r.get('exclude') or '-'):28s} {st:5s} {nfl:<5d} {(r.get('note') or '')[:60]}")


def _shade(ax, res):
    for a, b in (res["pre"], res["post"]):
        ax.axvspan(a, b, color=SHADE, lw=0, zorder=0)


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(direction="out", length=3)


def _legend_pol(ax, pols, extra=()):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=COL.get(p, INK), lw=1.2, label=p.upper() or "XAS") for p in sorted(set(pols))]
    h += list(extra)
    ax.legend(handles=h, fontsize=7, frameon=False)


def scan_rows(out):
    """Per-scan table: (file, pol, gain, post-edge level, rms/median deviation, status)."""
    res, d = out["res"], out["res"]["detail"]
    E = res["E"]
    mpost = (E >= res["post"][0]) & (E <= res["post"][1])
    groups = {}
    for f, p in zip(d["files"], d["pols"]):
        groups.setdefault(p, []).append(f)
    dev = {}
    for p, fl in groups.items():
        Y = np.array([d["normalised"][f] for f in fl if f in d["normalised"]])
        if len(Y) < 2:
            continue
        med = np.median(Y, axis=0)
        rms = {f: float(np.sqrt(((d["normalised"][f] - med) ** 2).mean())) for f in fl if f in d["normalised"]}
        mr = np.median(list(rms.values())) or np.nan
        dev.update({f: (v, v / mr) for f, v in rms.items()})
    flagged = " ".join(res["flags"])
    rows = []
    for s in out["scans"]:
        f = s["file"]
        if f in out["excluded"]:
            st = "EXCLUDED"
        elif f not in d["normalised"]:
            st = "dropped (empty)"
        else:
            st = "outlier?" if f"{f} (" in flagged else "used"
        y = d["normalised"].get(f)
        rows.append((f, s["pol"] or "-", d["gains"].get(f, np.nan),
                     float(y[mpost].mean()) if y is not None and mpost.any() else np.nan,
                     dev.get(f, (np.nan, np.nan))[1], st))
    return rows


def _scan_table(out):
    rows = scan_rows(out)
    print(f"\n{'file':18s} {'pol':4s} {'gain':>7s} {'post-edge':>9s} {'rms/med':>8s}  status")
    for f, p, g, pe, rr, st in rows:
        print(f"{f:18s} {p:4s} {g:7.3f} {pe:9.3f} {rr:8.2f}  {st}")
    print("gain = pre-edge level of the I0-normalised scan relative to the matched reference; "
          "post-edge = mean normalised level in the post-edge window (should be ~1 for edge normalisation); "
          "rms/med = rms deviation from the median of its polarisation group / typical value (>3: outlier)")


def show(dataset_id, detector="TEY", exclude=None, save=False, note=None, write=False, xlim=None, _project=None):
    """Plot every processing step of one dataset (see module docstring). Returns the pipeline result."""
    R = _project if _project is not None and not isinstance(_project, str) else root()
    if isinstance(dataset_id, dict):          # a row not (yet) in the index, e.g. from the GUI file list
        row, dataset_id = dataset_id, dataset_id["id"]
    else:
        row = pipeline.get_row(R, dataset_id, index=_INDEX)
    out = pipeline.run_dataset(row, R, detector, exclude=exclude, curves=True)
    res, d, scans = out["res"], out["res"]["detail"], out["scans"]
    E, el, kind = res["E"], row["edge"], row["kind"]
    meta = res["meta"]
    fmt = lambda v, n=2: "-" if v is None else f"{v:.{n}f}"
    src = "datasets.csv" if exclude is None else "this call (not saved)" if not save else "this call (saved)"
    print(f"{dataset_id}: {row['sample']}, {el} edge, {kind}, {detector}; scans {row['first_scan']}-{row['last_scan']}")
    print(f"  from the files: B = {fmt(meta['field'])} T, T = {fmt(meta['temp'], 1)} K, pitch = {fmt(meta['pitch'], 1)} deg")
    print(f"  excluded ({src}): {', '.join(out['excluded']) or 'none'}")
    wl = res["white_line_ratio"]
    print(f"  normalisation: {res['norm_mode']}" + (f" (white line / edge jump = {wl:.2f})" if wl is not None else "")
          + (f";  PC/NC post-edge mismatch = {100 * res['pcnc_post_mismatch']:+.1f} %"
             if res.get("pcnc_post_mismatch") is not None else ""))
    if row.get("note"):
        print(f"  note: {row['note']}")
    for fl in res["flags"]:
        print(f"  QC: {fl}")
    for line in out["extra"]:
        print(f"  {line}")
    xl = xlim or (E[0], E[-1])

    # 1 raw
    fig, ax = _subplots(1, 3, figsize=(12, 3.2))
    for s in scans:
        excl = s["file"] in out["excluded"]
        kw = dict(color=GREY if excl else COL.get(s["pol"], INK), lw=0.8, ls="--" if excl else "-",
                  alpha=0.9)
        ax[0].plot(s["energy"], s["mu"] * s["i0"], **kw)
        ax[1].plot(s["energy"], s["i0"], **kw)
        ax[2].plot(s["energy"], s["mu"], **kw)
    for a, t in zip(ax, ("detector signal", "I$_0$", r"$\mu$ = signal / I$_0$")):
        a.set_title(t, fontsize=9)
        a.set_xlabel("photon energy (eV)")
        a.set_xlim(*xl)
        _style(a)
    _shade(ax[2], res)
    from matplotlib.lines import Line2D
    _legend_pol(ax[2], [s["pol"] for s in scans],
                [Line2D([], [], color=GREY, ls="--", label="excluded")] if out["excluded"] else [])
    fig.suptitle(f"Step 1  raw scans - {dataset_id} ({detector})", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    _emit(fig)

    # 2 matching + background
    fig, ax = _subplots(1, 2, figsize=(12, 3.4))
    for f, p, m in zip(d["files"], d["pols"], d["matched"]):
        ax[0].plot(E, m, color=COL.get(p, INK), lw=0.8)
    ax[0].set_title("scans after gain matching on the pre-edge (pre/post windows shaded)", fontsize=9)
    ax[1].plot(E, d["ref"], color=INK, lw=1.0, label="averaged reference")
    ax[1].plot(E, d["bg"], color=MUTED, lw=1.0, ls="--", label="linear background")
    if res["steps"] is not None:
        from .normalise import two_step
        ax[1].plot(E, d["bg"] + d["J_edge"] * two_step(E, *res["steps"]), color=NOTE, lw=1.0,
                   label=f"background + edge jump J x 2:1 step  (J = {d['J_edge']:.3g})")
    ax[1].set_title("background + edge jump, fitted jointly on pre+post windows", fontsize=9)
    ax[1].legend(fontsize=7, frameon=False)
    for a in ax:
        _shade(a, res)
        a.set_xlabel("photon energy (eV)")
        a.set_xlim(*xl)
        _style(a)
    fig.suptitle("Step 2  scan matching and background", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    _emit(fig)

    # 3 normalised scans + deviation from the group median
    fig, ax = _subplots(1, 2, figsize=(12, 3.4))
    flagged = " ".join(res["flags"])
    groups = {}
    for f, p in zip(d["files"], d["pols"]):
        if f in d["normalised"]:
            groups.setdefault(p, []).append(f)
    for p, fl in groups.items():
        Y = np.array([d["normalised"][f] for f in fl])
        med = np.median(Y, axis=0)
        for f in fl:
            out_l = f"{f} (" in flagged
            ax[0].plot(E, d["normalised"][f], color=NOTE if out_l else COL.get(p, INK), lw=0.6, alpha=0.6)
            ax[1].plot(E, d["normalised"][f] - med, color=NOTE if out_l else COL.get(p, INK), lw=0.8,
                       label=f"{f} ({p})")
    for key in ("pc", "nc", "lh", "lv"):
        if key in res:
            ax[0].plot(E, res[key], color=COL[key], lw=1.6, label=f"{key.upper()} average")
    if "xas" in res and res["kind"] not in ("XMCD", "XMLD"):
        ax[0].plot(E, res["xas"], color=INK, lw=1.6, label="average")
    ax[0].set_title("normalised scans (red: flagged outlier) and averages", fontsize=9)
    ax[0].legend(fontsize=7, frameon=False)
    ax[1].axhline(0, color=GREY, lw=0.6)
    ax[1].set_title("each scan minus the median of its polarisation group", fontsize=9)
    ax[1].legend(fontsize=6, frameon=False, ncol=2)
    for a in ax:
        _shade(a, res)
        a.set_xlabel("photon energy (eV)")
        a.set_xlim(*xl)
        _style(a)
    fig.suptitle(f"Step 3  normalisation ({res['norm_mode']})", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    _emit(fig)

    # 4 dichroism
    if kind in ("XMCD", "XMLD"):
        fig, ax = _subplots(1, 1, figsize=(12, 3.2))
        if kind == "XMCD":
            raw = res["xmcd"]
            base = raw - res["xmcd_blc"]
            ax.plot(E, raw, color=GREY, lw=0.9, label=r"$\mu^+-\mu^-$ as measured")
            ax.plot(E, base, color=MUTED, lw=0.9, ls="--", label="linear baseline (pre/post windows)")
            ax.fill_between(E, res["xmcd_blc"] - res["xmcd_err"], res["xmcd_blc"] + res["xmcd_err"],
                            color="#b7d3f6", lw=0)
            ax.plot(E, res["xmcd_blc"], color=INK, lw=1.1, label="XMCD, baseline removed (+- scan-to-scan error)")
        else:
            ax.fill_between(E, res["xmld"] - res["xmld_err"], res["xmld"] + res["xmld_err"], color="#b7d3f6", lw=0)
            ax.plot(E, res["xmld"], color=INK, lw=1.1, label="LV - LH (+- scan-to-scan error)")
        ax.axhline(0, color=GREY, lw=0.6)
        ax.legend(fontsize=7, frameon=False)
        _shade(ax, res)
        ax.set_xlabel("photon energy (eV)")
        ax.set_xlim(*xl)
        _style(ax)
        fig.suptitle(f"Step 4  {'XMCD' if kind == 'XMCD' else 'linear dichroism'}", fontsize=10, x=0.01, ha="left")
        fig.tight_layout()
        _emit(fig)

    # 5 sum rules
    sr = out.get("sumrules")
    if sr is not None:
        c = sr["curves"]
        fig, ax = _subplots(1, 3, figsize=(12, 3.2))
        ax[0].plot(c["E"], c["mu_sum"], color=INK, lw=1.0, label=r"$\mu^++\mu^-$")
        ax[0].plot(c["E"], c["step"], color=NOTE, lw=1.0, label=f"2:1 step, h = {sr['step']:.3g}")
        ax[0].legend(fontsize=7, frameon=False)
        ax[1].plot(c["Ei"], c["int_r"], color=INK, lw=1.0)
        ax[1].axhline(sr["r"], color=GREY, lw=0.6)
        ax[1].set_title(f"r = integral of ($\\mu^++\\mu^-$ - step) = {sr['r']:.3g}", fontsize=9)
        ax[2].plot(c["Ei"], c["int_dmu"], color=INK, lw=1.0)
        ax[2].axvline(c["split"], color=GREY, lw=0.6, ls="--")
        ax[2].axhline(0, color=GREY, lw=0.6)
        ax[2].plot([c["split"]], [sr["p"]], "o", color=COL["pc"], ms=5, label=f"p = {sr['p']:.3g} (L3)")
        ax[2].plot([c["Ei"][-1]], [sr["q"]], "o", color=COL["nc"], ms=5, label=f"q = {sr['q']:.3g} (L3+L2)")
        ax[2].set_title("integral of the baseline-corrected XMCD", fontsize=9)
        ax[2].legend(fontsize=7, frameon=False)
        for a in ax:
            a.set_xlabel("photon energy (eV)")
            _style(a)
        ax[0].set_title("XAS sum and step background", fontsize=9)
        t = (f"m_orb/m_spin_eff = 2q/(9p-6q) = {sr['ratio']:+.3f}")
        if res["norm_mode"] == "edge":
            t += (f";   m_spin_eff = -(6p-4q) n_h/r = {sr['m_spin_eff']:+.3f},  m_orb = -4q n_h/(3r) = "
                  f"{sr['m_orb']:+.3f} mu_B  (n_h = {sr['n_h']}, P_circ = 1, no jj correction)")
        fig.suptitle(f"Step 5  sum rules:  {t}", fontsize=9, x=0.01, ha="left")
        fig.tight_layout()
        _emit(fig)

    _scan_table(out)
    if save:
        if exclude is None:
            print("\nsave=True needs exclude=[...]: nothing written")
        else:
            pipeline.set_exclude(R, dataset_id, list(exclude), note, index=_INDEX)
            print(f"\n{os.path.basename(_INDEX or 'datasets.csv')}: {dataset_id} exclude = {';'.join(exclude) or '(none)'}")
    if write:
        p = pipeline.write_outputs(out, R, detector, out_base=_OUT)
        print(f"written: {p}  (summary.csv is only rebuilt by run_all.py)")
    return out
