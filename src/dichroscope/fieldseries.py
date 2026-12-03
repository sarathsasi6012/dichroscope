"""Element-specific hysteresis from field-dependent XMCD spectra ("FeLongHyst" series, beamtime 2).

At each field value the beamline recorded a PC/NC set of L-edge spectra (usually pc, nc, nc, pc).
For every field point:
  1. scans with the same field (consecutive files) form one group; groups without both helicities
     are skipped and reported
  2. common energy grid; each scan scaled to the group reference by a gain fitted on the pre-edge
  3. linear background fitted on the pre-edge of the averaged reference, subtracted from all scans
  4. XAS = (PC + NC)/2 and dichroism D = -(PC - NC)  (= mu+ - mu- for B > 0, as in process.py; the sign is
     NOT flipped with the field here, so the loop shows the reversal of the magnetisation)
  5. L3 asymmetry  A = integral_L3 D dE / integral_L3 XAS dE   (window L3-4 eV ... split)
     and the peak asymmetry D(E*)/XAS(E*) at the L3 extremum of D
     error: half the difference of A from the two PC/NC pairs (if >= 2 of each helicity)
A is proportional to the projected moment along the beam (for a fixed spectral shape). For 3d ions the L3
XMCD is negative for a moment along +B in this convention, so the loop is plotted as M = -A (positive along
+B): an element-specific magnetisation loop in arbitrary units. Works for short scans (695-717 eV) without an L2
or post-edge region, because only the pre-edge and L3 are used.
"""
import csv
import os

import numpy as np

from .edges import EDGES
from .fileio import save_figure, new_figure


def group_by_field(scans, tol=2e-3):
    """Consecutive scans with the same field (|dB| < tol T) and pitch form one group."""
    groups, cur = [], []
    for s in scans:
        if cur:
            f0, p0 = cur[0]["field"], cur[0]["pitch"]
            same_f = (s["field"] is not None and f0 is not None and abs(s["field"] - f0) < tol)
            same_p = (s["pitch"] is None or p0 is None or abs(s["pitch"] - p0) < 0.5)
            if not (same_f and same_p):
                groups.append(cur)
                cur = []
        cur.append(s)
    if cur:
        groups.append(cur)
    return groups


def _grid(scans):
    lo = max(s["energy"][0] for s in scans)
    hi = min(s["energy"][-1] for s in scans)
    step = np.median(np.concatenate([np.diff(s["energy"]) for s in scans]))
    return np.arange(lo, hi + 0.5 * step, step)


def _trap(y, x):
    f = getattr(np, "trapezoid", None) or np.trapz
    return float(f(y, x))


def asymmetry(group, element="Fe", pre=None, l3_window=None):
    e = EDGES[element]
    E = _grid(group)
    pre = pre or (max(e["pre"][0], E[0]), min(e["pre"][1], e["L3"] - 4.0))
    if pre[1] - pre[0] < 2.0:                           # short scans: first 4 eV
        pre = (E[0], E[0] + 4.0)
    l3w = l3_window or (e["L3"] - 4.0, min(e["split"], E[-1]))
    MU = np.array([np.interp(E, s["energy"], s["mu"]) for s in group])
    pols = [s["pol"] for s in group]
    mpre = (E >= pre[0]) & (E <= pre[1])
    ref = MU.mean(axis=0)
    MU = MU / (MU[:, mpre].mean(axis=1, keepdims=True) / ref[mpre].mean())
    ref = MU.mean(axis=0)
    base = np.polyval(np.polyfit(E[mpre], ref[mpre], 1), E)
    MU = MU - base
    pc = [m for m, p in zip(MU, pols) if p == "pc"]
    nc = [m for m, p in zip(MU, pols) if p == "nc"]
    if not pc or not nc:
        return None
    PC, NC = np.mean(pc, axis=0), np.mean(nc, axis=0)
    xas, D = 0.5 * (PC + NC), -(PC - NC)
    m3 = (E >= l3w[0]) & (E <= l3w[1])
    if m3.sum() < 2:
        raise ValueError(f"{element} L3 window {l3w[0]:.1f}-{l3w[1]:.1f} eV not inside the scans "
                         f"({E[0]:.1f}-{E[-1]:.1f} eV): wrong element/edge for these files?")
    den = _trap(xas[m3], E[m3])
    A = _trap(D[m3], E[m3]) / den if den else np.nan
    k = np.argmax(np.abs(D[m3]))
    A_peak = D[m3][k] / xas[m3][np.argmax(xas[m3])] if xas[m3].max() else np.nan
    err = np.nan
    if len(pc) >= 2 and len(nc) >= 2 and den:           # two independent PC/NC pairs
        a1 = _trap(-(pc[0] - nc[0])[m3], E[m3]) / den
        a2 = _trap(-(pc[-1] - nc[-1])[m3], E[m3]) / den
        err = abs(a1 - a2) / 2
    return dict(E=E, xas=xas, xmcd=D, A=A, M=-A, A_err=err, A_peak=A_peak, E_peak=float(E[m3][k]),
                n_pc=len(pc), n_nc=len(nc), pre=pre, l3=l3w, PC=PC, NC=NC, l3_area=den)


def run_series(scans, element="Fe"):
    """Returns (points, skipped, info). points: one dict per field group, in measurement order."""
    pts, skipped = [], []
    for g in group_by_field(scans):
        files = [s["file"] for s in g]
        r = asymmetry(g, element)
        if r is None:
            skipped.append(f"{files[0]}..{files[-1]} (B = {g[0]['field']}): only one helicity")
            continue
        temps = [s["temp"] for s in g if s["temp"] is not None]
        r.update(field=float(np.mean([s["field"] for s in g])),
                 temp=float(np.mean(temps)) if temps else None,
                 pitch=g[0]["pitch"], files=files, sample=g[0].get("sample_name"))
        pts.append(r)
    info = dict(pitches=sorted({round(p["pitch"], 1) for p in pts if p["pitch"] is not None}),
                samples=sorted({p["sample"] for p in pts if p["sample"]}),
                fields=(min(p["field"] for p in pts), max(p["field"] for p in pts)) if pts else None)
    return pts, skipped, info


def save_series(pts, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["index", "field_T", "M_rel", "A_L3", "A_L3_err", "A_peak", "E_peak_eV", "temp_K", "pitch_deg",
                    "n_pc", "n_nc", "first_file", "last_file", "sample_name"])
        for i, p in enumerate(pts):
            w.writerow([i, f"{p['field']:.5f}", f"{p['M']:.6g}", f"{p['A']:.6g}", f"{p['A_err']:.3g}", f"{p['A_peak']:.6g}",
                        f"{p['E_peak']:.2f}", "" if p["temp"] is None else f"{p['temp']:.2f}",
                        "" if p["pitch"] is None else f"{p['pitch']:.1f}", p["n_pc"], p["n_nc"],
                        p["files"][0], p["files"][-1], p["sample"] or ""])


def plot_series(pts, path, title=""):
    fig, ax = new_figure(1, 2, figsize=(9.5, 3.6), gridspec_kw=dict(width_ratios=[1.2, 1], wspace=0.3))
    B = np.array([p["field"] for p in pts])
    A = np.array([p["M"] for p in pts])
    Ae = np.array([p["A_err"] for p in pts])
    n = len(B)
    # sweep direction from the sign of the step INTO each point (the first point takes the next step's sign), so the
    # turning point at +-Bmax belongs to the branch that reached it (np.gradient gives 0 there: point not drawn)
    if n > 1:
        d = np.sign(np.diff(B, prepend=B[0]))
        d[0] = np.sign(B[1] - B[0])
        for i in range(1, n):                          # repeated field values: keep the current direction
            if d[i] == 0:
                d[i] = d[i - 1]
    else:
        d = np.zeros(n)
    for sgn, c, lab in ((-1, "#2a78d6", "field decreasing"), (1, "#eb6834", "field increasing")):
        m = d == sgn
        ax[0].errorbar(B[m], A[m], yerr=np.nan_to_num(Ae[m]), fmt="o", ms=3, color=c, lw=0.8, label=lab)
    ax[0].plot(B, A, color="#c3c2b7", lw=0.6, zorder=0)
    ax[0].axhline(0, color="#898989", lw=0.5)
    ax[0].axvline(0, color="#898989", lw=0.5)
    ax[0].set_xlabel("field (T)")
    ax[0].set_ylabel("$-$L$_3$ XMCD asymmetry (along +B)")
    ax[0].legend(frameon=False, fontsize=7)
    ax[0].set_title(title, fontsize=9)
    if pts:
        for p, c in ((pts[int(np.argmax(B))], "#1b1b1b"), (pts[int(np.argmin(B))], "#8a3b00")):
            ax[1].plot(p["E"], p["xmcd"], color=c, lw=1.0, label=f"B = {p['field']:+.3f} T")
        ax[1].plot(pts[0]["E"], pts[0]["xas"] / max(pts[0]["xas"].max(), 1e-12) * np.abs(pts[0]["xmcd"]).max(),
                   color="#c3c2b7", lw=0.8, label="XAS (scaled)")
        ax[1].axvspan(*pts[0]["l3"], color="#eeede8", lw=0, zorder=0, label="L$_3$ window")
        ax[1].axhline(0, color="#898989", lw=0.5)
        ax[1].set_xlabel("photon energy (eV)")
        ax[1].set_ylabel(r"$\mu^+-\mu^-$ (pre-edge subtracted)")
        ax[1].legend(frameon=False, fontsize=7)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    save_figure(fig, path, dpi=150, bbox_inches="tight")
    pass  # Figure objects are garbage-collected (no pyplot state)


# ------------------------------------------------------------------------------------------------------------
# Quality control, fixed-energy asymmetry, lineshape check and per-field sum rules (added 2026-11-17)
# ------------------------------------------------------------------------------------------------------------
def _reference_shape(pts, frac=0.8):
    """XMCD lineshape at high field: mean of D(E) * sign(B) over the points with |B| >= frac * B_max."""
    B = np.array([p["field"] for p in pts])
    bmax = np.nanmax(np.abs(B))
    sel = [p for p in pts if abs(p["field"]) >= frac * bmax and p["field"] != 0]
    E = pts[0]["E"]
    D = np.mean([np.interp(E, p["E"], p["xmcd"]) * np.sign(p["field"]) for p in sel], axis=0)
    return E, D


def enrich(pts, element="Fe", low_frac=0.4):
    """Adds to every field point:
      A_fixed   (PC - NC)/(PC + NC) at E*, the energy of the L3 extremum of the HIGH-FIELD XMCD (one energy for
                the whole series, unlike A_peak whose energy follows the noise at low field). Same quantity as
                the fixed-energy sweeps (dichroscope.hysteresis), so the two can be overlaid; positive along +B.
      shape_r   correlation of D(E) in the L3 window with the high-field lineshape (sign of B removed):
                ~1 = same lineshape (A is then proportional to <m_z>), lower = lineshape change or noise
      ratio     m_orb/m_spin,eff = 2q/(9p - 6q) from sumrules.analyse, if the scans reach the post-edge window
      masked / why   'low signal' if the L3 area < low_frac x median (edge signal lost), 'spike' for isolated
                outliers of A_fixed along the measurement order
    Returns E*."""
    from . import sumrules
    from .hysteresis import _spikes
    if not pts:
        return None
    E_ref, D_ref = _reference_shape(pts)
    l3 = pts[0]["l3"]
    m3 = (E_ref >= l3[0]) & (E_ref <= l3[1])
    e_star = float(E_ref[m3][np.argmax(np.abs(D_ref[m3]))])
    e = EDGES[element]
    for p in pts:
        E = p["E"]
        pc, nc = np.interp(e_star, E, p["PC"]), np.interp(e_star, E, p["NC"])
        p["A_fixed"] = float((pc - nc) / (pc + nc)) if (pc + nc) > 0 else np.nan
        p["X_pc"], p["X_nc"] = float(pc), float(nc)
        d = np.interp(E_ref[m3], E, p["xmcd"])
        r = np.corrcoef(d, D_ref[m3])[0, 1] if np.std(d) > 0 else np.nan
        p["shape_r"] = float(r * np.sign(p["field"])) if p["field"] != 0 else float(abs(r))
        p["ratio"] = None
        if E[-1] >= e["post"][0] + 2.0:
            try:
                sr = sumrules.analyse(E, p["PC"], p["NC"], element, sign=-np.sign(p["field"]) or 1.0)
                p["ratio"] = float(sr["ratio"])
            except Exception:
                pass
    area = np.array([p["l3_area"] for p in pts], float)
    med = np.nanmedian(np.abs(area))
    low = ~np.isfinite(area) | (area < low_frac * med)
    A = np.array([p["A_fixed"] for p in pts], float)
    spk = np.zeros(len(pts), bool)
    for idx in branches(pts):                          # spikes within each monotonic branch
        sub = _spikes(A[idx], ~low[idx] & np.isfinite(A[idx]))
        spk[idx] |= sub                                # the shared turning point keeps a flag from either branch
    for i, p in enumerate(pts):
        p["masked"] = bool(low[i] or spk[i])
        p["why"] = "low signal" if low[i] else ("spike" if spk[i] else "")
    return e_star


def branches(pts):
    """Index arrays of the monotonic field segments (down / up), in measurement order; zero steps join the
    current segment."""
    B = np.array([p["field"] for p in pts], float)
    segs, cur, sgn = [], [0], 0
    for i in range(1, len(B)):
        d = np.sign(round(B[i] - B[i - 1], 6))
        if d == 0 or sgn == 0 or d == sgn:
            cur.append(i)
            sgn = sgn or d
        else:
            segs.append((sgn, cur))
            cur, sgn = [i - 1, i], d
    segs.append((sgn, cur))
    return [np.array(c) for _, c in segs]


def as_loop(pts, e_star, element="Fe"):
    """Series -> the loop structure of dichroscope.hysteresis (longest down and longest up segment), so that the
    same masking, symmetrisation, opening test and figure are used as for the fixed-energy sweeps."""
    from . import hysteresis as hy
    B = np.array([p["field"] for p in pts], float)
    segs = branches(pts)
    down = [s for s in segs if len(s) > 2 and B[s[-1]] < B[s[0]]]
    up = [s for s in segs if len(s) > 2 and B[s[-1]] > B[s[0]]]
    pick = lambda L: max(L, key=len) if L else None
    out = {}
    pre = pts[0]["pre"]
    for name, idx in (("down", pick(down)), ("up", pick(up))):
        if idx is None:
            out[name] = None
            continue
        sel = [pts[i] for i in idx]
        A = np.array([p["A_fixed"] for p in sel])
        mk = np.array([p["masked"] for p in sel])
        out[name] = dict(B=B[idx], asym=np.where(mk, np.nan, A), asym_raw=A, masked=mk,
                         why=np.array([p["why"] for p in sel]), pair=("pc", "nc"),
                         E_pre=0.5 * (pre[0] + pre[1]), E_main=e_star, A_E={e_star: np.where(mk, np.nan, A)},
                         Xa=np.array([p["X_pc"] for p in sel]), Xb=np.array([p["X_nc"] for p in sel]),
                         files=[f for p in sel for f in p["files"]])
    rng = round(float(np.nanmax(np.abs(B))), 3)
    sel = [x for x in (pick(down), pick(up)) if x is not None]
    used = len(set(np.concatenate(sel).tolist())) if sel else 0     # the turning point is in both branches
    return dict(range=rng, down=out["down"], up=out["up"],
                metrics=hy.loop_metrics(out["down"], out["up"]), n_unused=len(pts) - used)


def save_series_v2(pts, path):
    """CSV with all per-field quantities (old columns kept)."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["index", "field_T", "M_rel", "A_L3", "A_L3_err", "A_peak", "E_peak_eV", "A_fixed", "shape_r",
                    "ratio_morb_mspin", "masked", "why", "temp_K", "pitch_deg", "n_pc", "n_nc", "first_file",
                    "last_file", "sample_name"])
        g = lambda v, fmt: "" if v is None or (isinstance(v, float) and not np.isfinite(v)) else fmt.format(v)
        for i, p in enumerate(pts):
            w.writerow([i, f"{p['field']:.5f}", g(p["M"], "{:.6g}"), g(p["A"], "{:.6g}"), g(p["A_err"], "{:.3g}"),
                        g(p["A_peak"], "{:.6g}"), f"{p['E_peak']:.2f}", g(p.get("A_fixed"), "{:.6g}"),
                        g(p.get("shape_r"), "{:.3f}"), g(p.get("ratio"), "{:.4f}"), int(p.get("masked", False)),
                        p.get("why", ""), g(p["temp"], "{:.2f}"), g(p["pitch"], "{:.1f}"), p["n_pc"], p["n_nc"],
                        p["files"][0], p["files"][-1], p["sample"] or ""])


def plot_series_qc(pts, e_star, path, title=""):
    """Lineshape and sum-rule check of a field series: (a) XMCD spectra at all fields (colour = B), (b) the same
    normalised to the L3 extremum (shape comparison), (c) shape correlation vs B, (d) m_orb/m_spin,eff vs B."""
    import matplotlib
    from matplotlib import cm, colors
    B = np.array([p["field"] for p in pts])
    bmax = np.nanmax(np.abs(B)) or 1.0
    norm = colors.Normalize(-bmax, bmax)
    cmap = matplotlib.colormaps["coolwarm"]
    fig, ax = new_figure(1, 4, figsize=(18, 3.9), gridspec_kw=dict(wspace=0.45))
    E_ref, D_ref = _reference_shape(pts)
    l3 = pts[0]["l3"]
    m3 = (E_ref >= l3[0]) & (E_ref <= l3[1])
    k_ref = np.argmax(np.abs(D_ref[m3]))
    for p in pts:
        if p.get("masked"):
            continue
        c = cmap(norm(p["field"]))
        ax[0].plot(p["E"], p["xmcd"], color=c, lw=0.7, alpha=0.8)
        if abs(p["field"]) >= 0.25 * bmax:
            d = np.interp(E_ref, p["E"], p["xmcd"])
            ax[1].plot(E_ref, d / d[m3][k_ref], color=c, lw=0.7, alpha=0.8)
    ax[1].plot(E_ref, D_ref / D_ref[m3][k_ref], color="k", lw=1.5, label="high-field mean")
    for a in ax[:2]:
        a.axvline(e_star, color="#2e7d32", lw=1.2)
        a.axvspan(*l3, color="#eeede8", lw=0, zorder=0)
        a.axhline(0, color="0.6", lw=0.5)
        a.set_xlabel("Photon energy (eV)")
        a.set_xlim(l3[0] - 3, min(E_ref[-1], l3[1] + 18))
    ax[0].set_ylabel(r"$\mu^+-\mu^-$ (pre-edge subtracted)")
    ax[0].set_title("XMCD at every field (colour = B)", fontsize=10)
    ax[1].set_ylim(-1.6, 1.6)
    ax[1].set_title("normalised to the L3 extremum (|B| ≥ ¼ B$_{max}$)", fontsize=10)
    ax[1].legend(fontsize=7, frameon=False)
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    fig.colorbar(sm, ax=ax[0], fraction=0.05, pad=0.02, label="B (T)")
    ok = np.array([not p.get("masked") for p in pts])
    r = np.array([p.get("shape_r", np.nan) for p in pts], float)
    ax[2].plot(B[ok], r[ok], "o", ms=3, color="#1f5fa8")
    ax[2].axhline(1, color="0.6", lw=0.5)
    ax[2].set_ylim(-1.05, 1.05)
    ax[2].set_xlabel("B (T)")
    ax[2].set_ylabel("correlation with high-field lineshape")
    ax[2].set_title("same lineshape? (1 = yes)", fontsize=10)
    q = np.array([np.nan if p.get("ratio") is None else p["ratio"] for p in pts], float)
    if np.isfinite(q).any():
        hi = ok & (np.abs(B) >= 0.25 * bmax) & np.isfinite(q)
        ax[3].plot(B[hi], q[hi], "o", ms=3, color="#c0392b")
        if hi.sum() > 2:
            ax[3].axhline(np.median(q[hi]), color="0.4", ls="--", lw=0.8, label=f"median {np.median(q[hi]):+.3f}")
            ax[3].legend(fontsize=7, frameon=False)
        ax[3].set_title("m$_{orb}$/m$_{spin,eff}$ = 2q/(9p − 6q), |B| ≥ ¼ B$_{max}$", fontsize=10)
    else:
        ax[3].text(0.5, 0.5, "scans stop before the L2 / post-edge:\nno sum rules", ha="center", va="center",
                   transform=ax[3].transAxes, fontsize=9, color="0.4")
        ax[3].set_title("sum-rule ratio", fontsize=10)
    ax[3].set_xlabel("B (T)")
    fig.suptitle(title, fontsize=11, y=1.03)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    save_figure(fig, path, dpi=140, bbox_inches="tight")
    pass  # Figure objects are garbage-collected (no pyplot state)
