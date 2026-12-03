"""Averaging of PC/NC (or LH/LV) scans into normalised XAS, XMCD, XMLD.

1. all scans on one energy grid
2. scan matching: "pre" = gain from the pre-edge level (default for XMCD); "affine" = gain + offset
   on pre+post windows (default for XMLD; systematic check for XMCD)
3. background (linear) + edge jump (2:1 arctan two-step) fitted ONCE on the averaged reference,
   identical transform for all scans -> edge jump 1  (normalising PC and NC separately leaks
   (scale error) x XAS into the XMCD)
4. outlier flag, averages, scan-to-scan standard errors
5. XMCD = mu+ - mu- = -sign(B) (PC - NC);  XMLD = LV - LH
"""
import numpy as np
from .edges import EDGES
from .normalise import _windows, edge_normalise, common_grid, linear_baseline


def process(scans, element, kind="XMCD", exclude=(), outlier_k=3.0, pre_order=1, joint_fit=True,
            match="pre"):
    """match = "pre":    each scan scaled by a gain so its pre-edge level equals the reference
                         (multiplicative drift; as in xmcd_utils_original). Residual PC/NC
                         post-edge mismatch is left for the linear XMCD baseline in sumrules.py.
       match = "affine": gain AND offset per scan fitted on pre+post windows (forces identical
                         edge jumps). Any true dichroism left in the post-edge window leaks into
                         the XMCD as (residual x XAS) - use only as a systematic check.
       run_all.py evaluates both and reports the difference as a systematic uncertainty.
       scans: list of dicts from read_scan (or synthetic, same keys).
       Returns a result dict with the averaged, normalised spectra and QC information."""
    scans = [s for s in scans if s["file"] not in set(exclude)]
    flags = []
    # drop scans whose signal is empty, constant or mostly non-finite (dead detector channel)
    valid = []
    for s in scans:
        mu = np.asarray(s["mu"], float)
        fin = np.isfinite(mu)
        en = np.asarray(s["energy"], float)
        if en.size and np.ptp(en) < 2.0:
            flags.append(f"{s['file']}: energy range {np.ptp(en):.2f} eV (aborted scan) - scan dropped")
            continue
        if mu.size < 10 or fin.mean() < 0.9 or np.nanstd(mu[fin]) == 0 or np.nanmean(np.abs(mu[fin])) == 0:
            flags.append(f"{s['file']}: signal empty/constant/non-finite - scan dropped")
            continue
        ok = fin & np.isfinite(en)
        if not ok.all():         # a few non-finite points (readers drop them already) must not blank the whole grid
            flags.append(f"{s['file']}: {int((~ok).sum())} non-finite point(s) dropped")
            s = dict(s, energy=en[ok], mu=mu[ok])
        valid.append(s)
    scans = valid
    if not scans:
        raise ValueError("no valid scans (detector channel empty?) " + "; ".join(flags))
    E = common_grid(scans)
    pre, post = _windows(element, E)
    if element in EDGES and (pre[1] > EDGES[element]["pre"][1] + 0.01 or post[0] < EDGES[element]["post"][0] - 0.01):
        flags.append(f"short scan {E[0]:.1f}-{E[-1]:.1f} eV: normalisation windows moved to "
                     f"pre {pre[0]:.1f}-{pre[1]:.1f}, post {post[0]:.1f}-{post[1]:.1f} eV "
                     "(post between L3 and L2 -> the joint 2:1 step fit still gives edge jump 1)")
    steps = (EDGES[element]["L3"], EDGES[element]["L2"]) if (joint_fit and element in EDGES) else None
    pairs = {"XMCD": ("pc", "nc"), "XMLD": ("lh", "lv")}.get(kind)
    groups, jumps = {}, {}
    # (a) all scans on one grid (flags must exist before the I0 check below)
    MU = [np.interp(E, s["energy"], s["mu"]) for s in scans]
    for s in scans:
        if s.get("n_bad_i0"):
            flags.append(f"{s['file']}: {s['n_bad_i0']} points with I0 ~ 0 dropped")
    w = ((E >= pre[0]) & (E <= pre[1])) | ((E >= post[0]) & (E <= post[1]))
    # (b) per-scan gain/offset match to the common reference, fitted ONLY on the pre/post windows
    #     (non-dichroic), so PC and NC end up on exactly the same scale:  mu_i ~ alpha_i*ref + beta_i
    ref = np.mean([m / m[w].mean() for m in MU], axis=0)
    if match not in ("pre", "affine"):
        raise ValueError("match must be 'pre' or 'affine'")
    for _ in range(2):                                   # iterate once with the matched reference
        matched = []
        mpre = (E >= pre[0]) & (E <= pre[1])
        for m in MU:
            if match == "affine":
                A = np.column_stack([ref[w], np.ones(w.sum())])
                (alpha, beta), *_ = np.linalg.lstsq(A, m[w], rcond=None)
            else:
                alpha, beta = m[mpre].mean() / ref[mpre].mean(), 0.0
            matched.append((m - beta) / alpha)
        ref = np.mean(matched, axis=0)
    # (c) background + edge jump ONCE, from the helicity-averaged reference; same transform for all
    yref, J = edge_normalise(E, ref, pre, post, pre_order, steps)
    bg = ref - yref * J                                   # background in raw units
    # (d) plausibility of the edge-jump normalisation: white-line maximum / edge jump.
    #     3d L2,3 edges: typically ~3-40. Outside [2, 60] (or J <= 0) the edge jump is not
    #     determinable (edge jump tiny vs. a curved background, foreign edge in a window,
    #     inverse-yield signal). Fallback: normalise to the signed L3 extremum (= +1), which
    #     also turns an inverse-fluorescence-yield dip into an absorption-like peak.
    norm_mode, wl_ratio = "edge", None
    if steps is not None:
        m3 = np.abs(E - steps[0]) < 3.0
        ext = yref[m3][np.argmax(np.abs(yref[m3]))] if m3.any() else np.nan
        wl_ratio = float(ext)
        if not (J > 0 and 2.0 <= ext <= 60.0):
            norm_mode = "peak"
            flags.append(f"edge-jump normalisation not reliable (white line/edge jump = {ext:.3g}, J = {J:.3g}): "
                         f"spectra normalised to the L3 extremum instead; sum rules give the ratio only")
            J = J * ext                                   # y/ext: L3 extremum -> +1
    detail = dict(files=[s["file"] for s in scans], pols=[s["pol"] for s in scans], mu=MU,
                  matched=matched, ref=ref, bg=bg, J_edge=J if norm_mode == "edge" else J / wl_ratio,
                  J=J, normalised={}, gains={})
    mpre = (E >= pre[0]) & (E <= pre[1])
    for s, m, mm in zip(scans, MU, matched):
        detail["gains"][s["file"]] = float(m[mpre].mean() / mm[mpre].mean()) if mm[mpre].mean() else np.nan
    for s, m in zip(scans, matched):
        y = (m - bg) / J
        detail["normalised"][s["file"]] = y
        key = s["pol"] if pairs else "xas"
        if pairs and key not in pairs:
            flags.append(f"{s['file']}: polarisation '{s['pol']}' not in {pairs} - ignored")
            continue
        groups.setdefault(key, []).append((s, y))
        jumps[s["file"]] = J
    # outliers
    for key, lst in groups.items():
        if len(lst) < 3:
            continue
        Y = np.array([y for _, y in lst])
        med = np.median(Y, axis=0)
        rms = np.sqrt(((Y - med) ** 2).mean(axis=1))
        thr = outlier_k * np.median(rms)
        for (s, _), r in zip(lst, rms):
            if r > thr and thr > 0:
                flags.append(f"{s['file']} ({key}): rms {r:.3g} > {outlier_k}x median ({np.median(rms):.3g}) - check")

    def mean_err(lst):
        # one scan: no scan-to-scan error -> NaN (not 0, which would read as "no uncertainty"; as in export)
        Y = np.array([y for _, y in lst])
        err = Y.std(axis=0, ddof=1) / np.sqrt(len(Y)) if len(Y) > 1 else np.full_like(Y[0], np.nan)
        return Y.mean(axis=0), err

    meta_vals = lambda k: [s[k] for s in scans if isinstance(s.get(k), (int, float))]
    meta = {k: (float(np.mean(meta_vals(k))) if meta_vals(k) else None) for k in ("field", "temp", "pitch")}
    res = dict(E=E, element=element, kind=kind, pre=pre, post=post, steps=steps, match=match,
               norm_mode=norm_mode, white_line_ratio=wl_ratio,
               flags=flags, meta=meta, detail=detail,
               scans_norm=[(s["file"], s["pol"], y) for k_, v in groups.items() for s, y in v],
               files={k: [s["file"] for s, _ in v] for k, v in groups.items()},
               jumps=jumps)
    if kind == "XMCD":
        if "pc" not in groups or "nc" not in groups:
            raise ValueError(f"need pc and nc scans, got {list(groups)}")
        pc, epc = mean_err(groups["pc"])
        nc, enc = mean_err(groups["nc"])
        B = meta["field"]
        sgn = -np.sign(B) if B not in (None, 0) and abs(B) > 1e-3 else -1.0
        if B is None or abs(B or 0) <= 1e-3:
            flags.append("field missing or ~0: XMCD sign assumes B > 0")
        fields = [s["field"] for s, _ in groups["pc"] + groups["nc"] if s.get("field") is not None]
        if fields and (min(fields) < 0 < max(fields)):
            flags.append("scans with both field signs in one dataset - split them in datasets.csv")
        res.update(pc=pc, nc=nc, xas=0.5 * (pc + nc), xmcd=sgn * (pc - nc),
                   xmcd_blc=linear_baseline(E, sgn * (pc - nc), pre, post),
                   xmcd_err=np.sqrt(epc ** 2 + enc ** 2), xas_err=0.5 * np.sqrt(epc ** 2 + enc ** 2),
                   xmcd_sign=float(sgn))
        # PC/NC consistency: after normalisation both must end on the same post-edge level. A mismatch
        # means the two helicities saw different amounts of absorber (beam/spot shift, magnified at
        # grazing incidence) and adds a term proportional to the XAS to the "XMCD".
        mp = (E >= post[0]) & (E <= post[1])
        if res.get("norm_mode") == "edge" and mp.any():
            a, b = pc[mp].mean(), nc[mp].mean()
            mis = (a - b) / (0.5 * (a + b))
            res["pcnc_post_mismatch"] = float(mis)
            if abs(mis) > 0.10:
                flags.append(f"PC/NC post-edge levels differ by {100 * mis:+.0f}% (> 10%): helicity-dependent "
                             f"spot/intensity change - XMCD contains a part proportional to the XAS")
    elif kind == "XMLD":
        if "lh" not in groups or "lv" not in groups:
            raise ValueError(f"need lh and lv scans, got {list(groups)}")
        lh, elh = mean_err(groups["lh"])
        lv, elv = mean_err(groups["lv"])
        res.update(lh=lh, lv=lv, xas=0.5 * (lh + lv), xmld=lv - lh,
                   xmld_err=np.sqrt(elh ** 2 + elv ** 2))
    else:
        xas, exas = mean_err(groups["xas"])
        res.update(xas=xas, xas_err=exas)
    return res
