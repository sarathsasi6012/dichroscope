"""
hysteresis.py -- element-specific XMCD (or XLD) asymmetry loops A(B) from fixed-energy field sweeps (I10).

Two file layouts occur (00_admin/HysteresisAnalysis.docx and the file inventory):

  grid    one file = one field branch, e.g. "scan ips_field 14 -14.1 1 pol ('pc','nc') energy (848, 852.9)
          macj216 macj217 macj218 macj219 5"  (BT1 14 T magnet; also "scan magnetField ... pol energy" on the
          electromagnet). /entry/<pref>16/data = I0, <pref>17 = TEY, <pref>18 = front photodiode (TFY),
          <pref>19 = side photodiode; each a 3-D array [field, polarisation, energy]; the axes are stored next
          to the data (<pref>16/ips_field or magnetField, /pol, /energy).
  single  one file = one field branch at ONE energy and ONE polarisation, e.g. "scan magnetField 1 -1.01 0.04
          macr16 macr17 macr18 2" (BT1 electromagnet, BT2 FeI2 44625-44640); the energy and polarisation are
          the instrument values. Four files (2 polarisations x 2 energies) make one branch.

Signal at each field B and polarisation p (energies E_pre below the edge, E_L3 on the L3 white line):

    X_p(B) = I(E_L3)/I0(E_L3) - I(E_pre)/I0(E_pre)                       (edge signal, background removed)
    A(B)   = (X_a - X_b) / (X_a + X_b)      (a, b) = (pc, nc)  -> XMCD asymmetry at E_L3
                                            (a, b) = (lh, lv)  -> linear-dichroism asymmetry (e.g. Mn2Au)

The ratio cancels everything that multiplies both helicities alike at a given field (I0 drift, the field
dependence of the TEY collection efficiency in the 14 T magnet); the pre-edge subtraction removes additive
backgrounds. A > 0 at B > 0 (A = (PC - NC)/(PC + NC) at L3; for 3d L3 the dichroism mu+ - mu- = -(PC - NC) is
negative for a moment parallel to B). What is measured is the XMCD at ONE energy divided by the XAS there: it is
proportional to the projection <m_z> of the element's moment only if the spectral shape does not change with field
(then the single-energy XMCD scales like the sum-rule integrals); it has no absolute scale (not in mu_B).

QC: an ideal loop obeys A_down(B) = -A_up(-B) (time reversal: field AND history reversed). The even part
    A_even(B) = [A_down(B) + A_up(-B)] / 2       (A_up taken at -B by linear interpolation)
is therefore an artefact (drift between the branches, helicity-dependent background, bad points) or an exchange
bias; its rms relative to A(B_max) is reported. The symmetrised loop A_sym(B) = [A_down(B) - A_up(-B)] / 2 is the
loop used for the numbers. Points with lost edge signal and isolated spikes are masked first (asymmetry()).
References: Stohr & Siegmann, Magnetism (Springer 2006), ch. 10; van der Laan & Figueroa, Coord. Chem. Rev.
277-278, 95 (2014).
"""
import os
import warnings
import numpy as np
from .fileio import save_figure, new_figure

PAIRS = (("pc", "nc"), ("lh", "lv"))
POL_PATH = "/entry/instrument/id/polarisation"
ENERGY_NAMES = ("energy", "energyh", "pgm_energy", "energyd")


def _dec(v):
    if isinstance(v, bytes):
        return v.decode(errors="ignore").strip().lower()
    return str(v).strip().lower()


# ----------------------------------------------------------------------------------------------- reading
def read_fixed(path, detector="TEY", beamline=None):
    """Read one fixed-energy field sweep (see dichroscope.io.i10.read_sweep). Returns dict(file, kind 'grid'|'single',
    field, i0, sig, pol, energy, temp, pitch, command)."""
    from .io import read_sweep
    return read_sweep(path, detector, beamline=beamline)


def _vary_axis(a, kind):
    """Axis along which a full-size axis array changes (None if it is constant or not full-size)."""
    a = np.asarray(a)
    if a.ndim != 3:
        return None
    for ax in range(3):
        idx = [0, 0, 0]
        idx[ax] = slice(None)
        v = a[tuple(idx)]
        if kind == "num":
            v = np.asarray(v, float)
            if np.nanmax(v) - np.nanmin(v) > 0.05:
                return ax
        elif len({_dec(x) for x in np.ravel(v)}) > 1:
            return ax
    return None


def _to_field_pol_energy(sig, i0, field, pol, energy):
    """Bring a 3-D sweep to the order [field, polarisation, energy] (the I10 order per HysteresisAnalysis.docx),
    checking it with the full-size axis arrays when they are stored that way."""
    ax_e = _vary_axis(energy, "num") if energy is not None else None
    ax_p = _vary_axis(pol, "str") if pol is not None else None
    ax_b = _vary_axis(field, "num")
    order = [ax_b, ax_p, ax_e]
    if None in order or len(set(order)) < 3:
        return sig, i0, field, pol, energy                   # cannot tell: keep the documented order
    t = lambda a: np.transpose(np.asarray(a), order) if a is not None and np.ndim(a) == 3 else a
    return t(sig), t(i0), t(field), t(pol), t(energy)


def _axis_values(v, shape, axis):
    """Values along one axis of an [nB, nP, nE] grid, whether stored full-size or 1-D."""
    if v is None:
        return np.arange(shape[axis])
    a = np.asarray(v)
    if a.ndim == len(shape):
        idx = [0] * len(shape)
        idx[axis] = slice(None)
        return a[tuple(idx)]
    return np.ravel(a)[:shape[axis]]


def _axis_labels(v, shape, axis):
    vals = _axis_values(v, shape, axis)
    labels = [_dec(x) for x in vals]
    if not any(lab in ("pc", "nc", "lh", "lv") for lab in labels):     # numbers or missing: I10 order
        if shape[axis] > 2:          # the order of more than two unlabelled columns cannot be guessed
            raise KeyError(f"{shape[axis]} polarisation columns without pc/nc/lh/lv labels: order unknown")
        labels = ["pc", "nc"][:shape[axis]]
    return labels


# ------------------------------------------------------------------------------------------- branches
def _field_1d(field, n):
    f = np.asarray(field, float)
    if f.ndim > 1:
        f = f.reshape(f.shape[0], -1).mean(axis=1)
    return f[:n]


def branch_from_grid(rec):
    """One grid file -> one branch: dict(B, mu{pol:{E: array}}, energies, files, temp, pitch)."""
    sig, i0 = rec["sig"], rec["i0"]
    with np.errstate(divide="ignore", invalid="ignore"):
        mu = sig / i0
    B = _field_1d(rec["field"], mu.shape[0])
    acc = {}
    for j, p in enumerate(rec["pol"]):           # a polarisation measured twice (pc, nc, nc, pc) is averaged
        for k, e in enumerate(rec["energy"]):
            acc.setdefault(p, {}).setdefault(float(e), []).append(mu[:, j, k])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN field points stay NaN (masked later)
        out = {p: {e: (v[0] if len(v) == 1 else np.nanmean(v, axis=0)) for e, v in d.items()} for p, d in acc.items()}
    return dict(B=B, mu=out, energies=sorted({float(e) for e in rec["energy"]}), files=[rec["file"]],
                temp=rec["temp"], pitch=rec["pitch"])


def _same_range(r1, r2, step):
    """Field ranges equal within 5 % or 1.5 field steps (readback values differ slightly between files)."""
    return abs(r1 - r2) <= max(0.05 * max(r1, r2), 1.5 * step, 0.01)


def branches_from_singles(recs, e_tol=0.6):
    """Group single-energy/single-polarisation files into branches (same direction and field range)."""
    groups = {}
    for r in recs:
        B = _field_1d(r["field"], len(np.ravel(r["sig"])))
        if B.size < 3:
            continue
        d = "down" if B[-1] < B[0] else "up"
        rng = float(np.nanmax(np.abs(B)))
        step = float(np.nanmedian(np.abs(np.diff(B))))
        key = next((k for k in groups if k[0] == d and _same_range(k[1], rng, step)), (d, rng))
        groups.setdefault(key, []).append((r, B))
    out = []
    for key, items in sorted(groups.items()):
        ref = items[0][1]
        grid = ref if ref[-1] > ref[0] else ref[::-1]
        es = []
        for r, _ in items:
            e = r["energy"]
            if not any(abs(e - x) < e_tol for x in es):
                es.append(e)
        es = sorted(es)
        mu = {}
        for r, B in items:
            e = min(es, key=lambda x: abs(x - r["energy"]))
            with np.errstate(divide="ignore", invalid="ignore"):
                y = np.ravel(r["sig"]) / np.ravel(r["i0"])
            ok = np.isfinite(B) & np.isfinite(y)          # a NaN point (I0 = 0) must not spread to its neighbours
            o = np.argsort(B[ok])
            Bs_, ys_ = B[ok][o], y[ok][o]
            # outside this file's own field range: NaN (no repeated end values)
            yi = np.interp(grid, Bs_, ys_, left=np.nan, right=np.nan) if Bs_.size >= 2 else np.full(grid.size, np.nan)
            mu.setdefault(r["pol"], {}).setdefault(e, []).append(yi)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mu = {p: {e: np.nanmean(v, axis=0) for e, v in d.items()} for p, d in mu.items()}
        Bout = grid if key[0] == "up" else grid[::-1]
        if key[0] == "down":
            mu = {p: {e: v[::-1] for e, v in d.items()} for p, d in mu.items()}
        temps = [r["temp"] for r, _ in items if r["temp"] is not None]
        pitches = [r["pitch"] for r, _ in items if r["pitch"] is not None]
        out.append(dict(B=Bout, mu=mu, energies=es, files=sorted(r["file"] for r, _ in items),
                        temp=float(np.mean(temps)) if temps else None,
                        pitch=float(np.mean(pitches)) if pitches else None))
    return out


def _spikes(A, valid, k=5.0, floor=0.005):
    """Isolated outliers: a point that differs from BOTH neighbours by > T in the same direction (a spike, not a
    step - the switching point of a square loop is kept). T = max(k * sigma, floor), sigma from the median
    absolute first difference of the valid points."""
    n = len(A)
    idx = np.where(valid)[0]
    out = np.zeros(n, bool)
    if idx.size < 5:
        return out
    d = np.diff(A[idx])
    sig = 1.4826 * np.nanmedian(np.abs(d - np.nanmedian(d))) / np.sqrt(2)
    T = max(k * sig, floor)
    for j, i in enumerate(idx):
        if 0 < j < idx.size - 1:
            l, r = A[idx[j - 1]], A[idx[j + 1]]
            if abs(A[i] - l) > T and abs(A[i] - r) > T and np.sign(A[i] - l) == np.sign(A[i] - r):
                out[i] = True
        else:                                        # end point: compare with the extrapolation of the next two
            j1, j2 = (j + 1, j + 2) if j == 0 else (j - 1, j - 2)
            pred = 2 * A[idx[j1]] - A[idx[j2]]
            if abs(A[i] - pred) > 2 * T and abs(A[i] - A[idx[j1]]) > 2 * T:
                out[i] = True
    return out


def asymmetry(branch, low_frac=0.3):
    """XMCD (or XLD) asymmetry A(B) of one branch at every L3 energy of the sweep:
        X_p = I/I0(E) - I/I0(E_pre),  A = (X_a - X_b) / (X_a + X_b).
    Points are MASKED (set to NaN in 'asym', kept in 'asym_raw') when the edge signal of either helicity drops
    below low_frac x its median (signal lost) or when A is an isolated spike (see _spikes).
    Returns dict(B, asym, asym_raw, masked, why, pair, E_pre, E_main, A_E{E: masked A}, Xa, Xb) or None."""
    pols = set(branch["mu"])
    pair = next((p for p in PAIRS if set(p) <= pols), None)
    if pair is None or len(branch["energies"]) < 2:
        return None
    a, b = pair
    es = branch["energies"]
    e_pre = es[0]
    A, X = {}, {}
    for e in es[1:]:
        if e not in branch["mu"][a] or e not in branch["mu"][b]:
            continue
        xa = branch["mu"][a][e] - branch["mu"][a][e_pre]
        xb = branch["mu"][b][e] - branch["mu"][b][e_pre]
        with np.errstate(divide="ignore", invalid="ignore"):
            A[e] = (xa - xb) / (xa + xb)
        X[e] = (xa, xb)
    if not A:
        return None
    Bb = np.abs(np.asarray(branch["B"], float))
    hi = Bb >= 0.5 * np.nanmax(Bb)

    def strength(e):
        v = np.abs(A[e][hi])
        v = v[np.isfinite(v)]
        return np.median(v) if v.size else -1.0
    e_main = max(A, key=strength)       # L3 energy with the strongest dichroism at high field
    xa, xb = X[e_main]
    raw = A[e_main]
    with np.errstate(invalid="ignore"):
        low = ~np.isfinite(raw) | (xa < low_frac * np.nanmedian(np.abs(xa))) | \
            (xb < low_frac * np.nanmedian(np.abs(xb))) | (xa + xb <= 0)
    spk = _spikes(raw, ~low)
    masked = low | spk
    why = np.where(low, "low signal", np.where(spk, "spike", ""))
    A_E = {e: np.where(masked, np.nan, v) for e, v in A.items()}
    return dict(B=np.asarray(branch["B"], float), asym=A_E[e_main], asym_raw=raw, masked=masked, why=why,
                pair=pair, E_pre=e_pre, E_main=e_main, A_E=A_E, Xa=xa, Xb=xb)


# ------------------------------------------------------------------------------------------- loop QC
def _crossings(B, A):
    """Zero crossings of A(B): sign changes between neighbours (linear interpolation) and points with A = 0
    exactly that lie between values of opposite sign."""
    ok = np.isfinite(A)
    B, A = B[ok], A[ok]
    s = np.sign(A)
    idx = np.where(s[:-1] * s[1:] < 0)[0]
    out = [(i, float(B[i] - A[i] * (B[i + 1] - B[i]) / (A[i + 1] - A[i]))) for i in idx]
    nz = np.where(s != 0)[0]
    for i in np.where(s == 0)[0]:
        before, after = nz[nz < i], nz[nz > i]
        if before.size and after.size and s[before[-1]] != s[after[0]]:
            out.append((i, float(B[i])))
    return [b for _, b in sorted(out)]


def _split_turns(br, min_span=0.2):
    """A sweep that turns round inside one file (+B -> -B -> +B) -> one branch per direction. Runs shorter than
    min_span x the field range (readback jitter at the turning field) do not count as a turn."""
    B = np.asarray(br["B"], float)
    if B.size < 6 or not np.isfinite(B).all():
        return [br]
    total = float(B.max() - B.min())
    if not total > 0:
        return [br]
    runs = []                                    # [first index, last index, direction]
    for k, dk in enumerate(np.diff(B)):
        s = np.sign(dk)
        if runs and (s == 0 or s == runs[-1][2]):
            runs[-1][1] = k + 1
        elif s != 0:
            runs.append([k, k + 1, s])
    merged = []
    for r in runs:
        if merged and abs(B[r[1]] - B[r[0]]) < min_span * total:
            merged[-1][1] = r[1]                  # short run: part of the previous one
        elif merged and r[2] == merged[-1][2]:
            merged[-1][1] = r[1]
        else:
            merged.append(list(r))
    if len(merged) > 1 and abs(B[merged[0][1]] - B[merged[0][0]]) < min_span * total:
        merged[1][0] = merged[0][0]               # short run at the start: part of the next one
        merged = merged[1:]
    if len(merged) < 2:
        return [br]
    segs = []
    for a, b, _ in merged:                        # neighbouring branches share the turning point
        sl = slice(a, b + 1)
        segs.append(dict(br, B=B[sl], mu={p: {e: np.asarray(v)[sl] for e, v in d.items()}
                                          for p, d in br["mu"].items()}))
    return segs


def _interp_valid(x, xp, fp):
    ok = np.isfinite(fp)
    if ok.sum() < 2:
        return np.full(np.shape(x), np.nan)
    o = np.argsort(xp[ok])
    xs, ys = xp[ok][o], fp[ok][o]
    y = np.interp(x, xs, ys)
    return np.where((x < xs[0]) | (x > xs[-1]), np.nan, y)


def _noise(br):
    """Point-to-point noise of A from the second difference r_i = A_i - (A_{i-1} + A_{i+1})/2 (a linear trend
    cancels; var r = 1.5 sigma^2), robust (median absolute deviation) so a few switching points do not count."""
    A = br["asym"]
    y = A[np.isfinite(A)]
    if y.size < 5:
        return np.nan
    r = y[1:-1] - 0.5 * (y[:-2] + y[2:])
    return float(1.4826 * np.median(np.abs(r - np.median(r))) / np.sqrt(1.5))


def _bfmt(b):
    return "0 T" if abs(b) < 1e-6 else f"{b:+.3g} T"


def loop_metrics(down, up):
    """Quantities the data can support (asymmetries as fractions).

    XMCD (pc/nc) - odd in B:   A_sym(B) = [A_down(B) - A_up(-B)]/2 is the loop, A_even = [A_down(B) + A_up(-B)]/2
    is the artefact level. XLD (lh/lv) - XMLD is even in the moment (~ <M^2>), so the roles swap: A_even is the
    signal and the odd part is the artefact.

      A_hi       mean of the loop at |B| >= 0.9 B_hi (sign-corrected for XMCD); B_hi = largest field with valid data
      slope_low  dA/dB of the loop for |B| <= 0.25 B_hi                           [1/T]   (XMCD only)
      linearity  A(B_hi/2)/A(B_hi): 0.5 = linear in B, 1 = saturated                      (XMCD only)
      sigma      point-to-point noise of A (second differences)
      opening test  D(B) = A_down(B) - A_up(B). At |B| >= 0.5 B_hi the loop must be closed, so the median and the
                 scatter of D there give the branch offset (drift) d0 and its noise s_hi. 'open' if at least two
                 neighbouring fields with |B| <= 0.3 B_hi have D - d0 > 3 max(s_hi, sigma sqrt 2) and, for XMCD,
                 the zero crossings are in the order of a real loop (down branch crosses at negative B).
      Hc, shift, A_rem   only if open
      artefact_rms_rel   rms of the artefact part relative to |A_hi|"""
    out = {}
    brs = [b for b in (down, up) if b is not None]
    xld = brs[0]["pair"][0] == "lh"
    out["kind"] = "XLD" if xld else "XMCD"
    for name, br in (("down", down), ("up", up)):
        if br is not None:
            items = [(b, w) for b, w, m in zip(br["B"], br["why"], br["masked"]) if m]
            if len(items) > 8:
                nl = sum(w == "low signal" for _, w in items)
                out[f"masked_{name}"] = f"{len(items)} of {len(br['B'])} points ({nl} low signal, {len(items) - nl} spikes)"
            else:
                out[f"masked_{name}"] = ", ".join(f"{_bfmt(b)} ({w})" for b, w in items)
            out[f"valid_frac_{name}"] = float(np.isfinite(br["asym"]).mean())
    if max(out.get(f"valid_frac_{n}", 0) for n in ("down", "up")) < 0.5:
        out["usable"] = False
        out["_sym"] = (brs[0]["B"], np.full(len(brs[0]["B"]), np.nan), np.full(len(brs[0]["B"]), np.nan))
        out["_sym_branch"] = "down" if down is not None else "up"
        return out
    out["usable"] = True
    # one branch (almost) fully masked: analyse the other one alone instead of returning no numbers at all
    if down is not None and up is not None:
        for name in ("down", "up"):
            if out[f"valid_frac_{name}"] < 0.5:
                out["dropped_branch"] = f"{name} branch left out (more than half of its points masked)"
                down, up = (None, up) if name == "down" else (down, None)
                brs = [b for b in (down, up) if b is not None]
                break
    valid_B = np.concatenate([b["B"][np.isfinite(b["asym"])] for b in brs])
    bhi = float(np.nanmax(np.abs(valid_B)))
    out["B_hi"] = bhi
    if down is not None and up is not None:
        Bd = down["B"]
        Au_neg = _interp_valid(-Bd, up["B"], up["asym"])
        odd = 0.5 * (down["asym"] - Au_neg)
        even = 0.5 * (down["asym"] + Au_neg)
        Bs = Bd
        out["_sym_branch"] = "down"
    else:
        # one branch: no symmetrisation and no artefact estimate (odd and even parts need both branches)
        br = brs[0]
        Bs, nan = br["B"], np.full(len(br["B"]), np.nan)
        odd, even = (nan, br["asym"]) if xld else (br["asym"], nan)
        out["single_branch"] = True
        out["_sym_branch"] = "down" if down is not None else "up"
    sig_part, art = (even, odd) if xld else (odd, even)
    out["_sym"] = (Bs, sig_part, art)
    ok = np.isfinite(sig_part)
    hi = ok & (np.abs(Bs) >= 0.9 * bhi)
    if hi.any():
        out["A_hi"] = float(np.mean(sig_part[hi] if xld else sig_part[hi] * np.sign(Bs[hi])))
    else:
        out["A_hi"] = None
    if not xld:
        lo = ok & (np.abs(Bs) <= 0.25 * bhi)
        out["slope_low"] = float(np.polyfit(Bs[lo], sig_part[lo], 1)[0]) if lo.sum() >= 3 else None
        if out["A_hi"]:
            half = 0.5 * (_interp_valid(np.array([0.5 * bhi]), Bs, sig_part)[0]
                          - _interp_valid(np.array([-0.5 * bhi]), Bs, sig_part)[0])
            out["linearity"] = float(half / out["A_hi"]) if np.isfinite(half) else None
    else:
        a0 = _interp_valid(np.array([0.0]), Bs, sig_part)[0]
        out["A_zero"] = float(a0) if np.isfinite(a0) else None
    sigs = [x for x in (_noise(b) for b in brs) if np.isfinite(x)]
    sig = float(np.mean(sigs)) if sigs else np.nan
    out["sigma"] = sig if np.isfinite(sig) else None
    if np.isfinite(art).sum() > 3 and out["A_hi"]:
        out["artefact_rms_rel"] = float(np.sqrt(np.nanmean(art ** 2)) / abs(out["A_hi"]))
    out["open"] = False
    if down is not None and up is not None:
        D = down["asym"] - _interp_valid(down["B"], up["B"], up["asym"])
        Bd = down["B"]
        okd = np.isfinite(D)
        hiD = okd & (np.abs(Bd) >= 0.5 * bhi)
        loD = okd & (np.abs(Bd) <= 0.3 * bhi)
        if hiD.sum() >= 4 and loD.sum() >= 2:
            d0 = float(np.median(D[hiD]))
            s_hi = float(1.4826 * np.median(np.abs(D[hiD] - d0)))
            thr = 3 * max(s_hi, (sig if np.isfinite(sig) else 0) * np.sqrt(2), 1e-4)
            # XMCD: an open loop has A_down > A_up near B = 0 when A > 0 at +B, and A_down < A_up when the
            # dichroism at E_main is negative (M5 or L2 edge, negative-XMCD energy): orient D by the sign of A_hi
            sgn = np.sign(out["A_hi"]) if out.get("A_hi") else 0.0
            Dp = np.abs(D - d0) if (xld or sgn == 0) else (D - d0) * sgn
            exceed = loD & (Dp > thr)
            run = np.any(exceed[:-1] & exceed[1:])
            out.update(branch_offset=d0, opening=float(np.nanmax(Dp[loD])), threshold=thr)
            if run:
                if xld:
                    out["open"] = True
                else:
                    # crossings and remanence of the branches corrected for their offset d0 (drift between the
                    # branches, measured where the loop is closed): A_down - d0/2, A_up + d0/2
                    Ad, Au = down["asym"] - 0.5 * d0, up["asym"] + 0.5 * d0
                    cd, cu = _crossings(down["B"], Ad), _crossings(up["B"], Au)
                    if cd and cu:
                        hd, hu = min(cd, key=abs), min(cu, key=abs)
                        if hu > hd:                      # down branch crosses first (at lower B): real loop
                            out.update(open=True, Hc=0.5 * (hu - hd), shift=0.5 * (hu + hd))
                            r = 0.5 * (_interp_valid(np.array([0.0]), down["B"], Ad)[0]
                                       - _interp_valid(np.array([0.0]), up["B"], Au)[0])
                            out["A_rem"] = float(r) if np.isfinite(r) else None
                        else:
                            out["note"] = "branches differ near B = 0 but in the wrong order for a hysteresis loop"
    return out


def analyse_files(recs):
    """All files of one dataset -> list of loops: dict(range, down, up, metrics)."""
    branches = [seg for r in recs if r["kind"] == "grid" for seg in _split_turns(branch_from_grid(r))]
    branches += branches_from_singles([r for r in recs if r["kind"] == "single"])
    items = []                                   # (field range, direction, field step, order, asymmetry)
    for k, br in enumerate(branches):
        asy = asymmetry(br)
        if asy is None:
            continue
        B = asy["B"]
        d = "down" if B[-1] < B[0] else "up"
        step = float(np.nanmedian(np.abs(np.diff(B)))) if B.size > 1 else 0.0
        asy.update(files=br["files"], temp=br["temp"], pitch=br["pitch"])
        items.append((float(np.nanmax(np.abs(B))), d, step, k, asy))
    # branches with the same field range (within 5 % / 1.5 steps: readback values) belong to one loop
    clusters = []
    for it in sorted(items, key=lambda t: -t[0]):
        if clusters and _same_range(clusters[-1][0][0], it[0], max(it[2], clusters[-1][0][2])):
            clusters[-1].append(it)
        else:
            clusters.append([it])
    out = []
    for cl in clusters:
        cl.sort(key=lambda t: t[3])              # file order: down 1 + up 1, down 2 + up 2, ...
        downs = [t[4] for t in cl if t[1] == "down"]
        ups = [t[4] for t in cl if t[1] == "up"]
        n = max(len(downs), len(ups))
        for j in range(n):
            dn = downs[j] if j < len(downs) else None
            up = ups[j] if j < len(ups) else None
            # 3 significant digits: +-0.15 T and +-0.2 T loops of one dataset must keep different labels
            lp = dict(range=float(f"{cl[0][0]:.3g}"), down=dn, up=up, metrics=loop_metrics(dn, up))
            if n > 1:
                lp["repeat"] = j + 1             # repeated loops at one field range are kept apart, not overwritten
            out.append(lp)
    return out


def metrics_text(m, kind="XMCD"):
    """One line for figures and slides."""
    if not m.get("usable", True):
        return ["no usable edge signal (more than half of the points masked) - no loop"]
    f = lambda v, s=100, d=1: "?" if v is None else f"{s * v:+.{d}f}"
    bh = m.get("B_hi")
    lab = f"B = {bh:g} T" if bh else "B_max"
    if m.get("kind") == "XLD":
        t = [f"XLD asymmetry at {lab} = {f(m.get('A_hi'))} %, at B = 0: {f(m.get('A_zero'))} % (XMLD is even in B)"]
    else:
        t = [f"A({lab}) = {f(m.get('A_hi'))} %", f"dA/dB(|B| small) = {f(m.get('slope_low'), 100, 2)} %/T"]
        if m.get("linearity") is not None:
            t.append(f"A(B/2)/A(B) = {m['linearity']:.2f} (0.5 linear, 1 saturated)")
    if m.get("open"):
        t.append("loop OPEN" + (f": Hc = {1000 * m['Hc']:.0f} mT, shift {1000 * m['shift']:+.0f} mT"
                                if m.get("Hc") is not None else "")
                 + (f", A_rem = {f(m.get('A_rem'))} %" if m.get("A_rem") is not None else ""))
    elif m.get("opening") is not None:
        t.append(f"closed: largest branch difference near B = 0 {100 * m['opening']:.1f} % < 3σ = {100 * m['threshold']:.1f} %"
                 if m["opening"] <= m["threshold"] else
                 f"not a loop opening ({m.get('note', 'only one field above 3σ')})")
    if m.get("artefact_rms_rel") is not None:
        t.append(f"{'odd' if m.get('kind') == 'XLD' else 'even'} (artefact) part {100 * m['artefact_rms_rel']:.0f} % of the signal")
    if m.get("dropped_branch"):
        t.append(m["dropped_branch"])
    if m.get("single_branch"):
        t.append("one branch only: not symmetrised, no opening test, no artefact check")
    return t


# ------------------------------------------------------------------------------------------- output
def save_loop(loop, path):
    br0 = loop["down"] or loop["up"]
    es = sorted(set().union(*[set(loop[d]["A_E"]) for d in ("down", "up") if loop[d] is not None]))
    Bs, sym, even = loop["metrics"]["_sym"]
    sym_branch = loop["metrics"].get("_sym_branch", "down")
    rows = []
    for k, name in enumerate(("down", "up")):
        br = loop[name]
        if br is None:
            continue
        n = len(br["B"])
        for i in range(n):
            s_, e_ = (sym[i], even[i]) if (name == sym_branch and len(Bs) == n) else (np.nan, np.nan)
            rows.append([k, br["B"][i], br["asym"][i], br["asym_raw"][i], int(br["masked"][i]), br["Xa"][i],
                         br["Xb"][i], s_, e_] + [br["A_E"].get(e, np.full(n, np.nan))[i] for e in es])
    met = {k: v for k, v in loop["metrics"].items() if not k.startswith("_")}
    a, b = br0["pair"]
    from .output import scan_label
    files = (loop["down"] or {}).get("files", []) + (loop["up"] or {}).get("files", [])
    head = (f"fixed-energy field sweep (dichroscope.hysteresis); branch 0 = down (+Bmax -> -Bmax), 1 = up\n"
            f"A = (X_{a} - X_{b}) / (X_{a} + X_{b}),  X = I/I0(E_main) - I/I0(E_pre);  E_pre = {br0['E_pre']:.3f} eV, "
            f"E_main = {br0['E_main']:.3f} eV;  scans: {scan_label(files)}\n"
            "A_sym = [A_down(B) - A_up(-B)]/2, A_even = [A_down(B) + A_up(-B)]/2 (rows of branch 0); with one branch "
            "only: A_sym = its A (XMCD) and A_even = NaN, or the reverse for XLD\n"
            + "  ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in met.items()) + "\n"
            + f"branch field_T A A_raw masked X_{a} X_{b} A_sym A_even " + " ".join(f"A_at_{e:.2f}eV" for e in es))
    np.savetxt(path, np.array(rows, float), header=head, fmt="%.6g")
    return path


def plot_loops(loops, path, title="", ref=None, show_masked=True):
    """show_masked: True -> masked points inside the y-range as grey x, off-scale ones as small triangles on the
    axis edge (with a count); False -> clean figure, masked points not drawn at all (listed in the footer only).
    Figure per dataset: (1) both branches, symmetrised loop, even part, masked points; (2) zoom near B = 0;
    (3) edge signal of each helicity vs field; (4, if ref) the sweep energies on a measured spectrum
    (ref = dict(E, xas, xmcd, label) of the same sample and edge)."""
    from .output import scan_label
    n = len(loops)
    nc = 4 if ref is not None else 3
    fig, axs = new_figure(n, nc, figsize=(4.3 * nc + 0.6, 4.3 * n), squeeze=False,
                            gridspec_kw=dict(width_ratios=[1.25, 1, 1, 1][:nc], wspace=0.32, hspace=0.75))
    col = {"down": "#1f5fa8", "up": "#c0392b"}
    for row, lp in zip(axs, loops):
        br0 = lp["down"] or lp["up"]
        a, b = br0["pair"]
        kind = "XMCD" if a == "pc" else "XLD"
        m = lp["metrics"]
        Bs, sym, even = m["_sym"]
        valid = np.concatenate([lp[k]["asym"][np.isfinite(lp[k]["asym"])] for k in ("down", "up") if lp[k] is not None])
        if valid.size < 3:                       # nothing usable: show the raw asymmetry
            valid = np.concatenate([lp[k]["asym_raw"][np.isfinite(lp[k]["asym_raw"])] for k in ("down", "up")
                                    if lp[k] is not None])
        valid = valid[np.isfinite(valid)]
        ylo, yhi = (100 * np.percentile(valid, 2), 100 * np.percentile(valid, 98)) if valid.size else (-1, 1)
        pad = 0.12 * (yhi - ylo or 1)
        ylo, yhi = ylo - pad, yhi + pad
        for name in ("down", "up"):
            br = lp[name]
            if br is None:
                continue
            lab = ("+B$_{max}$ → −B$_{max}$" if name == "down" else "−B$_{max}$ → +B$_{max}$")
            for ax in row[:2]:
                okb = np.isfinite(br["asym"])          # line drawn through the valid points: no gaps at masked fields
                ax.plot(br["B"][okb], 100 * br["asym"][okb], "o-", ms=3, lw=1, color=col[name],
                        label=lab if ax is row[0] else None)
                mk = br["masked"]
                if show_masked and mk.any():
                    raw = 100 * br["asym_raw"][mk]
                    Bm = br["B"][mk]
                    inr = np.isfinite(raw) & (raw >= ylo) & (raw <= yhi)
                    up_ = np.isfinite(raw) & (raw > yhi)
                    dn_ = ~inr & ~up_                       # below the range or not finite
                    first = ax is row[0] and name == "down"
                    if inr.any():
                        ax.plot(Bm[inr], raw[inr], "x", ms=7, mew=1.5, color="0.35",
                                label="masked (left out of the loop)" if first else None)
                    edge = 0.025 * (yhi - ylo)               # just inside the axis, clipped like the data
                    if up_.any():
                        ax.plot(Bm[up_], np.full(up_.sum(), yhi - edge), "^", ms=5, color="0.55", zorder=4,
                                label="masked, off-scale (at axis edge)" if first and not dn_.any() else None)
                    if dn_.any():
                        ax.plot(Bm[dn_], np.full(dn_.sum(), ylo + edge), "v", ms=5, color="0.55", zorder=4,
                                label="masked, off-scale (at axis edge)" if first else None)
            for e in sorted(br["A_E"]):
                if e != br["E_main"]:
                    row[0].plot(br["B"], 100 * br["A_E"][e], ls=(0, (2, 2)), lw=0.9, color=col[name], alpha=0.55,
                                label=f"A at {e:.1f} eV" if name == "down" else None)
            row[2].plot(br["B"], br["Xa"] / np.nanmean(br["Xa"]), "-", lw=1, color=col[name], label=f"X$_{{{a}}}$ ({name})")
            row[2].plot(br["B"], br["Xb"] / np.nanmean(br["Xb"]), "--", lw=1, color=col[name], label=f"X$_{{{b}}}$ ({name})")
        if np.isfinite(sym).any() and lp["down"] is not None and lp["up"] is not None:
            sl, al = (("even part [A$_{down}$(B) + A$_{up}$(−B)]/2 (XMLD ∝ M²)", "odd part (artefact)") if kind == "XLD"
                      else ("symmetrised [A$_{down}$(B) − A$_{up}$(−B)]/2", "even part [A$_{down}$(B) + A$_{up}$(−B)]/2"))
            oks, oke = np.isfinite(sym), np.isfinite(even)
            for ax in row[:2]:
                ax.plot(Bs[oks], 100 * sym[oks], "-", color="k", lw=1.6, alpha=0.8, label=sl if ax is row[0] else None)
            row[0].plot(Bs[oke], 100 * even[oke], ":", color="0.45", lw=1.3, label=al)
        rng = lp["range"]
        zoom = 0.2 * rng if rng > 2 else 0.5 * rng
        row[1].set_xlim(-zoom, zoom)
        row[0].set_xlim(-1.05 * rng, 1.05 * rng)     # same x-range with and without the masked points
        for ax in row[:2]:
            ax.set_ylim(ylo, yhi)
            ax.axhline(0, color="0.7", lw=0.6)
            ax.axvline(0, color="0.7", lw=0.6)
            ax.set_xlabel("B (T)")
        row[0].set_ylabel(f"{kind} asymmetry A (%)")
        rep = f" (loop {lp['repeat']})" if lp.get("repeat") else ""
        row[0].set_title(f"±{rng:g} T{rep}: A at E = {br0['E_main']:.2f} eV (pre-edge {br0['E_pre']:.2f} eV)",
                         fontsize=9.5)
        row[1].set_title(f"zoom |B| < {zoom:g} T", fontsize=10)
        row[2].set_title("edge signal X = I/I$_0$(L3) − I/I$_0$(pre), / mean", fontsize=9.5)
        row[2].set_xlabel("B (T)")
        row[0].legend(fontsize=7, frameon=False, loc="upper left")
        row[2].legend(fontsize=7, frameon=False, ncol=2)
        if ref is not None:
            ax = row[3]
            es_all = sorted({br0["E_pre"], *br0["A_E"].keys()})
            lo, hi = min(es_all) - 6, max(es_all) + 8
            mm = (ref["E"] >= lo) & (ref["E"] <= hi)
            ax.plot(ref["E"][mm], ref["xas"][mm], color="k", lw=1.2, label="XAS")
            if ref.get("xmcd") is not None:
                ax.plot(ref["E"][mm], ref["xmcd"][mm], color="#c0392b", lw=1.1, label=kind)
            ax.axhline(0, color="0.7", lw=0.6)
            ax.axvline(br0["E_pre"], color="0.4", ls="--", lw=1.1)
            ax.axvline(br0["E_main"], color="#2e7d32", lw=1.6)
            yt = ax.get_ylim()[1]
            for e in br0["A_E"]:
                if e != br0["E_main"]:
                    ax.axvline(e, color="#2e7d32", ls=":", lw=1.2)
                    ax.text(e, yt, f" {e:.1f}", rotation=90, va="top", ha="left", fontsize=7.5, color="#2e7d32")
            ax.text(br0["E_pre"], yt, f" pre {br0['E_pre']:.1f}", rotation=90, va="top", ha="right", fontsize=7.5,
                    color="0.3")
            ax.text(br0["E_main"], yt, f" L3 {br0['E_main']:.1f} (A)", rotation=90, va="top", ha="right", fontsize=7.5,
                    color="#2e7d32", bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.5))
            ax.set_xlim(lo, hi)
            ax.set_xlabel("Photon energy (eV)")
            ax.set_title("sweep energies on the edge", fontsize=10)
            ax.legend(fontsize=7, frameon=False, loc="center right")
            ax.text(0.98, 0.02, ref.get("label", ""), transform=ax.transAxes, ha="right", fontsize=6.5, color="0.4")
        scans = "scans: " + "   |   ".join(f"{nm} {scan_label(lp[nm]['files'])}" for nm in ("down", "up") if lp[nm] is not None)
        masked = [f"{nm}: {m[f'masked_{nm}']}" for nm in ("down", "up") if m.get(f"masked_{nm}")]
        lines = [scans, "   ".join(metrics_text(m, kind))]
        if masked:
            lines.append(("masked (not shown): " if not show_masked else "masked: ") + "; ".join(masked))
        if show_masked:
            n_off = 0
            for nm in ("down", "up"):
                br = lp[nm]
                if br is not None and br["masked"].any():
                    raw = 100 * br["asym_raw"][br["masked"]]
                    n_off += int((~(np.isfinite(raw) & (raw >= ylo) & (raw <= yhi))).sum())
            if n_off:
                row[0].text(0.99, 0.08, f"{n_off} masked point(s) off-scale: ▲▼ on the axis edge",
                            transform=row[0].transAxes, ha="right", va="bottom", fontsize=7, color="0.4")
        row[0].text(0.0, -0.2, "\n".join(lines), transform=row[0].transAxes, va="top", ha="left", fontsize=7.5)
    fig.suptitle(title, fontsize=11, y=1.0 if n > 1 else 1.04)
    if path is None:          # GUI / notebooks: return the Figure instead of writing a file
        return fig
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    save_figure(fig, path, dpi=140, bbox_inches="tight")
    pass  # Figure objects are garbage-collected (no pyplot state)
    return path
