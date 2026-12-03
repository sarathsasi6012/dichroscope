"""
sumrules.py -- edge-aware XMCD sum-rule analysis for 3d L2,3 edges (TEY data).

Part of dichroscope. Replaces `calculate_sum_rules` of legacy/xmcd_utils_original.py.
Corrections with respect to the original routine:
  1. r = integral of (mu+ + mu-) (the SUM), as required by the Chen et al. formulas.
     The original used the average (pc+nc)/2  ->  all absolute moments were 2x too large.
  2. p is the XMCD integral over L3 only, taken at an explicit L3/L2 split energy per element
     (the original used a Fe-specific default or the mean index of a user window).
  3. Edge-step height from an explicit post-edge window above L2 (the original used the
     last N eV of the spectrum, which can contain the L2 white line or iodine edges).
  4. Sign convention fixed once: Delta_mu = SIGN * (PC - NC) with SIGN = -1 for I10 data
     (PC - NC > 0 at L3 in all spectra; standard convention mu+ - mu- < 0 at L3 for
     moments parallel to the field).
  5. n_h per ion (nominal ionic values; replace by Quanty/DFT values when available).
  6. Optional circular-polarisation degree and spin-sum-rule (jj-mixing) correction factor.
  7. Systematic uncertainty from variation of split energy, post-edge window and step width.
  8. Linear XMCD baseline (element pre-edge window + post-edge window) removed before integration
     (default on): corrects a PC/NC drift that is linear in time (= in E) during the scans.

Sum rules (Thole et al. PRL 68, 1943 (1992); Carra et al. PRL 70, 694 (1993);
Chen et al. PRL 75, 152 (1995)), with mu0 ~ (mu+ + mu-)/2:
    m_orb       = -4 q n_h / (3 r)                              [mu_B]
    m_spin_eff  = -(6 p - 4 q) n_h / r  = m_spin (1 + 7<T_z>/(2<S_z>))
    m_orb/m_spin_eff = 2 q / (9 p - 6 q)        (independent of n_h, r and P_circ)
p = int_L3 dmu, q = int_L3+L2 dmu, r = int_L3+L2 (mu+ + mu- - step).
Moments are projections on the beam/field direction (normal incidence: along c).
The spin sum rule is strongly affected by L3/L2 (jj) mixing for early 3d ions (Cr, Mn);
apply a multiplet-derived correction factor before quoting m_spin
(Piamonteze, Miedema, de Groot, PRB 80, 184410 (2009); Teramura et al., JPSJ 65, 1053 (1996)).
"""
import numpy as np
from .edges import EDGES

SIGN = -1.0  # Delta_mu = SIGN*(PC-NC); see point 4 above



def load(path):
    """Read the text files written by xmcd_utils (header lines start with '#')."""
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = [l for l in f if l.strip() and not l.startswith("#")]
    hdr = [h.strip() for h in lines[0].split("\t")]
    a = np.array([[float(v) for v in l.split("\t")] for l in lines[1:]])
    return hdr, a[:, 0], a[:, 1], a[:, 2]          # header, E, PC, NC


def _cumtrapz(y, x):
    out = np.zeros_like(y)
    out[1:] = np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x))
    return out


def two_step(E, e3, e2, height, width=0.5, ratio=(2/3, 1/3)):
    """Arctangent edge steps at L3 and L2 (heights 2/3 and 1/3 of the post-edge level)."""
    st = lambda e0, h: h * (0.5 + np.arctan((E - e0) / width) / np.pi)
    return st(e3, ratio[0] * height) + st(e2, ratio[1] * height)


def analyse(E, pc, nc, element, n_h=None, split=None, post=None, step_width=0.5,
            p_circ=1.0, spin_correction=1.0, sign=SIGN, e_max=None, xmcd_baseline=True,
            step_pos=None, step_shift=0.0, step_height=None, curves=False):
    """step_pos=(E_L3, E_L2): explicit step energies (default: white-line maxima found in the data).
    step_shift: rigid shift (eV) of both steps, used by analyse_with_errors for the systematic error
    (r changes by ~ (2/3) h x shift for the L3 step: ~1 % per 0.1 eV for typical spectra).
    step_height: asymptotic height of (mu+ + mu-) steps. For spectra already normalised to edge jump 1
    by dichroscope.process (norm_mode "edge") pass 2.0: then a foreign edge in the post-edge window
    (e.g. I M3 at the Ni L2 edge) cannot bias the step."""
    s = EDGES[element]
    n_h = s["n_h"] if n_h is None else n_h
    split = s["split"] if split is None else split
    post = s["post"] if post is None else post
    if e_max is not None:
        m = E <= e_max; E, pc, nc = E[m], pc[m], nc[m]
    mu_sum = pc + nc                                  # mu+ + mu-
    dmu = sign * (pc - nc) / p_circ                   # corrected for polarisation degree
    dmu_raw = dmu.copy()
    base = np.zeros_like(dmu)
    if xmcd_baseline:
        # Linear XMCD baseline through the element's pre-edge window and the post-edge window.
        # Physical meaning: a drift of the PC vs NC signal that is linear in time during the scan
        # (= linear in E, e.g. beam decay, charging). With pre-edge gain matching (pipeline
        # default) a pure gain error is already removed, so the residual PC-NC mismatch is of
        # this additive, time-linear kind. (Bug fixed 2026-11-16: the window was "first 5 eV of
        # the data", which for Mn scans starting at 627 eV lies on the I M4 edge at 631 eV.)
        pre = s["pre"]
        mb = ((E >= pre[0]) & (E <= pre[1])) | ((E >= post[0]) & (E <= post[1]))
        base = np.polyval(np.polyfit(E[mb], dmu[mb], 1), E)
        dmu = dmu - base
    # peak positions from the data near the nominal values
    def peak(e0):
        m = np.abs(E - e0) < 2.0
        return E[m][np.argmax(mu_sum[m])] if m.any() else e0
    e3, e2 = step_pos if step_pos is not None else (peak(s["L3"]), peak(s["L2"]))
    e3, e2 = e3 + step_shift, e2 + step_shift
    mpost = (E >= post[0]) & (E <= post[1])
    if mpost.sum() < 3:
        raise ValueError(f"post-edge window {post} outside data range {E[0]:.1f}-{E[-1]:.1f}")
    # Step height h = asymptotic edge jump of (mu+ + mu-). The arctan steps approach h only as
    # 1/(E - E_L2), so inside a post-edge window 5-10 eV above L2 they are still ~1-2 % short.
    # h is therefore chosen so that the step MODEL averaged over the window equals the data there.
    # (Bug fixed 2026-11-16: h = window mean of the data -> background too low above the edge,
    #  r ~4 % too large, all absolute moments ~4 % too small; ratios unaffected.)
    unit = two_step(E, e3, e2, 1.0, step_width)
    h = step_height if step_height is not None else mu_sum[mpost].mean() / unit[mpost].mean()
    step = h * unit
    i_end = np.searchsorted(E, post[0])               # integrate up to start of post-edge window
    Ei, ri, di = E[:i_end], (mu_sum - step)[:i_end], dmu[:i_end]
    if not (Ei.size > 2 and Ei[0] < split < Ei[-1]):  # else p would silently be taken at the wrong end
        raise ValueError(f"L3/L2 split {split:.1f} eV outside the integration range "
                         f"{E[0]:.1f}-{post[0]:.1f} eV")
    r = _cumtrapz(ri, Ei)[-1]
    q = _cumtrapz(di, Ei)[-1]
    p = _cumtrapz(di, Ei)[np.searchsorted(Ei, split) - 1]
    m_orb = -4 * q * n_h / (3 * r)
    m_spin_eff = -(6 * p - 4 * q) * n_h / r * spin_correction
    ratio = 2 * q / (9 * p - 6 * q)
    out = dict(element=element, ion=s["ion"], n_h=n_h, p=p, q=q, r=r, L3=e3, L2=e2,
               step=h, m_orb=m_orb, m_spin_eff=m_spin_eff, ratio=ratio,
               m_total=m_orb + m_spin_eff)
    if curves:                       # for the step-by-step notebooks
        mu_p, mu_m = (pc, nc) if sign > 0 else (nc, pc)     # mu+ - mu- = sign (PC - NC)
        out["curves"] = dict(E=E, mu_plus=mu_p, mu_minus=mu_m, mu_sum=mu_sum, step=step, dmu_raw=dmu_raw,
                             baseline=base, dmu=dmu,
                             Ei=Ei, int_r=_cumtrapz(ri, Ei), int_dmu=_cumtrapz(di, Ei), split=split,
                             post=post)
    return out


def analyse_with_errors(E, pc, nc, element, **kw):
    """Central value plus spread from split (+-1 eV), post-edge window (+-2 eV shift,
    clipped to the data), step width (0.3-1.0 eV) and step position (+-0.2 eV)."""
    s = EDGES[element]
    split0 = kw.pop("split", None) or s["split"]
    post0 = kw.pop("post", None) or s["post"]
    w0 = kw.pop("step_width", 0.5)
    c = analyse(E, pc, nc, element, split=split0, post=post0, step_width=w0, **kw)
    vals = []
    for ds in (-1.0, 0.0, 1.0):
        for dp in (-2.0, 0.0, 2.0):
            for w in (0.3, 0.5, 1.0):
                for sh in (-0.2, 0.0, 0.2):
                    post = (post0[0] + dp, min(post0[1] + dp, E[-1] - 0.2))
                    if post[1] - post[0] < 2:
                        continue
                    try:
                        vals.append(analyse(E, pc, nc, element, split=split0 + ds, post=post,
                                            step_width=w, step_shift=sh, **kw))
                    except ValueError:
                        pass
    for k in ("m_orb", "m_spin_eff", "ratio"):
        v = np.array([x[k] for x in vals])
        c[k + "_err"] = 0.5 * (v.max() - v.min()) if len(v) else np.nan
    return c
