"""
sumrule_plot.py -- one figure per XMCD dataset showing every ingredient of the sum rules,
in the layout of Chen et al., PRL 75, 152 (1995), Fig. 2:

    (a) mu+ and mu-  (edge-normalised, after I0 normalisation and pre-edge matching)
    (b) Delta mu = mu+ - mu-  : raw, linear XMCD baseline, baseline-corrected;
        cumulative integral  int Delta mu dE  on the right axis, with p (end of L3, E = split)
        and q (end of L2, E = start of the post-edge window) marked
    (c) mu+ + mu- with the two-step arctan background (heights 2/3 : 1/3 at L3 : L2), the
        step-subtracted spectrum, and the cumulative integral  int (mu+ + mu- - step) dE  on the
        right axis, with r marked

Sum rules evaluated (Thole et al. PRL 68, 1943 (1992); Carra et al. PRL 70, 694 (1993);
Chen et al. PRL 75, 152 (1995)), with r = int_{L3+L2} (mu+ + mu- - step) dE:

    m_orb      = -4 q n_h / (3 r)                       [mu_B]
    m_spin_eff = -(6 p - 4 q) n_h / r                   [mu_B]  (= m_spin + 7 <T_z>)
    m_orb / m_spin_eff = 2 q / (9 p - 6 q)              (independent of r and n_h)

These are Chen's eqs. (1)-(2) with r taken over mu+ + mu- (no factor 3/2), exactly as in
sumrules.analyse, so the figure and the numbers in the processed files agree.

The right-hand axes carry the integrals, as in Chen's figure: they are a different quantity
(eV x intensity) from the spectra on the left axes, so the two scales are deliberately separate.
"""
import os

import numpy as np
from .fileio import save_figure, new_figure

C_PLUS, C_MINUS = "#c0392b", "#1f5fa8"              # mu+ red, mu- blue (Chen convention)
C_DATA, C_INT, C_BG = "#222222", "#2e7d32", "#7f7f7f"


def _mark(ax, x, y, label, color, dx=0.0, va="bottom"):
    ax.plot([x], [y], "o", ms=5, color=color, zorder=5)
    ax.annotate(label, (x, y), xytext=(4 + dx, 4 if va == "bottom" else -14),
                textcoords="offset points", color=color, fontsize=11, fontweight="bold",
                annotation_clip=False)


def _align_zero(ax, ax2, y, y2, pad=0.16):
    """Limits for a twin-axis pair such that y = 0 is at the same height on both axes
    (zero line at the mean of the two natural heights; each axis is extended only as needed)."""
    lims = []
    for v in (y, y2):
        lo, hi = min(np.nanmin(v), 0.0), max(np.nanmax(v), 0.0)
        sp = (hi - lo) or 1.0
        lims.append([lo - pad * sp, hi + pad * sp])
    f = float(np.clip(np.mean([-lo / (hi - lo) for lo, hi in lims]), 0.05, 0.95))
    for a_, (lo, hi) in zip((ax, ax2), lims):
        hi = max(hi, -lo * (1 - f) / f)
        a_.set_ylim(-f * hi / (1 - f), hi)


def plot(sr, path, title="", norm_mode="edge", row=None, xlim=None):
    """sr: dict returned by sumrules.analyse(..., curves=True). row: the dataset summary row
    (adds the error bars from analyse_with_errors + affine matching to the value box)."""
    c = sr["curves"]
    E, Ei = c["E"], c["Ei"]
    split, post0 = c["split"], c["post"][0]
    fig, axs = new_figure(3, 1, figsize=(11.5, 8.2), sharex=True,
                            gridspec_kw=dict(hspace=0.08, height_ratios=[1, 1, 1.1]))
    # ---- (a) mu+ and mu-
    a = axs[0]
    a.plot(E, c["mu_plus"], color=C_PLUS, lw=1.4, label=r"$\mu^{+}$")
    a.plot(E, c["mu_minus"], color=C_MINUS, lw=1.4, label=r"$\mu^{-}$")
    a.set_ylabel(r"$\mu^{\pm}$ (norm.)")
    a.legend(loc="upper left", bbox_to_anchor=(1.02, 1.02), frameon=False, ncol=2)
    a.text(0.02, 0.92, "(a)", transform=a.transAxes, fontsize=11, fontweight="bold", va="top")

    # ---- (b) MCD and its integral
    b = axs[1]
    b.plot(E, c["dmu_raw"], color=C_BG, lw=0.9, alpha=0.8, label=r"$\Delta\mu$ raw")
    if np.any(c["baseline"] != 0):
        b.plot(E, c["baseline"], color=C_BG, lw=1.0, ls="--", label="linear XMCD baseline")
    b.plot(E, c["dmu"], color=C_DATA, lw=1.4, label=r"$\Delta\mu=\mu^{+}-\mu^{-}$ (corrected)")
    b.axhline(0, color="0.6", lw=0.6)
    b.set_ylabel(r"$\mu^{+}-\mu^{-}$")
    b2 = b.twinx()
    b2.plot(Ei, c["int_dmu"], color=C_INT, lw=1.6, label=r"$\int(\mu^{+}-\mu^{-})\,dE$")
    b2.axhline(0, color=C_INT, lw=0.5, ls=":")
    b2.set_ylabel(r"$\int(\mu^{+}-\mu^{-})\,dE$ (eV)", color=C_INT)
    b2.tick_params(axis="y", colors=C_INT)
    _mark(b2, split, sr["p"], "p", C_INT, va="bottom" if sr["p"] >= 0 else "top")
    _mark(b2, Ei[-1], sr["q"], "q", C_INT, va="bottom" if sr["q"] >= 0 else "top")
    h1, l1 = b.get_legend_handles_labels()
    h2, l2 = b2.get_legend_handles_labels()
    b.legend(h1 + h2, l1 + l2, loc="center left", bbox_to_anchor=(1.16, 0.5), frameon=False, fontsize=8.5)
    _align_zero(b, b2, np.r_[c["dmu_raw"], c["dmu"]], c["int_dmu"])
    b.text(0.02, 0.92, "(b)", transform=b.transAxes, fontsize=11, fontweight="bold", va="top")

    # ---- (c) XAS, step, integral
    d = axs[2]
    d.plot(E, c["mu_sum"], color=C_DATA, lw=1.4, label=r"$\mu^{+}+\mu^{-}$")
    d.plot(E, c["step"], color=C_BG, lw=1.2, ls="--", label="two-step background (2:1)")
    sub = c["mu_sum"] - c["step"]
    d.fill_between(E, 0, sub, where=E <= post0, color="#9ecae1", alpha=0.45, lw=0,
                   label=r"$\mu^{+}+\mu^{-}-$step")
    d.axhline(0, color="0.6", lw=0.6)
    d.set_ylabel(r"$\mu^{+}+\mu^{-}$")
    d.set_xlabel("Photon energy (eV)")
    d2 = d.twinx()
    d2.plot(Ei, c["int_r"], color=C_INT, lw=1.6, label=r"$\int(\mu^{+}+\mu^{-}-\mathrm{step})\,dE$")
    d2.set_ylabel(r"$\int(\mu^{+}+\mu^{-}-\mathrm{step})\,dE$ (eV)", color=C_INT)
    d2.tick_params(axis="y", colors=C_INT)
    _mark(d2, Ei[-1], sr["r"], "r", C_INT, dx=-14)
    h1, l1 = d.get_legend_handles_labels()
    h2, l2 = d2.get_legend_handles_labels()
    d.legend(h1 + h2, l1 + l2, loc="center left", bbox_to_anchor=(1.16, 0.5), frameon=False, fontsize=8.5)
    _align_zero(d, d2, np.r_[c["mu_sum"], sub], c["int_r"])
    d.text(0.02, 0.92, "(c)", transform=d.transAxes, fontsize=11, fontweight="bold", va="top")

    # guides: L3 / L2 step positions, split (end of p), end of integration (q, r)
    for ax in axs:
        for x, ls in ((split, ":"), (post0, "-.")):
            ax.axvline(x, color="0.55", lw=0.7, ls=ls)
    axs[0].text(split, 1.01, " split (p)", transform=axs[0].get_xaxis_transform(), fontsize=7, color="0.4")
    axs[0].text(post0, 1.01, " end (q, r)", transform=axs[0].get_xaxis_transform(), fontsize=7, color="0.4")
    if xlim:
        axs[-1].set_xlim(*xlim)
    else:
        axs[-1].set_xlim(E[0], E[-1])

    # ---- value box
    err = lambda k: "" if not row or row.get(k + "_err") is None else f" ± {row[k + '_err']:.3f}"
    lines = [f"p = {sr['p']:+.3f} eV", f"q = {sr['q']:+.3f} eV", f"r = {sr['r']:.3f} eV",
             f"step height h = {sr['step']:.3f}", f"L3 = {sr['L3']:.2f} eV,  L2 = {sr['L2']:.2f} eV", ""]
    if norm_mode == "edge":
        lines += [f"n_h = {sr['n_h']:g} ({sr['ion']}, nominal)", "P_circ = 1, no jj-mixing correction", "",
                  f"m_orb = {sr['m_orb']:+.3f}{err('m_orb')} μB",
                  f"m_spin,eff = {sr['m_spin_eff']:+.3f}{err('m_spin_eff')} μB",
                  f"m_orb/m_spin,eff = {sr['ratio']:+.3f}{err('ratio')}"]
    else:
        lines += ["edge jump not determinable", "(peak-normalised): r and the", "moments are not meaningful", "",
                  f"m_orb/m_spin,eff = {sr['ratio']:+.3f}{err('ratio')}", "(ratio only)"]
    fig.text(0.715, 0.885, "\n".join(lines), fontsize=8.5, family="DejaVu Sans", va="top",
             bbox=dict(boxstyle="round,pad=0.4", fc="#f7f7f7", ec="0.7"))
    fig.suptitle(title, y=0.995, fontsize=11)
    fig.subplots_adjust(left=0.07, right=0.62, top=0.95, bottom=0.07)
    if path is None:          # GUI / notebooks: return the Figure instead of writing a file
        return fig
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    save_figure(fig, path, dpi=150)
    pass  # Figure objects are garbage-collected (no pyplot state)
    return path


def save_curves(sr, path):
    """Text file with every curve shown in the figure (for re-plotting in Origin etc.)."""
    c = sr["curves"]
    n = len(c["E"])
    pad = lambda y: np.concatenate([y, np.full(n - len(y), np.nan)])
    cols = [c["E"], c["mu_plus"], c["mu_minus"], c["mu_sum"], c["step"], c["mu_sum"] - c["step"],
            c["dmu_raw"], c["baseline"], c["dmu"], pad(c["int_dmu"]), pad(c["int_r"])]
    hdr = ("sum-rule curves (dichroscope.sumrule_plot)\n"
           f"p={sr['p']:.5f} q={sr['q']:.5f} r={sr['r']:.5f} step={sr['step']:.5f} split={c['split']} "
           f"integration_end={c['Ei'][-1]:.2f} n_h={sr['n_h']} ratio={sr['ratio']:.5f}\n"
           "E mu_plus mu_minus mu_sum step mu_sum-step dmu_raw xmcd_baseline dmu int_dmu int_r")
    np.savetxt(path, np.column_stack(cols), header=hdr, fmt="%.6g")
    return path
