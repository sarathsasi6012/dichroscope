"""Energy grid, background and edge-jump normalisation."""
import numpy as np
from .edges import EDGES, XAS_WINDOWS


def _windows(element, E):
    if element in EDGES:
        pre, post = EDGES[element]["pre"], EDGES[element]["post"]
    elif element == "O":
        pre, post = XAS_WINDOWS["O"]["pre"], XAS_WINDOWS["O"]["post"]
    elif element == "I":
        w = XAS_WINDOWS["I_M45"] if E[-1] < 700 else XAS_WINDOWS["I_M32"]
        pre, post = w["pre"], w["post"]
    else:
        pre, post = (E[0], E[0] + 4.0), (E[-1] - 4.0, E[-1])
    # clip to the data
    pre = (max(pre[0], E[0]), min(pre[1], E[-1]))
    post = (max(post[0], E[0]), min(post[1], E[-1]))
    if element in EDGES:
        # short scans (e.g. FeI2 700-720 / 700-730 eV): nominal windows not covered
        L3, L2, split = EDGES[element]["L3"], EDGES[element]["L2"], EDGES[element]["split"]
        if pre[1] - pre[0] < 1.0:
            pre = (E[0], min(E[0] + 2.0, L3 - 4.0))
        if post[1] - post[0] < 2.0:
            if E[-1] > L2 + 6.0:
                post = (E[-1] - 3.0, E[-1])            # above L2, end of the scan
            else:
                post = (split - 1.0, min(E[-1], L2 - 3.0))   # plateau between L3 and L2
        if pre[1] - pre[0] < 0.5 or post[1] - post[0] < 0.5:
            raise ValueError(f"scan {E[0]:.1f}-{E[-1]:.1f} eV does not cover a pre-edge window below L3 = {L3} eV "
                             f"and a post-edge window for the {element} edge (needs about {L3 - 8:.0f}-{split + 2:.0f} eV)")
    else:
        # other edges (O K, I M, Te M): scan does not reach the nominal window -> scan ends
        if pre[1] - pre[0] < 1.0:
            pre = (E[0], E[0] + 2.0)
        if post[1] - post[0] < 2.0:
            post = (E[-1] - 4.0, E[-1])
    return pre, post


def two_step(E, L3, L2, width=0.5):
    """2:1 arctangent edge steps at L3 and L2 (total height 1)."""
    st = lambda e0: 0.5 + np.arctan((E - e0) / width) / np.pi
    return (2.0 / 3.0) * st(L3) + (1.0 / 3.0) * st(L2)


def edge_normalise(E, mu, pre, post, pre_order=1, steps=None):
    """Return (normalised mu, edge jump in raw units).
    steps=(L3, L2): joint linear least-squares fit of  a + b(E-E0) + J*two_step(E)  to the
    pre- AND post-edge windows; mu_norm = (mu - a - b(E-E0)) / J.  The background slope is fixed
    by both windows (long lever arm), so the white-line tail just below L3 cannot tilt it.
    steps=None: polynomial pre-edge fit + mean of the post-edge window (O K / I edges)."""
    m = (E >= pre[0]) & (E <= pre[1])
    if steps is not None:
        mp = (E >= post[0]) & (E <= post[1])
        if m.sum() < 3 or mp.sum() < 3:
            raise ValueError(f"windows {pre}/{post} have <3 points")
        w = m | mp
        E0 = E[w].mean()
        A = np.column_stack([np.ones(w.sum()), E[w] - E0, two_step(E[w], *steps)])
        (a, b, J), *_ = np.linalg.lstsq(A, mu[w], rcond=None)
        return (mu - a - b * (E - E0)) / J, J
    if m.sum() < 3:
        raise ValueError(f"pre-edge window {pre} has <3 points")
    base = np.polyval(np.polyfit(E[m], mu[m], pre_order), E)
    y = mu - base
    mp = (E >= post[0]) & (E <= post[1])
    if mp.sum() < 3:
        raise ValueError(f"post-edge window {post} has <3 points")
    jump = y[mp].mean()
    return y / jump, jump


def common_grid(scans):
    lo = max(s["energy"][0] for s in scans)
    hi = min(s["energy"][-1] for s in scans)
    if not hi > lo:
        raise ValueError(f"the scans have no common energy range (overlap {lo:.2f}-{hi:.2f} eV)")
    d = np.concatenate([np.diff(s["energy"]) for s in scans])
    d = d[np.isfinite(d) & (d > 0)]                    # repeated energies (step 0) do not set the grid
    if not d.size:
        raise ValueError("energy axis without increasing steps")
    step = np.median(d)
    return np.arange(lo, hi + 0.5 * step, step)


def linear_baseline(E, y, pre, post):
    """y minus a straight line fitted through the pre- and post-edge windows (used for the
    XMCD: a PC/NC drift linear in time during the scan; same windows as the sum rules)."""
    m = ((E >= pre[0]) & (E <= pre[1])) | ((E >= post[0]) & (E <= post[1]))
    if m.sum() < 3:
        return y.copy()
    return y - np.polyval(np.polyfit(E[m], y[m], 1), E)
