"""Element settings shared by normalisation and sum rules (single source).

Energies in eV, checked against the beamtime 1 and 2 scan ranges (2026-11-16).
pre/post : pre-edge and post-edge windows (non-dichroic) used for scan matching,
           background/edge-jump fit and the XMCD baseline
L3, L2   : nominal white-line maxima (step positions for the normalisation; the sum rules
           locate the maxima in the data within +-2 eV)
split    : L3/L2 boundary for the integral p
n_h      : nominal 3d hole number (ionic); replace by Quanty/DFT values for final numbers
Iodine edges (X-ray Data Booklet): I 3d5/2 619 eV, 3d3/2 631 eV, 3p3/2 875 eV.
"""
EDGES = {
    "Cr": dict(ion="Cr3+", n_h=7.0, pre=(562.0, 571.0), post=(591.0, 597.5), L3=576.5, L2=584.5,
               split=581.0, note="jj-mixing correction needed for the spin sum rule (early 3d)"),
    "Mn": dict(ion="Mn2+", n_h=5.0, pre=(628.0, 635.5), post=(660.0, 669.5), L3=639.2, L2=651.5,
               split=646.5, note="jj-mixing correction needed; I M4 (631 eV) inside the pre-edge window "
                                 "(T-series scans start at 627 eV, no clean window available)"),
    "Co": dict(ion="Co2+", n_h=3.0, pre=(766.0, 773.0), post=(800.0, 809.5), L3=778.0, L2=793.7,
               split=787.0, note=""),
    "Fe": dict(ion="Fe2+", n_h=4.0, pre=(691.0, 701.0), post=(734.0, 742.0), L3=707.8, L2=720.8,
               split=714.0, note="FeI2 (not in the paper for now); short-range field-series scans "
                                 "(695-717 eV) have no L2/post-edge -> L3 asymmetry only"),
    "Ni": dict(ion="Ni2+", n_h=2.0, pre=(842.0, 849.0), post=(874.0, 879.5), L3=852.6, L2=870.9,
               split=862.0, note="short post-edge (BT1 ends at 880 eV); I M3 (~875 eV) in the window"),
}


# Windows for edges without sum rules (O K, iodine M edges). Checked against the BT2 scan ranges.
# I M5,4 scans (610-650 eV) run into the Mn L3 edge (~637 eV) for MnI2 -> post window ends at 636.5 eV.
XAS_WINDOWS = {
    "O":     dict(pre=(510.0, 525.0), post=(556.0, 570.0)),
    "I_M45": dict(pre=(610.0, 614.5), post=(633.0, 636.5)),
    "I_M32": dict(pre=(865.0, 869.0), post=(935.0, 940.0)),
}


def update_edges(table):
    """Add or change edge settings, e.g. from a project.toml table
        [edges.Ni]
        n_h = 1.6            # e.g. a DFT / multiplet hole number
        pre = [842.0, 849.0]
    Lists are converted to tuples; unknown elements need ion, n_h, pre, post, L3, L2, split."""
    for el, d in (table or {}).items():
        d = {k: tuple(v) if isinstance(v, list) else v for k, v in d.items()}
        if el in XAS_WINDOWS:
            XAS_WINDOWS[el].update(d)
        elif el in EDGES:
            EDGES[el].update(d)
        else:
            missing = {"n_h", "pre", "post", "L3", "L2", "split"} - set(d)
            if missing:
                raise ValueError(f"new edge {el}: missing {sorted(missing)}")
            EDGES[el] = dict(dict(ion=el, note=""), **d)
