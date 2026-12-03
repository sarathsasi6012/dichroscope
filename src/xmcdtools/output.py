"""Text output of processed spectra and per-dataset QC plots."""
import numpy as np
from .fileio import save_figure, new_figure


def save(res, path, header_extra=None):
    """Text output. XMCD files keep the column order E, PC, NC so sumrules.load() reads them."""
    k = res["kind"]
    if k == "XMCD":
        cols = ["Energy(eV)", "PC_norm", "NC_norm", "XAS", "XMCD", "XMCD_err", "XMCD_blc"]
        data = [res["E"], res["pc"], res["nc"], res["xas"], res["xmcd"], res["xmcd_err"],
                res.get("xmcd_blc", res["xmcd"])]
    elif k == "XMLD":
        cols = ["Energy(eV)", "LH_norm", "LV_norm", "XAS", "XMLD(LV-LH)", "XMLD_err"]
        data = [res["E"], res["lh"], res["lv"], res["xas"], res["xmld"], res["xmld_err"]]
    else:
        cols = ["Energy(eV)", "XAS", "XAS_err"]
        data = [res["E"], res["xas"], res["xas_err"]]
    hdr = [f"kind: {k}", f"element: {res['element']}",
           f"pre-edge window: {res['pre']}", f"post-edge window: {res['post']}",
           f"scan matching: {res.get('match')}",
           f"normalisation: {res.get('norm_mode')} (white line / edge jump = {res.get('white_line_ratio')})",
           f"background: {'linear + 2:1 two-step (L3,L2)=' + str(res['steps']) + ', joint fit pre+post' if res.get('steps') else 'linear pre-edge, post-edge mean'}",
           f"mean field (T): {res['meta']['field']}", f"mean temperature (K): {res['meta']['temp']}" + (
               f"  [sample, logbook; Lakeshore cryostat sensor in the files: {res['meta']['temp_cryostat']:.2f} K]"
               if res['meta'].get('temp_cryostat') is not None else ""),
           f"mean pitch (deg): {res['meta']['pitch']}"]
    if k == "XMCD":
        hdr.append(f"XMCD = mu+ - mu- = {res['xmcd_sign']:+.0f} x (PC - NC); XMCD_blc = XMCD minus a straight "
                   f"line through the pre/post windows (PC/NC drift), as used by the sum rules")
    for g, fl in res["files"].items():
        hdr.append(f"{g} files: {', '.join(fl)}")
    hdr += [f"QC: {x}" for x in res["flags"]] + list(header_extra or [])
    with open(path, "w", encoding="utf-8") as f:        # read back as UTF-8 (datasets.load_processed)
        for h in hdr:
            f.write("# " + h + "\n")
        f.write("\t".join(cols) + "\n")
        np.savetxt(f, np.column_stack(data), delimiter="\t", fmt="%.6f")


def qc_plot(res, scans, path, title=""):
    """Per-dataset QC figure: every normalised scan, the averages, the XMCD/XMLD with error band."""
    E = res["E"]
    fig, ax = new_figure(2, 1, figsize=(6.4, 6.0), sharex=True,
                           gridspec_kw=dict(height_ratios=[2, 1], hspace=0.06))
    col = {"pc": "#2a78d6", "nc": "#eb6834", "lh": "#2a78d6", "lv": "#eb6834", "xas": "#1b1b1b"}
    for fname, pol, y in res["scans_norm"]:
        ax[0].plot(E, y, lw=0.6, alpha=0.45, color=col.get(pol if res["kind"] != "XAS" else "xas"))
    if res["kind"] == "XMCD":
        ax[0].plot(E, res["pc"], color=col["pc"], lw=1.6, label="PC (avg)")
        ax[0].plot(E, res["nc"], color=col["nc"], lw=1.6, label="NC (avg)")
        y, e, lab = res["xmcd"], res["xmcd_err"], r"XMCD $\mu^+-\mu^-$"
    elif res["kind"] == "XMLD":
        ax[0].plot(E, res["lh"], color=col["lh"], lw=1.6, label="LH (avg)")
        ax[0].plot(E, res["lv"], color=col["lv"], lw=1.6, label="LV (avg)")
        y, e, lab = res["xmld"], res["xmld_err"], "XLD LV$-$LH"
    else:
        ax[0].plot(E, res["xas"], color="#1b1b1b", lw=1.6, label="XAS (avg)")
        y, e, lab = None, None, None
    for k, w in enumerate((res["pre"], res["post"])):     # grey bands = normalisation windows
        ax[0].axvspan(*w, color="#c3c2b7", alpha=0.25, lw=0,
                      label="pre/post-edge windows" if k == 0 else None)
    ax[0].set_ylabel("normalised intensity")
    ax[0].legend(frameon=False, fontsize=8)
    ax[0].set_title(title, fontsize=10)
    if y is not None:
        ax[1].fill_between(E, y - e, y + e, color="#86b6ef", lw=0, label="\u00b11\u03c3 scan-to-scan")
        ax[1].plot(E, y, color="#1b1b1b", lw=1.2)
        ax[1].axhline(0, color="#898989", lw=0.6)
        ax[1].set_ylabel(lab)
    ax[1].set_xlabel("photon energy (eV)")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    if y is not None:
        ax[1].legend(frameon=False, fontsize=7, loc="lower right")
    if res["flags"]:                                   # wrapped below the axes, inside the figure width
        import textwrap
        txt = "\n".join(textwrap.fill(f, 110) for f in res["flags"])[:600]
        fig.text(0.02, -0.02, txt, fontsize=6, color="#8a3b00", va="top", ha="left")
    if path is None:          # GUI / notebooks: return the Figure instead of writing a file
        return fig
    save_figure(fig, path, dpi=150, bbox_inches="tight")
    pass  # Figure objects are garbage-collected (no pyplot state)


def scan_label(files):
    """'i10-772287.nxs', ... -> '772287–772294' (consecutive numbers compressed into ranges)."""
    import re
    nums = sorted({int(m.group(1)) for f in files for m in [re.search(r"(\d+)\.\w+$", str(f))] if m})
    if not nums:
        return ", ".join(str(f) for f in files)
    out, start, prev = [], nums[0], nums[0]
    for x in nums[1:] + [None]:
        if x is not None and x == prev + 1:
            prev = x
            continue
        out.append(f"{start}" if start == prev else f"{start}–{prev}")
        if x is not None:
            start = prev = x
    return ", ".join(out)
