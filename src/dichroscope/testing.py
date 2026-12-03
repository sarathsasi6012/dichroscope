"""Synthetic data in the I10 layouts (for tests, the demo project and the documentation; NOT measured data).

    from dichroscope.testing import make_demo_project
    make_demo_project("demo")                 # I10 NeXus files (needs h5py) + project.toml + datasets.csv
    make_demo_project("demo", fmt="text")     # the same spectra as column-text files (no h5py needed)

Spectra: Ni2+-like L2,3 edge = Gaussian white lines + exact 2:1 arctan two-step, XMCD with known L3/L2 areas,
so the sum-rule values are known in closed form (Chen et al., PRL 75, 152 (1995)).
"""
from __future__ import annotations

import os

import numpy as np

L3, L2 = 852.6, 870.9


def gauss(E, e0, s, area):
    return area / (s * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((E - e0) / s) ** 2)


def two_step(E, e3=L3, e2=L2, height=1.0, width=0.5):
    st = lambda e0: 0.5 + np.arctan((E - e0) / width) / np.pi
    return height * ((2 / 3) * st(e3) + (1 / 3) * st(e2))


def ni_pc_nc(E, A_w3=8.0, A_w2=3.0, X3=-1.6, X2=+0.9, sig=0.35):
    """PC, NC for B > 0 in the I10 convention (PC - NC = -(mu+ - mu-)); mu+ + mu- has a step of height 2."""
    white = gauss(E, L3, sig, A_w3) + gauss(E, L2, sig, A_w2)
    mu_sum = white + two_step(E, height=2.0)
    dmu = gauss(E, L3, sig, X3) + gauss(E, L2, sig, X2)
    return 0.5 * (mu_sum - dmu), 0.5 * (mu_sum + dmu)


def ni_lh_lv(E, xld=0.08):
    pc, nc = ni_pc_nc(E)
    avg = 0.5 * (pc + nc)
    d = xld * (gauss(E, L3 - 0.4, 0.3, 1.0) - gauss(E, L3 + 0.6, 0.3, 1.0))
    return avg - 0.5 * d, avg + 0.5 * d


def detector_signals(mu, rng, i0_level=1000.0, gain=1.0):
    """I0 and TEY / front-FY / side-FY signals for an absorption mu (FY with self-absorption saturation)."""
    i0 = i0_level * (1 + 0.02 * rng.standard_normal()) * np.ones_like(mu)
    tey = i0 * gain * (3.0 + 0.3 * mu) * (1 + 1e-3 * rng.standard_normal(mu.size))
    fy = i0 * gain * (0.5 + 0.2 * mu / (1 + 0.15 * mu)) * (1 + 2e-3 * rng.standard_normal(mu.size))
    fy2 = i0 * gain * (0.4 + 0.15 * mu / (1 + 0.30 * mu)) * (1 + 3e-3 * rng.standard_normal(mu.size))
    return i0, tey, fy, fy2


SEQ = ("pc", "nc", "nc", "pc", "pc", "nc", "nc", "pc")


def demo_scans(seed=0):
    """List of (scan number, pol, field T, temp K, pitch deg, E, mu) for the demo project."""
    rng = np.random.default_rng(seed)
    E = np.arange(840.0, 880.01, 0.1)
    out, n = [], 100
    pc, nc = ni_pc_nc(E)
    for pol in SEQ:                                  # XMCD at +14 T, normal incidence
        out.append((n, pol, 14.0, 2.3, 0.0, E, pc if pol == "pc" else nc))
        n += 1
    for pol in SEQ:                                  # XMCD at -14 T (PC and NC swap roles)
        out.append((n, pol, -14.0, 2.3, 0.0, E, nc if pol == "pc" else pc))
        n += 1
    lh, lv = ni_lh_lv(E)
    for pol in ("lh", "lv", "lv", "lh"):             # XLD at B = 0, 70 deg
        out.append((n, pol, 0.0, 2.3, 70.0, E, lh if pol == "lh" else lv))
        n += 1
    return out, rng


def write_i10_nexus(path, E, i0, tey, fy, fy2, pol, field, temp, pitch, sample="demo", em=False):
    """One energy scan in the I10 layout (high-field magnet 'mcsh', or electromagnet 'mcse' with em=True)."""
    import h5py
    p = "mcse" if em else "mcsh"
    with h5py.File(path, "w") as f:
        f[f"/entry/{p}16/energy"] = E
        for ch, d in zip((16, 17, 18, 19), (i0, tey, fy, fy2)):
            f[f"/entry/{p}{ch}/data"] = d
        f["/entry/instrument/id/polarisation"] = pol.encode()
        if em:
            f["/entry/instrument/magnet/field"] = field
            f["/entry/instrument/lakeshore336/cryostat"] = 10.0 if temp <= 20 else temp
            f["/entry/instrument/em/pitch"] = pitch
        else:
            f["/entry/instrument/ips/demand_field"] = field
            f["/entry/instrument/itc3_device/sensor_temp"] = temp
            f["/entry/instrument/hfm/pitch"] = pitch
        f["/entry/sample/sample_name"] = sample.encode()


def write_i10_sweep(path, branch="down", Bmax=5.0, step=0.25, energies=(848.0, 852.9), Hc=0.3, seed=0):
    """Fixed-energy field sweep in the I10 'grid' layout: data [field, polarisation (pc, nc), energy]."""
    import h5py
    rng = np.random.default_rng(seed)
    B = np.arange(Bmax, -Bmax - 1e-9, -step) if branch == "down" else np.arange(-Bmax, Bmax + 1e-9, step)
    M = np.tanh((B + (Hc if branch == "down" else -Hc)) / 0.15)
    sig = np.zeros((B.size, 2, len(energies)))
    for j, s in enumerate((+1, -1)):
        sig[:, j, 0] = 2.0
        sig[:, j, 1] = 2.0 * (1.0 + 0.8 * (1 + s * 0.12 * M))
    sig *= 1 + rng.normal(0, 1e-4, sig.shape)
    i0 = np.full_like(sig, 1.0)
    with h5py.File(path, "w") as f:
        for ch, d in zip((16, 17, 18, 19), (i0, i0 * sig, i0 * (0.5 + 0.1 * sig), i0 * (0.4 + 0.08 * sig))):
            f[f"/entry/macj2{ch}/data"] = d
        f["/entry/macj216/ips_field"] = np.broadcast_to(B[:, None, None], sig.shape).copy()
        f["/entry/macj216/pol"] = np.broadcast_to(np.array([b"pc", b"nc"])[None, :, None], sig.shape).copy()
        f["/entry/macj216/energy"] = np.broadcast_to(np.array(energies)[None, None, :], sig.shape).copy()
        f["/entry/instrument/itc3_device/sensor_temp"] = 2.3
        f["/entry/instrument/hfm/pitch"] = 0.0
        f["/entry/diamond_scan/scan_command"] = (f"scan ips_field {B[0]} {B[-1]} {step} pol ('pc','nc') energy "
                                                 f"{tuple(energies)} macj216 macj217 macj218 macj219").encode()


DEMO_INDEX = [
    dict(id="DEMO_XMCD_Ni_p14T", beamtime="BT1", sample="NiI2", edge="Ni", kind="XMCD", first_scan="100",
         last_scan="107", field_T="14", temp_K="2.3", polar_deg="0", exclude="", note="synthetic", files=""),
    dict(id="DEMO_XMCD_Ni_m14T", beamtime="BT1", sample="NiI2", edge="Ni", kind="XMCD", first_scan="108",
         last_scan="115", field_T="-14", temp_K="2.3", polar_deg="0", exclude="", note="synthetic", files=""),
    dict(id="DEMO_XMLD_Ni_B0", beamtime="BT1", sample="NiI2", edge="Ni", kind="XMLD", first_scan="116",
         last_scan="119", field_T="0", temp_K="2.3", polar_deg="70", exclude="", note="synthetic", files=""),
]


def make_demo_project(folder, fmt="nexus", seed=0):
    """Create a complete demo project (raw files, project.toml, datasets.csv). Returns the Project."""
    from .project import init_project, Project
    from .io.text import write_scan
    folder = os.path.abspath(folder)
    raw = os.path.join(folder, "raw", "BT1")
    os.makedirs(raw, exist_ok=True)
    pattern = "i10-{scan:d}.nxs" if fmt == "nexus" else "i10-{scan:d}.dat"
    init_project(folder, name="demo", raw="raw/BT1", pattern=pattern)
    scans, rng = demo_scans(seed)
    for n, pol, B, T, a, E, mu in scans:
        g = rng.uniform(0.7, 1.4)
        i0, tey, fy, fy2 = detector_signals(mu, rng, gain=g)
        if fmt == "nexus":
            write_i10_nexus(os.path.join(raw, pattern.format(scan=n)), E, i0, tey, fy, fy2, pol, B, T, a)
        else:
            write_scan(os.path.join(raw, pattern.format(scan=n)), E, dict(I0=i0, TEY=tey, TFY=fy, TFY2=fy2),
                       meta=dict(pol=pol, field=B, temp=T, pitch=a, sample_name="demo"))
    rows = [dict(r) for r in DEMO_INDEX]
    if fmt == "nexus":
        write_i10_sweep(os.path.join(raw, pattern.format(scan=120)), "down")
        write_i10_sweep(os.path.join(raw, pattern.format(scan=121)), "up", seed=1)
        rows.append(dict(id="DEMO_HYST_Ni", beamtime="BT1", sample="NiI2", edge="Ni", kind="HYST", first_scan="120",
                         last_scan="121", field_T="5", temp_K="2.3", polar_deg="0", exclude="", note="synthetic",
                         files=""))
    proj = Project.open(folder)
    proj.write_rows(rows)
    from .templates import build_notebook
    build_notebook(proj, path=os.path.join(folder, "notebooks", "steps_all.ipynb"))
    return proj
