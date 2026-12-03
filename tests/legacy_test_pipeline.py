"""
test_pipeline.py -- checks the dichroscope package (process, sumrules, nexus) against exactly known answers.

    conda activate xmcd
    python 03_analysis/test_pipeline.py

T1  sum rules on analytic spectra (Gaussian white lines + exact 2:1 arctan steps):
    p, q, r and m_orb, m_spin_eff, m_orb/m_spin_eff must equal the closed-form values
    m_orb = -4 q n_h/(3 r),  m_spin_eff = -(6p - 4q) n_h / r   [Chen et al., PRL 75, 152 (1995)]
T2  identity m_orb/m_spin_eff = 2q/(9p - 6q)
T3  polarisation degree: moments scale as 1/P_circ, ratio unchanged
T4  pipeline: field reversal (B -> -B with PC/NC swapped) gives identical XMCD and moments
T5  pipeline: scans with random gain (x0.5-2), noise and a PC/NC drift linear in time recover
    the true XMCD shape and m_orb/m_spin_eff  (pre-edge matching + linear XMCD baseline)
T7  pipeline: a dead detector channel (constant signal) is dropped, not crashing the dataset
T8  pipeline: edge jump not determinable (tiny edge on a strongly curved background, or an inverse-
    yield dip) -> flagged, normalised to the signed L3 extremum
T9  notebook path: dichroscope.steps.show() draws all step figures on synthetic data, gives the same
    numbers as pipeline.run_dataset (= run_all.py), and set_exclude() round-trips datasets.csv
T10 field series (FeI2 folder): synthetic loop with Hc = 0.05 T recovered from the L3 XMCD asymmetry
T6  pipeline: per-scan I0 dropouts (I0 = 0) do not produce NaN/inf  (needs h5py: writes a small
    synthetic file with the I10 NeXus layout and reads it with read_scan)
"""
import os
import sys
import tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src")); sys.path.insert(0, HERE)
from dichroscope import sumrules as sr        # noqa: E402
from dichroscope import nexus                 # noqa: E402
from dichroscope.process import process       # noqa: E402

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond)))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}  {detail}")


def gauss(E, e0, s, area):
    return area / (s * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((E - e0) / s) ** 2)


def analytic_ni(E, A_w3=8.0, A_w2=3.0, X3=-1.6, X2=+0.9, sig=0.35):
    """mu_sum = white lines (areas A_w3, A_w2) + exact two-step of height 2 (= 2 x edge jump 1);
    Delta_mu = Gaussians with areas X3 (L3) and X2 (L2). Returns pc, nc in the I10 convention
    (PC - NC = -Delta_mu for B > 0, i.e. sumrules sign = -1)."""
    s = sr.EDGES["Ni"]
    white = gauss(E, s["L3"], sig, A_w3) + gauss(E, s["L2"], sig, A_w2)
    mu_sum = white + sr.two_step(E, s["L3"], s["L2"], 2.0, 0.5)
    dmu = gauss(E, s["L3"], sig, X3) + gauss(E, s["L2"], sig, X2)
    return 0.5 * (mu_sum - dmu), 0.5 * (mu_sum + dmu)


def t1_t2_t3():
    E = np.arange(840.0, 880.0, 0.02)
    A_w3, A_w2, X3, X2 = 8.0, 3.0, -1.6, 0.9
    pc, nc = analytic_ni(E, A_w3, A_w2, X3, X2)
    n_h = 2.0
    p_ex, q_ex, r_ex = X3, X3 + X2, A_w3 + A_w2
    m_orb_ex = -4 * q_ex * n_h / (3 * r_ex)
    m_spin_ex = -(6 * p_ex - 4 * q_ex) * n_h / r_ex
    for bl in (False, True):
        st = (sr.EDGES["Ni"]["L3"], sr.EDGES["Ni"]["L2"])     # same step positions as the model
        r = sr.analyse(E, pc, nc, "Ni", n_h=n_h, sign=-1, xmcd_baseline=bl, step_pos=st)
        ok = (abs(r["p"] - p_ex) < 2e-3 and abs(r["q"] - q_ex) < 2e-3 and abs(r["r"] / r_ex - 1) < 3e-3
              and abs(r["m_orb"] - m_orb_ex) < 2e-3 and abs(r["m_spin_eff"] - m_spin_ex) < 2e-3)
        check(f"T1 sum rules exact (baseline={bl})", ok,
              f"p {r['p']:+.4f}/{p_ex:+.4f}  q {r['q']:+.4f}/{q_ex:+.4f}  r {r['r']:.4f}/{r_ex:.4f}  "
              f"m_orb {r['m_orb']:+.4f}/{m_orb_ex:+.4f}  m_spin {r['m_spin_eff']:+.4f}/{m_spin_ex:+.4f}")
    r = sr.analyse(E, pc, nc, "Ni", n_h=n_h, sign=-1)
    check("T2 ratio identity", abs(r["ratio"] - r["m_orb"] / r["m_spin_eff"]) < 1e-12,
          f"{r['ratio']:.6f} vs {r['m_orb'] / r['m_spin_eff']:.6f}")
    rp = sr.analyse(E, pc, nc, "Ni", n_h=n_h, sign=-1, p_circ=0.8)
    check("T3 P_circ scaling", abs(rp["m_orb"] * 0.8 - r["m_orb"]) < 1e-9 and abs(rp["ratio"] - r["ratio"]) < 1e-9,
          f"m_orb(P=0.8)*0.8 = {rp['m_orb'] * 0.8:+.5f}, m_orb(P=1) = {r['m_orb']:+.5f}")


def synthetic_scans(B=14.0, n=4, drift=0.0, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(2 * n):
        E = np.linspace(840, 880, 401)
        pc, nc = analytic_ni(E)                      # convention for B > 0
        if B < 0:
            pc, nc = nc, pc                          # reversing B swaps the roles of PC and NC
        pol = "pc" if i in (0, 3, 4, 7) else "nc"    # I10 sequence p n n p p n n p
        mu = pc if pol == "pc" else nc
        g = rng.uniform(0.5, 2.0)
        t = (E - E[0]) / (E[-1] - E[0])              # time within the scan
        d = drift * (t - 0.5) * (1 if pol == "pc" else -1)
        sig = g * (3.0 + 0.01 * (E - 840) + 0.3 * (mu + d)) + rng.normal(0, 0.002, E.size)
        out.append(dict(file=f"s{i}", energy=E, mu=sig, pol=pol, field=B, temp=3.0, pitch=0.0))
    return out


def t4_t5():
    Ef = np.linspace(840, 880, 2001)
    pcf, ncf = analytic_ni(Ef)
    E0 = np.linspace(845, 873, 600)                 # comparison range (inside the common grid)
    pc0, nc0 = analytic_ni(E0)
    x_true = -(pc0 - nc0)                            # mu+ - mu- for B > 0
    rp = process(synthetic_scans(+14.0), "Ni", "XMCD")
    rm = process(synthetic_scans(-14.0, seed=1), "Ni", "XMCD")
    a = np.interp(E0, rp["E"], rp["xmcd"])
    b = np.interp(E0, rm["E"], rm["xmcd"])
    check("T4 field reversal", np.abs(a - b).max() < 0.05 * np.abs(a).max() and rp["xmcd_sign"] == -rm["xmcd_sign"],
          f"max diff {np.abs(a - b).max():.3f} of peak {np.abs(a).max():.2f}")
    truth = sr.analyse(Ef, pcf, ncf, "Ni", sign=-1)
    for drift in (0.0, 0.05):
        r = process(synthetic_scans(14.0, drift=drift, seed=2), "Ni", "XMCD", match="pre")
        s = sr.analyse(r["E"], r["pc"], r["nc"], "Ni", sign=r["xmcd_sign"])
        xi = np.interp(E0, r["E"], r["xmcd"])
        scale = np.dot(xi, x_true) / np.dot(x_true, x_true)
        shape_err = np.abs(xi - scale * x_true).max() / np.abs(x_true).max()
        check(f"T5 recovery, PC/NC time drift {drift}", shape_err < 0.06 and abs(s["ratio"] - truth["ratio"]) < 0.03,
              f"XMCD shape error {100 * shape_err:.1f}% (scale {scale:.3f}), ratio {s['ratio']:+.3f} vs {truth['ratio']:+.3f}")


def t6():
    try:
        import h5py
    except ImportError:
        print("[SKIP] T6 read_scan / I0 guard (h5py not installed here)")
        return
    E = np.linspace(840, 880, 401)
    pc, _ = analytic_ni(E)
    i0 = np.full(E.size, 1000.0)
    i0[100:110] = 0.0                                # beam dump
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "i10-1-99999.nxs")
        with h5py.File(p, "w") as f:
            f["/entry/mcse16/energy"] = E
            f["/entry/mcse16/data"] = i0
            f["/entry/mcse17/data"] = i0 * (3.0 + 0.3 * pc)
            f["/entry/instrument/id/polarisation"] = b"pc"
            f["/entry/instrument/magnet/field"] = 1.5
            f["/entry/instrument/lakeshore336/cryostat"] = 20.0
        s = nexus.read_scan(p, "TEY")
    ok = np.isfinite(s["mu"]).all() and s["n_bad_i0"] == 10 and s["pol"] == "pc" and s["field"] == 1.5
    check("T6 read_scan + I0 guard", ok, f"dropped {s['n_bad_i0']} points, pol {s['pol']}, B {s['field']}, T {s['temp']}")


def t7_t8():
    sc = synthetic_scans(14.0, seed=5)
    sc[1] = dict(sc[1], mu=np.full_like(sc[1]["mu"], 3.2))           # dead channel
    r = process(sc, "Ni", "XMCD")
    check("T7 dead channel dropped", any("scan dropped" in f for f in r["flags"]) and
          sum(len(v) for v in r["files"].values()) == 7, f"flags: {r['flags'][:1]}")
    # inverse-yield signal: mu_obs = c - k*mu_true  (dips at the edges)
    sc = synthetic_scans(14.0, seed=6)
    for s in sc:
        s["mu"] = 10.0 - s["mu"]
    r = process(sc, "Ni", "XMCD")
    E0 = np.linspace(845, 873, 600)
    pc0, nc0 = analytic_ni(E0)
    xas_true = 0.5 * (pc0 + nc0)
    xas = np.interp(E0, r["E"], r["xas"])
    corr = np.corrcoef(xas, xas_true)[0, 1]
    check("T8 inverse-yield / bad edge jump -> peak normalisation", r["norm_mode"] == "peak" and corr > 0.99
          and abs(xas.max() - 1) < 0.05, f"norm {r['norm_mode']}, corr with true XAS {corr:.4f}, L3 max {xas.max():.3f}")


def t9():
    import csv
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from dichroscope import pipeline, steps
    tmp = tempfile.mkdtemp()
    os.makedirs(os.path.join(tmp, "03_analysis"))
    idx = os.path.join(tmp, "03_analysis", "datasets.csv")
    cols = ["id", "beamtime", "sample", "edge", "kind", "first_scan", "last_scan", "field_T", "temp_K",
            "polar_deg", "exclude", "note"]
    with open(idx, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerow(dict(id="SYN_Ni", beamtime="BT1", sample="NiI2", edge="Ni", kind="XMCD", first_scan="1",
                        last_scan="8", field_T="14", temp_K="3", polar_deg="0", exclude="", note=""))
    sc = synthetic_scans(14.0, seed=9)
    for s in sc:
        s["i0"] = np.full_like(s["energy"], 2.0)
        s["mu"] = s["mu"] / 2.0
    pipeline.load_scans = lambda row, root, detector="TEY": [dict(x) for x in sc]
    steps.set_root(tmp)
    shown = []
    plt.show = lambda *a, **k: shown.append(len(plt.get_fignums())) or plt.close("all")
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        o = steps.show("SYN_Ni", exclude=["s4"], save=True, note="test")
        ref = pipeline.run_dataset(pipeline.get_row(tmp, "SYN_Ni"), tmp)
    row = pipeline.get_row(tmp, "SYN_Ni")
    same = all(o["row"][k] == ref["row"][k] for k in ("n_scans", "ratio", "m_orb", "m_spin_eff"))
    check("T9 notebook steps == run_all numbers, exclusion saved", len(shown) == 5 and same
          and row["exclude"] == "s4" and o["row"]["n_scans"] == 7 and "s4" in buf.getvalue(),
          f"{len(shown)} step figures, n_scans {o['row']['n_scans']}, ratio {o['row']['ratio']}")


def t10():
    """Field series: synthetic Fe L3 spectra whose XMCD follows a square-ish loop (Hc = 0.05 T) with
    gain drift between scans; the recovered L3 asymmetry must reproduce the loop."""
    from dichroscope import fieldseries
    from dichroscope.process import process
    E = np.arange(690.0, 742.0, 0.1)
    L = lambda c, w=0.7: 1 / (1 + ((E - c) / w) ** 2)
    xas = 3 * L(707.8) + 1.5 * L(720.8) + 0.5 * (1 + np.arctan((E - 707.8) / 0.4) / (np.pi / 2))
    dich = -0.6 * L(707.8) + 0.4 * L(720.8)
    rng = np.random.default_rng(5)
    Bs = list(np.round(np.arange(0.15, -0.151, -0.01), 3)) + list(np.round(np.arange(-0.14, 0.151, 0.01), 3))
    scans, truth, n = [], [], 0
    for k, B in enumerate(Bs):
        down = k < len(Bs) // 2
        m = np.tanh((B + (0.05 if down else -0.05)) / 0.02)
        truth.append(m)
        for pol in ("pc", "nc", "nc", "pc"):
            s = -1 if pol == "pc" else 1          # mu_pc - mu_nc = -m*dich  (Delta mu = -(PC-NC) = m*dich)
            g = 1 + 0.03 * rng.standard_normal()
            mu = g * (2.0 + 0.002 * (E - 690) + xas + s * 0.5 * m * dich) + 0.002 * rng.standard_normal(E.size)
            scans.append(dict(file=f"f{n}", energy=E, mu=mu, pol=pol, field=float(B), pitch=0.0, temp=10.0,
                              sample_name="syn"))
            n += 1
    pts, skipped, info = fieldseries.run_series(scans, "Fe")
    A = np.array([p["M"] for p in pts])          # M = -A_L3: positive along +B
    c = np.corrcoef(A, truth)[0, 1]
    # coercive fields from the zero crossings of the two branches
    B = np.array([p["field"] for p in pts]); half = len(B) // 2
    hc_down = np.interp(0, A[:half][::-1], B[:half][::-1])
    hc_up = np.interp(0, A[half:], B[half:])
    ok = len(pts) == len(Bs) and not skipped and c > 0.99 and abs(hc_down + 0.05) < 0.006 and abs(hc_up - 0.05) < 0.006
    check("T10 field series -> loop (Hc recovered)", ok,
          f"{len(pts)} points, corr {c:.4f}, Hc down {hc_down:+.3f} T, up {hc_up:+.3f} T (true -/+0.050)")
    # Fe in the edge table: full process + sum rules run without error
    r = process(scans[:4], "Fe", "XMCD", match="pre")
    check("T10b Fe edge processing", r["norm_mode"] in ("edge", "peak") and np.isfinite(r["xmcd"]).all(),
          f"norm {r['norm_mode']}")


def t11():
    """Sum-rule figure: written by write_outputs, and the plotted integrals reproduce p, q, r."""
    import csv
    from dichroscope import pipeline
    tmp = tempfile.mkdtemp()
    os.makedirs(os.path.join(tmp, "03_analysis"))
    idx = os.path.join(tmp, "03_analysis", "datasets.csv")
    cols = ["id", "beamtime", "sample", "edge", "kind", "first_scan", "last_scan", "field_T", "temp_K",
            "polar_deg", "exclude", "note"]
    with open(idx, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerow(dict(id="SYN_Ni", beamtime="BT1", sample="NiI2", edge="Ni", kind="XMCD", first_scan="1",
                        last_scan="8", field_T="14", temp_K="3", polar_deg="0", exclude="", note=""))
    sc = synthetic_scans(14.0, seed=11)
    for s in sc:
        s["i0"] = np.full_like(s["energy"], 1.0)
    out = pipeline.run_dataset(pipeline.get_row(tmp, "SYN_Ni"), tmp, scans=sc, curves=True)
    pipeline.write_outputs(out, tmp)
    fig = os.path.join(tmp, "07_figures", "sumrules", "SYN_Ni.png")
    cur = np.loadtxt(os.path.join(tmp, "07_figures", "sumrules", "SYN_Ni_curves.txt"))
    sr_ = out["sumrules"]
    c = sr_["curves"]
    ok_int = abs(c["int_dmu"][-1] - sr_["q"]) < 1e-9 and abs(c["int_r"][-1] - sr_["r"]) < 1e-9
    mu_ok = np.allclose(c["mu_plus"] - c["mu_minus"], c["dmu_raw"])
    same = abs(sr_["ratio"] - out["row"]["ratio"]) < 1e-3
    check("T11 sum-rule figure + curves (p, q, r consistent, mu+ - mu- = dmu)",
          os.path.getsize(fig) > 20000 and cur.shape[1] == 11 and ok_int and mu_ok and same,
          f"ratio {sr_['ratio']:+.3f} (row {out['row']['ratio']:+.3f}), r {sr_['r']:.3f}")


def t12():
    """Short Fe scans (700-720 / 700-730 eV, FeI2 BT2): moved windows give the same normalised L3
    as a full 690-743 eV scan; an aborted scan (one energy) is dropped instead of crashing."""
    from dichroscope.normalise import two_step
    def fe(E):
        return (0.02 * (E - 690) + 4.0 * np.exp(-0.5 * ((E - 707.8) / 0.6) ** 2)
                + 1.5 * np.exp(-0.5 * ((E - 720.8) / 0.7) ** 2) + two_step(E, 707.8, 720.8))
    def scans(lo, hi):
        E = np.arange(lo, hi + 0.05, 0.1)
        return [dict(file=f"f{i}", energy=E, mu=3 + 0.5 * fe(E), i0=np.ones_like(E), pol="pc" if i % 2 else "nc",
                     field=1.0, temp=300.0, pitch=0.0) for i in range(4)]
    full = process(scans(690, 743), "Fe", "XMCD")
    errs, flags = [], []
    for lo, hi in ((700, 720), (700, 730)):
        r = process(scans(lo, hi), "Fe", "XMCD")
        m = (r["E"] > 702) & (r["E"] < 718)
        errs.append(np.abs(r["xas"][m] - np.interp(r["E"][m], full["E"], full["xas"])).max())
        flags.append(any("windows moved" in f for f in r["flags"]))
    sc = scans(690, 743)
    sc.append(dict(sc[0], file="aborted", energy=np.full(60, 689.48), mu=np.linspace(3, 3.1, 60), i0=np.ones(60)))
    r = process(sc, "Fe", "XMCD")
    ok_ab = any("aborted" in f for f in r["flags"]) and sum(len(v) for v in r["files"].values()) == 4
    check("T12 short Fe scans (moved windows) + aborted scan dropped",
          max(errs) < 0.03 and all(flags) and ok_ab and not any("windows moved" in f for f in full["flags"]),
          f"max |xas - full| = {max(errs):.4f}, aborted dropped {ok_ab}")


def t13():
    """Fixed-energy field sweeps: 14 T grid files and single-energy electromagnet files give the input loop;
    an open loop is recognised (Hc), a closed linear one is not; lost-signal points and spikes are masked; an even
    (helicity-dependent) artefact is detected; the axis order is checked; run_hyst writes the outputs."""
    import csv
    import _hyst_synthetic as H
    from dichroscope import hysteresis as hy
    from dichroscope.hysteresis import _to_field_pol_energy
    from dichroscope import hystrun, hysteresis as hy_mod
    from dichroscope.project import Project
    lp = hy.analyse_files([H.grid_rec("down"), H.grid_rec("up", seed=1)])[0]
    err = np.nanmax(np.abs(lp["down"]["asym"] - 0.12 * H.Mtrue(lp["down"]["B"], "down")))
    m = lp["metrics"]
    ok1 = err < 2e-3 and m["open"] and abs(m["Hc"] - 0.3) < 0.06 and abs(m["A_hi"] - 0.12) < 0.003
    ls = hy.analyse_files(H.single_recs())[0]["metrics"]
    ok2 = ls["open"] and abs(ls["Hc"] - 0.02) < 0.004 and ls["artefact_rms_rel"] < 0.01
    # closed, linear (paramagnet-like) loop with noise: no opening, linearity ~0.5, slope recovered
    rs = [H.grid_rec("down"), H.grid_rec("up", seed=1)]
    for r in rs:
        B = r["field"][:, 0, 0]
        x0 = r["sig"][:, 0, 0]
        rng = np.random.default_rng(len(B) + int(B[0]))
        for j, sgn in enumerate((+1, -1)):
            r["sig"][:, j, 1] = x0 * (1 + 0.8 * (1 + sgn * 0.01 * B)) * (1 + rng.normal(0, 4e-4, B.size))
    r0 = rs[1]
    r0["sig"][len(r0["sig"]) // 2, 0, 1] *= 0.97           # spike at B = 0 (up branch, pc only)
    r0["sig"][-1, :, 1] = r0["sig"][-1, :, 0] * 1.02       # lost edge signal at the last point
    lc = hy.analyse_files(rs)[0]
    mc = lc["metrics"]
    ok3 = (not mc["open"]) and abs(mc["slope_low"] - 0.01) < 0.001 and abs(mc["linearity"] - 0.5) < 0.05 \
        and lc["up"]["masked"].sum() == 2 and "spike" in mc["masked_up"] and "low signal" in mc["masked_up"]
    # helicity-dependent even artefact
    rs = [H.grid_rec("down"), H.grid_rec("up")]
    for r in rs:
        r["sig"][:, 0, 1] *= 1 + 0.02 * (r["field"][:, 0, 0] / 14) ** 2
    ok4 = hy.analyse_files(rs)[0]["metrics"]["artefact_rms_rel"] > 0.05
    # axis order: a file stored as [pol, field, energy] with full-size axis arrays gives the same loop
    g = H.grid_rec("down")
    pol3 = np.broadcast_to(np.array(["pc", "nc"])[None, :, None], g["sig"].shape)
    en3 = np.broadcast_to(g["energy"][None, None, :], g["sig"].shape)
    tr = lambda a: np.transpose(a, (1, 0, 2))
    s2, i2, f2, p2, e2 = _to_field_pol_energy(tr(g["sig"]), tr(g["i0"]), tr(g["field"]), tr(pol3), tr(en3))
    ok5 = np.allclose(s2, g["sig"]) and np.allclose(f2, g["field"])
    tmp = tempfile.mkdtemp()
    idx = os.path.join(tmp, "idx.csv")
    with open(idx, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "beamtime", "sample", "edge", "kind", "first_scan", "last_scan", "exclude"])
        w.writerow(["SYN_HYST", "BT1", "NiI2", "Ni", "HYST", "1", "2", ""])
    recs = iter([H.grid_rec("down"), H.grid_rec("up", seed=1)])
    save = (Project.scan_paths, hy_mod.read_fixed)
    Project.scan_paths = lambda self, row: ["a.nxs", "b.nxs"]
    hy_mod.read_fixed = lambda p, det, beamline=None: next(recs)
    hystrun.run_project(Project.from_index(idx, out=tmp), "TEY", out=tmp, log=lambda *a: None)
    Project.scan_paths, hy_mod.read_fixed = save
    d = os.path.join(tmp, "hyst", "TEY")
    ok6 = all(os.path.exists(os.path.join(d, f)) for f in ("SYN_HYST.txt", "SYN_HYST.png", "summary.csv",
                                                           os.path.join("clean", "SYN_HYST.png")))
    check("T13 field sweeps -> asymmetry loops (open/closed, masking, even part, axis order, outputs)",
          ok1 and ok2 and ok3 and ok4 and ok5 and ok6,
          f"open loop: |A - A_true| {err:.1e}, Hc {1000 * m['Hc']:.0f} mT (true 300); closed loop: slope "
          f"{100 * mc['slope_low']:.2f} %/T (true 1.00), linearity {mc['linearity']:.2f}, masked {mc['masked_up']}")


def t14():
    """Real-data cases of the field sweeps: (a) closed loop whose branches are offset by a drift is NOT called open,
    (b) linear-polarisation (XLD) sweep is treated as even in B, (c) a channel without edge signal is 'unusable',
    (d) summary files in the Windows code page (en dash = 0x96) are read by the decks."""
    import _hyst_synthetic as H
    from dichroscope import hysteresis as hy
    try:
        import make_presentation as mp      # XMCD_paper deck script (not part of the package)
    except ImportError:
        mp = None
    # (a) linear XMCD, the up branch offset by +1 % plus noise (drift between the two files)
    rs = [H.grid_rec("down", step=1.0), H.grid_rec("up", seed=1, step=1.0)]
    for k, r in enumerate(rs):
        B = r["field"][:, 0, 0]
        x0 = r["sig"][:, 0, 0]
        rng = np.random.default_rng(10 + k)
        for j, sgn in enumerate((+1, -1)):
            A = 0.005 * B + (0.01 if k == 1 else 0.0) + rng.normal(0, 0.002, B.size)
            r["sig"][:, j, 1] = x0 * (1 + 0.8 * (1 + sgn * A))
    ma = hy.analyse_files(rs)[0]["metrics"]
    ok_a = not ma["open"]
    # (b) XLD: lh/lv asymmetry = 0.02 + 0.01 (B/Bmax)^2 (even in B), single-energy files
    recs = H.single_recs(c=0.0, pair=("lh", "lv"))
    for r in recs:
        if r["energy"] > 850:
            Bf = r["field"]
            s_ = +1 if r["pol"] == "lh" else -1
            r["sig"] = 3.0 * (1.0 + 0.8 * (1 + s_ * (0.02 + 0.01 * Bf ** 2)))
    mb = hy.analyse_files(recs)[0]["metrics"]
    ok_b = mb["kind"] == "XLD" and abs(mb["A_hi"] - 0.03) < 0.002 and abs(mb["A_zero"] - 0.02) < 0.002 \
        and mb["artefact_rms_rel"] < 0.05
    # (c) no edge signal: L3 = pre-edge
    rs = [H.grid_rec("down"), H.grid_rec("up")]
    for r in rs:
        r["sig"][:, :, 1] = r["sig"][:, :, 0] * (1 + np.random.default_rng(3).normal(0, 1e-3, r["sig"][:, :, 0].shape))
    mc = hy.analyse_files(rs)[0]["metrics"]
    ok_c = mc["usable"] is False
    # (d) cp1252 summary
    tmp = tempfile.mkdtemp()
    p = os.path.join(tmp, "summary.csv")
    with open(p, "w", encoding="cp1252", newline="") as f:
        f.write("id,files\nX,772344\u2013772345\n")
    ok_d = mp.read_csv(p)[0]["files"] == "772344\u2013772345" if mp else True
    check("T14 drifted closed loop not 'open', XLD even in B, empty channel unusable, cp1252 summary readable",
          ok_a and ok_b and ok_c and ok_d,
          f"(a) open={ma['open']} (Δ {100 * ma.get('opening', 0):.2f} % vs 3σ {100 * ma.get('threshold', 0):.2f} %), "
          f"(b) XLD A(Bmax) {100 * mb['A_hi']:.2f} % (3.00), A(0) {100 * mb['A_zero']:.2f} % (2.00), "
          f"(c) usable={mc['usable']}, (d) {ok_d}")


def t15():
    """Field series of full spectra: A at one energy E* recovers the input (linear) loop, a zero-field point
    with lost edge signal is masked, the lineshape correlation is ~1, the per-field sum-rule ratio is constant,
    the loop is closed; the series-vs-sweep figure and the QC figure are written."""
    from dichroscope import fieldseries as fs
    from dichroscope.normalise import two_step
    E = np.arange(690.0, 742.01, 0.1)
    g = lambda c, w: np.exp(-0.5 * ((E - c) / w) ** 2)
    xas0 = 2.0 * g(707.8, 0.7) + 1.0 * g(720.8, 0.8) + two_step(E, 707.8, 720.8)
    shape = -1.0 * g(707.6, 0.6) + 0.45 * g(720.6, 0.7)            # XMCD lineshape, L3 negative
    Bs = list(np.arange(14, -14.01, -1.0)) + list(np.arange(-13, 14.01, 1.0))
    scans, k = [], 0
    for B in Bs:
        m = 0.02 * B                                                   # linear, unsaturated
        for pol in ("pc", "nc", "nc", "pc"):
            s_ = +1 if pol == "pc" else -1                             # PC - NC = -(mu+ - mu-) for B > 0
            mu = 5.0 + 0.01 * (E - 690) + xas0 - s_ * 0.5 * m * shape
            if B == 0 and k < 60:                                      # first zero-field point: edge signal lost
                mu = 5.0 + 0.01 * (E - 690) + 0.1 * (xas0 - s_ * 0.5 * m * shape)
            scans.append(dict(energy=E, mu=mu * (1 + np.random.default_rng(k).normal(0, 2e-4, E.size)), pol=pol,
                              field=float(B), pitch=0.0, temp=3.0, file=f"i10-{772361 + k}.nxs", sample_name=None))
            k += 1
    pts, skipped, info = fs.run_series(scans, "Fe")
    e_star = fs.enrich(pts, "Fe")
    B = np.array([p["field"] for p in pts])
    A = np.array([p["A_fixed"] for p in pts])
    mk = np.array([p["masked"] for p in pts])
    i0 = int(np.where(B == 0)[0][0])
    # expected A at E*: (PC-NC)/(PC+NC) = m*|shape(E*)| / (2*xas_pre-subtracted(E*))
    ok = ~mk & (np.abs(B) > 0)
    slope = np.polyfit(B[ok], A[ok], 1)[0]
    loop = fs.as_loop(pts, e_star, "Fe")
    r_ = [p["shape_r"] for p in pts if not p["masked"] and abs(p["field"]) >= 4]
    q = [p["ratio"] for p in pts if p["ratio"] is not None and not p["masked"] and abs(p["field"]) >= 4]
    tmp = tempfile.mkdtemp()
    fs.save_series_v2(pts, os.path.join(tmp, "s.csv"))
    fs.plot_series_qc(pts, e_star, os.path.join(tmp, "qc", "s.png"), title="synthetic")
    ok_all = (abs(e_star - 707.6) < 0.15 and mk[i0] and pts[i0]["why"] == "low signal" and mk.sum() == 1
              and abs(np.median(r_) - 1) < 0.01 and np.std(q) < 0.01 and not loop["metrics"]["open"]
              and abs(loop["metrics"]["linearity"] - 0.5) < 0.03 and slope > 0
              and os.path.exists(os.path.join(tmp, "qc", "s.png")))
    check("T15 field series of full spectra: A at E*, masking, lineshape, per-field sum rules, closed loop",
          ok_all, f"E* = {e_star:.2f} eV, masked {mk.sum()} (B = 0: {pts[i0]['why']}), shape r {np.median(r_):.3f}, "
                  f"ratio {np.median(q):+.3f} ± {np.std(q):.3f}, linearity {loop['metrics']['linearity']:.2f}, "
                  f"open {loop['metrics']['open']}")


def t16():
    """A figure whose file is locked (here: the path is a folder, so it cannot be opened for writing) is saved as
    '<name>__new.png' with a warning instead of stopping the run."""
    import io, contextlib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from dichroscope.fileio import save_figure
    tmp = tempfile.mkdtemp()
    locked = os.path.join(tmp, "BT1_HYST_Ni_b.png")
    os.makedirs(locked)                                  # cannot be overwritten, like a file held open on Windows
    fig = plt.figure()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = save_figure(fig, locked, retries=2, wait=0.01)
    plt.close(fig)
    ok = out is not None and out.endswith("__new.png") and os.path.isfile(out) and "locked" in buf.getvalue()
    check("T16 locked figure file -> saved as __new.png with a warning, run continues", ok, os.path.basename(out or "none"))


if __name__ == "__main__":
    t1_t2_t3()
    t4_t5()
    t7_t8()
    t9()
    t10()
    t11()
    t12()
    t13()
    t14()
    t15()
    t16()
    t6()
    n_fail = sum(1 for _, ok in RESULTS if not ok)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} passed")
    sys.exit(1 if n_fail else 0)
