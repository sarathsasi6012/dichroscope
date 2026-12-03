"""Tests of the package layer (config, readers, project, batch, export, inventory, GUI model).
The numerical core is tested by legacy_test_pipeline.py (closed-form sum rules etc.).

    pytest tests/
"""
import csv
import os

import numpy as np
import pytest

from dichroscope import config, io, pipeline, sumrules
from dichroscope.project import Project, init_project
from dichroscope.testing import make_demo_project, ni_pc_nc

try:
    import h5py  # noqa: F401
    HAVE_H5 = True
except ImportError:
    HAVE_H5 = False
needs_h5 = pytest.mark.skipif(not HAVE_H5, reason="h5py not installed")

# closed-form values of the demo spectra (Chen et al. 1995): p = X3, q = X3 + X2, r = A3 + A2, n_h = 2
P, Q, R, NH = -1.6, -0.7, 11.0, 2.0
M_ORB = -4 * Q * NH / (3 * R)
M_SPIN = -(6 * P - 4 * Q) * NH / R


def test_beamline_config():
    bl = config.load_beamline("i10")
    assert bl.channel("I0") == 16 and bl.channel("TEY") == 17
    assert bl.channel("TFY") == 18 and bl.channel("TFY2") == 19
    assert bl.channel("TFY_side") == 19 and bl.channel("fy") == 18
    assert bl.detectors() == ["TEY", "TFY", "TFY2"]
    assert bl.sample_temperature(10.0, "lakeshore336/cryostat") == 20.0       # EM end station at base
    assert bl.sample_temperature(100.0, "lakeshore336/cryostat") == 100.0
    assert bl.sample_temperature(2.3, "itc3_device/sensor_temp") == 2.3
    with pytest.raises(KeyError):
        bl.channel("XYZ")


def test_user_beamline_merge(tmp_path):
    p = tmp_path / "bl.toml"
    p.write_text('[beamline]\nname = "other"\n[detectors]\nTFY2 = 20\n[polarisation.map]\n"circ+" = "pc"\n')
    bl = config.load_beamline(str(p))
    assert bl.name == "other" and bl.channel("TFY2") == 20 and bl.channel("TEY") == 17
    assert bl.pol_label("CIRC+") == "pc" and bl.pol_label("lh") == "lh"


def test_text_reader(tmp_path):
    from dichroscope.io.text import write_scan
    E = np.linspace(840, 880, 101)
    i0 = np.full_like(E, 2.0)
    i0[10] = 0.0
    p = tmp_path / "s1.dat"
    write_scan(str(p), E, dict(I0=i0, TEY=4.0 * np.ones_like(E), TFY=np.ones_like(E)),
               meta=dict(pol="nc", field=-1.5, temp=20, pitch=45))
    s = io.read_scan(str(p), "TEY")
    assert s["pol"] == "nc" and s["field"] == -1.5 and s["pitch"] == 45.0
    assert s["n_bad_i0"] == 1 and np.allclose(s["mu"], 2.0)
    with pytest.raises(KeyError):
        io.read_scan(str(p), "TFY2")


@pytest.fixture(scope="module")
def demo_text(tmp_path_factory):
    return make_demo_project(str(tmp_path_factory.mktemp("demo_text")), fmt="text")


def test_project_and_batch(demo_text):
    proj = demo_text
    assert [r["id"] for r in proj.rows()][:2] == ["DEMO_XMCD_Ni_p14T", "DEMO_XMCD_Ni_m14T"]
    assert len(proj.scan_paths(proj.get_row("DEMO_XMCD_Ni_p14T"))) == 8
    for det in ("TEY", "TFY", "TFY2"):
        summ = pipeline.run_project(proj, det, log=lambda *a: None)
        assert all(s["status"] == "ok" for s in summ), summ
        assert os.path.exists(os.path.join(proj.processed_dir(det), "summary.csv"))
        assert os.path.exists(os.path.join(proj.qc_dir(det), "DEMO_XMCD_Ni_p14T.png"))
    rows = {r["id"]: r for r in csv.DictReader(open(os.path.join(proj.processed_dir("TEY"), "summary.csv")))}
    for i in ("DEMO_XMCD_Ni_p14T", "DEMO_XMCD_Ni_m14T"):          # field reversal gives the same moments
        assert abs(float(rows[i]["m_orb"]) - M_ORB) < 0.01
        assert abs(float(rows[i]["m_spin_eff"]) - M_SPIN) < 0.02
    assert os.path.exists(os.path.join(proj.sumrules_dir(), "DEMO_XMCD_Ni_p14T.png"))


def test_exclusions_roundtrip(demo_text):
    proj = demo_text
    proj.set_exclude("DEMO_XMCD_Ni_p14T", ["i10-101.dat"], note="test")
    out = pipeline.run_dataset(proj.get_row("DEMO_XMCD_Ni_p14T"), proj, "TEY")
    assert out["row"]["n_scans"] == 7
    proj.set_exclude("DEMO_XMCD_Ni_p14T", [])
    assert pipeline.run_dataset(proj.get_row("DEMO_XMCD_Ni_p14T"), proj, "TEY")["row"]["n_scans"] == 8


def test_export_targets(demo_text):
    from dichroscope.export import export_project
    idx = export_project(demo_text, ("TEY", "TFY2"), log=lambda *a: None)
    ok = [i for i in idx if i.get("file")]
    assert len(ok) == 6
    d = np.loadtxt(os.path.join(demo_text.targets, ok[0]["file"]))
    assert d.shape[1] == 10                                   # E PC PC_err NC NC_err AVG AVG_err diff err step
    E, pc, nc = d[:, 0], d[:, 1], d[:, 3]
    pct, nct = ni_pc_nc(E)                                    # PC - NC recovered (edge jump 1 = half of step 2)
    assert np.abs((pc - nc) - (pct - nct)).max() < 0.08


def test_inventory_and_suggest(demo_text):
    from dichroscope.inventory import scan_folder, suggest_datasets
    infos = scan_folder(demo_text.raw_dir("BT1"))
    rows = suggest_datasets(infos, "BT1", "NiI2")
    assert [(r["kind"], r["first_scan"], r["last_scan"]) for r in rows] == [
        ("XMCD", 100, 107), ("XMCD", 108, 115), ("XMLD", 116, 119)]
    assert all(r["edge"] == "Ni" for r in rows)


def test_gui_model(demo_text):
    from dichroscope.gui.model import Session
    s = Session(demo_text)
    r = s.process(demo_text.get_row("DEMO_XMCD_Ni_p14T"), "TEY")
    assert not r.error and len(r.step_figs) == 5 and r.sumrule_fig is not None and r.qc_fig is not None
    assert len(r.scans) == 8
    row = s.row_from_files("BT1", [f"i10-{n}.dat" for n in range(100, 104)], "ADHOC", "NiI2", "Ni", "XMCD")
    r2 = s.process(row, "TFY2")
    assert not r2.error and r2.out["row"]["n_scans"] == 4 and r2.sumrule_fig is None


def test_legacy_layout(tmp_path):
    (tmp_path / "03_analysis").mkdir()
    (tmp_path / "03_analysis" / "datasets.csv").write_text("id,beamtime,sample,edge,kind,first_scan,last_scan\n")
    p = Project.open(str(tmp_path))
    assert p.legacy and p.raw_dir("BT2").endswith(os.path.join("01_raw", "BT2_mm41464_1p5T"))
    assert p.processed_dir("TEY") == os.path.join(str(tmp_path), "04_processed", "v2", "TEY")
    assert p.qc_dir("TFY") == os.path.join(str(tmp_path), "07_figures", "qc", "TFY")


def test_init_and_cli(tmp_path):
    from dichroscope.cli import main
    assert main(["init", str(tmp_path / "p")]) == 0
    p = Project.open(str(tmp_path / "p"))
    assert p.rows() == [] and os.path.exists(os.path.join(p.root, "ANALYSIS_GUIDE.md"))
    assert main(["info", str(tmp_path / "p")]) == 0


def test_edge_override(tmp_path):
    from dichroscope.edges import EDGES
    init_project(str(tmp_path))
    with open(tmp_path / "project.toml", "a") as f:
        f.write("\n[edges.Ni]\nn_h = 1.5\n")
    old = EDGES["Ni"]["n_h"]
    try:
        Project.open(str(tmp_path))
        assert EDGES["Ni"]["n_h"] == 1.5
        E = np.arange(840, 880, 0.02)
        pc, nc = ni_pc_nc(E)
        assert sumrules.analyse(E, pc, nc, "Ni", sign=-1)["n_h"] == 1.5
    finally:
        EDGES["Ni"]["n_h"] = old


# ------------------------------------------------------------------------------- NeXus (needs h5py)
@needs_h5
def test_i10_nexus_three_detectors(tmp_path):
    proj = make_demo_project(str(tmp_path / "demo"), fmt="nexus")
    p = proj.scan_paths(proj.get_row("DEMO_XMCD_Ni_p14T"))[0]
    for det, ch in (("TEY", 17), ("TFY", 18), ("TFY2", 19), ("TFY_side", 19)):
        s = io.read_scan(p, det)
        assert s["channel"] == ch and s["pol"] == "pc" and s["field"] == 14.0 and s["temp"] == 2.3
        assert s["group"] == "mcsh" and np.isfinite(s["mu"]).all()
    info = io.scan_info(p)
    assert info["kind"] == "spectrum" and set(info["detectors"]) == {"I0", "TEY", "TFY", "TFY2"}
    for det in ("TEY", "TFY", "TFY2"):
        assert all(s["status"] == "ok" for s in pipeline.run_project(proj, det, log=lambda *a: None))


@needs_h5
def test_i10_missing_channel_and_em_temperature(tmp_path):
    import h5py
    p = str(tmp_path / "i10-1-1.nxs")
    E = np.linspace(840, 880, 50)
    with h5py.File(p, "w") as f:
        f["/entry/mcse16/energy"] = E
        f["/entry/mcse16/data"] = np.ones_like(E)
        f["/entry/mcse17/data"] = np.ones_like(E)
        f["/entry/instrument/id/polarisation"] = b"nc"
        f["/entry/instrument/magnet/field"] = 1.5
        f["/entry/instrument/lakeshore336/cryostat"] = 10.0
        f["/entry/instrument/em/pitch"] = 80.0
    s = io.read_scan(p, "TEY")
    assert s["temp"] == 20.0 and s["temp_cryostat"] == 10.0 and s["pitch"] == 80.0 and s["field"] == 1.5
    with pytest.raises(KeyError, match="TFY2"):
        io.read_scan(p, "TFY2")


@needs_h5
def test_i10_sweeps(tmp_path):
    from dichroscope import hystrun
    proj = make_demo_project(str(tmp_path / "demo"), fmt="nexus")
    rec = io.read_sweep(proj.scan_paths(proj.get_row("DEMO_HYST_Ni"))[0], "TFY2")
    assert rec["kind"] == "grid" and rec["pol"] == ["pc", "nc"] and rec["sig"].ndim == 3
    hystrun.run_project(proj, "TEY", log=lambda *a: None)
    assert os.path.exists(os.path.join(proj.hyst_dir("TEY"), "summary.csv"))
