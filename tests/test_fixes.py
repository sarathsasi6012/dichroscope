"""Regression tests for the fixes of 2026-11-29 (see CHANGELOG.md): one test per corrected behaviour.

    pytest tests/test_fixes.py
"""
import csv
import os
import warnings

import numpy as np
import pytest

from dichroscope import _minitoml, export, fieldseries, hysteresis as hy, pipeline, sumrules
from dichroscope.inventory import _num, suggest_datasets
from dichroscope.io import list_files
from dichroscope.io.text import read_scan as read_text, write_scan
from dichroscope.normalise import common_grid
from dichroscope.process import process
from dichroscope.project import Project, as_project, check_id, init_project, safe_name
from dichroscope.testing import make_demo_project, ni_lh_lv, ni_pc_nc

E = np.arange(840.0, 880.01, 0.1)
M_ORB = -4 * -0.7 * 2.0 / (3 * 11.0)          # closed form of the demo spectra (Chen et al. 1995)


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    return make_demo_project(str(tmp_path_factory.mktemp("demo_fix")), fmt="text")


def _scan(name, pol, energy, mu, field=14.0):
    return dict(file=name, pol=pol, energy=np.asarray(energy, float), mu=np.asarray(mu, float), field=field,
                temp=2.0, pitch=0.0)


def _xmcd_scans(energy=E, n=2):
    pc, nc = ni_pc_nc(energy)
    return [_scan(f"{p}{i}", p, energy, 3 + 0.3 * m) for i in range(n) for p, m in (("pc", pc), ("nc", nc))]


def _moments(scans):
    res = process(scans, "Ni", "XMCD")
    return res, sumrules.analyse(res["E"], res["pc"], res["nc"], "Ni", sign=res["xmcd_sign"], step_height=2.0)


# ------------------------------------------------------------------------------------------- core numerics
def test_nan_points_do_not_blank_the_result():
    sc = [dict(s, mu=np.where(np.arange(E.size) % 20 == 0, np.nan, s["mu"])) for s in _xmcd_scans()]
    res, s = _moments(sc)
    assert res["norm_mode"] == "edge" and abs(s["m_orb"] - M_ORB) < 0.005
    assert any("non-finite point(s) dropped" in f for f in res["flags"])


def test_repeated_energies_do_not_break_the_grid():
    g = common_grid([_scan("a", "pc", np.repeat(E, 2), np.repeat(E, 2))])
    assert np.allclose(np.diff(g), 0.1)
    _, s = _moments(_xmcd_scans(np.repeat(E, 2)))
    assert abs(s["m_orb"] - M_ORB) < 0.005


def test_clear_errors_for_unusable_input():
    with pytest.raises(ValueError, match="pre-edge window"):
        process(_xmcd_scans(np.arange(855.0, 880.0, 0.1)), "Ni", "XMCD")
    lh, _ = ni_lh_lv(E)
    with pytest.raises(ValueError, match="need lh and lv"):
        process([_scan("lh0", "lh", E, 3 + 0.3 * lh, 0.0)], "Ni", "XMLD")
    pc, nc = ni_pc_nc(E)
    with pytest.raises(ValueError, match="split"):
        sumrules.analyse(E, pc, nc, "Ni", split=830.0)


def test_single_scan_error_is_nan_not_zero():
    res = process(_xmcd_scans(n=1), "Ni", "XMCD")
    assert np.isnan(res["xmcd_err"]).all()


# ------------------------------------------------------------------------------------------- hysteresis
def _grid(B, A, name, offset=0.0, pols=("pc", "nc")):
    """A fixed-energy sweep record as read_sweep returns it: [field, polarisation, energy (pre, L3)]."""
    B = np.asarray(B, float)
    sig = np.ones((B.size, len(pols), 2))
    for j, p in enumerate(pols):
        s = 1.0 if p == "pc" else -1.0
        sig[:, j, 1] = 1.0 + 0.8 * (1 + s * (A + offset))
    return dict(kind="grid", file=name, field=B, i0=np.ones_like(sig), sig=sig, pol=list(pols),
                energy=np.array([848.0, 852.9]), temp=2.0, pitch=0.0)


def _loop(Bmax=5.0, step=0.25, Hc=0.3, amp=0.12, sign=1.0):
    down = np.arange(Bmax, -Bmax - 1e-9, -step)
    up = down[::-1]
    return (_grid(down, sign * amp * np.tanh((down + Hc) / 0.15), "down.nxs"),
            _grid(up, sign * amp * np.tanh((up - Hc) / 0.15), "up.nxs"))


def test_loop_with_negative_dichroism_is_open():
    for sign in (1.0, -1.0):
        (lp,) = hy.analyse_files(list(_loop(sign=sign)))
        m = lp["metrics"]
        assert m["open"] and abs(m["Hc"] - 0.3175) < 0.002 and np.sign(m["A_hi"]) == sign


def test_single_branch_has_no_artefact_estimate():
    (lp,) = hy.analyse_files([_loop()[0]])
    m = lp["metrics"]
    assert m.get("single_branch") and m.get("artefact_rms_rel") is None
    assert any("one branch only" in t for t in hy.metrics_text(m))


def test_branches_with_slightly_different_range_are_one_loop():
    d, u = _loop()
    u = dict(u, field=u["field"] * 4.94 / 5.0)
    (lp,) = hy.analyse_files([d, u])
    assert lp["down"] is not None and lp["up"] is not None


def test_repeated_branches_are_kept_and_ranges_labelled():
    d, u = _loop()
    loops = hy.analyse_files([d, u, dict(d, file="down2.nxs"), dict(u, file="up2.nxs")])
    assert [lp.get("repeat") for lp in loops] == [1, 2]
    small = hy.analyse_files([d, u] + list(_loop(Bmax=0.15, step=0.01, Hc=0.05)))
    assert sorted(lp["range"] for lp in small) == [0.15, 5.0]


def test_masked_branch_falls_back_to_the_other():
    d, u = _loop()
    u = dict(u, i0=np.where(np.arange(u["i0"].shape[0])[:, None, None] < 35, np.nan, u["i0"]))
    (lp,) = hy.analyse_files([d, u])
    m = lp["metrics"]
    assert m["usable"] and m.get("dropped_branch") and m["A_hi"] is not None


def test_repeated_polarisations_are_averaged():
    B = np.linspace(1, -1, 9)
    rec = _grid(B, 0.1 * B, "x.nxs", pols=("pc", "nc", "nc", "pc"))
    rec["sig"][:, 0, 1] += 0.2                       # first pc column differs from the last
    br = hy.branch_from_grid(rec)
    assert np.allclose(br["mu"]["pc"][852.9], 0.5 * (rec["sig"][:, 0, 1] + rec["sig"][:, 3, 1]))
    with pytest.raises(KeyError, match="without pc/nc"):
        hy._axis_labels(np.arange(4), (9, 4, 2), 1)


def test_crossing_exactly_on_a_point_and_loop_in_one_file():
    assert hy._crossings(np.array([1, .5, 0, -.5, -1.]), np.array([1, .5, 0, -.5, -1.])) == [0.0]
    d, u = _loop()
    whole = dict(d, field=np.concatenate([d["field"], u["field"][1:]]),
                 sig=np.concatenate([d["sig"], u["sig"][1:]]), i0=np.concatenate([d["i0"], u["i0"][1:]]))
    (lp,) = hy.analyse_files([whole])
    assert lp["down"] is not None and lp["up"] is not None and lp["metrics"]["open"]


def test_branch_offset_does_not_shift_hc():
    d, u = _loop()
    (lp,) = hy.analyse_files([_grid(d["field"], 0.12 * np.tanh((d["field"] + 0.3) / 0.15) + 0.004, "d"), u])
    assert abs(lp["metrics"]["Hc"] - 0.3175) < 0.002


def test_save_loop_writes_the_symmetrised_column_of_a_lone_up_branch(tmp_path):
    (lp,) = hy.analyse_files([_loop()[1]])
    p = hy.save_loop(lp, str(tmp_path / "up.txt"))
    a = np.loadtxt(p)
    assert np.isfinite(a[:, 7]).all()                # A_sym column of the only (up) branch


# ------------------------------------------------------------------------------------------- field series
def _series_points(n_side=5):
    B = np.concatenate([np.linspace(1, -1, n_side), np.linspace(-1, 1, n_side)[1:]])
    return [dict(field=b, A_fixed=0.1 * b, masked=False, why="", X_pc=1.0, X_nc=1.0, files=[f"s{i}"],
                 pre=(840.0, 845.0)) for i, b in enumerate(B)]


def test_field_series_turning_point_counted_once():
    loop = fieldseries.as_loop(_series_points(), 852.6, "Ni")
    assert loop["n_unused"] == 0


def test_field_series_wrong_element_message():
    pc, nc = ni_pc_nc(E)
    group = [dict(energy=E, mu=3 + 0.3 * pc, pol="pc"), dict(energy=E, mu=3 + 0.3 * nc, pol="nc")]
    with pytest.raises(ValueError, match="L3 window"):
        fieldseries.asymmetry(group, "Fe")


# ------------------------------------------------------------------------------------------- project / index
def test_index_from_excel_and_malformed_rows(tmp_path):
    q = tmp_path / "semi.csv"
    q.write_text("id;beamtime;kind\nA;BT1;XMCD\n", encoding="utf-8")
    assert Project.from_index(str(q)).get_row("A")["kind"] == "XMCD"
    q = tmp_path / "cp.csv"
    q.write_bytes("id,beamtime,kind,note\nA,BT1,XMCD,20 µm\n".encode("cp1252"))
    assert Project.from_index(str(q)).rows()[0]["note"] == "20 µm"
    q = tmp_path / "extra.csv"
    q.write_text("id,beamtime,kind,custom\nA,BT1,XMCD,x,EXTRA\n", encoding="utf-8")
    p = Project.from_index(str(q))
    with pytest.warns(UserWarning, match="beyond the header"):
        rows = p.rows()
    p.write_rows(rows)
    assert open(q, encoding="utf-8").read().splitlines()[0].startswith("id,beamtime,kind,custom")
    assert "EXTRA" not in q.read_text(encoding="utf-8")
    p.write_rows([])
    assert "custom" in q.read_text(encoding="utf-8").splitlines()[0]


def test_dataset_ids_and_names():
    for bad in ("A:B", "A?B", " A", "A.", "", "a/b"):
        with pytest.raises(ValueError):
            check_id(bad)
    assert check_id("BT1_XMCD_Ni-1.5T") == "BT1_XMCD_Ni-1.5T"
    assert safe_name("Ni/Fe") == "Ni_Fe" and safe_name("") == "sample"


def test_upsert_rejects_invalid_id(demo):
    with pytest.raises(ValueError):
        demo.upsert_row(dict(id="DEMO:bad", kind="XMCD"))


def test_scan_ranges_and_bracket_folders(tmp_path):
    proj = make_demo_project(str(tmp_path / "raw [2024]"), fmt="text")
    row = dict(proj.get_row("DEMO_XMCD_Ni_p14T"), first_scan="100.0", last_scan="107")
    assert len(proj.scan_paths(row)) == 8
    assert len(proj.scan_paths(dict(row, files="i10-10[0-7].dat"))) == 8


def test_as_project_accepts_files_and_rejects_random_folders(demo, tmp_path):
    assert as_project(demo.index).index == demo.index
    assert as_project(os.path.join(demo.root, "project.toml")).root == demo.root
    with pytest.raises(FileNotFoundError):
        as_project(str(tmp_path))
    assert as_project(demo, out_base=str(tmp_path)).processed == os.path.join(str(tmp_path), "processed")


def test_init_with_windows_paths(tmp_path):
    bl = tmp_path / "my bl.toml"
    bl.write_text('[beamline]\nbase = "i10"\n', encoding="utf-8")
    # str(bl) is a native path: backslashes on Windows (the case that broke the TOML), slashes elsewhere
    raw, want = ("C:\\data\\BT1", "C:/data/BT1") if os.name == "nt" else ("/data/BT1", "/data/BT1")
    p = init_project(str(tmp_path / "prj"), name='name "quoted"', beamline=str(bl), raw=raw,
                     pattern="i10-1-{scan:d}.nxs")
    assert p.name == 'name "quoted"' and p.beamtimes["BT1"]["raw"] == want
    assert os.path.samefile(p.beamline.source, str(bl))


def test_suggest_lists_files_when_scans_are_skipped():
    mk = lambda f, pol: dict(file=f, kind="spectrum", n=400, pol=pol, e_min=840., e_max=880., field="14 T",
                             temp=2.3, pitch=0., sample_name="s")
    rows = suggest_datasets([mk("i10-100.nxs", "pc"), dict(file="i10-101.nxs", kind="sweep"),
                             mk("i10-102.nxs", "nc"), mk("i10-103.nxs", "pc")], "BT1")
    assert rows[0]["files"] == "i10-100.nxs;i10-102.nxs;i10-103.nxs" and rows[0]["field_T"] == "14.000"
    assert suggest_datasets([mk("i10-200.nxs", "pc"), mk("i10-201.nxs", "nc")], "*")[0]["id"].startswith("XMCD")
    assert _num("1.5 T") == 1.5 and _num("x") is None


def test_text_reader_units_and_index_files_skipped(tmp_path):
    p = tmp_path / "s.dat"
    write_scan(str(p), E, dict(I0=np.ones_like(E), TEY=E), meta=dict(pol="pc", field="1.5 T", temp="20 K"))
    s = read_text(str(p))
    assert s["field"] == 1.5 and s["temp"] == 20.0
    (tmp_path / "datasets.csv").write_text("id\n", encoding="utf-8")
    assert [os.path.basename(f) for f in list_files(str(tmp_path))] == ["s.dat"]


# ------------------------------------------------------------------------------------------- pipeline / export
def test_detector_aliases(demo):
    row = demo.get_row("DEMO_XMCD_Ni_p14T")
    assert "m_orb" in pipeline.run_dataset(row, demo, "tey")["row"]
    assert export.recommendation("FY", dict(norm_mode="edge"))[2].startswith("FY")


def test_bad_id_does_not_abort_batch_or_export(tmp_path):
    proj = make_demo_project(str(tmp_path / "d"), fmt="text")
    rows = proj.rows()
    rows[1]["id"] = "DEMO?bad"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        proj.write_rows(rows)
        summary = pipeline.run_project(proj, "TEY", log=lambda *a: None)
        idx = export.export_project(proj, ("TEY",), log=lambda *a: None)
    assert [s["status"].split(":")[0] for s in summary] == ["ok", "FAIL", "ok"]
    assert os.path.exists(os.path.join(proj.processed_dir("TEY"), "summary.csv"))
    assert sum(1 for i in idx if i["file"]) == 2 and os.path.exists(os.path.join(proj.targets, "index.csv"))


def test_processed_files_are_utf8(demo, tmp_path):
    out = pipeline.run_dataset(demo.get_row("DEMO_XMCD_Ni_p14T"), demo, "TEY")
    out["extra"] = ["sample Fe₃O₄ → µ"]
    p = pipeline.write_outputs(out, demo, "TEY", out_base=str(tmp_path))
    assert "Fe₃O₄ → µ" in open(p, encoding="utf-8").read()


def test_notebook_template_continues_after_a_failing_dataset(demo):
    from dichroscope.templates import build_notebook
    import json
    nb = json.load(open(build_notebook(demo), encoding="utf-8"))
    ns = {}
    setup = "".join(nb["cells"][1]["source"]).replace("%matplotlib inline", "").replace("xs.overview(None, DET)", "")
    exec(setup, ns)
    files = [os.path.basename(p) for p in demo.scan_paths(demo.get_row("DEMO_XMCD_Ni_p14T"))]
    assert ns["show"]("DEMO_XMCD_Ni_p14T", detector="TEY", exclude=files) is None      # reported, no exception
    assert ns["show"]("DEMO_XMCD_Ni_m14T", detector="TEY") is not None


# ------------------------------------------------------------------------------------------- minimal TOML reader
def test_minimal_toml_reader():
    t = _minitoml.loads('# a comment with """ in it\n[beamtimes."BT1.a"]\nraw = "r"\n[a]\nx = "a[b"\ny = 0x10\n'
                        'files = ["scan[1].nxs"]\n')
    assert t == {"beamtimes": {"BT1.a": {"raw": "r"}}, "a": {"x": "a[b", "y": 16, "files": ["scan[1].nxs"]}}
    with pytest.raises(ValueError, match="tomli"):
        _minitoml.loads("[[a]]\nx = 1\n")


# ------------------------------------------------------------------------------------------- GUI job queue
def test_gui_runs_one_job_at_a_time(demo):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PyQt6.QtWidgets", exc_type=ImportError)    # also: Qt DLLs not found (env not activated)
    import time
    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from dichroscope.gui.app import MainWindow
    w = MainWindow(demo.root)
    got = []
    w.show_result = lambda r: got.append((r.row["id"], r.error))
    rows = [r for r in demo.rows() if r["kind"] in ("XMCD", "XMLD")]
    for r in rows:                                   # three clicks before the first job ends
        w.process_row(r)
    t0 = time.time()
    while (w._pending or w._queue) and time.time() - t0 < 120:
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()
    assert [g[0] for g in got] == [rows[0]["id"], rows[-1]["id"]] and not any(g[1] for g in got)
