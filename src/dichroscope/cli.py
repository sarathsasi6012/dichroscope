"""Command line:  dichroscope <command> [project folder] [options]

    init       create project.toml, datasets.csv, raw/, ANALYSIS_GUIDE.md and a notebook template
    inventory  list every raw file (kind, polarisation, B, T, angle, energy range, detectors) -> inventory_*.csv
    suggest    propose datasets.csv rows from the inventory (consecutive scans with equal conditions)
    run        process all datasets (XMCD, XMLD, XAS) -> processed/<detector>/, figures/
    hyst       process all field sweeps (kind HYST) -> processed/hyst/<detector>/
    export     fit targets for multiplet codes -> processed/fit_targets/
    notebooks  (re)build the step-by-step notebooks from datasets.csv
    gui        start the desktop application (PyQt6)
    info       show the beamline configuration and the project folders
"""
from __future__ import annotations

import argparse
import sys


def _proj(path):
    from .project import as_project
    return as_project(path)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="dichroscope", description="XAS / XMCD / XMLD analysis",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init")
    p.add_argument("folder")
    p.add_argument("--name")
    p.add_argument("--beamline", default="i10")
    p.add_argument("--raw", help="raw-data folder of the first beamtime (default raw/BT1)")
    p.add_argument("--pattern", help="file-name pattern, e.g. i10-1-{scan:d}.nxs")
    for name in ("inventory", "info", "notebooks"):
        p = sub.add_parser(name)
        p.add_argument("project", nargs="?", default=".")
        if name == "notebooks":
            p.add_argument("--per-beamtime", action="store_true")
    p = sub.add_parser("suggest")
    p.add_argument("project", nargs="?", default=".")
    p.add_argument("--beamtime", default=None)
    p.add_argument("--sample", default="")
    p.add_argument("--write", action="store_true", help="append the proposals to datasets.csv")
    for name in ("run", "hyst", "export"):
        p = sub.add_parser(name)
        p.add_argument("project", nargs="?", default=".")
        p.add_argument("--detector", "-d", action="append",
                       help="TEY, TFY (front photodiode), TFY2 (side photodiode); repeat for several")
        p.add_argument("--only", default="", help="substring of the dataset id")
        if name == "run":
            p.add_argument("--exclude", default="", help="comma-separated file names dropped from every dataset")
    p = sub.add_parser("gui")
    p.add_argument("project", nargs="?", default=None)
    a = ap.parse_args(argv)

    if a.cmd == "init":
        from .project import init_project
        pr = init_project(a.folder, a.name, a.beamline, a.raw, a.pattern)
        print(f"project '{pr.name}' in {pr.root}\n  edit project.toml (raw folders, file pattern), then:\n"
              f"  dichroscope inventory \"{pr.root}\"   and   dichroscope gui \"{pr.root}\"")
    elif a.cmd == "info":
        pr = _proj(a.project)
        bl = pr.beamline
        print(f"project  {pr.name}  ({'XMCD_paper layout' if pr.legacy else 'project.toml'})\n  index  {pr.index}")
        for k, b in pr.beamtimes.items():
            print(f"  beamtime {k}: {b['raw']}  pattern {b.get('pattern', bl.get('files', 'pattern'))}")
        print(f"  processed {pr.processed}\n  figures {pr.figures}\n  targets {pr.targets}")
        print(f"beamline {bl.name} ({bl.source}), reader {bl.reader}")
        for d, ch in bl.get("detectors").items():
            print(f"  {d:5s} channel {ch:3d}  {bl.get('detector_labels', d, '') or ''}")
    elif a.cmd == "inventory":
        from .inventory import project_inventory
        project_inventory(a.project)
    elif a.cmd == "suggest":
        from .inventory import scan_folder, suggest_datasets
        pr = _proj(a.project)
        rows = []
        for bt, b in pr.beamtimes.items():
            if a.beamtime and bt != a.beamtime:
                continue
            rows += suggest_datasets(scan_folder(b["raw"], beamline=pr.beamline_for(bt)), bt, a.sample)
        for r in rows:
            print(f"{r['id']:30s} {r['kind']:5s} {r['edge']:3s} {r['first_scan']}-{r['last_scan']}  {r['note']}")
        if a.write:
            old = pr.rows()
            key = lambda r: (r.get("beamtime"), str(r.get("first_scan") or ""), str(r.get("last_scan") or ""),
                             r.get("files") or "")
            have_id, have_scans = {r["id"] for r in old}, {key(r) for r in old}
            new = [r for r in rows if r["id"] not in have_id and key(r) not in have_scans]
            pr.write_rows(old + new)
            print(f"-> {pr.index}: {len(new)} new, {len(rows) - len(new)} already in the index")
    elif a.cmd in ("run", "hyst", "export"):
        dets = a.detector or (["TEY", "TFY"] if a.cmd == "export" else ["TEY"])
        try:        # "tey", "FY", "TFY_side" -> configured names (sum rules / FY rules check the name)
            bl = _proj(a.project).beamline
            dets = list(dict.fromkeys(bl.canonical_detector(d) for d in dets))
        except KeyError as e:
            ap.error(str(e))
        if a.cmd == "run":
            from .pipeline import run_project
            ex = [x.strip() for x in a.exclude.replace(";", ",").split(",") if x.strip()]   # ',' or ';' as in datasets.csv
            for d in dets:
                run_project(a.project, d, a.only, ex)
        elif a.cmd == "hyst":
            from .hystrun import run_project
            for d in dets:
                run_project(a.project, d, only=a.only)
        else:
            from .export import export_project
            export_project(a.project, tuple(dets), a.only)
    elif a.cmd == "notebooks":
        from .templates import build_notebook
        pr = _proj(a.project)
        bts = sorted({r.get("beamtime") for r in pr.rows()}) if a.per_beamtime else [None]
        for bt in bts:
            print("wrote", build_notebook(pr, bt))
    elif a.cmd == "gui":
        from .gui import main as gui_main
        return gui_main(a.project)
    return 0


if __name__ == "__main__":
    sys.exit(main())
