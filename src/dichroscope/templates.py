"""Project templates: a step-by-step notebook per beamtime and an analysis guide.

    dichroscope notebooks <project>         # (re)build notebooks/steps_<beamtime>.ipynb from datasets.csv
"""
from __future__ import annotations

import json
import os

INTRO = r"""# {title}: step-by-step XAS / XMCD / XMLD processing

Every dataset section shows each processing step with exactly the code of the batch run
(`dichroscope run`, `dichroscope.pipeline`) and of the GUI, so what you see here is what ends up in `processed/`.

| step | what is done | what to look for |
|---|---|---|
| 1 raw | detector signal, $I_0$, $\mu = S/I_0$ for every scan | dead channel, $I_0$ dropouts, jumps |
| 2 matching + background | each scan scaled to the reference by a gain fitted on the pre-edge; linear background $a+b(E-E_0)$ and edge jump $J$ fitted **jointly** on the pre- and post-edge windows with a 2:1 arctan step at $L_3$, $L_2$ | background through both windows, sensible $J$ |
| 3 normalisation | $\mu_{\rm norm} = (\mu - a - b(E-E_0))/J$, same transform for all scans (edge jump = 1); if the edge jump is not determinable, the $L_3$ extremum is set to 1 | scans deviating from the median of their polarisation group, PC/NC post-edge levels |
| 4 dichroism | $\Delta\mu = \mu^+ - \mu^- = -{\rm sign}(B)\,(\mu_{PC}-\mu_{NC})$, linear baseline through the pre/post windows removed; XLD $= \mu_{LV}-\mu_{LH}$ | flat pre/post regions, $L_2$ lobe of the right sign |
| 5 sum rules (TEY XMCD) | $r=\int(\mu^++\mu^- - {\rm step})$, $p=\int_{L_3}\Delta\mu$, $q=\int_{L_3+L_2}\Delta\mu$; $m_{\rm orb}=-\frac{4q\,n_h}{3r}$, $m_{\rm spin}^{\rm eff}=-\frac{(6p-4q)\,n_h}{r}$ | integrals reach plateaus |

Sum rules: Thole *et al.*, PRL **68**, 1943 (1992); Carra *et al.*, PRL **70**, 694 (1993); Chen *et al.*, PRL **75**, 152 (1995).

**Removing a scan.** Pass `exclude=[...]` to try; add `save=True, note="reason"` to store the choice in `datasets.csv`
(used by the batch run and the GUI). `exclude=[]` with `save=True` clears the exclusions.

Detector: set `DET` in the next cell (`"TEY"`, `"TFY"` = front photodiode, `"TFY2"` = side photodiode;
fluorescence = line shape only, no sum rules).
"""

SETUP = """%matplotlib inline
import dichroscope.steps as xs
xs.set_project(r"{root}")
DET = "TEY"            # "TEY", "TFY" (front photodiode) or "TFY2" (side photodiode)


def show(dataset_id, **kw):
    \"\"\"xs.show, but a dataset that cannot be processed (e.g. empty detector channel) is reported, so that
    "Run All" continues with the next dataset.\"\"\"
    try:
        return xs.show(dataset_id, **kw)
    except (ValueError, FileNotFoundError) as e:
        print(f"{{dataset_id}} ({{kw.get('detector', 'TEY')}}): cannot be processed - {{e}}")


xs.overview({bt}, DET)"""

FINAL = """# after changing exclusions: reprocess everything
import dichroscope.pipeline as pl
for det in ("TEY", "TFY"):
    pl.run_project(r"{root}", det)"""


def _md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(True)}


def _code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.splitlines(True)}


def build_notebook(project, beamtime=None, path=None, title=None):
    """One section per dataset of the index (optionally one beamtime). Returns the notebook path."""
    from .project import as_project
    proj = as_project(project)
    rows = [r for r in proj.rows() if (beamtime is None or r.get("beamtime") == beamtime)
            and r.get("kind") not in ("HYST", "SKIP")]
    title = title or (f"{proj.name} - beamtime {beamtime}" if beamtime else proj.name)
    cells = [_md(INTRO.replace("{title}", title)),
             _code(SETUP.format(root=proj.root, bt=repr(beamtime) if beamtime else "None"))]
    for r in rows:
        paths = proj.scan_paths(r) if os.path.isdir(proj.raw_dir(r.get("beamtime", "*"))) else []
        first = os.path.basename(paths[0]) if paths else "<file name>"
        info = (f"### {r['id']}\n{r.get('sample')}, {r.get('edge')} edge, {r['kind']}; "
                f"scans {r.get('first_scan') or ''}-{r.get('last_scan') or ''} {r.get('files') or ''}; "
                f"logbook: B = {r.get('field_T')} T, T = {r.get('temp_K')} K, angle = {r.get('polar_deg')} deg"
                + (f"  \nexcluded: `{r['exclude']}`" if r.get("exclude") else "")
                + (f"  \nnote: {r['note']}" if r.get("note") else ""))
        cells.append(_md(info))
        ex = '", "'.join(dict.fromkeys([x for x in (r.get("exclude") or "").split(";") if x] + [first]))
        cells.append(_code(f'r = show("{r["id"]}", detector=DET)\n'
                           f'# try without a scan:  r = show("{r["id"]}", detector=DET, exclude=["{ex}"])\n'
                           f'# keep that choice:    r = show("{r["id"]}", detector=DET, exclude=["{ex}"], '
                           f'save=True, note="why")'))
    cells.append(_md("## Reprocess all datasets"))
    cells.append(_code(FINAL.format(root=proj.root)))
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}}
    path = path or os.path.join(proj.root, "notebooks", f"steps_{beamtime or 'all'}.ipynb")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    return path


GUIDE = """# Analysis guide ({name})

1. Put the raw files in the folders named in `project.toml` ([beamtimes.*] raw) and set the file-name `pattern`.
2. `dichroscope inventory .` lists every file (kind, polarisation, field, temperature, angle, energy range,
   detectors present) in `inventory.csv`: use it to group scans into datasets.
3. Fill `datasets.csv`: one row per group of scans averaged together
   (`id, beamtime, sample, edge, kind, first_scan, last_scan, field_T, temp_K, polar_deg, exclude, note`;
   kind = XMCD | XMLD | XAS | HYST | SKIP; or list files/globs in the optional `files` column).
   The GUI (`dichroscope gui .`) can build the rows by selecting files.
4. Inspect each dataset: GUI, or `dichroscope notebooks .` and the notebooks in `notebooks/`.
   Exclude bad scans there (stored in `datasets.csv`).
5. Batch: `dichroscope run . --detector TEY` (and TFY, TFY2); loops: `dichroscope hyst .`;
   fit targets for multiplet codes: `dichroscope export .`.

Outputs: `processed/<detector>/<id>.txt` (+ `summary.csv`), `figures/qc/<detector>/<id>.png`,
`figures/sumrules/<id>.png`, `processed/hyst/`, `processed/fit_targets/`.

Conventions: mu+ - mu- = -sign(B) (PC - NC) (Chen et al., PRL 75, 152 (1995)); XLD = LV - LH. Sum rules use the
nominal hole number of `dichroscope/edges.py` (override per project in `project.toml`, table `[edges.<element>]`),
P_circ = 1 and no jj-mixing correction (needed for early 3d metals: Piamonteze et al., PRB 80, 184410 (2009)).
"""


def write_templates(folder):
    from .project import Project
    p = os.path.join(folder, "ANALYSIS_GUIDE.md")
    if not os.path.exists(p):
        with open(p, "w", encoding="utf-8") as f:
            f.write(GUIDE.format(name=os.path.basename(os.path.abspath(folder))))
    try:
        proj = Project.open(folder)
        nb = os.path.join(folder, "notebooks", "steps_all.ipynb")
        if not os.path.exists(nb):
            build_notebook(proj, path=nb)
    except FileNotFoundError:
        pass
