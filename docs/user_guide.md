# User guide

## 1 Project
`dichroscope init <folder>` creates:
- `project.toml`;
- `datasets.csv`;
- `raw/BT1/`;
- `ANALYSIS_GUIDE.md`;
- `notebooks/steps_all.ipynb`.

```toml
[project]
name = "MI2_rGO"
beamline = "i10"                  # or "my_beamline.toml"
index = "datasets.csv"

[output]
processed = "processed"
figures = "figures"
targets = "processed/fit_targets"

[beamtimes.BT1]                   # one table per raw-data folder
raw = "D:/data/mm33279"
pattern = "i10-{scan:d}.nxs"

[beamtimes.BT2]
raw = "D:/data/mm41464"
pattern = "i10-1-{scan:d}.nxs"

[edges.Ni]                        # optional: change element settings
n_h = 1.65
```

A folder with the original XMCD_paper layout (`03_analysis/datasets.csv`, `01_raw/...`) opens as it is. Its outputs go to `04_processed/v2` and `07_figures`.

## 2 datasets.csv
There is one row per group of scans that are averaged together.

| column | meaning |
|---|---|
| id | unique name; used for the output files |
| beamtime | key of `[beamtimes.*]` |
| sample, edge | edge = element (Cr, Mn, Fe, Co, Ni, ...; O; I) |
| kind | XMCD, XMLD, XAS, HYST (field sweeps) or SKIP |
| first_scan, last_scan | scan-number range, turned into file names by `pattern` |
| files | optional: `;`-separated file names or globs (used instead of the range) |
| field_T, temp_K, polar_deg | logbook values. B, T and the angle used in the analysis are read from the files. |
| exclude | `;`-separated file names left out. Set this from the notebooks or the GUI. |
| note | free text |

`dichroscope suggest --write` proposes rows. It groups consecutive scans whose energy range, field, temperature, angle and type of polarisation are the same.

## 3 Detectors
Detectors are named in the beamline file. For I10 they are:

| name | channel | signal |
|---|---|---|
| TEY | 17 | electron yield |
| TFY | 18 | front photodiode |
| TFY2 | 19 | side photodiode |

The aliases `FY`, `TFY_front`, `TFY_side` and `side` are also accepted.

If a detector was not recorded in a file, that file is skipped with a clear message. A constant or empty channel is dropped and flagged in the QC.

## 4 GUI (`dichroscope gui [project]`)
**Left panel**
- **Datasets:** the index, with a filter. Double-click a row to process it.
- **Files:** the raw files of a beamtime, with their metadata and the detectors present. Select files, then:
  - *Preview* processes the selection without saving;
  - *Dataset from selection* adds a row to the index;
  - *Auto-group* proposes rows for the whole folder.

**Toolbar**
- detector selector: changing it reprocesses the dataset on screen at once (with a previewed scan selection kept);
- *Process* (F5);
- *Write outputs* (Ctrl+S);
- *Export fit target*;
- batch actions: *Run all*, *Hysteresis all*, *Export all*. The status bar shows the progress (datasets done /
  total) and a *Cancel* button, which stops the batch after the dataset being processed; the summary files of a
  cancelled run are not written.

One job runs at a time: a request made while a job runs is queued, and of several *Process* requests only the last
one (the last dataset clicked) is run.

**Tabs**
- **Spectra:** curves can be switched on and off.
  - *Save shown curves (CSV)* writes the ticked curves and their errors (columns `E_eV, PC, NC, XAS, XMCD,
    XMCD_err, ...`) with a header naming the dataset, detector, normalisation and excluded scans.
  - *Add to comparison* puts the dataset into the Compare tab.
- **Steps:** the same figures as the notebooks.
- **Scans:**
  - shows the gain, post-edge level and rms/median of each scan;
  - untick scans, then *Reprocess* to preview;
  - *Save exclusions* writes them to `datasets.csv`.
- **Sum rules**, **QC**, **Hysteresis**.
- **Compare:** overlays the XAS (top) and the dichroism (bottom) of the datasets added; tick entries on and off,
  remove or clear them. *Scale dichroism to its L3 extremum* compares line shapes (e.g. the same edge at two fields
  or temperatures). A previewed scan selection is marked `[preview]`.
- **Log**.

## 5 Notebooks
`dichroscope notebooks .` builds one notebook with one section per dataset. Each section calls `show(id)` and has the exclusion example cells. `show` is defined in the first cell: it calls `xs.show` and, when a dataset cannot be processed (for example an empty detector channel), prints the reason instead of stopping "Run All".

## 6 Outputs
| path | content |
|---|---|
| `processed/<det>/<id>.txt` | E, PC, NC, XAS, XMCD, error, baseline-corrected XMCD (or LH, LV, XLD). The header holds the windows, matching, B/T/angle, QC flags and sum rules. |
| `processed/<det>/summary.csv` | one line per dataset |
| `figures/qc/<det>/<id>.png` | QC figure |
| `figures/sumrules/<id>.png`, `_curves.txt` | sum-rule figure and its curves (TEY XMCD) |
| `processed/hyst/<det>/` | loops and their summary |
| `processed/fit_targets/<sample>/<det>/<id>.dat` | fit targets, with `index.csv` |
