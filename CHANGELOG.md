# Changelog

## Unreleased (2026-12-03)
Renamed: **xmcdtools is now dichroscope**; the desktop application is **Dichroscope Studio**.
- `pip install dichroscope`, `import dichroscope`, command `dichroscope ...`; the GUI also starts with
  `dichroscope-studio`.
- Old code keeps working for now: `import xmcdtools` / `import xmcdtools.steps` give the dichroscope modules (with a
  FutureWarning), and the `xmcdtools` command still runs. Both will be removed in a later release.
- Projects without project.toml (`Project.from_index`) write to `dichroscope_output/`; an existing
  `xmcdtools_output/` folder is still used.
- Numbers unchanged.
- Python 3.10 or newer is required (3.9 is end-of-life and no longer available on GitHub's test
  machines). The tests on GitHub run on Python 3.10, 3.12 and 3.14.

## 2026-11-30
GUI:
- Changing the detector reprocesses the dataset on screen at once (a previewed scan selection is kept).
- Compare tab: overlay the XAS and the dichroism of several datasets (any detector), optionally scaled to the L3
  extremum of the dichroism to compare line shapes.
- Spectra tab: save the ticked curves with their errors as CSV.
- Batches (*Run all*, *Hysteresis all*, *Export all*) show their progress in the status bar and can be cancelled;
  a cancelled batch stops after the current dataset and does not write its summary files.

## 2026-11-29
Fixes; numerics unchanged (the real-data results match `04_processed/v2` exactly).
- GUI: one processing job at a time (further requests are queued; only the last dataset clicked is processed).
  Two jobs at once broke every result and could crash the application. Closing the window waits for a running job.
- GUI: matplotlib's mathtext parser is serialised, so redrawing a figure while the next dataset is processed
  no longer fails with "ParseException".
- GUI: an invalid dataset id in the New/Edit dialog is reported instead of aborting the application.
- Notebooks: a dataset that cannot be processed (e.g. an empty detector channel) is reported and "Run All" continues.
- datasets.csv: Excel files (cp1252, `;` delimiter) are read; cells beyond the header are dropped with a warning
  instead of corrupting the file; custom columns are kept; writes replace the file in one step; invalid ids warn.
- Dataset ids with characters not allowed in file names (`: ? * / \ < > | " ;`) are rejected when saved
  (a `:` silently wrote the data into a hidden NTFS stream); sample names are made safe for export folders.
- `as_project` accepts a `project.toml` or `datasets.csv` path and no longer treats any folder as an XMCD_paper
  project; `out_base` is applied when a Project object is passed.
- `init`: Windows paths and quotes in the name, beamline, raw folder and pattern give a valid project.toml.
- Scan ranges: `100.0` (Excel) is accepted; raw folders with `[` in the name work with glob patterns.
- CLI and export: detector aliases and lower case (`-d tey`, `FY`) are mapped to the configured names, so sum rules
  and FY recommendations apply; unknown detectors give a clear error; one failing dataset no longer aborts the export.
- `suggest`: groups that skip scan numbers list their files explicitly (the range would load the skipped scans);
  `suggest --write` skips proposals already covered by the index; text headers like `field: 1.5 T` are numeric.

Hysteresis and field series (`hysteresis.py`, `fieldseries.py`; the BT1 loops of the paper are unchanged):
- The opening test is oriented by the sign of the dichroism: loops with A < 0 at +B (M5 or L2 edge, negative-XMCD
  energy) were never found open.
- One branch only: no symmetrisation and no artefact estimate (it reported ~99 % "artefact"); the A_sym column is
  also written for a lone up branch. A branch with more than half of its points masked is left out and the loop is
  analysed with the other branch (all numbers were None).
- Branches are paired by field range within 5 % / 1.5 field steps (5.0 T and 4.94 T readbacks gave two half
  loops), repeated branches at one range are kept as loop 1, 2, ... (the second silently replaced the first), and
  ranges are labelled with 3 significant digits. FeI2 BT2 44625-44640: the +-0.15 T loop is now reported next to
  the +-0.2 T loop (it was overwritten before).
- Hc, shift and A_rem are taken from the branches corrected for their offset d0 (drift measured where the loop is
  closed). FeI2 BT2 +-0.2 T: Hc 10.5 -> 9.5 mT (d0 = 13 % of the signal).
- A polarisation measured twice in a grid file (pc, nc, nc, pc) is averaged (only the last column was used);
  more than two unlabelled polarisation columns raise a clear error. A sweep that turns round inside one file is
  split into its down and up branches. A zero crossing exactly on a data point is found.
- Single-energy sweeps: no repeated end values outside a file's own field range; NaN points do not spread.
  Fixed-energy sweeps drop beam-loss points (I0 <= 2 % of the median) like the energy scans.
- Field series: the turning point is counted once (`n_outside_loop` was -1), keeps its spike flag, and is drawn in
  `plot_series`; a scan range without the L3 window gives a clear error.

Core:
- A few non-finite points in a scan are dropped instead of turning the whole result into NaN.
- Repeated energies cannot give a zero grid step; scans without a common energy range, without a pre-edge window,
  XMLD without both polarisations, and a sum-rule split outside the data give clear errors (p was silently taken
  at the wrong end of the integral).
- One scan per polarisation: the error columns are NaN (were 0, which read as "no uncertainty").
- `run_dataset`/`run_project` map detector aliases; a failing write no longer stops `run_project`.
- Processed text files and the field-series CSV are written in UTF-8; `steps.overview` handles rows without
  scan numbers. `--exclude` accepts ',' or ';'. The project's own CSV tables are not listed as data files.
- The minimal TOML reader (Python < 3.11 without tomli) handles comments with """, brackets in strings, quoted dotted
  table names and hex numbers, and reports unsupported TOML clearly.
- `tests/test_fixes.py`: one regression test per fix (55 tests in total).

## 0.1.0 (2026-11-20)
First stand-alone release, extracted from the analysis code of the MI2/rGO XMCD project (validated pipeline v2.4).
- Beamline description in TOML (`configs/i10.toml`); reader registry (`i10_nexus`, `text`).
- Third detector: side photodiode (`TFY2`, scaler channel 19) next to TEY (17) and the front photodiode (TFY, 18).
- Project layer (`project.toml` + `datasets.csv`); the XMCD_paper folder layout opens unchanged.
- CLI: `init, inventory, suggest, run, hyst, export, notebooks, gui, info`.
- PyQt6 desktop application.
- Automatic grouping of scans into datasets; fit-target export for multiplet codes.
- Figures without pyplot (no backend switch; safe in Qt and notebooks).
- Numerics unchanged: the 18 checks of the original test suite pass.
