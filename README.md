# Dichroscope

**Data reduction for soft X-ray absorption: XAS, XMCD and XMLD (X-ray magnetic linear dichroism), sum rules, and element-specific hysteresis loops.**

Dichroscope turns raw beamline files into normalised spectra, dichroism, and sum-rule moments with error bars. It also produces hysteresis loops and fit targets for multiplet codes. The same code path runs from the command line, from Jupyter notebooks and from a desktop GUI.

The processing does not depend on the beamline. Readers are included for **Diamond I10** NeXus files and for plain column text. Any other beamline is described in a short TOML file.

## Features
- **Readers.**
  - Diamond I10 NeXus: high-field magnet and electromagnet end stations; energy scans and fixed-energy field sweeps.
  - Three detectors: TEY (drain current), TFY (front photodiode) and TFY2 (side photodiode).
  - Generic text files.
  - New readers can be registered from your own code.
- **Normalisation.**
  - μ = S/I₀, with beam-loss points dropped.
  - All scans are put on a common grid and matched by a gain fitted on the pre-edge.
  - A linear background and a 2:1 arctan two-step are fitted **once** on the polarisation-averaged reference. The identical transform is then applied to every scan, giving edge jump = 1.
  - If the edge jump cannot be determined, the code falls back to normalising on the L₃ peak.
- **Dichroism.**
  - XMCD: Δμ = μ⁺ − μ⁻ = −sign(B)(PC − NC), with a linear baseline correction.
  - XMLD: LV − LH.
  - Errors are the scan-to-scan standard error.
- **Quality control.**
  - Outlier scans and dead channels are flagged.
  - Mismatched PC/NC post-edge levels are flagged.
  - Every step is plotted.
- **Sum rules** (Thole 1992; Carra 1993; Chen 1995).
  - Gives m_orb, m_spin,eff and their ratio.
  - The errors include the systematic difference between pre-edge and affine scan matching.
- **Hysteresis.** Asymmetry loops A(B) from field sweeps, with symmetrisation, the even-part artefact check, masking, and H_c / remanence. Field series of full spectra are also supported.
- **Fit targets** for Quanty, QuaXSS, CTM4XAS and similar codes. Each target has every polarisation with its error, the fitted step, and a header stating the helicity, field and geometry conventions.
- **Projects.**
  - A `project.toml` file and a `datasets.csv` index.
  - An automatic inventory and grouping of scans into datasets.
  - Notebook templates; batch runs.
- **Desktop GUI** (PyQt6). You can:
  - browse files;
  - build datasets from a selection;
  - tick scans in or out;
  - view spectra, step, sum-rule, QC and hysteresis figures;
  - export results.

## Install
```bash
conda env create -f environment.yml        # or:
pip install -e .[gui,dev]
```

## Quick start
```bash
dichroscope init MyBeamtime --raw "D:/data/i10" --pattern "i10-1-{scan:d}.nxs"
cd MyBeamtime
dichroscope inventory          # every file: kind, polarisation, B, T, angle, energy range, detectors
dichroscope suggest --write    # proposed datasets -> datasets.csv (check them!)
dichroscope gui .              # inspect, exclude scans, export
dichroscope run . -d TEY -d TFY -d TFY2
dichroscope hyst .
dichroscope export .           # fit targets
```

From Python:
```python
from dichroscope import Project, pipeline, steps
proj = Project.open("MyBeamtime")
out = pipeline.run_dataset(proj.get_row("BT1_XMCD_Ni_NiI2"), proj, "TEY", curves=True)
steps.set_project("MyBeamtime"); steps.show("BT1_XMCD_Ni_NiI2")      # every step, in a notebook
```

To try everything without measured data:
```python
from dichroscope.testing import make_demo_project
make_demo_project("demo")              # synthetic I10 NeXus files with known sum-rule values
```

## Documentation
- `docs/user_guide.md`: projects, datasets.csv, the CLI, the GUI and the notebooks.
- `docs/methods.md`: equations, conventions and references for every processing step.
- `docs/beamline_config.md`: how to describe another beamline or write a reader.

## Tests
`pytest` runs both test sets below.
- The original validation suite: closed-form sum rules, field reversal, drift, dead channels, inverse yield, hysteresis loops, and more.
- The package tests: readers, three detectors, project, CLI, export and the GUI model.
- The NeXus tests need h5py.

## License
MIT. See `LICENSE`. If you use dichroscope, please cite it (`CITATION.cff`).
