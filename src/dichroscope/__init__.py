"""dichroscope -- XAS / XMCD / XMLD data reduction, sum rules and hysteresis loops for soft X-ray absorption
(beamline-independent processing; readers for Diamond I10 NeXus files and plain text).

Modules
    config     beamline description (TOML): detector channels, metadata paths, rules
    io         reader registry (i10_nexus, text); read_scan(), read_sweep(), scan_info()
    project    Project: raw folders, dataset index (datasets.csv), output folders
    edges      element settings (windows, L3/L2, split, n_h)
    normalise  common_grid(), two_step(), edge_normalise()
    process    process(): matching, background, edge jump, XMCD/XMLD
    sumrules   analyse(), analyse_with_errors()
    pipeline   run_dataset(), run_project(), write_outputs()
    hysteresis field-sweep loops; hystrun.run_project()
    fieldseries XMCD asymmetry vs field from series of spectra
    export     fit targets for multiplet codes (Quanty, QuaXSS, ...)
    inventory  file inventory, automatic dataset grouping
    steps      step-by-step figures for notebooks and the GUI
    gui        PyQt6 desktop application (dichroscope gui)
"""
from .edges import EDGES
from . import config, io, normalise, process, sumrules, output, datasets, project, pipeline  # noqa: F401
from .project import Project, init_project  # noqa: F401
from .config import load_beamline  # noqa: F401

__version__ = "0.1.0"
