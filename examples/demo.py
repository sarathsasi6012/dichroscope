"""Build the synthetic demo project and process it with all three detectors (no measured data needed).

    python examples/demo.py demo_project          # NeXus files (needs h5py)
    python examples/demo.py demo_project text     # text files
Then:  dichroscope gui demo_project
"""
import sys

from dichroscope import pipeline, hystrun
from dichroscope.testing import make_demo_project

folder = sys.argv[1] if len(sys.argv) > 1 else "demo_project"
fmt = sys.argv[2] if len(sys.argv) > 2 else "nexus"
proj = make_demo_project(folder, fmt=fmt)
for det in ("TEY", "TFY", "TFY2"):
    pipeline.run_project(proj, det)
if fmt == "nexus":
    hystrun.run_project(proj, "TEY")
print(f"\nexpected (closed form): m_orb = +0.170, m_spin_eff = +1.236, ratio = +0.137  (n_h = 2)")
print(f"see {proj.processed}/TEY/summary.csv, figures in {proj.figures}")
