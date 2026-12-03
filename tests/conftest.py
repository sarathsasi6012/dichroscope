import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                                     # legacy_test_pipeline, _hyst_synthetic
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
