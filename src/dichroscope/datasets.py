"""Backward-compatible helpers of the original XMCD_paper module. New code: dichroscope.project.Project."""
import csv

from .project import LEGACY_RAW as RAW_SUBDIR  # noqa: F401


def read_index(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def raw_dir(root, beamtime):
    from .project import as_project
    return as_project(root).raw_dir(beamtime)


def load_processed(path):
    """Read a file written by output.save(): returns {column name: array} and the header lines."""
    import numpy as np
    lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    hdr = [l[2:] for l in lines if l.startswith("#")]
    body = [l for l in lines if l and not l.startswith("#")]
    cols = [c.strip() for c in body[0].split("\t")]
    a = np.loadtxt(body[1:], ndmin=2)
    return {c: a[:, i] for i, c in enumerate(cols)}, hdr
