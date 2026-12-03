"""File readers and the reader registry.

Every reader returns the same scan dictionary (keys: file, energy, mu = signal/I0, i0, signal, pol in
pc/nc/lh/lv, field (T), temp (K, sample), pitch (deg), sample_name, ...), so all processing is
independent of the beamline. Register a new reader with

    from dichroscope.io import register
    register("mybeamline", read_scan=my_read, scan_info=my_info, extensions=(".dat",))

and select it with  [beamline] reader = "mybeamline"  in a beamline TOML file.
"""
from __future__ import annotations

import os

from ..config import load_beamline
from . import i10, text

_READERS = {}


def register(name, read_scan, scan_info=None, read_sweep=None, extensions=()):
    _READERS[name] = dict(read_scan=read_scan, scan_info=scan_info, read_sweep=read_sweep,
                          extensions=tuple(e.lower() for e in extensions))


register("i10_nexus", i10.read_scan, i10.scan_info, i10.read_sweep, (".nxs", ".nx", ".h5", ".hdf5", ".nx5"))
register("text", text.read_scan, text.scan_info, None, (".txt", ".dat", ".csv", ".xy"))


def readers():
    return dict(_READERS)


def _pick(path, beamline):
    cfg = load_beamline(beamline)
    ext = os.path.splitext(str(path))[1].lower()
    name = cfg.reader
    if ext and name in _READERS and _READERS[name]["extensions"] and ext not in _READERS[name]["extensions"]:
        for n, r in _READERS.items():           # e.g. a text export inside an I10 project
            if ext in r["extensions"]:
                name = n
                break
    return _READERS[name], cfg


def read_scan(path, detector="TEY", beamline=None):
    """Read one energy scan with the reader of the beamline configuration (or the one matching the extension)."""
    r, cfg = _pick(path, beamline)
    return r["read_scan"](path, detector, beamline=cfg)


def read_sweep(path, detector="TEY", beamline=None):
    r, cfg = _pick(path, beamline)
    if not r["read_sweep"]:
        raise NotImplementedError("this reader has no field-sweep support")
    return r["read_sweep"](path, detector, beamline=cfg)


def scan_info(path, beamline=None):
    r, cfg = _pick(path, beamline)
    return r["scan_info"](path, beamline=cfg) if r["scan_info"] else dict(file=os.path.basename(path), kind="?")


def list_files(folder, beamline=None, recursive=False):
    """Data files in a folder (by the extensions of the registered readers), sorted by scan number."""
    import re
    exts = {e for r in _READERS.values() for e in r["extensions"]}
    out = []
    for root, dirs, files in os.walk(folder):
        for f in files:
            low = f.lower()
            if low.startswith(("datasets", "inventory", "summary", "index")) and low.endswith(".csv"):
                continue                     # the project's own tables next to the raw files are not data
            if os.path.splitext(f)[1].lower() in exts:
                out.append(os.path.join(root, f))
        if not recursive:
            break

    def key(p):
        m = re.search(r"(\d+)\D*$", os.path.basename(p))
        return (int(m.group(1)) if m else 0, p)
    return sorted(out, key=key)
