"""Backward-compatible interface of the original XMCD_paper module (read_scan, scan_paths, constants).
New code: dichroscope.io (reader registry) and dichroscope.config (beamline TOML)."""
import os

from .config import load_beamline
from .io import i10 as _i10
from .io.i10 import instrument_meta as _instrument_meta, group_is_em  # noqa: F401

_CFG = load_beamline("i10")
CHANNEL = {k: int(v) for k, v in _CFG.get("detectors").items()}
FIELD_PATHS = tuple(_CFG.get("paths", "field"))
TEMP_KEYS = tuple(_CFG.get("paths", "temperature"))
PITCH_GROUPS = tuple(_CFG.get("paths", "angle_groups"))
OPTICS = tuple(_CFG.get("paths", "optics_groups"))
POL_PATH = _CFG.get("paths", "polarisation")
CRYOSTAT_BASE_MAX = float(_CFG.get("temperature", "base_max"))
SAMPLE_T_AT_BASE = float(_CFG.get("temperature", "sample_at_base"))


def sample_temperature(value, sensor):
    return _CFG.sample_temperature(value, sensor)


def read_scan(path, detector="TEY", beamline=None):
    return _i10.read_scan(path, detector, beamline=beamline or _CFG)


def scan_paths(raw_dir, beamtime, first, last, pattern=None):
    """File names: BT1 'i10-772287.nxs', BT2 'i10-1-44436.nxs' (XMCD_paper layout), or an explicit pattern
    such as 'i10-1-{scan:d}.nxs'."""
    if pattern is None:
        pattern = "i10-{scan:d}.nxs" if beamtime == "BT1" else "i10-1-{scan:d}.nxs"
    paths = [os.path.join(raw_dir, pattern.format(scan=n)) for n in range(int(first), int(last) + 1)]
    return [p for p in paths if os.path.exists(p)]
