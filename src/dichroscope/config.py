"""Beamline configuration (TOML).

A beamline file describes where the data are in the raw files (detector channels, field / temperature /
angle paths, polarisation labels) and beamline-specific rules (sample temperature at base, I0 threshold,
measurement geometry). The built-in configurations live in ``dichroscope/configs`` (``i10.toml``). A user
file only needs the keys that differ: it is merged on top of the built-in file named in
``[beamline] base`` (default ``i10``).

    from dichroscope.config import load_beamline
    cfg = load_beamline("i10")                 # built-in
    cfg = load_beamline("my_beamline.toml")    # user file merged on i10
    cfg.channel("TFY_side")                    # -> 19
"""
from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field
from importlib import resources

try:                                    # Python >= 3.11
    import tomllib as _toml
except ModuleNotFoundError:             # pragma: no cover - Python 3.9/3.10
    try:
        import tomli as _toml
    except ModuleNotFoundError:
        from . import _minitoml as _toml

CANONICAL_POL = ("pc", "nc", "lh", "lv")


def _read_toml(path):
    with open(path, "rb") as f:
        return _toml.load(f)


def _builtin(name):
    ref = resources.files("dichroscope").joinpath("configs", f"{name}.toml")
    with ref.open("rb") as f:
        return _toml.load(f)


def builtin_names():
    return sorted(p.name[:-5] for p in resources.files("dichroscope").joinpath("configs").iterdir()
                  if p.name.endswith(".toml"))


def merge(base, over):
    """Recursive dict merge: values of ``over`` win, nested tables are merged."""
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


@dataclass
class Beamline:
    data: dict
    source: str = "i10"
    _aliases: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self._aliases = {k.lower(): v for k, v in self.data.get("detector_aliases", {}).items()}

    # ---- convenience accessors -------------------------------------------------------------------
    def __getitem__(self, key):
        return self.data[key]

    def get(self, section, key=None, default=None):
        sec = self.data.get(section, {})
        return sec if key is None else sec.get(key, default)

    @property
    def name(self):
        return self.get("beamline", "name", self.source)

    @property
    def reader(self):
        return self.get("beamline", "reader", "i10_nexus")

    def detectors(self, include_i0=False):
        """Signal detector names in file order, e.g. ['TEY', 'TFY', 'TFY2']."""
        d = self.get("detectors")
        return [k for k in d if include_i0 or k != "I0"]

    def canonical_detector(self, name):
        if isinstance(name, int):
            return name
        if name in self.get("detectors"):
            return name
        alias = self._aliases.get(str(name).lower())
        if alias:
            return alias
        for k in self.get("detectors"):
            if k.lower() == str(name).lower():
                return k
        raise KeyError(f"unknown detector '{name}' for {self.name}: use one of "
                       f"{self.detectors(True)} or aliases {sorted(self._aliases)}")

    def channel(self, name):
        """Scaler channel number of a detector name or alias (an int is returned unchanged)."""
        if isinstance(name, (int,)) or (isinstance(name, str) and name.isdigit()):
            return int(name)
        return int(self.get("detectors")[self.canonical_detector(name)])

    def pol_label(self, raw):
        """File polarisation label -> canonical pc/nc/lh/lv (unknown labels are returned lower-cased)."""
        s = (raw or "").strip().lower()
        return self.get("polarisation", "map", {}).get(s, s)

    def sample_temperature(self, value, sensor):
        """Sample temperature from a sensor reading (base-temperature rule of the end station)."""
        t = self.get("temperature")
        key = t.get("base_sensor") or ""
        if value is not None and sensor and key and key in sensor and value <= float(t.get("base_max", -1)):
            return float(t.get("sample_at_base"))
        return value


def load_beamline(spec=None) -> Beamline:
    """spec: None / 'i10' (built-in name), a path to a .toml file, a dict, or a Beamline (returned as is)."""
    if isinstance(spec, Beamline):
        return spec
    if spec is None:
        spec = "i10"
    if isinstance(spec, dict):
        base = spec.get("beamline", {}).get("base", "i10")
        return Beamline(merge(_builtin(base), spec), source="dict")
    spec = str(spec)
    if os.path.isfile(spec):
        user = _read_toml(spec)
        base = user.get("beamline", {}).get("base", "i10")
        return Beamline(merge(_builtin(base), user), source=os.path.abspath(spec))
    return Beamline(_builtin(spec), source=spec)
