"""Reader for Diamond I10 NeXus files (needs h5py).

Energy scans (one spectrum per file)
    /entry/<p>16/data = I0, <p>17 = TEY, <p>18 = front photodiode (TFY), <p>19 = side photodiode (TFY2),
    p = mcsh (high-field magnet), mcse (electromagnet), ...; the energy axis is stored next to the data.
Fixed-energy field sweeps (hysteresis)
    /entry/mac<x>16 ... 19, either 3-D [field, polarisation, energy] ("grid") or 1-D at one energy and one
    polarisation ("single").
Metadata: polarisation, magnet field, temperatures (Lakeshore 336 / Oxford ITC), sample-stage pitch, sample
name. All paths, channel numbers and rules come from the beamline configuration (configs/i10.toml).

The numerics are those of the validated XMCD_paper pipeline (2026-11): mu = signal / I0, points with
I0 <= 2 % of the scan median or non-finite values dropped, energies sorted.
"""
from __future__ import annotations

import os
import re

import numpy as np

from ..config import load_beamline


def _h5py():
    try:
        import h5py
    except ImportError as e:              # pragma: no cover
        raise ImportError("reading NeXus files needs h5py:  conda install h5py  (or pip install h5py)") from e
    return h5py


def _dec(v):
    if isinstance(v, bytes):
        return v.decode(errors="ignore").strip().lower()
    return str(v).strip().lower()


def _first(f, paths):
    for p in paths:
        if p in f:
            v = f[p][()]
            if isinstance(v, bytes):
                return v.decode()
            if hasattr(v, "dtype") and v.dtype.kind in "SO":
                x = np.ravel(v)[0]
                return x.decode() if hasattr(x, "decode") else str(x)
            try:
                return float(np.mean(v))
            except (TypeError, ValueError):
                return v
    return None


def instrument_meta(f):
    """Collect temperature, angle, field and sample-name entries wherever they are in the file
    (the two I10 end stations use different controllers). Returns {path: value}."""
    h5py = _h5py()
    found = {}

    def visit(name, obj):
        if not isinstance(obj, h5py.Dataset) or obj.size > 100000:
            return
        leaf = name.rsplit("/", 1)[-1].lower()
        ls = "lakeshore336" in name.lower() or "ls336" in name.lower()
        if leaf in ("tsample", "cryostat", "sensor_temp", "pitch", "sample_name", "demand_field", "field") or (
                ls and leaf in ("sample", "shield", "demand", "heater", "heater_range")):
            try:
                v = obj[()]
                if isinstance(v, bytes):
                    v = v.decode()
                elif hasattr(v, "dtype") and v.dtype.kind in "SO":
                    v = v.item().decode() if hasattr(v.item(), "decode") else str(v.item())
                else:
                    v = float(np.nanmean(v))
                found["/" + name] = v
            except Exception:
                pass
    f["/entry"].visititems(lambda n, o: visit("entry/" + n, o))
    return found


def group_is_em(meta):
    """True if the scan used the electromagnet end station (Lakeshore 336 present, no itc3 sensor)."""
    keys = " ".join(meta.keys()).lower()
    return "lakeshore336" in keys and "itc3" not in keys


def _temperature(meta, cfg):
    for key in cfg.get("paths", "temperature"):
        hit = [v for p, v in meta.items() if p.endswith(key) and isinstance(v, float)]
        if hit:
            return hit[0], key
    return None, None


def _pitch(meta, cfg):
    optics = cfg.get("paths", "optics_groups")
    name = cfg.get("geometry", "angle_name", "pitch")
    cands = {p.lower().split("/")[-2]: v for p, v in meta.items()
             if p.lower().split("/")[-1] == name and isinstance(v, float)
             and not any(o in p.lower().split("/")[-2] for o in optics)}
    pitch = None
    for g in cfg.get("paths", "angle_groups"):             # sample stages first, in this order
        if g in cands:
            pitch = cands[g]
            break
    else:
        if cands:
            pitch = next(iter(cands.values()))
    # two end stations on one beamtime: a file can carry a stale angle of the other stage
    if "hfm" in cands and "em" in cands and group_is_em(meta):
        pitch = cands["em"]
    return pitch


def _prefix(entry, regex, i0_ch):
    for k in entry.keys():
        m = re.fullmatch(f"({regex}){i0_ch}", k)
        if m:
            return m.group(1)
    return None


def _missing(path, entry, pref, ch, detector):
    have = sorted(k for k in entry.keys() if k.startswith(pref))
    return KeyError(f"{os.path.basename(path)}: detector {detector} (channel {ch}) not recorded; "
                    f"groups in the file: {', '.join(have)}")


def read_scan(path, detector="TEY", beamline=None):
    """Read one energy scan. Returns a dict: file, energy, mu = signal/I0, i0, signal, pol (canonical), field,
    temp (sample), temp_cryostat, temp_sensor, pitch, sample_name, meta_all, group, detector, channel."""
    h5py = _h5py()
    cfg = load_beamline(beamline)
    ch = cfg.channel(detector)
    i0_ch = cfg.channel("I0")
    with h5py.File(path, "r") as f:
        entry = f["/entry"]
        pref = _prefix(entry, cfg.get("groups", "spectrum_prefix"), i0_ch)
        if pref is None:
            raise KeyError(f"{path}: no /entry/mcs?{i0_ch} group (not an energy scan)")
        if f"{pref}{ch}" not in entry:
            raise _missing(path, entry, pref, ch, detector)
        g16, gch = entry[f"{pref}{i0_ch}"], entry[f"{pref}{ch}"]
        energy = None
        for g in (gch, g16):
            for name in cfg.get("groups", "energy_names")[:2]:
                if name in g:
                    energy = np.asarray(g[name][()], float)
                    break
            if energy is not None:
                break
        if energy is None:
            raise KeyError(f"{os.path.basename(path)}: no energy axis next to the data (not an energy scan)")
        i0 = np.asarray(g16["data"][()], float)
        sig = np.asarray(gch["data"][()], float)
        if sig.ndim != 1:
            raise KeyError(f"{os.path.basename(path)}: {sig.ndim}-D data (not a 1-D energy scan)")
        frac = float(cfg.get("i0", "min_fraction", 0.02))
        good = (np.isfinite(energy) & np.isfinite(i0) & np.isfinite(sig)
                & (i0 > frac * np.nanmedian(np.abs(i0))))
        n_bad = int((~good).sum())
        pol = _first(f, (cfg.get("paths", "polarisation"),))
        meta = instrument_meta(f)
    field = next((meta[p] for p in cfg.get("paths", "field") if p in meta), None)
    temp, temp_sensor = _temperature(meta, cfg)
    pitch = _pitch(meta, cfg)
    sname = next((v for p, v in meta.items() if p.endswith("sample_name") and isinstance(v, str)), None)
    energy, i0, sig = energy[good], i0[good], sig[good]
    order = np.argsort(energy)
    return dict(file=os.path.basename(path), path=os.path.abspath(path), energy=energy[order], i0=i0[order],
                signal=sig[order], mu=(sig / i0)[order], n_bad_i0=n_bad,
                pol=cfg.pol_label(pol if isinstance(pol, str) else ""),
                field=field, temp=cfg.sample_temperature(temp, temp_sensor),
                temp_cryostat=temp if temp_sensor and "cryostat" in temp_sensor else None,
                temp_sensor=temp_sensor, pitch=pitch, sample_name=sname, meta_all=meta, group=pref,
                detector=cfg.canonical_detector(detector), channel=ch)


# --------------------------------------------------------------------------------------- field sweeps
def _to_field_pol_energy(sig, i0, field, pol, energy):
    from ..hysteresis import _to_field_pol_energy as f
    return f(sig, i0, field, pol, energy)


def read_sweep(path, detector="TEY", beamline=None):
    """Read one fixed-energy field sweep. Returns dict(file, kind 'grid'|'single', field, i0, sig, pol, energy,
    temp, pitch, command). grid: arrays [nB, nP, nE] with pol (nP labels) and energy (nE values);
    single: 1-D arrays [nB] with pol (str) and energy (float)."""
    from ..hysteresis import _axis_labels, _axis_values
    h5py = _h5py()
    cfg = load_beamline(beamline)
    ch = cfg.channel(detector)
    i0_ch = cfg.channel("I0")
    names = tuple(cfg.get("groups", "energy_names"))
    pol_path = cfg.get("paths", "polarisation")
    with h5py.File(path, "r") as f:
        entry = f["/entry"]
        pref = _prefix(entry, cfg.get("groups", "sweep_prefix"), i0_ch)
        if pref is None:
            raise KeyError(f"{os.path.basename(path)}: no /entry/mac*{i0_ch} group (not a fixed-energy sweep)")
        if f"{pref}{ch}" not in entry:
            raise _missing(path, entry, pref, ch, detector)
        g16, gch = entry[f"{pref}{i0_ch}"], entry[f"{pref}{ch}"]
        i0 = np.asarray(g16["data"][()], float)
        sig = np.asarray(gch["data"][()], float)
        # beam-loss points as in read_scan (I0 <= 2 % of the median): NaN, masked later as "low signal"
        frac = float(cfg.get("i0", "min_fraction", 0.02))
        with np.errstate(invalid="ignore"):
            lost = ~np.isfinite(i0) | (i0 <= frac * np.nanmedian(np.abs(i0)))
        if lost.any():
            sig = np.where(lost, np.nan, sig)
        axes = {}
        for g in (g16, gch):
            for name in g.keys():
                if name == "data" or name in axes or not isinstance(g[name], h5py.Dataset):
                    continue
                axes[name] = g[name][()]
        field = pol = energy = None
        for name, v in axes.items():
            low = name.lower()
            if field is None and ("field" in low or low.startswith("magnet")):
                field = np.asarray(v, float)
            elif pol is None and low in ("pol", "polarisation", "polarization"):
                pol = v
            elif energy is None and low in names:
                energy = np.asarray(v, float)
        cmd = ""
        for p in cfg.get("paths", "scan_command"):
            if p in f:
                cmd = _dec(f[p][()])
                break
        if pol is None and pol_path in f:
            pol = _dec(f[pol_path][()])
        if energy is None:
            found = []
            f["/entry"].visititems(lambda n, o: found.append((n, o)) if isinstance(o, h5py.Dataset)
                                   and n.rsplit("/", 1)[-1].lower() in names and "instrument" in n
                                   and o.size == 1 else None)
            if found:
                energy = np.asarray(found[0][1][()], float)
        meta = instrument_meta(f)
    if field is None:
        raise KeyError(f"{os.path.basename(path)}: no field axis next to the data")
    temp = cfg.sample_temperature(*_temperature(meta, cfg))
    pitch = _pitch(meta, cfg)
    if sig.ndim == 3:
        sig, i0, field, pol, energy = _to_field_pol_energy(sig, i0, field, pol, energy)
    rec = dict(file=os.path.basename(path), field=field, i0=i0, sig=sig, temp=temp, pitch=pitch, command=cmd,
               shape=tuple(sig.shape), detector=cfg.canonical_detector(detector), channel=ch)
    if sig.ndim >= 3:
        rec["kind"] = "grid"
        rec["pol"] = [cfg.pol_label(p) for p in _axis_labels(pol, sig.shape, 1)]
        rec["energy"] = np.asarray(_axis_values(energy, sig.shape, 2), float)
    else:
        rec["kind"] = "single"
        p = _dec(np.ravel(pol)[0]) if pol is not None and not isinstance(pol, str) else (pol or "")
        rec["pol"] = cfg.pol_label(p)
        rec["energy"] = float(np.nanmean(energy)) if energy is not None else np.nan
    return rec


# --------------------------------------------------------------------------------------- inventory
def scan_info(path, beamline=None):
    """Light-weight description of one file for file lists and the GUI: kind ('spectrum' | 'sweep' | 'other'),
    detectors present (with an 'empty' flag for constant/non-finite channels), polarisation, field,
    temperature, angle, energy range, number of points, scan command."""
    h5py = _h5py()
    cfg = load_beamline(beamline)
    i0_ch = cfg.channel("I0")
    out = dict(file=os.path.basename(path), path=os.path.abspath(path), kind="other", detectors={},
               pol="", field=None, temp=None, pitch=None, e_min=None, e_max=None, n=0, command="", sample_name=None)
    try:
        with h5py.File(path, "r") as f:
            entry = f["/entry"]
            pref = _prefix(entry, cfg.get("groups", "spectrum_prefix"), i0_ch)
            kind = "spectrum"
            if pref is None:
                pref = _prefix(entry, cfg.get("groups", "sweep_prefix"), i0_ch)
                kind = "sweep" if pref else "other"
            out["kind"] = kind
            if pref:
                for det in cfg.detectors(include_i0=True):
                    key = f"{pref}{cfg.channel(det)}"
                    if key in entry and "data" in entry[key]:
                        d = np.asarray(entry[key]["data"][()], float)
                        fin = np.isfinite(d)
                        out["detectors"][det] = dict(
                            empty=bool(d.size == 0 or fin.mean() < 0.9 or np.nanstd(d[fin]) == 0), shape=d.shape)
                        if kind == "spectrum" and out["n"] == 0:
                            out["n"] = int(d.size)
                            for name in cfg.get("groups", "energy_names")[:2]:
                                if name in entry[key]:
                                    e = np.asarray(entry[key][name][()], float)
                                    out["e_min"], out["e_max"] = float(np.nanmin(e)), float(np.nanmax(e))
                                    break
            pol = _first(f, (cfg.get("paths", "polarisation"),))
            out["pol"] = cfg.pol_label(pol if isinstance(pol, str) else "")
            for p in cfg.get("paths", "scan_command"):
                if p in f:
                    out["command"] = _dec(f[p][()])
                    break
            meta = instrument_meta(f)
        out["field"] = next((meta[p] for p in cfg.get("paths", "field") if p in meta), None)
        out["temp"] = cfg.sample_temperature(*_temperature(meta, cfg))
        out["pitch"] = _pitch(meta, cfg)
        out["sample_name"] = next((v for p, v in meta.items() if p.endswith("sample_name") and isinstance(v, str)),
                                  None)
    except OSError as e:
        out["kind"] = f"unreadable ({e})"
    return out
