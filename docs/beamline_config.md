# Describing another beamline

## Option A: a NeXus/HDF5 layout close to I10
Write a TOML file containing only the keys that differ from `src/dichroscope/configs/i10.toml`:

```toml
[beamline]
name = "My beamline"
base = "i10"                     # keys not given here come from i10.toml

[detectors]                      # scaler channel numbers
I0 = 1
TEY = 2
TFY = 3

[paths]
polarisation = "/entry/instrument/insertion_device/polarisation"
field = ["/entry/instrument/magnet/field"]
temperature = ["sample_stage/temperature"]

[polarisation.map]               # file label -> pc / nc / lh / lv
"circ+" = "pc"
"circ-" = "nc"
h = "lh"
v = "lv"

[temperature]
base_sensor = ""                 # no base-temperature rule
```

Then set `beamline = "my_beamline.toml"` in `project.toml`.

## Option B: a different file format
Write a reader that returns the scan dictionary, then register it:

```python
from dichroscope.io import register

def read_scan(path, detector="TEY", beamline=None):
    ...
    return dict(file=..., energy=E, mu=S / I0, i0=I0, signal=S, pol="pc",   # pc / nc / lh / lv
                field=B, temp=T, pitch=angle, sample_name=None, n_bad_i0=0, meta_all={})

register("mybeamline", read_scan, extensions=(".h5",))
```

Then set `[beamline] reader = "mybeamline"`.

## Option C: plain text
The `text` reader takes:
- `# key: value` metadata lines (`pol`, `field`, `temp`, `pitch`);
- one header line with the column names (`energy`, `I0`, `TEY`, `TFY`, ...);
- the numbers.

A file with this layout can be used directly in any project.
