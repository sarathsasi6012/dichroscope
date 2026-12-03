"""Synthetic fixed-energy field sweeps for test_pipeline.py T13 (not data)."""
import numpy as np
def Mtrue(B, d, Hc=0.3, w=0.15):
    return np.tanh((B + (Hc if d == "down" else -Hc)) / w)
def grid_rec(d, c=0.12, Bmax=14.0, step=0.5, seed=0, even=0.0):
    rng = np.random.default_rng(seed)
    B = np.arange(Bmax, -Bmax - 0.01, -step) if d == "down" else np.arange(-Bmax, Bmax + 0.01, step)
    E = np.array([848.0, 852.9])
    g = 1 + 0.02 * B / Bmax + 0.03 * (B / Bmax) ** 2           # field dependence of the TEY gain
    M = Mtrue(B, d)
    sig = np.zeros((B.size, 2, 2)); i0 = np.full_like(sig, 2.0)
    for j, s in enumerate((+1, -1)):
        sig[:, j, 0] = 2.0 * g * 1.0
        sig[:, j, 1] = 2.0 * g * (1.0 + 0.8 * (1 + s * c * M) + even * (B / Bmax) ** 2)
    sig *= 1 + rng.normal(0, 1e-4, sig.shape)
    fld = np.broadcast_to(B[:, None, None], sig.shape).copy()
    return dict(file=f"g_{d}", kind="grid", field=fld, i0=i0, sig=sig, pol=["pc", "nc"], energy=E, temp=3.0, pitch=0.0, command="")
def single_recs(c=0.1, pair=("pc", "nc")):
    out = []
    for d in ("down", "up"):
        B = np.arange(1, -1.0001, -0.04) if d == "down" else np.arange(-1, 1.0001, 0.04)
        M = Mtrue(B, d, Hc=0.02, w=0.01)
        for p, s in zip(pair, (+1, -1)):
            for e in (848.0, 852.72):
                y = 1.0 if e < 850 else 1.0 + 0.8 * (1 + s * c * M)
                out.append(dict(file=f"s_{d}_{p}_{e}", kind="single", field=B + np.random.default_rng(1).normal(0, 1e-4, B.size),
                                i0=np.full(B.size, 3.0), sig=3.0 * y * np.ones(B.size), pol=p, energy=e + 0.003, temp=300.0, pitch=45.0, command=""))
    return out
