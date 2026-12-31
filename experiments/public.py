"""Adapters for published baselines. Never read a previous score or point selection."""

from pathlib import Path
from tempfile import TemporaryDirectory
import ctypes as ct
import subprocess
import numpy as np
from scipy.spatial import cKDTree
from signed import fps
from hilbert_sampling import sample_hilbert
from plyfile import PlyData

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "build"

PUBLIC = ["fps", "wse", "lds", "fusion", "wlop", "wpd"]


def command(exe, args, p):
    result = subprocess.run(
        [str(BIN / exe), *map(str, args)],
        input=p.tobytes(),
        capture_output=True,
        timeout=120,
        cwd=BIN,
    )
    if result.returncode:
        raise RuntimeError((exe, result.returncode, result.stderr[-200:]))
    return result.stdout


def public(name, p, k):
    if name == "fps":
        return p[fps(p, k)]
    if name == "lds":
        return sample_hilbert(p, k)
    center = p.mean(0)
    x = np.ascontiguousarray(p - center, dtype="d")
    if name == "fusion":
        y = np.frombuffer(
            command("fusion", [k, len(p)], (x / 1000).astype("f")), dtype="f"
        ).reshape(k, 3)
        d, i = cKDTree((x / 1000).astype("f")).query(y)
        assert max(d) < 1.0e-6
        return p[i]
    if name == "wlop":
        return np.frombuffer(command("wlop", [k, len(p)], x), dtype="d").reshape(k, 3) + center
    if name == "wse":
        arr = np.ctypeslib.ndpointer(dtype="d", flags="C_CONTIGUOUS")
        mass = ct.CDLL(str(BIN / "mass.so")).mass
        mass.argtypes = [ct.c_int, arr, ct.c_double, arr, arr]
        area = mass(len(x), x, 12.5, np.empty(len(p)), np.empty(len(p))) * 12.5**3 / 50
        assert area > 0
        f = ct.CDLL(str(BIN / "eliminate.so")).eliminate
        f.argtypes = [ct.c_int, arr, ct.c_int, ct.c_double, arr]
        f.restype = None
        y = np.empty((k, 3))
        f(len(x), x, k, area, y)
        return y + center
    if name == "wpd":
        with TemporaryDirectory(dir=BIN) as d:
            src, out = Path(d) / "in.ply", Path(d) / "out.ply"
            np.savetxt(
                src,
                x,
                fmt="%.10g",
                header=f"ply\nformat ascii 1.0\nelement vertex {len(x)}\nproperty float x\nproperty float y\nproperty float z\nend_header",
                comments="",
            )
            command("wpd_cli", [src, out, k], np.empty(0))
            v = PlyData.read(out)["vertex"]
            return np.column_stack([v[f] for f in "xyz"]).astype("d") + center
    raise ValueError(name)


def infer(name, p, n, k):
    y = public(name, p, k)
    assert y.shape == (k, 3) and np.isfinite(y).all(), (name, y.shape)
    # Same extension for every output, exactly preserves source normals on subsets.
    d, i = cKDTree(p).query(y)
    if name in ["fusion", "fps", "wse", "lds"]:
        assert d.max() < 1e-5
    return y, n[i], d.max(), len(np.unique(y, axis=0))
