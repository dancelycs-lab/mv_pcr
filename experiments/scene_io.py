"""Read-only calibration, point and mesh readers for the experiment protocol."""

import io
from zipfile import ZipFile
import os
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(0)
ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("PAPER4_DATA", ROOT / "data")).expanduser().resolve()
CASES = ROOT / "experiments" / "scenes.csv"


def frame_indices(row, n):
    """Check that the archive matches the frozen, zero-based alternating split."""
    if n != int(row.frames):
        raise ValueError(f"{row.unit}: expected {row.frames} frames, found {n}")
    step = min(10, (n - 1) // 8)
    indices = n // 2 + step * np.arange(-4, 5)
    for a, field in [(indices[::2], row.inputs), (indices[1::2], row.withheld)]:
        if a.tolist() != list(map(int, field.split())):
            raise ValueError(f"{row.unit}: frame split does not match scenes.csv")
    return indices


def info(f):
    a = dict(v.split(" = ", 1) for v in f.read("_info.txt").decode().splitlines() if " = " in v)
    h = np.fromstring(a["m_calibrationDepthIntrinsic"], sep=" ").reshape(4, 4)[:3, :3]
    return (
        int(a["m_frames.size"]),
        int(a["m_depthHeight"]),
        int(a["m_depthWidth"]),
        float(a["m_depthShift"]),
        h,
    )


def geometry(f):
    from plyfile import PlyData

    mesh = PlyData.read(f, known_list_len={"face": {"vertex_indices": 4}})
    pts = np.column_stack([mesh["vertex"][k] for k in "xyz"]).astype("d") * 1000.0
    quads = mesh["face"]["vertex_indices"]
    assert 2000 < np.ptp(pts, axis=0).max() < 200000 and np.isfinite(pts).all()
    tri = np.vstack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    assert tri.min() >= 0 and tri.max() < len(pts)
    return pts, tri


def observation(z, ds, files, mat, idx, step):
    if ds == "seven":
        fn = files[idx]
        pose = fn.replace("/depth_", "/pose_").replace(".png", ".txt")
    else:
        fn = f"frame-{idx:06d}.depth.pgm"
        pose = f"frame-{idx:06d}.pose.txt"
    pose = np.loadtxt(io.BytesIO(z.read(pose)))
    assert np.isfinite(pose).all()
    np.testing.assert_allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=0.001)
    img = cv2.imdecode(np.frombuffer(z.read(fn), np.uint8), cv2.IMREAD_UNCHANGED)
    assert img.dtype == np.uint16
    v, u = np.indices(img.shape)
    # Estimate orientation independently inside each original depth frame.
    sl = np.s_[step // 2 : -step // 2 : step, step // 2 : -step // 2 : step]
    origin = pose[:3, 3] * 1000.0

    def xyz(i, j):
        h, w = i.shape
        pix = np.stack([j, i, np.ones((h, w))], -1)
        d = img[i, j]
        return (pix @ np.linalg.inv(mat).T * d[..., None]) @ pose[:3, :3].T, (d > 0) & (d < 65535)

    u, v = u[sl], v[sl]
    x, ok = xyz(v, u)

    def tangent(dy, dx):
        a, m = xyz(v + dy, u + dx)
        b, w = xyz(v - dy, u - dx)
        f, g = a - x, x - b
        take = np.where(m, np.linalg.norm(f, axis=-1), np.inf) < np.where(
            w, np.linalg.norm(g, axis=-1), np.inf
        )
        return np.where((m | w)[..., None], np.where(take[..., None], f, g), 0.0)

    n = np.cross(tangent(0, 3), tangent(3, 0))
    n /= np.maximum(1e-9, np.linalg.norm(n, axis=-1, keepdims=True))
    n[(x * n).sum(-1) > 0] *= -1
    return origin, x[ok] + origin, n[ok]


def frames(row):
    ds = row.dataset
    path = DATA / (
        "7Scenes/archives/unicorrn/7Scenes.zip"
        if ds == "seven"
        else f"3RScan/{row.unit}/sequence.zip"
    )
    with ZipFile(path) as z:
        if ds == "seven":
            base = f"7Scenes/data/{row.unit}/"
            mat = np.loadtxt(io.BytesIO(z.read(base + "camera-intrinsics.txt")))
            folder = base + row.video[len(row.unit) + 1 :] + "/depth_"
            files = sorted(f for f in z.namelist() if f.startswith(folder))
            num = len(files)
        else:
            num, h, w, shift, mat = info(z)
            assert shift == 1000.0
            files = None
        ids = frame_indices(row, num)
        views = [
            observation(z, ds, files, mat, i, 12 if j % 2 == 0 else 8) for j, i in enumerate(ids)
        ]
        return views[::2], views[1::2], ids
