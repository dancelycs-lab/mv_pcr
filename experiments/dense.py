"""Separate large-input study. Compare reduced inputs with full-input FPS."""

import io
import ctypes as ct
from zipfile import ZipFile
from time import perf_counter
import numpy as np
import pandas as pd
import cv2
from scipy.spatial import cKDTree
from fast import fast
from rig import samples, rig, cloud
from compare import DATA, evaluate
from scene_io import observation
from scene_io import CASES, frame_indices
from public import PUBLIC, infer, BIN
from compare import EXT


def recording(name):
    base = "7Scenes/data/" + name + "/"
    with ZipFile(DATA / "7Scenes/archives/unicorrn/7Scenes.zip") as z:
        mat = np.loadtxt(io.BytesIO(z.read(base + "camera-intrinsics.txt")))
        files = sorted(f for f in z.namelist() if f.startswith(base + "seq-01/depth_"))
        cases = pd.read_csv(CASES)
        row, = cases.query("split == 'dense' and dataset == 'seven' and unit == @name").itertuples()
        ids = frame_indices(row, len(files))
        test = [observation(z, "seven", files, mat, j, 8) for j in ids[1::2]]
        for stride in [1]:
            train = []
            for j in ids[::2]:
                fn = files[j]
                pose = np.loadtxt(
                    io.BytesIO(z.read(fn.replace("/depth_", "/pose_").replace(".png", ".txt")))
                )
                img = cv2.imdecode(np.frombuffer(z.read(fn), np.uint8), -1)
                v, u = np.indices(img.shape)[:, 3:-3:stride, 3:-3:stride]

                def xyz(i, j):
                    d = img[i, j].astype("d")
                    q = np.stack([j, i, np.ones_like(i)], -1) @ np.linalg.inv(mat).T
                    return (q * d[..., None]) @ pose[:3, :3].T, (d > 0) & (d < 65535)

                x, ok = xyz(v, u)

                def tangent(dy, dx):
                    a, m = xyz(v + dy, u + dx)
                    b, w = xyz(v - dy, u - dx)
                    f, g = a - x, x - b
                    which = np.where(m, np.linalg.norm(f, axis=2), np.inf) < np.where(
                        w, np.linalg.norm(g, axis=2), np.inf
                    )
                    return np.where((m | w)[..., None], np.where(which[..., None], f, g), 0.0)

                n = np.cross(tangent(0, 3), tangent(3, 0))
                n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1.0e-9)
                n[(x * n).sum(2) > 0] *= -1
                o = pose[:3, 3] * 1000
                train.append((o, x[ok] + o, n[ok]))
            yield stride, train, test, None


def render(name):
    gt, tr, te = rig(name)
    test = [cloud(gt, c, (60, 80), 0.0, np.random.default_rng(0)) for c in te]
    for factor in [12]:
        rng = np.random.default_rng(204)
        train = [cloud(gt, c, (36 * factor, 48 * factor), 2.0, rng) for c in tr]
        yield factor, train, test, gt

spread = ct.CDLL(str(BIN / "spread.so")).reduce_spread
spread.argtypes = [ct.c_int, np.ctypeslib.ndpointer(dtype="d",flags="C_CONTIGUOUS"),
                   ct.c_int, np.ctypeslib.ndpointer(dtype="i",flags="C_CONTIGUOUS")]
spread.restype = ct.c_double


def fitted(o, x, points, normal):
    # Fixed physical scale. All neighbors inside a ball, independent of image stride.
    neighborhoods = cKDTree(x).query_ball_point(points, 30.0)
    y = normal.copy()
    for j, ids in enumerate(neighborhoods):
        if len(ids) < 6:
            continue
        q = x[ids]
        q -= q.mean(0)
        e, b = np.linalg.eigh(q.T @ q)
        if e[1] > 1.0e-8:
            y[j] = b[:, 0]
    y[((points - o) * y).sum(1) > 0] *= -1
    return y


def compress(train):
    views = []
    old = []
    bounds = []
    for o, x, n in train:
        valid = np.linalg.norm(n, axis=1) > 0.99
        x, n = np.ascontiguousarray(x[valid]), n[valid]
        k = min(len(x), 1728)
        a = np.empty(k, dtype="i")
        bounds.append(spread(len(x), x, k, a))
        assert len(set(a)) == k
        y = x[a]
        old.append((o, y, n[a]))
        views.append((o, y, fitted(o, x, y, n[a])))
    return old, views, max(bounds, default=np.nan)


def main():
    records = []
    for ds, names in [
        ("replica", ["room_1", "office_0", "room_2"]),
        ("seven", ["office", "pumpkin", "redkitchen"]),
    ]:
        for name in names:
            for level, tr, test, gt in render(name) if ds == "replica" else recording(name):
                x, n = samples(tr)
                t = perf_counter()
                old, new, bound = compress(tr)
                pre = perf_counter() - t
                p, m = samples(new)
                eps = cKDTree(p).query(x)[0].max()
                assert eps <= bound + 1.0e-7

                def emit(method, kind, y, b, info, elapsed, x=x):
                    full = cKDTree(y).query(x)[0].max()
                    if method == "blocks":
                        assert full <= info["rho"] + eps + 1.0e-6
                    result = evaluate(y, b, gt, test)
                    records.append(
                        dict(
                            dataset=ds,
                            scene=name,
                            level=level,
                            method=method,
                            variant=kind,
                            raw=len(x),
                            candidates=len(p),
                            eps=eps,
                            bound=bound,
                            full_rho=full,
                            pre_sec=pre,
                            solve_sec=elapsed,
                            **result,
                        )
                    )

                store = {}
                t = perf_counter()
                y, b, s = fast(old, 400)
                emit("blocks", "diameter", y, b, s, perf_counter() - t)
                store["unfitted"] = np.c_[y, b]
                for method in PUBLIC + ["blocks"]:
                    t = perf_counter()
                    if method == "blocks":
                        y, b, s = fast(new, 400)
                    else:
                        y, b, _, _ = infer(method, p, m, 400)
                        s = {}
                    emit(
                        method,
                        "diameter_fit",
                        y,
                        b,
                        s,
                        perf_counter() - t,
                    )
                    store[method] = np.c_[y, b]
                np.savez_compressed(
                    EXT / f"coreset_{name}_{level}.npz", **store
                )
                print(name, level, len(x), flush=True)
                pd.DataFrame(records).to_csv(EXT / "coreset.csv", index=False)
                del tr, x, n
    z = pd.DataFrame(records)
    assert len(z) == 48
    g = z.groupby(["dataset", "level", "variant", "method"])[
        ["correct", "f1", "mean_mm", "eps", "full_rho", "pre_sec", "solve_sec"]
    ].mean()
    g.to_csv(EXT / "coreset_summary.csv")
    print(g.reset_index().query("method=='blocks'").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
