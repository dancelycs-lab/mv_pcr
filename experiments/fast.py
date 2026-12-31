"""Exact sparse feasibility checks; the surface witness is the frozen implementation."""

import ctypes as ct
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from signed import protected, incidence, fps
from candidate import Witness
from rig import samples

lib = ct.CDLL(str(Path(__file__).resolve().parents[1] / "build/rays.so"))
d = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
lib.compute.argtypes = [
    ct.c_int,
    d,
    d,
    ct.c_int,
    d,
    d,
    i32,
    ct.c_double,
    ct.c_double,
    ct.POINTER(ct.c_longlong),
]
lib.compute.restype = ct.c_void_p
lib.emit.argtypes = [ct.c_void_p, ct.c_int, i32, i32]
lib.emit.restype = None


def incidence_fast(train, p, n, r=150.0, t=20.0):
    cameras = np.ascontiguousarray([o for o, _, _ in train], dtype="d")
    targets = np.ascontiguousarray(np.vstack([x for _, x, _ in train]), dtype="d")
    offsets = np.cumsum([0] + [len(x) for _, x, _ in train], dtype=np.int32)
    total = ct.c_longlong()
    h = lib.compute(
        len(p),
        np.ascontiguousarray(p),
        np.ascontiguousarray(n),
        len(train),
        cameras,
        targets,
        offsets,
        r,
        t,
        ct.byref(total),
    )
    a, b = np.empty((2, total.value), dtype="i")
    m = len(targets)
    lib.emit(h, m, a, b)
    return incidence(a, b, np.r_[np.ones(m), -np.ones(m)], 2 * m, len(p))


def fast(train, k):
    p, n = samples(train)
    seed = fps(p, k)
    A, sign = incidence_fast(train, p, n)
    trg, info = protected(A, sign, p, seed)
    idx = seed.copy()
    geom = Witness(p, n, 150.0, 20.0)
    v = geom(seed)
    # Only points adjacent to the seed or its proposals can change feasibility.
    pool, rev = np.unique(np.r_[seed, trg], return_inverse=True)
    cover = cKDTree(p).query_ball_point(p[pool], info["rho"] + 1e-7)
    block = cKDTree(p[pool]).query_ball_point(p[pool], info["delta"] - 1e-7)
    cover = [np.asarray(l, dtype=int) for l in cover]
    # Exclude points strictly inside the separation ball.
    block = [
        np.asarray(l, dtype=int)[np.linalg.norm(p[pool[l]] - p[j], axis=1) < info["delta"] - 1e-7]
        for j, l in zip(pool, block)
    ]
    ct_cover = np.zeros(len(p), dtype="i")
    ct_block = np.zeros(len(pool), dtype="i")
    votes = A[seed].sum(axis=0).A1
    f = sign[votes > 0].sum()
    for a in rev[:k]:
        ct_cover[cover[a]] += 1
        ct_block[block[a]] += 1

    def alter(a, direction):
        ct_cover[cover[a]] += direction
        ct_block[block[a]] += direction
        row = pool[a]
        ids = A.indices[A.indptr[row] : A.indptr[row + 1]]
        votes[ids] += direction
        return direction * sign[ids[votes[ids] == int(direction > 0)]].sum()

    def search(pos):
        nonlocal v, f
        old = rev[pos]
        new = rev[pos + k]
        score = f
        for a, b in zip(old, new):
            score += alter(a, -1) + alter(b, 1)
        if (
            score > f
            and (ct_block[new] == 1).all()
            and all(ct_cover[cover[a]].min() > 0 for a in old)
        ):
            trial = idx.copy()
            trial[pos] = trg[pos]
            val = geom(trial)
            if val >= v:
                v, f = val, score
                idx[pos] = trg[pos]
                return
        for a, b in zip(old, new):
            alter(b, -1)
            alter(a, 1)
        if len(pos) > 1:
            mid = len(pos) // 2
            search(pos[:mid])
            search(pos[mid:])

    changes = np.flatnonzero(seed != trg)
    for j in range(0, len(changes), 8):
        search(changes[j : j + 8])
    assert ct_cover.min() > 0 and sign[votes > 0].sum() == f
    return (
        p[idx],
        n[idx],
        dict(
            mesh_evals=geom.count,
            train_witness=v,
            end_count=f,
            rho=info["rho"],
            delta=info["delta"],
        ),
    )
