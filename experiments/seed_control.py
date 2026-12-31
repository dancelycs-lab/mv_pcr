"""Spatial and initialization controls for the frozen exchange procedure."""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from acquisition import BASE, OUT
from compare import manifest, inputs, evaluate
from candidate import Witness
from rig import interactions, samples
from signed import fps, objective
from analyze import groupname


def radii(p, i):
    tree = cKDTree(p[i])
    return tree.query(p)[0].max(), tree.query(p[i], k=2)[0][:, 1].min()


def proposal(A, s, p, seed, cover=True, pack=True, bounds=None):
    # Direct neighborhood tests also apply to sets with covering radius > separation.
    rho, delta = radii(p, seed) if bounds is None else bounds
    tree = cKDTree(p)
    C = tree.query_ball_tree(tree, rho + 1e-7) if cover else None
    P = tree.query_ball_tree(tree, delta - 1e-7) if pack else None
    mask = np.zeros(len(p), int)
    counts = np.zeros(len(p), int)

    def setsite(i, d):
        if cover:
            counts[C[i]] += d
        if pack:
            mask[P[i]] += d
        else:
            mask[i] += d

    sel = seed.copy()
    for i in sel:
        setsite(i, 1)
    h = A[sel].sum(axis=0).A1
    for j, i in enumerate(sel):
        setsite(i, -1)
        h[A.indices[A.indptr[i] : A.indptr[i + 1]]] -= 1
        g = A @ (s * (h == 0))
        valid = (mask == 0) & (g > g[i])
        if cover:
            for v in C[i]:
                if not counts[v]:
                    other = np.zeros(len(p), bool)
                    other[C[v]] = True
                    valid &= other
                    if not valid.any():
                        break
        if valid.any():
            cand = np.flatnonzero(valid)
            sel[j] = cand[g[cand].argmax()]
        a = sel[j]
        setsite(a, 1)
        h[A.indices[A.indptr[a] : A.indptr[a + 1]]] += 1
    assert len(np.unique(sel)) == len(sel)
    return sel


def support(A, s, p, n, seed, target, bounds=None):
    rho, delta = radii(p, seed) if bounds is None else bounds
    surface = Witness(p, n, 150.0, 20.0)

    def hit(x):
        return s[A[x].getnnz(axis=0) > 0].sum()

    idx = seed.copy()
    val, best = hit(idx), surface(idx)

    def recurse(chunk):
        nonlocal idx, val, best
        u = idx.copy()
        u[chunk] = target[chunk]
        score = hit(u)
        if score > val:
            r, d = radii(p, u)
            if r <= rho + 1e-7 and d >= delta - 1e-7:
                v = surface(u)
                if v >= best:
                    idx, val, best = u, score, v
                    return
        if len(chunk) > 1:
            a = len(chunk) // 2
            recurse(chunk[:a])
            recurse(chunk[a:])

    diff = np.flatnonzero(target != seed)
    for j in range(0, len(diff), 8):
        recurse(diff[j : j + 8])
    return idx


def run():
    folder = BASE / "ablation"
    folder.mkdir(exist_ok=True, parents=True)
    for ds, name, row in manifest("confirm"):
        if ds != "replica":
            continue
        dest = folder / (name + ".csv")
        if dest.exists():
            continue
        rows = []
        for noise, tr, te, gt in inputs(ds, name, row):
            p, n = samples(tr)
            A, s = objective(interactions(tr, p, n, 150.0), len(p), 20.0, "front")
            f = fps(p, 400)
            root = OUT / "confirm/400"
            file = f"{name}_{noise}.npz"
            with np.load(root / "public" / file) as z:
                d, w = cKDTree(p).query(z["wse"][:, :3])
                assert d.max() < 1.0e-5 and len(np.unique(w)) == 400
            selections = {"fps": f, "wse": w}
            for label, c, b in [
                ("free", False, False),
                ("cover", True, False),
                ("pack", False, True),
                ("no_gate", True, True),
            ]:
                selections[label] = proposal(A, s, p, f, c, b)
            selections["blocks"] = support(A, s, p, n, f, selections["no_gate"])
            with np.load(root / "blocks" / file) as z:
                np.testing.assert_allclose(
                    p[selections["blocks"]], z["blocks"][:, :3], atol=1e-8, rtol=0
                )
            selections["wse_refined"] = support(A, s, p, n, w, proposal(A, s, p, w))
            for key, idx in selections.items():
                rho, delta = radii(p, idx)
                rows.append(
                    dict(
                        scene=name,
                        group=groupname(name),
                        noise=noise,
                        method=key,
                        rho=rho,
                        delta=delta,
                        **evaluate(p[idx], n[idx], gt, te),
                    )
                )
            np.savez_compressed(folder / file, **selections)
        pd.DataFrame(rows).to_csv(dest, index=False)
        print(name, flush=True)
    raw = pd.concat([pd.read_csv(f) for f in sorted(folder.glob("*.csv"))])
    assert len(raw) == 192
    old = (
        pd.read_csv(OUT / "ablation.csv")
        .query("method=='no_gate'")
        .set_index(["scene", "noise"])
        .sort_index()
    )
    new = raw.query("method=='no_gate'").set_index(["scene", "noise"]).sort_index()
    np.testing.assert_allclose(
        old[["correct", "f1"]], new[["correct", "f1"]], rtol=0, atol=1.0e-12
    )
    g = raw.groupby(["group", "method"])[["correct", "f1", "rho", "delta"]].mean()
    g.to_csv(BASE / "seed_groups.csv")
    out = g.groupby(level=1).mean()
    out[["correct", "f1"]] *= 100
    out.to_csv(BASE / "seed_summary.csv")
    print(out.round(2))


if __name__ == "__main__":
    run()
