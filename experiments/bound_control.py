"""Disentangle changes to the initial point set from changes to its feasible region."""

import sys
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree
from seed_control import radii, proposal, support
from compare import inputs, manifest, OUT, evaluate
from rig import samples
from fast import incidence_fast
from analyze import groupname
from candidate import Witness
from progressive import DEST


def controls(split, name, noise, tr):
    p, n = samples(tr)
    A, s = incidence_fast(tr, p, n)
    path = OUT / split / "400"
    tree = cKDTree(p)

    def load(folder, m):
        with np.load(path / folder / f"{name}_{noise}.npz") as z:
            dist, idx = tree.query(z[m][:, :3])
            assert max(dist) < 1e-6 and len(np.unique(idx)) == 400
            return idx

    f = load("public", "fps")
    w = load("public", "wse")
    b = load("blocks", "blocks")
    rf, df = radii(p, f)
    rw, dw = radii(p, w)
    common = max(rf, rw), min(df, dw)

    def sweep(i):
        target = proposal(A, s, p, i, bounds=common)
        return support(A, s, p, n, i, target, bounds=common)

    fw = sweep(f)
    ww = sweep(w)
    # Map alternative sites to current sites by minimum total squared distance.
    # An assignment suggests swaps but does not circumvent any of the four acceptance tests.
    _, order = linear_sum_assignment(cdist(p[b], p[ww], "sqeuclidean"))
    target = ww[order]
    projected = support(A, s, p, n, b, target, bounds=(rf, df))
    surface = Witness(p, n, 150.0, 20.0)

    def vis(idx):
        return s[A[idx].getnnz(axis=0) > 0].sum()

    rows = []
    results = dict(fps_default=b, fps_shared=fw, wse_shared=ww, projected=projected)
    for m, idx in results.items():
        r, d = radii(p, idx)
        limit, sep = common if "shared" in m else (rf, df)
        assert r <= limit + 1.0e-7 and d >= sep - 1.0e-7 and len(np.unique(idx)) == 400
        rows.append(
            dict(
                method=m,
                rho=r,
                delta=d,
                limit=limit,
                sep=sep,
                train_hits=vis(idx),
                surface=surface(idx),
                changed=(idx != b).sum(),
                alt_overlap=len(np.intersect1d(idx, ww)),
            )
        )
    assert (
        rows[-1]["train_hits"] >= rows[0]["train_hits"]
        and rows[-1]["surface"] >= rows[0]["surface"]
    )
    return results, rows


def run(split, part, parts):
    folder = DEST / ("bounds_" + split)
    folder.mkdir(exist_ok=True, parents=True)
    cases = [case for case in manifest(split) if case[0] == "replica"]
    for ds, name, row in cases[part::parts]:
        dest = folder / f"{name}.csv"
        if dest.exists():
            continue
        records = []
        for noise, tr, te, gt in inputs(ds, name, row):
            p, n = samples(tr)
            indices, stats = controls(split, name, noise, tr)
            for rec in stats:
                idx = indices[rec["method"]]
                records.append(
                    dict(
                        scene=name,
                        group=groupname(name),
                        noise=noise,
                        **rec,
                        **evaluate(p[idx], n[idx], gt, te),
                    )
                )
            np.savez_compressed(folder / f"{name}_{noise}.npz", **indices)
        pd.DataFrame(records).to_csv(dest, index=False)
        print(split, name, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
