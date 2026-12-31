"""Decompose the block mechanism without changing the frozen sampler."""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from compare import OUT, manifest, inputs, evaluate
from signed import fps, protected, objective
from rig import samples, interactions
from candidate import Witness


def simpler(p, n, seed, trg, A, sign, info, size):
    geom = Witness(p, n, 150.0, 20.0)

    def count(idx):
        return sign[A[idx].getnnz(axis=0) > 0].sum()

    idx = seed.copy()
    v, c = geom(seed), count(seed)
    change = np.flatnonzero(trg != seed)
    for j in range(0, len(change), size):
        pos = change[j : j + size]
        trial = idx.copy()
        trial[pos] = trg[pos]
        h = count(trial)
        if h <= c:
            continue
        tree = cKDTree(p[trial])
        if tree.query(p[trial], k=2)[0][:, 1].min() < info["delta"] - 1.0e-7:
            continue
        if tree.query(p)[0].max() > info["rho"] + 1.0e-7:
            continue
        g = geom(trial)
        if g >= v:
            idx, v, c = trial, g, h
    return idx, geom.count


def main():
    rows = []
    for ds, name, row in manifest("confirm"):
        if ds != "replica":
            continue
        for noise, train, test, gt in inputs(ds, name, row):
            p, n = samples(train)
            A, sign = objective(interactions(train, p, n, 150.0), len(p), 20.0, "front")
            seed = fps(p, 400)
            trg, info = protected(A, sign, p, seed)
            for size in [1, 8]:
                idx, z = simpler(p, n, seed, trg, A, sign, info, size)
                rows.append(
                    dict(
                        scene=name,
                        noise=noise,
                        method="single" if size == 1 else "unsplit",
                        mesh_evals=z,
                        changed=(idx != seed).sum(),
                        **evaluate(p[idx], n[idx], gt, test),
                    )
                )
        print(name, flush=True)
    data = pd.DataFrame(rows)
    data.to_csv(OUT / "blocking.csv", index=False)
    full = pd.read_csv(OUT / "all_cases.csv").query(
        "split=='confirm' and dataset=='replica' and method=='blocks' and budget==400"
    )
    z = pd.concat([data, full], ignore_index=True)
    z["group"] = z.scene.where(~z.scene.str.startswith("frl_"), "frl")
    summary = (
        z.groupby(["group", "method"])[["mesh_evals", "changed", "correct", "f1"]]
        .mean()
        .groupby(level=1)
        .mean()
    )
    summary.to_csv(OUT / "blocking_summary.csv")
    print(summary)


if __name__ == "__main__":
    main()
