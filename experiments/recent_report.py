"""Audit the extra selections, join the frozen controls, and export paired results."""

import numpy as np
import pandas as pd
from recent import ROOT, METHODS, SEEDS, cases
from compare import OUT
from compare import EXT


def collect():
    frames = []
    for ds, name, _ in cases():
        path = ROOT / ds
        t = pd.read_csv(path / (name + ".csv"))
        assert t.dataset.eq(ds).all() and t.scene.eq(name).all()
        keys = ["noise", "budget", "seed", "method"]
        expected = pd.MultiIndex.from_product(
            [
                [0, 2] if ds in ["replica", "shape"] else [0],
                [200, 400, 800, 1600]
                if ds == "replica"
                else [200]
                if ds == "shape"
                else [400],
                SEEDS,
                METHODS,
            ],
            names=keys,
        )
        assert t.set_index(keys).sort_index().index.equals(expected.sort_values())
        for (noise, k), group in t.groupby(["noise", "budget"]):
            with np.load(path / f"{name}_{noise}_{k}.npz") as data:
                for r in group.itertuples():
                    tag = f"{r.method}_{r.seed}"
                    idx = data[tag + "_indices"]
                    pts = data[tag]
                    assert pts.shape == (k, 6) and np.isfinite(pts).all()
                    assert idx.min() >= 0 and idx.max() < r.points
                    assert len(np.unique(idx)) == r.unique
                    assert r.unique == len(np.unique(pts[:, :3], axis=0))
                    assert r.unique == k
        frames.append(t)
    t = pd.concat(frames, ignore_index=True)
    assert len(t) == 136 * len(METHODS) * len(SEEDS) and t.correct.between(0, 1).all()
    t.to_csv(ROOT / "runs.csv", index=False)
    return t


def combine(t):
    keys = ["dataset", "scene", "noise", "method", "budget"]
    b = pd.read_csv(EXT / "budgets.csv")
    a = pd.read_csv(OUT / "all_cases.csv").query(
        "split=='confirm' and dataset!='replica' and budget==400"
    )
    p = (
        pd.read_csv(OUT / "poisson.csv")
        .rename(columns={"f1": "sp"})
        .assign(dataset="replica", budget=400)
    )
    s = (
        pd.read_csv(EXT / "footprint.csv")
        .rename(columns={"correct": "scaled"})
        .assign(dataset="replica")
    )
    r = (
        pd.read_csv(EXT / "regions.csv")
        .pivot(index=keys[:-1], columns="region", values="correct")
        .add_prefix("local_")
        .reset_index()
        .assign(budget=400)
    )
    base = pd.concat([b, a], ignore_index=True)
    for ext, fields in [
        (s, ["scaled"]),
        (p, ["sp"]),
        (r, [k for k in r if k.startswith("local_")]),
    ]:
        base = base.merge(
            ext[keys + fields], on=keys, how="left", validate="one_to_one"
        )
    sh = pd.read_csv(EXT / "shapes.csv").assign(dataset="shape", budget=200)
    sh["group"] = sh.scene
    dn = (
        pd.read_csv(EXT / "coreset.csv")
        .query(
            "variant=='diameter_fit' and ((dataset=='replica' and level==12) or (dataset=='seven' and level==1))"
        )
        .copy()
    )
    dn = dn.assign(dataset="dense_" + dn.dataset, budget=400, noise=0, group=dn.scene)
    cols = keys + [
        "group",
        "region",
        "correct",
        "f1",
        "scaled",
        "sp",
        "local_edge",
        "local_fold",
        "local_parallel",
        "early",
        "miss",
        "late",
    ]
    z = pd.concat([base, sh, dn], ignore_index=True)[cols]
    assert len(z) == 136 * 7 and not z.duplicated(keys).any()
    out = pd.concat([z, t[cols]], ignore_index=True)
    out["region"] = out.region.fillna("all")
    agg = out.groupby(["dataset", "region", "budget", "method", "group"])[
        cols[7:]
    ].mean()
    agg.to_csv(ROOT / "groups.csv")
    summary = agg.groupby(level=[0, 1, 2, 3]).mean()
    summary.to_csv(ROOT / "summary.csv")
    return agg.reset_index(), summary.reset_index()


def report(g, s):
    rng = np.random.default_rng(20261225)
    comparisons = []
    for (ds, reg, k), z in g.groupby(["dataset", "region", "budget"]):
        assert z.groupby("group").size().eq(7 + len(METHODS)).all()
        for metric in [
            "correct",
            "f1",
            "sp",
            "scaled",
            "local_edge",
            "local_fold",
            "local_parallel",
        ]:
            v = z.pivot(index="group", columns="method", values=metric)
            if not v.notna().any().any():
                continue
            assert not v.isna().any().any(), (ds, k, metric, v)
            delta = 100 * (v.blocks.to_numpy()[:, None] - v.to_numpy())
            lo, hi = np.percentile(
                delta[rng.integers(0, len(v), (20000, len(v)))].mean(axis=1),
                [2.5, 97.5],
                axis=0,
            )
            for i, m in enumerate(v):
                if m == "blocks":
                    continue
                comparisons.append(
                    dict(
                        dataset=ds,
                        region=reg,
                        budget=k,
                        metric=metric,
                        method=m,
                        groups=len(v),
                        wins=int((delta[:, i] > 0).sum()),
                        gain=delta[:, i].mean(),
                        lo=lo[i],
                        hi=hi[i],
                    )
                )
    pd.DataFrame(comparisons).to_csv(ROOT / "differences.csv", index=False)

    def column(ds, key="correct", k=400, reg="all"):
        return (
            s[(s.dataset == ds) & (s.budget == k) & (s.region == reg)].set_index(
                "method"
            )[key]
            * 100
        )

    tables = {
        "main": [
            column("replica"),
            column("replica", "f1"),
            column("replica", "sp"),
            column("rgbd"),
            column("sixth"),
            column("replica", "correct", 800),
            column("replica", "f1", 800),
        ],
        "regions": [
            column(ds, "local_" + q)
            for ds, q in [
                ("replica", "edge"),
                ("replica", "fold"),
                ("replica", "parallel"),
                ("rgbd", "edge"),
                ("sixth", "edge"),
            ]
        ]
        + [column("shape", "correct", 200, q) for q in ["crease", "thin"]],
        "dense": [
            column("dense_replica"),
            column("dense_replica", "f1"),
            column("dense_seven"),
        ],
    }
    names = {
        "main": "Depth400 BP400 SP400 RGBD 3RScan Depth800 BP800",
        "regions": "Jump Crease Nearby RGBD 3RScan Fold Plate",
        "dense": "Depth BP Seven",
    }
    for name, cols in tables.items():
        table = pd.concat(cols, axis=1)
        table.columns = names[name].split()
        assert not table.isna().any().any()
        table.to_csv(ROOT / (name + ".csv"))
        print(name, table.round(2).to_string(), sep="\n")
    for k in (400, 800):
        z = g.query("dataset=='replica' and budget==@k")
        winners = z.loc[
            z.groupby("group")[["correct", "f1"]].idxmax().values.ravel()
        ].method.values.reshape(-1, 2)
        print(
            k, "joint wins", np.sum((winners == "blocks").all(axis=1)), winners.tolist()
        )


if __name__ == "__main__":
    report(*combine(collect()))
