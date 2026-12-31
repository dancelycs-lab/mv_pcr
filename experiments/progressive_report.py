"""Integrate progressive samplers with earlier frozen tables, preserving original summaries."""

import numpy as np
import pandas as pd
from progressive import DEST, ROOT, SEEDS, all_cases, CODES
from acquisition import BASE, CASES, METHODS

ORDER = METHODS[:-1] + CODES + ["blocks"]


def collect():
    frames = []
    for ds, name, _ in all_cases():
        folder = DEST / ds
        f = pd.read_csv(folder / (name + ".csv"))
        assert f.dataset.eq(ds).all() and f.scene.eq(name).all()
        keys = ["noise", "budget", "method", "seed"]
        pairs = [
            (a, k)
            for a in (
                CASES
                if ds == "stress"
                else [0, 2]
                if ds in ["replica", "shape"]
                else [0]
            )
            for k in (
                [200, 400, 800, 1600]
                if ds == "replica"
                else [200]
                if ds == "shape"
                else [400]
            )
        ]
        expected = {(a, k, m, s) for a, k in pairs for m in CODES for s in SEEDS}
        assert (
            len(f) == len(expected)
            and set(f[keys].itertuples(index=False, name=None)) == expected
        )
        for noise in f.noise.unique():
            prev = {}
            for k, rows in f[f.noise == noise].groupby("budget"):
                with np.load(folder / f"{name}_{noise}_{k}.npz") as z:
                    for r in rows.itertuples():
                        label = f"{r.method}_{r.seed}"
                        y = z[label]
                        ids = z[label + "_indices"]
                        assert (
                            len(np.unique(ids)) == k
                            and ids.min() >= 0
                            and ids.max() < r.points
                        )
                        assert (
                            y.shape == (k, 6)
                            and np.isfinite(y).all()
                            and len(np.unique(y[:, :3], axis=0)) == k
                        )
                        if label in prev:
                            np.testing.assert_array_equal(
                                ids[: len(prev[label])], prev[label]
                            )
                        prev[label] = ids
        frames.append(f)
    raw = pd.concat(frames, ignore_index=True)
    assert len(raw) == 996 and raw.correct.between(0, 1).all()
    raw.to_csv(DEST / "runs.csv", index=False)
    return raw


def run():
    t = collect()
    base = pd.read_csv(ROOT / "groups.csv")
    keys = ["dataset", "region", "budget", "method", "group"]
    sel = t[t.dataset != "stress"].copy()
    sel["region"] = sel.region.fillna("all")
    joined = pd.concat(
        [base, sel.groupby(keys)[list(base.columns[5:])].mean().reset_index()],
        ignore_index=True,
    )
    assert (
        joined.groupby(["dataset", "region", "budget", "group"])
        .size()
        .eq(len(ORDER))
        .all()
    )
    joined.to_csv(DEST / "groups.csv", index=False)
    means = joined.groupby(keys[:-1])[list(base.columns[5:])].mean().reset_index()
    means.to_csv(DEST / "summary.csv", index=False)

    def col(ds, metric="correct", k=400, reg="all"):
        z = means[
            (means.dataset == ds) & (means.budget == k) & (means.region == reg)
        ].set_index("method")
        return z.loc[ORDER, metric] * 100

    data = {
        "main": [
            col("replica"),
            col("replica", "f1"),
            col("replica", "sp"),
            col("rgbd"),
            col("sixth"),
            col("replica", "correct", 800),
            col("replica", "f1", 800),
        ],
        "regions": [
            col(ds, "local_" + q)
            for ds, q in [
                ("replica", "edge"),
                ("replica", "fold"),
                ("replica", "parallel"),
                ("rgbd", "edge"),
                ("sixth", "edge"),
            ]
        ]
        + [col("shape", "correct", 200, q) for q in ["crease", "thin"]],
        "dense": [col("dense_replica"), col("dense_replica", "f1"), col("dense_seven")],
    }
    for name, values in data.items():
        a = pd.concat(values, axis=1)
        old = pd.read_csv(ROOT / (name + ".csv"), index_col=0).loc[METHODS]
        a.columns = old.columns
        np.testing.assert_allclose(a.loc[METHODS], old, atol=1.0e-10, rtol=0)
        assert a.notna().all().all()
        a.to_csv(DEST / (name + ".csv"))
        print(name, a.loc[CODES + ["blocks"]].round(2).to_string(), sep="\n")
    a = (
        t.query("dataset=='stress'")
        .groupby(["noise", "scene", "method"])[["correct", "f1"]]
        .mean()
        .reset_index()
        .rename(columns={"noise": "case"})
    )
    st = pd.concat([pd.read_csv(BASE / "stress.csv"), a], ignore_index=True)
    assert len(st) == 330
    st.to_csv(DEST / "stress.csv", index=False)
    s = st.groupby(["case", "method"])[["correct", "f1"]].mean().unstack(0).loc[ORDER]
    s = 100 * s.reindex(columns=pd.MultiIndex.from_product([["correct", "f1"], CASES]))
    s.to_csv(DEST / "stress_summary.csv")
    print(s.loc[CODES + ["blocks"]].round(2).to_string())
    b = t.dropna(subset=["robust"])
    assert len(b) == 276
    z = (
        b.groupby(["dataset", "method", "group"])
        .robust.mean()
        .groupby(level=[0, 1])
        .mean()
        .unstack(0)
        * 100
    )
    interval = pd.concat(
        [pd.read_csv(BASE / "interval_summary.csv", index_col=0), z]
    ).loc[ORDER]
    interval.to_csv(DEST / "interval_summary.csv")
    print(interval.loc[CODES + ["blocks"]].round(2).to_string())
    print(
        means.query("method in @CODES and dataset=='replica'")[
            ["method", "budget", "correct", "f1", "scaled"]
        ].round(4)
    )
    rng = np.random.default_rng(20261225)
    records = []
    for (ds, reg, k), rows in joined.groupby(["dataset", "region", "budget"]):
        for metric in [
            "correct",
            "f1",
            "scaled",
            "sp",
            "local_edge",
            "local_fold",
            "local_parallel",
        ]:
            v = rows.pivot(index="group", columns="method", values=metric)
            if v.isna().all().all():
                continue
            assert v.notna().all().all()
            draw = rng.integers(0, len(v), size=(20000, len(v)))
            for m in CODES:
                d = 100 * (v.blocks - v[m]).to_numpy()
                lo, hi = np.percentile(d[draw].mean(axis=1), [2.5, 97.5])
                records.append(
                    dict(
                        dataset=ds,
                        region=reg,
                        budget=k,
                        metric=metric,
                        method=m,
                        groups=len(v),
                        wins=(d > 0).sum(),
                        gain=d.mean(),
                        lo=lo,
                        hi=hi,
                    )
                )
    pd.DataFrame(records).to_csv(DEST / "paired.csv", index=False)
    for k in (400, 800):
        g = joined.query("dataset=='replica' and budget==@k")
        print(
            k,
            g.loc[g.groupby("group")[["correct", "f1"]].idxmax().values.ravel()]
            .method.values.reshape(-1, 2)
            .tolist(),
        )


if __name__ == "__main__":
    run()
