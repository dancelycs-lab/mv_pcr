"""Paired summaries. Raw conditions stay in the long table, including losses."""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from compare import OUT, manifest
from public import PUBLIC


def groupname(name):
    return "frl_apartment" if name.startswith("frl_") else name


def check(split, budget):
    root = OUT / split / str(budget)
    allrows = []
    for ds, scene, _ in manifest(split):
        if budget == 800 and ds != "replica":
            continue
        tables = []
        for sub, expected in [("public", PUBLIC), ("blocks", ["blocks"])]:
            t = pd.read_csv(root / sub / (scene + ".csv"))
            assert set(t.scene) == {scene} and set(t.method) == set(expected)
            assert set(t.noise) == ({0, 2} if ds == "replica" else {0})
            assert len(t) == len(set(t.noise)) * len(expected)
            assert (t.budget == budget).all() and (t.dataset == ds).all()
            assert np.allclose(t[["correct", "early", "late", "miss"]].sum(axis=1), 1.0)
            if ds == "replica":
                np.testing.assert_allclose(
                    t.f1, 2 * t.precision * t.recall / (t.precision + t.recall)
                )
            tables.append(t)
        t = pd.concat(tables, ignore_index=True)
        for noise, g in t.groupby("noise"):
            assert len(g) == len(PUBLIC) + 1 and g.points.nunique() == 1
            stored = {}
            for sub in ["public", "blocks"]:
                with np.load(root / sub / f"{scene}_{noise}.npz") as archive:
                    for m in archive.files:
                        x = archive[m]
                        assert x.shape == (budget, 6) and np.isfinite(x).all()
                        np.testing.assert_allclose(np.linalg.norm(x[:, 3:], axis=1), 1.0, atol=1e-6)
                        stored[m] = x[:, :3]
                        t.loc[(t.noise == noise) & (t.method == m), "distinct"] = len(
                            np.unique(x[:, :3], axis=0)
                        )
            assert set(stored) == set(PUBLIC + ["blocks"])
            ref = g[g.method == "blocks"].iloc[0]
            assert ref.end_count >= ref.start_count and ref.train_witness >= ref.seed_witness
            for m in ["fps", "blocks"]:
                x = stored[m]
                assert cKDTree(x).query(x, k=2)[0][:, 1].min() >= ref.delta - 1.0e-6
        allrows.append(t.assign(split=split, group=groupname(scene)))
    return pd.concat(allrows, ignore_index=True)


def main():
    t = pd.concat(
        [check("dev", 400), check("confirm", 400), check("confirm", 800)], ignore_index=True
    )
    print("audited", len(t), "rows, min distinct", t.distinct.min())
    t.to_csv(OUT / "all_cases.csv", index=False)
    metrics = ["correct", "early", "worst", "mean_mm", "p95_mm", "f1", "recall", "precision", "sec"]
    columns = ["split", "dataset", "budget"]
    groups = t.groupby(columns + ["method", "group"])[metrics].mean().reset_index()
    groups.to_csv(OUT / "groups.csv", index=False)
    summary = groups.groupby(columns + ["method"])[metrics].mean().reset_index()
    summary.to_csv(OUT / "summary.csv", index=False)
    rows = []

    def contrast(z, metric, split, ds, k):
        z = z.pivot(index="group", columns="method", values=metric)
        n = len(z)
        assert not z.isna().any().any()
        take = np.random.default_rng(4031).integers(n, size=(20000, n))
        for m in PUBLIC:
            d = (z.blocks - z[m]).to_numpy() * 100
            low, high = np.quantile(d[take].mean(axis=1), [0.025, 0.975])
            rows.append(
                dict(
                    split=split,
                    dataset=ds,
                    budget=k,
                    metric=metric,
                    control=m,
                    groups=n,
                    gain_pp=d.mean(),
                    l95=low,
                    u95=high,
                    wins=sum(d > 0),
                    ties=sum(d == 0),
                    minimum=d.min(),
                    min_leave_one_out=(d.sum() - d.max()) / (n - 1),
                )
            )

    for (split, ds, k), z in groups.groupby(columns):
        contrast(z, "correct", split, ds, k)
        if ds == "replica":
            contrast(z, "f1", split, ds, k)
    poisson = pd.read_csv(OUT / "poisson.csv")
    assert len(poisson) == 168
    po = (
        poisson.assign(group=poisson.scene.map(groupname))
        .groupby(["group", "method"])[["precision", "recall", "f1"]]
        .mean()
        .reset_index()
    )
    po.groupby("method")[["precision", "recall", "f1"]].mean().to_csv(OUT / "poisson_summary.csv")
    contrast(po.rename(columns={"f1": "poisson_f1"}), "poisson_f1", "confirm", "replica", 400)
    contrasts = pd.DataFrame(rows)
    contrasts.to_csv(OUT / "contrasts.csv", index=False)
    print(contrasts.query("split=='confirm' and control=='fps'").round(3).to_string(index=False))
    print(
        summary.query("split=='confirm' and method in ('fps','blocks')")[
            ["method", "dataset", "budget", "correct", "f1", "mean_mm", "sec"]
        ].round(4)
    )
    print(
        contrasts.query("split=='confirm' and budget==400")
        .groupby(["dataset", "metric"])
        .gain_pp.min()
    )
    if (OUT / "ablation.csv").exists():
        b = pd.read_csv(OUT / "ablation.csv")
        if len(b) == 72:
            h = pd.concat(
                [
                    b,
                    t.query(
                        "split=='confirm' and budget==400 and dataset=='replica' and method in ['fps','blocks']"
                    ),
                ]
            )
            a = (
                h.assign(group=h.scene.map(groupname))
                .groupby(["group", "method"])[["correct", "f1", "early", "mean_mm"]]
                .mean()
                .groupby(level=1)
                .mean()
            )
            print(a.round(5))
            a.to_csv(OUT / "ablation_summary.csv")
    if (OUT / "stress.csv").exists():
        z = pd.read_csv(OUT / "stress.csv")
        if len(z) == 60:
            a = z.groupby(["case", "method"])[["correct", "f1", "early", "mean_mm"]].mean()
            print(a.round(4))
            a.to_csv(OUT / "stress_summary.csv")


if __name__ == "__main__":
    main()
