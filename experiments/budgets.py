"""Evaluate the additional budgets and assemble the four-budget comparison."""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from analyze import groupname
from compare import manifest, OUT
from public import PUBLIC
from compare import EXT

BUDGETS = (200, 400, 800, 1600)


def collect():
    rows = []
    for k in BUDGETS:
        root = (OUT if k in (400, 800) else EXT) / "confirm" / str(k)
        for ds, name, _ in manifest("confirm"):
            if ds != "replica":
                continue
            for sub, methods in [("public", PUBLIC), ("blocks", ["blocks"])]:
                d = pd.read_csv(root / sub / (name + ".csv"))
                assert (d.budget == k).all() and (d.scene == name).all() and (d.dataset == ds).all()
                assert set(d.noise) == {0, 2} and len(d) == 2 * len(methods)
                np.testing.assert_allclose(
                    d[["correct", "early", "late", "miss"]].to_numpy().sum(1), 1
                )
                np.testing.assert_allclose(
                    d.f1, 2 * d.precision * d.recall / (d.precision + d.recall)
                )
                for noise, g in d.groupby("noise"):
                    assert set(g.method) == set(methods)
                    with np.load(root / sub / f"{name}_{noise}.npz") as store:
                        assert set(store.files) == set(methods)
                        for m in methods:
                            a = store[m]
                            assert a.shape == (k, 6) and np.isfinite(a).all()
                            np.testing.assert_allclose(
                                np.linalg.norm(a[:, 3:], axis=1), 1, atol=1e-6
                            )
                            d.loc[(d.noise == noise) & (d.method == m), "distinct"] = len(
                                np.unique(a[:, :3], axis=0)
                            )
                            if m == "blocks":
                                b = g.iloc[0]
                                assert (
                                    b.end_count >= b.start_count
                                    and b.train_witness >= b.seed_witness
                                )
                                x = a[:, :3]
                                assert cKDTree(x).query(x, k=2)[0][:, 1].min() >= b.delta - 1e-6
                rows.append(d.assign(group=groupname(name)))
    d = pd.concat(rows, ignore_index=True)
    assert len(d) == 672 and not d.duplicated(["budget", "scene", "noise", "method"]).any()
    assert (d.groupby(["budget", "scene", "noise"]).points.nunique() == 1).all()
    assert d.group.nunique() == 7 and d.scene.nunique() == 12
    assert (d.distinct == d.budget).all()
    d.to_csv(EXT / "budgets.csv", index=False)
    return d

if __name__ == "__main__":
    import compare
    compare.OUT = EXT
    replica = [n for ds, n, row in manifest("confirm") if ds == "replica"]
    for mode in ("public", "blocks"):
        for k in (200, 1600):
            compare.run("confirm", k, mode, replica)
    collect()
