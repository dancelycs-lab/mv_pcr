"""Coverage and separation from actual selections, plus matched-bound counterfactuals."""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from compare import OUT, manifest, inputs
from acquisition import BASE
from progressive_report import ORDER
from progressive import ROOT, DEST, CODES, SEEDS
from analyze import groupname
from rig import samples


def bounds():
    for split, size in [("dev", 6), ("confirm", 12)]:
        folder = DEST / ("bounds_" + split)
        a = pd.concat([pd.read_csv(f) for f in sorted(folder.glob("*.csv"))])
        assert (
            len(a) == size * 8 and not a.duplicated(["scene", "noise", "method"]).any()
        )
        table = a.set_index(["scene", "noise", "method"]).unstack("method")
        for m in ("fps_default", "projected"):
            assert (table.rho[m] <= table.limit[m] + 1e-7).all()
            assert (table.delta[m] >= table.sep[m] - 1e-7).all()
        for k in ["limit", "sep"]:
            assert np.allclose(table[k].fps_shared, table[k].wse_shared)
        for metric in ["train_hits", "surface"]:
            assert (table[metric].projected >= table[metric].fps_default).all()
        g = a.groupby(["group", "method"]).mean(numeric_only=True).drop(columns="noise")
        g.to_csv(DEST / f"{split}_bounds_groups.csv")
        out = g.groupby(level="method").mean()
        out[["correct", "f1"]] *= 100
        out.to_csv(DEST / f"{split}_bounds.csv")
        print(
            split,
            out[["correct", "f1", "rho", "delta", "changed"]].round(3).to_string(),
        )
        if split == "confirm":
            prev = pd.read_csv(BASE / "seed_summary.csv", index_col=0)
            for m, k in [("fps_default", "blocks"), ("wse_shared", "wse_refined")]:
                cols = ["correct", "f1", "rho", "delta"]
                np.testing.assert_allclose(
                    out.loc[m, cols], prev.loc[k, cols], rtol=0, atol=1.0e-9
                )


def geometry():
    old = pd.read_csv(OUT / "verified.csv").query(
        "split=='confirm' and dataset=='replica' and budget==400"
    )
    fields = ["scene", "group", "noise", "method", "rho", "delta"]
    rec = []
    for ds, name, row in manifest("confirm"):
        if ds != "replica":
            continue
        for noise, tr, _, _ in inputs(ds, name, row):
            p, n = samples(tr)
            for folder, methods in [(ROOT, ["flash", "mfcm_u"]), (DEST, CODES)]:
                with np.load(folder / ds / f"{name}_{noise}_400.npz") as z:
                    for m in methods:
                        for seed in SEEDS:
                            tag = f"{m}_{seed}"
                            arr = z[tag]
                            ids = z[tag + "_indices"]
                            np.testing.assert_array_equal(np.c_[p[ids], n[ids]], arr)
                            y = arr[:, :3]
                            tree = cKDTree(y)
                            rec.append(
                                dict(
                                    scene=name,
                                    group=groupname(name),
                                    noise=noise,
                                    method=m,
                                    seed=seed,
                                    rho=tree.query(p)[0].max(),
                                    delta=tree.query(y, k=2)[0][:, 1].min(),
                                )
                            )
    a = pd.concat([old[fields].assign(seed=0), pd.DataFrame(rec)], ignore_index=True)
    assert len(a) == 24 * (7 + 4 * 3)
    a.to_csv(DEST / "geometry.csv", index=False)
    g = (
        a.groupby(["group", "method"])[["rho", "delta"]]
        .mean()
        .groupby(level="method")
        .mean()
        .loc[ORDER]
    )
    print(g.round(2))
    g.to_csv(DEST / "geometry_summary.csv")
    main = pd.read_csv(DEST / "main.csv", index_col=0)
    g = main.join(g)[
        [
            "Depth400",
            "BP400",
            "SP400",
            "rho",
            "delta",
            "RGBD",
            "3RScan",
            "Depth800",
            "BP800",
        ]
    ]
    g.to_csv(DEST / "main_geometry.csv")


if __name__ == "__main__":
    bounds()
    geometry()
