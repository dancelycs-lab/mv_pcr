"""Audit saved inputs, visibility, spacing and a continuum of evaluation radii."""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from compare import OUT, manifest, inputs
from rig import samples, interactions
from signed import fps
from analyze import groupname


def check():
    table = pd.read_csv(OUT / "all_cases.csv")
    records = []
    for split in ["dev", "confirm"]:
        for ds, name, row in manifest(split):
            for noise, tr, te, gt in inputs(ds, name, row):
                x, n = samples(tr)
                source = cKDTree(x)
                mask = table[
                    (table.split == split) & (table.scene == name) & (table.noise == noise)
                ]
                for k, b in mask.groupby("budget"):
                    root = OUT / split / str(k)
                    trial = b.query("method=='blocks'").iloc[0]
                    paths = [root / z / f"{name}_{noise}.npz" for z in ["public", "blocks"]]
                    methods = {}
                    for path in paths:
                        with np.load(path) as archive:
                            for method in archive.files:
                                methods[method] = archive[method]
                    np.testing.assert_allclose(methods["fps"][:, :3], x[fps(x, k)], atol=1e-8)
                    for method, arr in methods.items():
                        y, m = arr[:, :3], arr[:, 3:]
                        d, idx = source.query(y)
                        if method not in ["wpd", "wlop"]:
                            assert d.max() < 1.0e-5
                        np.testing.assert_allclose(m, n[idx], atol=1e-6)
                        dest = cKDTree(y)
                        rho = dest.query(x)[0].max()
                        delta = dest.query(y, k=2)[0][:, 1].min()
                        if method in ["fps", "blocks"]:
                            assert rho <= trial.rho + 1e-6 and delta >= trial.delta - 1e-6
                            _, col, dist, num = interactions(tr, y, m, 150.0)
                            nearest = np.full(num, np.inf)
                            np.minimum.at(nearest, col, dist)
                            target = trial.start_count if method == "fps" else trial.end_count
                            assert (abs(nearest) <= 20).sum() == target
                        # For all common radii in [120,180] and all errors in [-5,5] mm,
                        # the first hit must remain inside the intersection of success bands.
                        depths = []
                        for radius in [120.0, 150.0, 180.0]:
                            _, col, dist, num = interactions(te, y, m, radius)
                            nearest = np.full(num, np.inf)
                            np.minimum.at(nearest, col, dist)
                            depths.append(nearest)
                        small, mid, large = depths
                        assert (small >= mid - 1e-6).all() and (mid >= large - 1e-6).all()
                        np.testing.assert_allclose(
                            (abs(mid) <= 20).mean(),
                            b[b.method == method].correct.iloc[0],
                            atol=1e-8,
                        )
                        records.append(
                            dict(
                                split=split,
                                dataset=ds,
                                scene=name,
                                group=groupname(name),
                                budget=k,
                                noise=noise,
                                method=method,
                                rho=rho,
                                delta=delta,
                                robust=((small <= 15) & (large >= -15)).mean(),
                                small=(abs(small) <= 20).mean(),
                                large=(abs(large) <= 20).mean(),
                            )
                        )
            print(split, name, flush=True)
    d = pd.DataFrame(records)
    assert len(d) == len(table)
    d.to_csv(OUT / "verified.csv", index=False)
    v = d.groupby(["split", "dataset", "budget", "method", "group"])[
        ["small", "large", "robust", "rho", "delta"]
    ].mean()
    s = v.groupby(level=[0, 1, 2, 3]).mean().reset_index()
    s.to_csv(OUT / "robust_summary.csv", index=False)
    print(
        s.query("split=='confirm' and method in ['fps','blocks']").round(4).to_string(index=False)
    )


if __name__ == "__main__":
    check()
