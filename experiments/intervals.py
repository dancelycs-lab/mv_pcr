"""Held-out first-hit stability for all nine selections at a common budget."""

import numpy as np
import pandas as pd
from compare import manifest, inputs, OUT
from acquisition import BASE, METHODS
from analyze import groupname
from recent import SEEDS, ROOT
from rig import interactions


def test_interval(test, arr):
    ends = []
    for r in (120, 180):
        _, j, x, n = interactions(test, arr[:, :3], arr[:, 3:], r)
        v = np.full(n, np.inf)
        np.minimum.at(v, j, x)
        ends.append(v)
    lo, hi = ends
    assert (lo >= hi - 1e-6).all()
    return ((lo <= 15) & (hi >= -15)).mean()


def run():
    BASE.mkdir(parents=True, exist_ok=True)
    frames = []
    for ds, name, row in manifest("confirm"):
        for noise, _, te, _ in inputs(ds, name, row):
            with np.load(ROOT / ds / f"{name}_{noise}_400.npz") as z:
                for m in ["flash", "mfcm_u"]:
                    for seed in SEEDS:
                        frames.append(
                            dict(
                                dataset=ds,
                                scene=name,
                                group=groupname(name),
                                noise=noise,
                                method=m,
                                seed=seed,
                                robust=test_interval(te, z[f"{m}_{seed}"]),
                            )
                        )
    old = pd.read_csv(OUT / "verified.csv").query("split=='confirm' and budget==400")
    raw = pd.concat([old.assign(seed=0), pd.DataFrame(frames)], ignore_index=True)[
        ["dataset", "scene", "group", "noise", "method", "seed", "robust"]
    ]
    assert len(raw) == 46 * 13
    raw.to_csv(BASE / "intervals.csv", index=False)
    g = raw.groupby(["dataset", "method", "group"]).robust.mean()
    s = (
        g.groupby(level=[0, 1])
        .mean()
        .unstack(0)
        .loc[METHODS, ["replica", "rgbd", "sixth"]]
        * 100
    )
    s.to_csv(BASE / "interval_summary.csv")
    print(s.round(2).to_string())


if __name__ == "__main__":
    run()
