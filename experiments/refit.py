"""Transfer a shared, optional normal refit. Keep matched XYZ baselines unchanged."""

from time import perf_counter
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from normal_study import normal_consensus
from fast import fast
from rig import samples
from compare import evaluate, manifest, inputs, OUT
from compare import EXT
from analyze import groupname


def main():
    orig = pd.read_csv(OUT / "all_cases.csv").query("split=='confirm' and budget==400")
    rows = []
    for ds, name, row in manifest("confirm"):
        for noise, tr, test, gt in inputs(ds, name, row):
            t = perf_counter()
            # Keep the candidate mask fixed even for missing normal estimates.
            fit = normal_consensus(tr, 150.0, 20.0)
            train = [
                (o, x, np.where((np.linalg.norm(raw, axis=1) > 0.99)[:, None], corrected, raw))
                for (o, x, raw), (_, _, corrected) in zip(tr, fit)
            ]
            pre = perf_counter() - t
            p, n = samples(train)
            np.testing.assert_array_equal(p, samples(tr)[0])
            tree = cKDTree(p)
            data = {}
            with np.load(OUT / "confirm/400/public" / f"{name}_{noise}.npz") as saved:
                for m in saved.files:
                    y = saved[m][:, :3]
                    data[m] = np.c_[y, n[tree.query(y)[1]]]
            y, b, stats = fast(train, 400)
            data["blocks"] = np.c_[y, b]
            for m, arr in data.items():
                ev = evaluate(arr[:, :3], arr[:, 3:], gt, test)
                base = orig[(orig.scene == name) & (orig.noise == noise) & (orig.method == m)].iloc[
                    0
                ]
                rows.append(
                    dict(
                        dataset=ds,
                        scene=name,
                        group=groupname(name),
                        noise=noise,
                        method=m,
                        pre_sec=pre,
                        d_depth=ev["correct"] - base.correct,
                        d_f1=ev.get("f1", np.nan) - base.f1,
                        **ev,
                    )
                )
            np.savez_compressed(EXT / f"refit_{name}_{noise}.npz", **data)
        print(ds, name, flush=True)
        pd.DataFrame(rows).to_csv(EXT / "refit.csv", index=False)
    df = pd.DataFrame(rows)
    assert len(df) == 322
    s = (
        df.groupby(["dataset", "method", "group"])[["correct", "f1", "d_depth", "d_f1", "pre_sec"]]
        .mean()
        .groupby(level=[0, 1])
        .mean()
    )
    s.to_csv(EXT / "refit_summary.csv")
    print(s.round(5).to_string())


if __name__ == "__main__":
    main()
