"""Sensitivity to optimization thresholds while fixing the evaluation protocol."""

import pandas as pd
from rig import samples
from candidate import blocks
from fast import incidence_fast
from signed import fps
from compare import manifest, evaluate, inputs, OUT
from compare import EXT


def main():
    rows = []
    for ds, name, row in manifest("dev"):
        if ds != "replica":
            continue
        for noise, tr, test, gt in inputs(ds, name, row):
            if noise != 2:
                continue
            p, n = samples(tr)
            seed = fps(p, 400)
            for r, t in [
                (100, 20),
                (125, 20),
                (150, 20),
                (175, 20),
                (200, 20),
                (150, 10),
                (150, 15),
                (150, 25),
                (150, 30),
            ]:
                A, s = incidence_fast(tr, p, n, r, t)
                idx, meta = blocks(A, s, p, n, seed, r, t)
                q = evaluate(p[idx], n[idx], gt, test, 150, 20)
                rows.append(dict(scene=name, train_r=r, train_t=t, **q))
        print(name, flush=True)
        pd.DataFrame(rows).to_csv(EXT / "sensitivity.csv", index=False)
    df = pd.DataFrame(rows)
    old = (
        pd.read_csv(OUT / "all_cases.csv")
        .query("split=='dev' and dataset=='replica' and method=='blocks' and noise==2")
        .set_index("scene")
    )
    for metric in ["correct", "f1"]:
        assert (
            df.query("train_r==150 and train_t==20").set_index("scene")[metric] - old[metric]
        ).abs().max() < 1e-6
    g = df.groupby(["train_r", "train_t"])[["correct", "early", "f1", "mean_mm"]].mean()
    print(g.round(4))
    g.to_csv(EXT / "sensitivity_summary.csv")


if __name__ == "__main__":
    main()
