"""Acquisition stress on the original development trajectories with shared distinct sites."""

import numpy as np
import pandas as pd
from compare import manifest, evaluate, OUT
from rig import rig, cloud, samples, interactions
from recent import SEEDS, prepare, sample
from public import PUBLIC, infer
from signed import objective, fps
from candidate import blocks

BASE = OUT.parent / "audit"
CASES = ("three", "nine", "repeat", "uneven", "pose")
METHODS = PUBLIC + ["flash", "mfcm_u", "blocks"]


def stress():
    folder = BASE / "acquisition"
    folder.mkdir(parents=True, exist_ok=True)
    for ds, name, row in manifest("dev"):
        if ds != "replica":
            continue
        gt, tr, te = rig(name)
        for case in CASES:
            dest = folder / f"{name}_{case}.csv"
            if dest.exists():
                continue
            rng = np.random.default_rng(204)
            cams = tr[::2] if case == "three" else tr + te if case == "nine" else tr
            testcams = (
                te
                if case != "nine"
                else [((a[0] + b[0]) / 2, a[1]) for a, b in zip(tr[:-1], te)]
            )
            train = [cloud(gt, c, (36, 48), 2.0, rng) for c in cams]
            test = [cloud(gt, c, (60, 80), 0.0, rng) for c in testcams]
            if case == "uneven":
                train = [
                    (o, x[::s], b[::s]) for (o, x, b), s in zip(train, [1, 2, 4, 2, 1])
                ]
            if case == "pose":
                train = [
                    (o + d, x + d, b)
                    for (o, x, b), d in zip(
                        train, rng.normal(0.0, 5.0, size=(len(train), 3))
                    )
                ]
            p, n = samples(train)
            assert len(np.unique(p, axis=0)) == len(p)
            # The repeated frame weights rays only. Duplicated sites would change the usable budget.
            if case == "repeat":
                train = train + [train[0]] * 3
            records = []
            arrays = {}

            def add(m, y, b, seed=0):
                assert (
                    np.isfinite(y).all() and len(y) == len(np.unique(y, axis=0)) == 400
                ), (name, case, m)
                arrays[f"{m}_{seed}"] = np.c_[y, b]
                records.append(
                    dict(
                        scene=name,
                        case=case,
                        method=m,
                        seed=seed,
                        points=len(p),
                        **evaluate(y, b, gt, test),
                    )
                )

            for m in PUBLIC:
                add(m, *infer(m, p, n, 400)[:2])
            dist = prepare(p)
            for seed in SEEDS:
                for m, i in sample(p, 400, dist, seed):
                    add(m, p[i], n[i], seed)
            A, s = objective(interactions(train, p, n, 150.0), len(p), 20.0, "front")
            i = blocks(A, s, p, n, fps(p, 400))[0]
            add("blocks", p[i], n[i])
            np.savez_compressed(dest.with_suffix(".npz"), **arrays)
            pd.DataFrame(records).to_csv(dest, index=False)
            print(name, case, flush=True)
    a = pd.concat(
        [pd.read_csv(path) for path in sorted(folder.glob("*.csv"))], ignore_index=True
    )
    k = ["case", "scene", "method"]
    assert len(a) == 390 and not a.duplicated(k + ["seed"]).any()
    assert (
        a.groupby(k)
        .size()
        .reset_index(name="n")
        .eval('n == 1 + 2 * (method in ["flash","mfcm_u"])', engine="python")
        .all()
    )
    t = a.groupby(k)[["correct", "f1"]].mean()
    old = pd.read_csv(OUT / "stress.csv").set_index(k)[["correct", "f1"]]
    d = (t.loc[old.index] - old).abs().groupby(level=[0, 2]).max()
    assert d.drop("repeat").max().max() < 1e-10
    d.to_csv(BASE / "stress_replay.csv")
    t.to_csv(BASE / "stress.csv")
    summary = t.groupby(level=[0, 2]).mean().unstack(0).loc[METHODS]
    assert len(t) == 270
    summary = (
        summary.reindex(columns=pd.MultiIndex.from_product([["correct", "f1"], CASES]))
        * 100
    )
    summary.to_csv(BASE / "stress_summary.csv")
    print(summary.round(2).to_string())


if __name__ == "__main__":
    stress()
