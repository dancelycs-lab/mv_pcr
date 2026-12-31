"""Post-freeze mechanism and trajectory perturbation studies; no candidate updates."""

import numpy as np
import pandas as pd
from compare import manifest, inputs, evaluate, OUT
from candidate import blocks
from signed import protected, objective, fps, select
from rig import interactions, samples, rig, cloud


def ids_for(train, k, ablate):
    p, n = samples(train)
    seed = fps(p, k)
    inter = interactions(train, p, n, 150.0)
    A, s = objective(inter, len(p), 20.0, "front")
    if not ablate:
        yield "fps", seed
        yield "blocks", blocks(A, s, p, n, seed)[0]
    else:
        yield "unconstrained", select(A, s, k)[1]
        yield "no_gate", protected(A, s, p, seed)[0]
        B, sign = objective(inter, len(p), 20.0, "hits")
        yield "no_first_hit", blocks(B, sign, p, n, seed)[0]


def mechanisms():
    rows = []
    for ds, name, row in manifest("confirm"):
        if ds != "replica":
            continue
        for noise, tr, test, gt in inputs(ds, name, row):
            p, n = samples(tr)
            for method, idx in ids_for(tr, 400, True):
                result = evaluate(p[idx], n[idx], gt, test)
                rows.append(dict(scene=name, noise=noise, method=method, **result))
        print("ablation", name, flush=True)
        pd.DataFrame(rows).to_csv(OUT / "ablation.csv", index=False)


def stress():
    # Keep the same four intermediate views for the 3- and 5-view experiments.
    # Use separate interleaved half-steps for the 9-view test.
    rows = []
    for ds, name, row in manifest("dev"):
        if ds != "replica":
            continue
        gt, tr, te = rig(name)
        allcams = tr + te
        for case in ["three", "nine", "repeat", "uneven", "pose"]:
            rng = np.random.default_rng(204)
            cams = tr[::2] if case == "three" else allcams if case == "nine" else tr
            testcams = te
            if case == "nine":
                testcams = [((a[0] + b[0]) / 2, a[1]) for a, b in zip(tr[:-1], te)]
            train = [cloud(gt, c, (36, 48), 2.0, rng) for c in cams]
            test = [cloud(gt, c, (60, 80), 0.0, rng) for c in testcams]
            if case == "repeat":
                train = train + [train[0]] * 3
            if case == "uneven":
                train = [(o, x[::s], n[::s]) for (o, x, n), s in zip(train, [1, 2, 4, 2, 1])]
            if case == "pose":
                shifts = rng.normal(0.0, 5.0, size=(len(train), 3))
                train = [(o + d, x + d, n) for (o, x, n), d in zip(train, shifts)]
            p, n = samples(train)
            for m, idx in ids_for(train, 400, False):
                rows.append(
                    dict(scene=name, case=case, method=m, **evaluate(p[idx], n[idx], gt, test))
                )
        print("stress", name, flush=True)
        pd.DataFrame(rows).to_csv(OUT / "stress.csv", index=False)


if __name__ == "__main__":
    mechanisms()
    stress()
