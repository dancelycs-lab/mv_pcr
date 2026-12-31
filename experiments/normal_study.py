"""Test whether cross-crease normals explain the failure on sharply folded sheets."""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from regions import measure
from compare import EXT
from rig import samples, cloud, rig, interactions
from signed import fps, objective
from candidate import blocks
from public import infer, PUBLIC


def normal_consensus(train, r, t):
    p, n = samples(train)
    cat = cKDTree(p)
    result = []
    for o, x, b in train:
        d, idx = cat.query(x, k=64)
        corrected = []
        for j, near in enumerate(idx):
            near = near[d[j] <= 1.5 * r]
            orig = b[j]
            if np.linalg.norm(orig) <= 0.99 or len(near) < 6:
                corrected.append(orig)
                continue
            q = p[near] - x[j]
            directions = n[near]
            residual = q @ directions.T
            v = np.maximum(1 - (residual / t) ** 2, 0.0)
            v[:, (np.abs((directions * q).sum(1)) > t)] = 0
            col = v.sum(0).argmax()
            w = v[:, col]
            if w.sum() < 5:
                corrected.append(orig)
                continue
            _, axes = np.linalg.eigh(q.T @ (w[:, None] * q))
            a = axes[:, 0]
            corrected.append(-a if a @ (x[j] - o) > 0 else a)
        result.append((o, x, np.stack(corrected)))
    return result


def main():
    rows = []
    for name in [
        "fold45",
        "fold90",
        "fold120",
        "plate20",
        "plate40",
        "plate80",
    ]:
        gt, tr, te = rig(name)
        views = [cloud(gt, c, (120, 160), 0.0, np.random.default_rng(1)) for c in te]
        q = np.vstack([x for o, x, b in views])
        plate = name.startswith("plate")
        if plate:
            side = int(name[5:]) / 2
            masks = {"face1": abs(q[:, 1] - side) < 0.1, "face2": abs(q[:, 1] + side) < 0.1}
        else:
            masks = {"crease": np.hypot(q[:, 0], q[:, 1]) <= 50}
        for noise in [0, 2]:
            rng = np.random.default_rng(204)
            orig = [cloud(gt, c, (36, 48), noise, rng) for c in tr]
            fitted = normal_consensus(orig, 110, 8)
            np.testing.assert_array_equal(samples(orig)[0], samples(fitted)[0])
            for condition, train in [("original", orig), ("refit", fitted)]:
                p, n = samples(train)
                if plate:
                    angle = np.nan  # Crease-normal error is undefined on a flat plate.
                else:
                    a = np.deg2rad(int(name[4:]) / 2)
                    truth = np.c_[
                        -np.sign(p[:, 0]) * np.sin(a), np.full(len(p), -np.cos(a)), np.zeros(len(p))
                    ]
                    err = np.rad2deg(np.arccos(np.clip(abs((truth * n).sum(1)), 0, 1)))
                    angle = err[np.hypot(p[:, 0], p[:, 1]) <= 60].mean()
                for mode in PUBLIC + ["blocks"]:
                    if mode == "blocks":
                        A, s = objective(interactions(train, p, n, 110.0), len(p), 8.0, "front")
                        idx, _ = blocks(A, s, p, n, fps(p, 200), 110.0, 8.0)
                        y, b = p[idx], n[idx]
                    else:
                        y, b, _, _ = infer(mode, p, n, 200)
                    reg, err = measure(views, masks, y, b, 110, 8)
                    rows.append(
                        dict(
                            scene=name,
                            noise=noise,
                            condition=condition,
                            method=mode,
                            normal_error=angle,
                            correct=min(h["correct"] for h in reg),
                            global_correct=(abs(err) <= 8).mean(),
                            early=max(h["early"] for h in reg),
                        )
                    )
        print(name, flush=True)
        pd.DataFrame(rows).to_csv(EXT / "normal_study.csv", index=False)
    z = pd.DataFrame(rows)
    assert len(z) == 6 * 2 * 2 * (len(PUBLIC) + 1)
    s = z.groupby(["scene", "condition", "method"])[
        ["correct", "normal_error", "global_correct"]
    ].mean()
    s.to_csv(EXT / "normal_summary.csv")
    print(s.reset_index().query("method=='blocks'").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
