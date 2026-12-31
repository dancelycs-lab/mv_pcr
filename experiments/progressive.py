"""Brandt et al. (CGF 2019) on already visible depth fragments. No reference rendering."""

import sys
import numpy as np
import pandas as pd
import open3d as o3d
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree
from recent import tasks, cases, SEEDS, ROOT
from rig import samples, interactions, cloud, rig
from compare import manifest, evaluate
from metrics import scores
from analyze import groupname
from acquisition import CASES
from transfer import transfer
from regions import measure
from intervals import test_interval

DEST = ROOT.parent / "progressive"
CODES = ["vpfs", "vpfs_r"]


def progressive(p, k, seed, weight):
    # Nonhierarchical variant. Distance at the target fragment is multiplied by its weight.
    assert len(p) >= k and len(weight) == len(p) and weight.min() > 0
    out = [int(np.random.default_rng(seed).integers(len(p)))]
    while len(out) < k:
        d, cell = cKDTree(p[out]).query(p)
        d *= weight
        radii = np.zeros(len(out))
        np.maximum.at(radii, cell, d)
        ids = np.flatnonzero(d == radii[cell])
        loc = np.full(len(out), -1)
        np.maximum.at(loc, cell[ids], ids)
        active = np.flatnonzero(radii >= 0.75 * radii.max())
        active = active[np.lexsort((-loc[active], -radii[active]))]
        cand = loc[active]
        r = radii[active]
        assert r[0] > 0
        # A candidate is rejected if any higher priority dart covers it, even a rejected dart.
        dist = cdist(p[cand], p[cand]) * weight[cand][None, :]
        lose = np.triu(dist <= r[:, None], k=1).any(axis=0)
        out.extend(cand[~lose].tolist())
    sel = np.array(out[:k])
    assert len(np.unique(sel)) == k
    return sel


def exposure(tr, p, n, r, t):
    i, _, d, _ = interactions(tr, p, n, r)
    votes = np.bincount(i[np.abs(d) <= t], minlength=len(p))
    return np.sqrt(np.maximum(1, votes))


def shifts(name):
    gt, tr, te = rig(name)
    for case in CASES:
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
        yield case, train, test, gt, [400], None, None


def run(ds, name, row):
    folder = DEST / ds
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / (name + ".csv")
    if dest.exists():
        return
    records = []
    for noise, tr, te, gt, ks, views, masks in (
        shifts(name) if ds == "stress" else tasks(ds, name, row)
    ):
        p, n = samples(tr)
        assert len(np.unique(p, axis=0)) == len(p)
        if noise == "repeat":
            tr = tr + [tr[0]] * 3
        r, t = (110, 8) if ds == "shape" else (150, 20)
        weights = exposure(tr, p, n, r, t)
        archive = {k: {} for k in ks}
        for m, w in zip(CODES, [np.ones(len(p)), weights]):
            for seed in SEEDS:
                order = progressive(p, max(ks), seed, w)
                for k in ks:
                    idx = order[:k]
                    y, b = p[idx], n[idx]
                    tag = f"{m}_{seed}"
                    archive[k][tag] = np.c_[y, b]
                    archive[k][tag + "_indices"] = idx
                    stats = dict(
                        dataset=ds,
                        scene=name,
                        group=groupname(name),
                        noise=noise,
                        method=m,
                        seed=seed,
                        budget=k,
                        points=len(p),
                    )
                    if ds == "shape":
                        rec, _ = measure(views, masks, y, b, r, t)
                        stats.update(
                            region="thin" if len(masks) == 2 else "crease",
                            correct=min(a["correct"] for a in rec),
                        )
                    else:
                        stats.update(evaluate(y, b, gt, te))
                        if ds == "replica":
                            stats["scaled"] = scores(
                                te, y, b, 150 * np.sqrt(400 / k), 20
                            )["correct"]
                            if k == 400:
                                obs = np.vstack([x for _, x, _ in te]).astype("f")
                                stats["sp"] = transfer(y, b, gt, obs)[2]
                        if k == 400 and views is not None:
                            rec, _ = measure(views, masks, y, b)
                            stats.update(
                                {"local_" + a["region"]: a["correct"] for a in rec}
                            )
                            stats["robust"] = test_interval(te, np.c_[y, b])
                    records.append(stats)
        for k, z in archive.items():
            np.savez_compressed(folder / f"{name}_{noise}_{k}.npz", **z)
    pd.DataFrame(records).to_csv(dest.with_suffix(".tmp"), index=False)
    dest.with_suffix(".tmp").replace(dest)
    print(ds, name, len(records), flush=True)


def all_cases():
    yield from cases()
    for ds, name, row in manifest("dev"):
        if ds == "replica":
            yield "stress", name, row


if __name__ == "__main__":
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    for case in list(all_cases())[int(sys.argv[1]) :: int(sys.argv[2])]:
        run(*case)
