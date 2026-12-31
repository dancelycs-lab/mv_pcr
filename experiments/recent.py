"""Independent, single-stage reproductions of two 2026 samplers on frozen inputs."""

import sys
from pathlib import Path
import numpy as np
import open3d as o3d
import pandas as pd
from compare import manifest, inputs, evaluate
from metrics import scores
from rig import rig, cloud, samples
from signed import fps
from analyze import groupname
from regions import reference, real_masks, measure
from transfer import transfer

ROOT = Path(__file__).resolve().parents[1] / "results/2026"
SEEDS = (1701, 1702, 1703)
METHODS = ("flash", "mfcm_u")


def memberships(x):
    # Cao et al., Eqs. 4, 5, 7, 15 and 16. Input coordinates in mm.
    span = np.ptp(x)
    if span == 0:
        return np.ones(len(x))
    spread = np.diff(np.quantile(x, [0.25, 0.75]))[0]
    c = 2 + int(np.ceil(np.log2(max(1.0, spread / 2.0))))
    t = (x - x.mean()) / x.std()
    m = 1 + (np.mean(t**3) ** 2 + 1) / (np.log2(c) * np.mean(t**4))
    x = (x - x.min()) / span
    centers = np.quantile(x, (np.arange(c) + 0.5) / c)

    def update(z):
        d = np.abs(x[:, None] - z).clip(min=np.finfo(float).eps)
        logp = np.log(d) * (-2 / (m - 1))
        u = np.exp(logp - logp.max(1, keepdims=True))
        return u / u.sum(1, keepdims=True)

    for _ in range(100):
        w = update(centers) ** m
        z = (x @ w) / w.sum(0)
        if np.max(abs(z - centers)) <= 1.0e-5:
            centers = z
            break
        centers = z
    return update(centers).max(1)


def prepare(p):
    weight = np.prod([memberships(x) for x in p.astype(float).T], axis=0)
    order = np.argsort(-weight, kind="stable")
    cdf = np.cumsum(weight[order])
    return order, cdf / cdf[-1]


def sample(p, k, dist, seed):
    # Fu et al., Alg. 1 lines 2-6, p=0.5. The completion pool is the full complement.
    rng = np.random.default_rng(seed)
    pool = rng.choice(len(p), len(p) // 2, replace=False)
    start = pool[fps(p[pool], k // 2)]
    tail = rng.choice(
        np.setdiff1d(np.arange(len(p)), start), k - len(start), replace=False
    )
    yield "flash", np.r_[start, tail]
    order, cdf = dist
    rng = np.random.default_rng(seed)

    def draws():
        return order[np.searchsorted(cdf, rng.random(k))]

    seq = draws()
    while True:
        _, first = np.unique(seq, return_index=True)
        if len(first) >= k:
            break
        seq = np.r_[seq, draws()]
    yield "mfcm_u", seq[np.sort(first)[:k]]


def tasks(ds, name, row):
    if ds == "shape":
        gt, tr, te = rig(name)
        views = [cloud(gt, c, (120, 160), 0.0, np.random.default_rng(1)) for c in te]
        q = np.vstack([x for _, x, _ in views])
        if name.startswith("plate"):
            masks = {i: abs(q[:, 1] - i * int(name[5:]) / 2) < 0.1 for i in (-1, 1)}
        else:
            masks = {"crease": np.hypot(q[:, 0], q[:, 1]) <= 50}
        for noise in [0, 2]:
            rng = np.random.default_rng(204)
            yield (
                noise,
                [cloud(gt, c, (36, 48), noise, rng) for c in tr],
                views,
                None,
                [200],
                views,
                masks,
            )
    elif ds.startswith("dense"):
        from dense import recording, render
        from dense import compress

        rep = ds == "dense_replica"
        for level, tr, te, gt in render(name) if rep else recording(name):
            if level == (12 if rep else 1):
                yield 0, compress(tr)[1], te, gt, [400], None, None
    else:
        if ds == "replica":
            truth, _, cams = rig(name)
            res = [reference(truth, c) for c in cams]
            views = [a[0] for a in res]
            masks = {key: np.concatenate([a[1][key] for a in res]) for key in res[0][1]}
            del truth
        else:
            masks = real_masks(row)
        for noise, tr, te, gt in inputs(ds, name, row):
            yield (
                noise,
                tr,
                te,
                gt,
                [200, 400, 800, 1600] if ds == "replica" else [400],
                views if ds == "replica" else te,
                masks,
            )


def run(ds, name, row):
    folder = ROOT / ds
    folder.mkdir(exist_ok=True, parents=True)
    dest = folder / (name + ".csv")
    if dest.exists():
        return
    rows = []
    for noise, tr, te, gt, ks, views, masks in tasks(ds, name, row):
        p, n = samples(tr)
        dist = prepare(p)
        for k in ks:
            cache = {}
            for seed in SEEDS:
                for method, idx in sample(p, k, dist, seed):
                    y, b = p[idx], n[idx]
                    unique = len(np.unique(idx))
                    assert len(y) == k and unique == k
                    tag = f"{method}_{seed}"
                    cache[tag] = np.column_stack((y, b))
                    cache[tag + "_indices"] = idx
                    a = dict(
                        dataset=ds,
                        scene=name,
                        group=groupname(name),
                        noise=noise,
                        budget=k,
                        seed=seed,
                        method=method,
                        points=len(p),
                        unique=unique,
                    )
                    if ds == "shape":
                        rec, _ = measure(views, masks, y, b, 110, 8)
                        a.update(
                            region="thin" if len(masks) == 2 else "crease",
                            correct=min(s["correct"] for s in rec),
                        )
                    else:
                        a.update(evaluate(y, b, gt, te))
                        if ds == "replica":
                            a["scaled"] = scores(te, y, b, 150 * np.sqrt(400 / k), 20)[
                                "correct"
                            ]
                            if k == 400:
                                obs = np.vstack([x for _, x, _ in te]).astype("f")
                                a["sp"] = transfer(y, b, gt, obs)[2]
                        if k == 400 and views is not None:
                            rec, _ = measure(views, masks, y, b)
                            a.update(
                                {"local_" + s["region"]: s["correct"] for s in rec}
                            )
                    rows.append(a)
            np.savez_compressed(folder / f"{name}_{noise}_{k}.npz", **cache)
    pd.DataFrame(rows).to_csv(dest.with_suffix(".tmp"), index=False)
    dest.with_suffix(".tmp").replace(dest)
    print(ds, name, len(rows), flush=True)


def cases():
    yield from manifest("confirm")
    for name in ["plate20", "plate40", "plate80", "fold45", "fold90", "fold120"]:
        yield "shape", name, None
    for ds, names in [
        ("dense_replica", ["room_1", "office_0", "room_2"]),
        ("dense_seven", ["office", "pumpkin", "redkitchen"]),
    ]:
        for name in names:
            yield ds, name, None


if __name__ == "__main__":
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    for case in list(cases())[int(sys.argv[1]) :: int(sys.argv[2])]:
        run(*case)
