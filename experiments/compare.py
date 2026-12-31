"""Run all public samplers on identical unselected inputs. No scores are imported."""

import argparse, os
from time import perf_counter
import numpy as np
import pandas as pd
from scene_io import CASES, DATA, frame_indices
from scene_io import frames, observation
from rig import rig, cloud, samples
from metrics import scores
from metrics import quality
from public import PUBLIC, ROOT, infer
import io
from zipfile import ZipFile

OUT = ROOT / "results/comparison"
EXT = ROOT / "results/extension"


def manifest(split):
    if split not in {"dev", "confirm"}:
        raise ValueError(split)
    cases = pd.read_csv(CASES, keep_default_na=False)
    for row in cases[cases.split == split].itertuples(index=False):
        yield row.dataset, row.unit, None if row.dataset == "replica" else row


def sensor(row):
    if row.dataset != "rgbd":
        return frames(row)[:2]
    base = "RGBDScenesV2/data/" + row.unit + "/"
    with ZipFile(DATA / "RGBDScenesV2/archives/unicorrn/RGBDScenesV2.zip") as z:
        mat = np.loadtxt(io.BytesIO(z.read(base + "camera-intrinsics.txt")))
        files = sorted(f for f in z.namelist() if f.startswith(base + "depth_"))
        ids = frame_indices(row, len(files))
        v = [
            observation(z, "seven", files, mat, i, 12 if j % 2 == 0 else 8)
            for j, i in enumerate(ids)
        ]
        return v[::2], v[1::2]


def inputs(ds, name, row):
    if ds == "replica":
        gt, tr, te = rig(name)
        test = [cloud(gt, c, (60, 80), 0.0, np.random.default_rng(0)) for c in te]
        for noise in [0, 2]:
            rng = np.random.default_rng(204)
            train = [cloud(gt, c, (36, 48), noise, rng) for c in tr]
            yield noise, train, test, gt
    else:
        train, test = sensor(row)
        yield 0, train, test, None


def evaluate(y, n, gt, test, r=150, t=20):
    stats = scores(test, y, n, r, t)
    if gt is not None:
        obs = np.vstack([x for _, x, _ in test]).astype("f")
        stats.update(quality(y, n, r, t, gt, obs))
    return stats


def run(split, k, mode, only=None):
    if mode != "public":
        from candidate import solve
    dest = OUT / split / str(k) / mode
    dest.mkdir(parents=True, exist_ok=True)
    for ds, name, row in manifest(split):
        if only and name not in only:
            continue
        csv = dest / (name + ".csv")
        if csv.exists():
            continue
        rows = []
        for noise, train, test, gt in inputs(ds, name, row):
            p, n = samples(train)
            assert len(p) > k and all(len(x) > 0 for _, x, _ in train + test)
            if mode == "public":

                def public_samples():
                    for m in PUBLIC:
                        start = perf_counter()
                        y, ny, off, u = infer(m, p, n, k)
                        yield m, y, ny, dict(sec=perf_counter() - start, offset=off, unique=u)

                methods = public_samples()
            else:
                methods = solve(train, k, mode)
            output = {}
            for m, y, ny, info in methods:
                assert len(y) == k and np.isfinite(y).all()
                output[m] = np.column_stack([y, ny])
                stats = evaluate(y, ny, gt, test)
                rows.append(
                    dict(
                        dataset=ds,
                        scene=name,
                        noise=noise,
                        method=m,
                        budget=k,
                        points=len(p),
                        **info,
                        **stats,
                    )
                )
            np.savez_compressed(dest / f"{name}_{noise}.npz", **output)
            print(
                split,
                k,
                name,
                noise,
                [
                    str(v["method"]) + " " + str(round(v["correct"], 3))
                    for v in rows
                    if v["noise"] == noise
                ],
                flush=True,
            )
        temp = csv.with_suffix(".tmp")
        pd.DataFrame(rows).to_csv(temp, index=False)
        os.replace(temp, csv)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=["dev", "confirm"])
    ap.add_argument("mode")
    ap.add_argument("--k", type=int, default=400)
    ap.add_argument("--only", nargs="+")
    a = ap.parse_args()
    run(a.split, a.k, a.mode, a.only)
