"""Matched perturbations of the twelve held-out Replica scenes, in mm and degrees."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from time import monotonic
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from compare import manifest, evaluate, OUT
from rig import rig, samples, cloud
from recent import SEEDS, prepare, sample
from progressive import exposure, progressive, CODES
from public import PUBLIC, infer
from candidate import blocks
from signed import fps
from fast import incidence_fast
from analyze import groupname

DEST = OUT.parent / "robustness"
SCENES = [name for ds, name, _ in manifest("confirm") if ds == "replica"]
METHODS = PUBLIC + ["flash", "mfcm_u", *CODES, "blocks"]
LEVELS = {"noise": [0, 2, 4, 6, 8, 10], "shift": [0, 2, 5, 10, 15, 20],
          "rotation": [0, .25, .5, 1, 2], "views": [3, 5, 7, 9]}
BASE = {"shift": 0, "rotation": 0, "views": 5}
CASES = [(k, v) for k, levels in LEVELS.items() for v in levels if v != BASE.get(k)]


def views(gt, cameras, withheld, trial, scene):
    # All acquisitions share test cameras and standard-normal deviates for each observed pixel.
    test = [cloud(gt, c, (60, 80), 0., np.random.default_rng(0)) for c in withheld]
    for sigma in ([2] if trial else LEVELS["noise"]):
        rng = np.random.default_rng(204)
        tr = [cloud(gt, c, (36, 48), sigma, rng) for c in cameras]
        if sigma == 2:
            base = tr
        if not trial:
            yield "noise", sigma, tr, test
    # Match the original five-view acquisition test's RNG sequence, including clean views.
    rng = np.random.default_rng(204)
    rng.normal(size=5*36*48 + 4*60*80)
    if trial:
        rng = np.random.default_rng([204, trial, SCENES.index(scene)])
    translations = rng.normal(size=(5, 3))
    axes = rng.normal(size=(5, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    for s in LEVELS["shift"][1:]:
        yield "shift", s, [(o+d, x+d, n) for (o,x,n),d in zip(base,s*translations)], test
    for a in LEVELS["rotation"][1:]:
        rot = Rotation.from_rotvec(axes * np.deg2rad(a)).as_matrix()
        yield "rotation", a, [(o, (x-o) @ R.T + o, n @ R.T)
                               for (o,x,n),R in zip(base,rot)], test
    if trial:
        return
    yield "views", 3, base[::2], test
    # Baseline coordinates in mm: add symmetric pairs at +/-420 and +/-180,
    # between the original input and withheld cameras, without changing any test ray.
    rng = np.random.default_rng(205)
    extra = []
    for j in (0, 4, 1, 3):
        a, b = cameras[j], cameras[j+1 if j < 2 else j-1]
        c = tuple(.75*x + .25*y for x,y in zip(a,b))
        assert min(np.linalg.norm(c[0]-t[0]) for t in withheld) > 1
        extra.append(cloud(gt,c,(36,48),2.,rng))
    for k in [7,9]:
        yield "views", k, base + extra[:k-5], test


def selections(tr, p, n):
    for m in PUBLIC:
        yield m, 0, *infer(m, p, n, 400)[:2]
    dist = prepare(p)
    for seed in SEEDS:
        for m, idx in sample(p, 400, dist, seed):
            yield m, seed, p[idx], n[idx]
    for m,w in zip(CODES, [np.ones(len(p)), exposure(tr,p,n,150,20)]):
        for seed in SEEDS:
            idx = progressive(p, 400, seed, w)
            yield m, seed, p[idx], n[idx]
    A, sign = incidence_fast(tr,p,n)
    idx, _ = blocks(A, sign, p, n, fps(p,400))
    yield "blocks", 0, p[idx], n[idx]


TRIALS = range(5)


def folder(trial):
    return DEST / f"pose_{trial}" if trial else DEST


def run(task):
    scene, trial = task
    dest = folder(trial)
    dest.mkdir(exist_ok=True)
    targets = [(k,v) for k,v in CASES if not trial or k in ("shift","rotation")]
    if all((dest / f"{scene}_{k}_{v}.csv").is_file() for k,v in targets):
        return
    gt, cameras, withheld = rig(scene)
    for kind, level, tr, te in views(gt, cameras, withheld, trial, scene):
        stem = dest / f"{scene}_{kind}_{level}"
        csv = stem.parent / (stem.name+".csv")
        if csv.exists():
            continue
        start = monotonic()
        p,n = samples(tr)
        assert len(np.unique(p,axis=0)) == len(p)
        records, arrays = [], {}
        for m,seed,y,b in selections(tr,p,n):
            assert len(y)==len(np.unique(y,axis=0))==400 and np.isfinite([y,b]).all()
            values = evaluate(y,b,gt,te,150,20)
            records.append(dict(scene=scene,group=groupname(scene),kind=kind,level=level,
                                method=m,seed=seed,points=len(p),**values))
            arrays[f"{m}_{seed}"] = np.c_[y,b]
        assert len(records)==19
        np.savez_compressed(str(stem)+".npz", **arrays)
        pd.DataFrame(records).to_csv(str(csv)+".tmp",index=False)
        csv.with_name(csv.name+".tmp").replace(csv)
        print(trial,scene,kind,level,round(monotonic()-start,2),flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    DEST.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(args.jobs,mp_context=mp.get_context("spawn")) as pool:
        list(pool.map(run, ((s,t) for t in TRIALS for s in SCENES)))
