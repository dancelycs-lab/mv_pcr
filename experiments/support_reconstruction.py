"""Paired reconstruction ablation using frozen 400-site selections on Replica."""

import numpy as np
import open3d as o3d
import pandas as pd

from analyze import groupname
from compare import inputs, manifest, OUT
from metrics import quality
from rig import samples
from transfer import transfer

DEST = OUT.parent / "audit"
METHODS = ("no_gate", "blocks")


def run():
    records = []
    for ds, name, row in manifest("confirm"):
        if ds != "replica":
            continue
        ref = pd.read_csv(DEST / "ablation" / (name + ".csv")).set_index(["noise", "method"])
        for noise, train, test, truth in inputs(ds, name, row):
            p, n = samples(train)
            obs = np.vstack([x for _, x, _ in test]).astype("f")
            with np.load(DEST / "ablation" / f"{name}_{noise}.npz") as archive:
                for method in METHODS:
                    ids = archive[method]
                    assert len(ids) == len(np.unique(ids)) == 400
                    bp = quality(p[ids], n[ids], 150, 20, truth, obs)["f1"]
                    np.testing.assert_allclose(bp, ref.loc[(noise, method), "f1"], atol=1e-7)
                    sp = transfer(p[ids], n[ids], truth, obs)[2]
                    records.append(dict(scene=name, group=groupname(name), noise=noise,
                                        method=method, bp=bp, sp=sp))
        print(name, flush=True)
    data = pd.DataFrame(records)
    assert len(data) == 48 and data.scene.nunique() == 12
    prior = pd.read_csv(OUT / "poisson.csv").query("method == 'blocks'")
    paired = data.query("method == 'blocks'").merge(prior, on=["scene", "noise", "method"],
                                                   validate="one_to_one")
    assert len(paired) == 24
    print("Largest absolute difference from archived full-method SP F1:",
          abs(paired.sp - paired.f1).max())
    np.testing.assert_allclose(paired.sp, paired.f1, rtol=0, atol=0.001)
    data.to_csv(DEST / "support_reconstruction.csv", index=False)
    return data


def summarize(data):
    assert not data.duplicated(["scene", "noise", "method"]).any()
    assert data.groupby(["scene", "method"]).size().eq(2).all()
    means = data.groupby(["group", "method"])[["bp", "sp"]].mean().unstack() * 100
    assert len(means) == 7 and not means.isna().any().any()
    effects = means.xs("blocks", level=1, axis=1) - means.xs("no_gate", level=1, axis=1)
    effects["bp_minus_sp"] = effects.bp - effects.sp
    ix = np.random.default_rng(4031).integers(0, len(effects), (20000, len(effects)))
    print(means.mean())
    rows = []
    for k, v in effects.items():
        ci = np.percentile(v.to_numpy()[ix].mean(1), [2.5, 97.5])
        print(k, v.mean(), ci, "wins", int((v > 0).sum()))
        rows.append(dict(effect=k, gain_pp=v.mean(), lo=ci[0], hi=ci[1], wins=int((v > 0).sum())))
    return effects, pd.DataFrame(rows)


if __name__ == "__main__":
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    groups, stats = summarize(run())
    groups.to_csv(DEST / "support_reconstruction_groups.csv")
    stats.to_csv(DEST / "support_reconstruction_intervals.csv", index=False)
