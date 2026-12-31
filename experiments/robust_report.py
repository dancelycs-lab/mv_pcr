"""Seed, scene and group reductions for the matched Replica stress tests."""
import numpy as np
import pandas as pd
from robustness import DEST, SCENES, METHODS, SEEDS, CASES, BASE, LEVELS, groupname, TRIALS, folder

METRICS = ["correct","f1","early","miss","late"]
KEYS = ["kind","level","method"]


def collect():
    expected = {(m,s) for m in METHODS for s in
                (SEEDS if m in ["flash","mfcm_u","vpfs","vpfs_r"] else [0])}
    rows = []
    for trial in TRIALS:
        for scene in SCENES:
            for k,v in CASES:
                if trial and k not in ("rotation","shift"):
                    continue
                stem = folder(trial) / f"{scene}_{k}_{v}"
                data = pd.read_csv(str(stem)+".csv")
                assert len(data)==len(expected) and set(zip(data.method,data.seed))==expected
                assert data.scene.eq(scene).all() and data.group.eq(groupname(scene)).all()
                assert data.kind.eq(k).all() and data.level.eq(v).all() and data.points.nunique()==1
                with np.load(str(stem)+".npz") as z:
                    assert set(z.files)=={f"{m}_{s}" for m,s in expected}
                    for key in z.files:
                        a = z[key]
                        assert a.shape == (400,6) and np.isfinite(a).all()
                        assert len(np.unique(a[:,:3],axis=0))==400
                rows.append(data.assign(trial=trial))
    runs = pd.concat(rows,ignore_index=True)
    assert len(SCENES)==12 and len(METHODS)==11 and len(CASES)==18 and len(runs)==12312
    assert ((runs[METRICS] >= 0) & (runs[METRICS] <= 1)).all().all()
    np.testing.assert_allclose(runs.correct+runs.early+runs.late+runs.miss,1,atol=1e-12)
    # Every individual seed in the clean and 2 mm conditions must reproduce Table V's inputs.
    old = pd.concat([pd.read_csv(DEST.parent/f,low_memory=False) for f in
                     ["extension/budgets.csv","2026/runs.csv","progressive/runs.csv"]])
    old = old.query("dataset=='replica' and budget==400").copy()
    old["seed"] = old.seed.fillna(0).astype(int)
    old["level"] = old.noise.astype(int).astype(float)
    idx = ["scene","group","method","level","seed"]
    anchors = runs.query("kind=='noise' and level<=2")
    assert len(anchors)==len(old)==456
    pd.testing.assert_frame_equal(anchors.set_index(idx)[["correct","f1"]].sort_index(),
                                  old.set_index(idx)[["correct","f1"]].sort_index(),
                                  check_dtype=False,rtol=0,atol=1e-10)
    runs.to_csv(DEST/"runs.csv",index=False)
    trials = runs.groupby(KEYS+["group","scene","trial"])[METRICS].mean()
    averaged = trials.groupby(KEYS+["group","scene"]).mean()
    g = averaged.groupby(KEYS+["group"]).mean()
    repeat = trials.groupby(KEYS+["group","trial"]).mean().groupby(KEYS+["trial"]).mean()
    (100*repeat).to_csv(DEST/"trial_means.csv")
    g = (100*g).reset_index()
    return g


def report():
    g = collect()
    base = g.query("kind=='noise' and level==2")
    g = pd.concat([g]+[base.assign(kind=k,level=v) for k,v in BASE.items()],ignore_index=True)
    assert g.groupby(KEYS).size().eq(7).all() and g.group.nunique()==7
    g.to_csv(DEST/"groups.csv",index=False)
    stats = g.groupby(KEYS)[METRICS].mean()
    assert len(stats)==sum(map(len,LEVELS.values()))*len(METHODS)
    stats.to_csv(DEST/"summary.csv")
    rank = stats[["correct","f1"]].groupby(level=["kind","level"]).rank(ascending=False,method="min")
    rank.to_csv(DEST/"ranks.csv")
    # Paired differences at each level, with the same bootstrap groups for every method.
    draws = np.random.default_rng(204).integers(7,size=(20000,7))
    records = []
    for (k,v),d in g.groupby(["kind","level"]):
        for metric in ["correct","f1"]:
            a = d.pivot(index="group",columns="method",values=metric)
            for m in METHODS[:-1]:
                diff = (a.blocks-a[m]).to_numpy()
                lo,hi = np.percentile(diff[draws].mean(axis=1),[2.5,97.5])
                records.append(dict(kind=k,level=v,metric=metric,method=m,
                                    gain_pp=diff.mean(),lo=lo,hi=hi))
    pd.DataFrame(records).to_csv(DEST/"paired.csv",index=False)
    # Paired change in accuracy advantage from clean inputs to 10 mm noise.
    noise = g[g.kind=="noise"].pivot(index="group",columns=["method","level"],values="correct")
    changes = noise.xs(10,level="level",axis=1) - noise.xs(0,level="level",axis=1)
    gains = changes.apply(lambda col: changes.blocks-col).drop(columns="blocks")
    low,high = np.percentile(gains.to_numpy()[draws].mean(axis=1),[2.5,97.5],axis=0)
    pd.DataFrame(dict(smaller_loss=gains.mean(),lo=low,hi=high)).to_csv(DEST/"noise_loss.csv")
    for metric in ["correct","f1"]:
        print(stats[metric].unstack("method").round(2).to_string())


if __name__=="__main__":
    report()
