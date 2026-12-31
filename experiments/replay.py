"""Replay against saved outputs. No original output is overwritten."""

from compare import EXT
from compare import OUT, manifest, inputs
from fast import fast
from time import perf_counter
import numpy as np
import pandas as pd


def saved(split, k):
    return (OUT if k in [400, 800] else EXT) / split / str(k)


def main():
    rows = []
    for split in ("dev", "confirm"):
        for ds, name, row in manifest(split):
            for noise, tr, te, gt in inputs(ds, name, row):
                for k in [400] if ds != "replica" or split == "dev" else [400, 800, 200, 1600]:
                    root = saved(split, k) / "blocks"
                    with np.load(root / f"{name}_{noise}.npz") as archive:
                        ref = archive["blocks"]
                    record = pd.read_csv(root / f"{name}.csv").query("noise==@noise").iloc[0]
                    t = perf_counter()
                    p, n, s = fast(tr, k)
                    elapsed = perf_counter() - t
                    diff = np.abs(np.c_[p, n] - ref).max()
                    rows.append(
                        dict(
                            split=split,
                            dataset=ds,
                            scene=name,
                            noise=noise,
                            budget=k,
                            max_diff=diff,
                            votes_delta=s["end_count"] - record.end_count,
                            mesh_delta=s["mesh_evals"] - record.mesh_evals,
                            witness_delta=s["train_witness"] - record.train_witness,
                            seconds=elapsed,
                        )
                    )
            print(split, name, flush=True)
            pd.DataFrame(rows).to_csv(EXT / "replay.csv", index=False)
    d = pd.DataFrame(rows)
    print(d[["max_diff", "votes_delta", "mesh_delta", "witness_delta"]].abs().max())
    assert len(d) == 136 and not d.duplicated(["scene", "split", "budget", "noise"]).any()
    assert (d.max_diff == 0).all() and (d.votes_delta == 0).all() and (d.mesh_delta == 0).all()
    assert d.witness_delta.abs().max() < 1e-10


if __name__ == "__main__":
    main()
