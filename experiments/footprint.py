"""Post hoc control with constant nominal sum of surfel areas. Saved outputs only."""

import numpy as np
import pandas as pd
from compare import inputs, manifest, scores, OUT
from compare import EXT
from analyze import groupname


def main():
    rows = []
    for ds, scene, row in manifest("confirm"):
        if ds != "replica":
            continue
        for noise, _, test, _ in inputs(ds, scene, row):
            for k in [200, 400, 800, 1600]:
                root = (OUT if k in [400, 800] else EXT) / "confirm" / str(k)
                radius = 150 * np.sqrt(400 / k)
                for folder in ["blocks", "public"]:
                    with np.load(root / folder / f"{scene}_{noise}.npz") as store:
                        for m in store.files:
                            y = store[m]
                            stats = scores(test, y[:, :3], y[:, 3:], radius, 20)
                            rows.append(
                                dict(
                                    scene=scene,
                                    group=groupname(scene),
                                    noise=noise,
                                    method=m,
                                    budget=k,
                                    radius=radius,
                                    **stats,
                                )
                            )
        print(scene, flush=True)
    d = pd.DataFrame(rows)
    assert len(d) == 672
    d.to_csv(EXT / "footprint.csv", index=False)


if __name__ == "__main__":
    main()
