"""Paired CPU benchmarks. Run before or after the heavy follow-up studies."""

import os, sys, time, subprocess, json, random, resource
from pathlib import Path

EXT = Path(__file__).resolve().parents[1] / "results" / "extension"


def memory(pid):
    try:
        s = Path(f"/proc/{pid}/status").read_text()
        return int(s.split("VmRSS:")[1].split()[0])
    except (FileNotFoundError, IndexError, ProcessLookupError):
        return 0


def worker(scene, k, mode):
    allowed = os.sched_getaffinity(0)
    os.sched_setaffinity(0, {2, 4} if {2, 4} <= allowed else sorted(allowed)[:2])
    import numpy as np
    from fast import fast
    from candidate import solve
    from rig import samples
    import public

    with np.load(EXT / f"bench_{scene}.npz") as z:
        train = [(z["o"][j], z[f"x{j}"], z[f"n{j}"]) for j in range(5)]
    p, n = samples(train)

    def single():
        if mode == "blocks":
            _, y, m, _ = next(solve(train, k, "blocks"))
        elif mode == "fast":
            y, m, _ = fast(train, k)
        else:
            y, m, _, _ = public.infer(mode, p, n, k)
        return y, m

    before = memory(os.getpid())
    print(before, flush=True)
    sys.stdin.readline()
    a, b = single()
    ts = []
    diffs = []
    for _ in range(5):
        start = time.perf_counter()
        y, m = single()
        ts.append(time.perf_counter() - start)
        diffs.append(float(np.max(abs(y - a))))
    assert y.shape == (k, 3) and np.isfinite(y).all()
    if mode in ("fast", "blocks"):
        with np.load(EXT / f"bench_{scene}.npz") as z:
            np.testing.assert_array_equal(y, z["ref"][:, :3])
    print(
        json.dumps(
            dict(
                seconds=ts,
                max_coord_diff=max(diffs),
                points=len(p),
                rss_before=before,
                parent_hwm=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                child_hwm=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
            )
        ),
        flush=True,
    )


def run():
    import pandas as pd
    import numpy as np
    from rig import generate
    from public import PUBLIC

    todo = []
    for scene in ["room_1", "office_0", "room_2"]:
        tr, _ = generate(scene, 2)
        with np.load(EXT.parent / "comparison/dev/400/blocks" / f"{scene}_2.npz") as z:
            buff = dict(o=np.array([o for o, x, n in tr]), ref=z["blocks"])
        for j, (o, x, n) in enumerate(tr):
            buff.update({f"x{j}": x, f"n{j}": n})
        np.savez(EXT / f"bench_{scene}.npz", **buff)
        todo.extend((scene, m) for m in PUBLIC + ["blocks", "fast"])
    random.Random(431).shuffle(todo)
    rows = []
    for scene, m in todo:
        cmd = [sys.executable, __file__, scene, "400", m]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as p:
            base = int(p.stdout.readline())
            peak = base
            p.stdin.write("go\n")
            p.stdin.flush()
            children = Path(f"/proc/{p.pid}/task/{p.pid}/children")
            while p.poll() is None:
                used = memory(p.pid)
                try:
                    for j in children.read_text().split():
                        # Skip the brief pre-exec duplicate of the Python process.
                        if "python" not in os.readlink(f"/proc/{j}/exe"):
                            used += memory(j)
                except (FileNotFoundError, PermissionError, ProcessLookupError):
                    pass
                peak = max(peak, used)
                time.sleep(0.002)
            assert p.returncode == 0, (scene, m, p.returncode)
            info = json.loads(p.stdout.read().strip().splitlines()[-1])
            ts = info.pop("seconds")
            print(scene, m, round(np.median(ts), 4), flush=True)
            for j, s in enumerate(ts):
                rows.append(
                    dict(
                        scene=scene,
                        method=m,
                        rep=j,
                        sec=s,
                        peak_tree_mib=peak / 1024,
                        extra_mib=(peak - base) / 1024,
                        **info,
                    )
                )
            pd.DataFrame(rows).to_csv(EXT / "timing.csv", index=False)
    df = pd.DataFrame(rows)
    med = (
        df.groupby(["method", "scene"])[["sec", "peak_tree_mib", "extra_mib"]]
        .median()
        .groupby(level=0)
        .mean()
    )
    med.to_csv(EXT / "timing_summary.csv")
    print(med)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        worker(sys.argv[1], int(sys.argv[2]), sys.argv[3])
    else:
        run()
