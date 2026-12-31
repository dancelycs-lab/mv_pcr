"""Matched CPU benchmark for all locally evaluated samplers. Run after performance.py."""
from pathlib import Path
import sys, os, time, json, random, subprocess
from performance import memory, EXT
OUT = EXT.parent / 'supplementary'
METHODS = 'fps wse wlop wpd fusion lds flash mfcm_u vpfs vpfs_r blocks fast'.split()
SCENES = ['office_0','room_1','room_2']

def worker(scene, mode):
    allowed = os.sched_getaffinity(0)
    os.sched_setaffinity(0, {2,4} if {2,4} <= allowed else sorted(allowed)[:2])
    import numpy as np
    from rig import samples
    from fast import fast
    from candidate import solve
    import public
    from recent import prepare, sample
    from progressive import progressive, exposure
    with np.load(EXT/f'bench_{scene}.npz') as z:
        tr = [(o,z[f'x{i}'],z[f'n{i}']) for i,o in enumerate(z['o'])]
        ref = z['ref']
    p,n = samples(tr)
    k,seed = 400,1701
    def once():
        if mode in public.PUBLIC:
            return public.infer(mode,p,n,k)[:2]
        if mode=='fast':
            return fast(tr,k)[:2]
        if mode=='blocks':
            return next(solve(tr,k,'blocks'))[1:3]
        if mode=='flash':
            idx=next(sample(p,k,None,seed))[1]
        elif mode=='mfcm_u':
            order,cdf=prepare(p)
            rng=np.random.default_rng(seed)
            draws=[]
            while True:
                draws.extend(order[np.searchsorted(cdf,rng.random(k))])
                _,pos=np.unique(draws,return_index=True)
                if len(pos)>=k:break
            idx=np.asarray(draws)[np.sort(pos)[:k]]
        else:
            w=np.ones(len(p)) if mode=='vpfs' else exposure(tr,p,n,150,20)
            idx=progressive(p,k,seed,w)
        return p[idx],n[idx]
    print(memory(os.getpid()),flush=True)
    sys.stdin.readline()
    x,v=once()
    times=[]
    for i in range(5):
        start=time.perf_counter()
        y,m=once()
        times.append(time.perf_counter()-start)
        assert np.array_equal(y,x) and np.array_equal(m,v)
    assert y.shape==m.shape==(k,3) and np.isfinite(y).all()
    print(json.dumps(times),flush=True)
    if mode in ('blocks','fast'):
        np.testing.assert_array_equal(np.c_[x,v],ref)
    if mode in ('flash','mfcm_u'):
        np.testing.assert_array_equal(x,p[dict(sample(p,k,prepare(p),seed))[mode]])

def run():
    import pandas as pd
    todo=[(scene,m) for scene in SCENES for m in METHODS]
    random.Random(431).shuffle(todo)
    rows=[]
    OUT.mkdir(exist_ok=True)
    for scene,m in todo:
        with subprocess.Popen([sys.executable,__file__,scene,m],stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE,text=True) as p:
            base=int(p.stdout.readline())
            peak=base
            children=Path(f'/proc/{p.pid}/task/{p.pid}/children')
            p.stdin.write('go\n')
            p.stdin.flush()
            while p.poll() is None:
                rss=memory(p.pid)
                try:
                    for j in children.read_text().split():
                        if 'python' not in os.readlink(f'/proc/{j}/exe'):
                            rss+=memory(j)
                except (OSError,ProcessLookupError):pass
                peak=max(peak,rss)
                time.sleep(.002)
            assert p.returncode==0,(scene,m)
            ts=json.loads(p.stdout.read().strip().splitlines()[-1])
        for i,sec in enumerate(ts):
            rows.append((scene,m,i,sec,peak/1024,(peak-base)/1024))
        print(scene,m,sorted(ts)[2],flush=True)
    pd.DataFrame(rows,columns=['scene','method','rep','sec','peak_mib','extra_mib']).to_csv(OUT/'time.csv',index=False)

if __name__=='__main__':
    if len(sys.argv)>1:worker(*sys.argv[1:])
    else:run()
