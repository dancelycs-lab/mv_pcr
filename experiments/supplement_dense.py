"""Cell-specific covering bounds for the six dense inputs."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from dense import render, recording
from dense import compress
from rig import samples
from signed import fps

def compute():
    root=Path(__file__).resolve().parents[1]/'results'
    base=root/'extension'
    table=pd.read_csv(base/'coreset.csv').query("variant=='diameter_fit' and method=='blocks'")
    rows=[]
    for q in table.itertuples():
        gen=render if q.dataset=='replica' else recording
        level,tr,_,_=next(entry for entry in gen(q.scene) if entry[0]==q.level)
        x,_=samples(tr)
        _,red,_=compress(tr)
        c,_=samples(red)
        assert (len(x),len(c))==(q.raw,q.candidates)
        with np.load(base/f'coreset_{q.scene}_{level}.npz') as a:
            s=a['blocks'][:,:3]
            f=a['fps'][:,:3]
        np.testing.assert_allclose(c[fps(c,400)],f,rtol=0,atol=1e-7)
        d,i=cKDTree(c).query(x)
        e=np.zeros(len(c))
        np.maximum.at(e,i,d)
        ds=cKDTree(s).query(c)[0]
        rho=cKDTree(f).query(c)[0].max()
        exact=cKDTree(s).query(x)[0].max()
        np.testing.assert_allclose([max(e),exact],[q.eps,q.full_rho],atol=1e-6,rtol=0)
        loc=max(e+ds)
        assert exact<=loc+1e-6 and loc<=max(e)+max(ds)+1e-6 and max(ds)<=rho+1e-6
        rows.append((q.scene,q.raw,max(e),rho,max(ds),max(e)+rho,loc,exact))
        print(rows[-1],flush=True)
    out=root/'supplementary'
    out.mkdir(exist_ok=True)
    pd.DataFrame(rows,columns=['scene','raw','epsilon','rho','rcs','global','local','measured']).to_csv(out/'bounds.csv',index=False)
if __name__=='__main__':compute()
