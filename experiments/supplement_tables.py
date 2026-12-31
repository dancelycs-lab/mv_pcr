"""Compile the per-scene, perturbation, and resource measurements."""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results'
S=R/'supplementary'
S.mkdir(exist_ok=True)
read=lambda key:pd.read_csv(R/(key+'.csv'),low_memory=False)
methods='fps wse wlop wpd fusion lds flash mfcm_u vpfs vpfs_r blocks'.split()
names=['FPS','WSE','WLOP','WPD','Fusion','LDS','FlashFPS','MFCM-U','VPFS','VPFS-R','Ours']
def save(k,frame):
    frame.to_csv(S/(k+'.csv'),float_format='%.9f')
    print(k,frame.round(2).to_string())
def make():
    raw=read('extension/budgets')
    g=read('progressive/groups').query('budget==400')
    rep=pd.concat([raw,read('2026/runs'),read('progressive/runs')],ignore_index=True).query('budget==400 and dataset=="replica"')
    assert len(rep)==12*2*19
    rep=rep.groupby(['group','scene','noise','method'])[['correct','f1']].mean().groupby(level=[0,1,3]).mean()
    scene=[]
    for metric in ['correct','f1']:
        x=rep[metric].unstack()[methods]*100
        y=g.query('dataset=="replica"').pivot(index='group',columns='method',values=metric)
        np.testing.assert_allclose(x.groupby(level=0).mean(),100*y.loc[x.index.levels[0],methods],atol=1e-7)
        x.index=x.index.droplevel(0)
        scene.append(x)
    def groups(ds,metric='correct'):
        return 100*g[g.dataset==ds].pivot(index='group',columns='method',values=metric)[methods]
    for ds in ['rgbd','sixth','dense_seven']:scene.append(groups(ds))
    big=pd.concat(scene,keys=['Accuracy','F1','RGB-D','3RScan','7-Scenes'],names=['metric','scene'])
    big['gain_fps']=big.blocks-big.fps
    big['gain_vpfs_r']=big.blocks-big.vpfs_r
    assert big.shape==(49,13) and not big.isna().any().any()
    save('scenes',big)
    for f in scene:
        print('top',f.idxmax(axis=1).value_counts().to_dict(),'public wins',(f.blocks>f.iloc[:,:9].max(axis=1)).sum())
    leave=[]
    for ds,metric,comp in [('replica','correct','vpfs'),('replica','correct','vpfs_r'),('replica','f1','fps'),('replica','f1','vpfs_r'),('rgbd','correct','vpfs'),('rgbd','correct','vpfs_r'),('sixth','correct','fps'),('sixth','correct','vpfs_r')]:
        x=groups(ds,metric)
        d=x.blocks-x[comp]
        delta=(d.sum()-d)/(len(d)-1)
        leave.append((ds,metric,comp,(d>0).sum(),len(d),d.mean(),delta.min(),delta.max()))
    save('omission',pd.DataFrame(leave,columns='dataset metric comparator wins n mean minimum maximum'.split()).set_index(['dataset','metric','comparator']))
    rb=read('robustness/groups')
    data={};lower={};paired=[]
    for kind,start,level in [('noise',0,10),('shift',0,10),('rotation',0,0.5),('views',5,3)]:
        def by_level(v):
            return rb[(rb.kind==kind)&(rb.level==v)].set_index(['method','group'])[['correct','f1']]
        d=by_level(level)-by_level(start)
        assert len(d)==77 and not d.isna().any().any()
        scores=by_level(level).correct.unstack('method')
        delta=scores.blocks-scores.vpfs_r
        omit=(delta.sum()-delta)/6
        paired.append((kind,(delta>0).sum(),delta.mean(),omit.min(),omit.max()))
        for col in d:
            data[kind+'_'+col]=d[col].groupby(level=0).mean()
            g_pert=by_level(level)[col].groupby(level=0)
            lower[kind+'_'+col]=(g_pert.sum()-g_pert.max())/6
    save('paired_perturbations',pd.DataFrame(paired,columns=['kind','wins','mean','min','max']).set_index('kind'))
    save('lower',pd.DataFrame(lower).loc[methods])
    save('change',pd.DataFrame(data).loc[methods])
    a=read('audit/support_reconstruction_groups').set_index('group')
    np.testing.assert_allclose(a.bp-a.sp,a.bp_minus_sp)
    save('support',a)
    tt=read('supplementary/time')
    assert tt.groupby(['method','scene']).size().eq(5).all() and len(tt)==180
    med=tt.groupby(['method','scene']).median()
    t=med.sec.unstack()*1000
    t['Mean']=t.mean(axis=1)
    t['Peak']=med.peak_mib.groupby(level=0).mean()
    t['Extra']=med.extra_mib.groupby(level=0).mean()
    save('cpu',t.loc[methods+['fast']])
    ours=raw.query('method=="blocks"').copy()
    ours['hits']=ours.end_count-ours.start_count
    assert (ours.hits>=ours.accepted).all() and (ours.train_witness>=ours.seed_witness).all()
    x=ours.groupby(['budget','group'])[['accepted','mesh_evals','changed','hits']].mean().groupby(level=0).mean()
    x['fraction']=100*x.accepted/(x.mesh_evals-1)
    save('work',x)
    z=read('supplementary/bounds').set_index('scene')
    print(z.round(2).to_string(),'\nTightening', (z['global']-z.local).round(3).to_list())
    print('Gaps', (z['global']-z.measured).mean(), (z.local-z.measured).mean())
    print('Mean support',a.mean())
    print('sensor error')
    for ds in ['rgbd','sixth','dense_seven']:
        t=g[g.dataset==ds].groupby('method')[['correct','early','late','miss']].mean()*100
        print(ds,t.loc[['blocks','fps','vpfs_r']].round(2).to_string())
if __name__=='__main__':make()
