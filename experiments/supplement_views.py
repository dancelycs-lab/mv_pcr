"""New held-out mesh renderings and dense range diagnostics, all methods."""
from pathlib import Path
import io
from zipfile import ZipFile
import numpy as np
import pandas as pd
import cv2
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from rig import rig,scene_mesh,interactions
from scene_io import DATA, CASES, frame_indices, info
from compare import sensor
from gallery import arrays, mesh, render, LABELS, colors
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results'
DEST=R/'supplementary/figures'
OUT=R/'supplementary'
for d in (DEST,OUT):d.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'Times New Roman','pdf.fonttype':42})
NAMES=list(LABELS)
assert NAMES[0]=='gt' and NAMES[-1]=='blocks' and len(NAMES)==12
def plate(which,panels,legend):
    w=510
    cell=83
    hh=cell*0.75
    pitch=hh+12
    gap=2
    block=pitch*2+16
    h=3*block+14
    f=plt.figure(figsize=(w/72,h/72))
    def label(x,y,t,size=8.4,bold=False):
        f.text(x/w,1-y/h,t,fontsize=size,ha='center',va='center',
               weight='bold' if bold else 'normal',color='#141414')
    for q,(title,imgs,scores) in enumerate(panels):
        top=q*block
        label(w/2,top+6,'('+chr(97+q)+')  '+title,9.5,True)
        for j,key in enumerate(NAMES):
            x=1+j%6*(cell+gap)
            y=top+13+j//6*pitch
            title=LABELS[key]
            if key!='gt':title+='  %.1f'%scores[key]
            best=key!='gt' and round(scores[key],1)==round(max(scores.values()),1)
            label(x+cell/2,y+5,title,8.1,best)
            ax=f.add_axes([x/w,1-(y+10+hh)/h,cell/w,hh/h])
            ax.imshow(imgs[key],interpolation='none',aspect='equal')
            ax.set_axis_off()
    for x,c,labeltext in legend:
        f.add_artist(Rectangle((x/w,4/h),8/w,6/h,color=c,ec='k',lw=.35))
        f.text((x+11)/w,7/h,labeltext,fontsize=8.7,ha='left',va='center')
    f.savefig(DEST/f'FigS{which}.pdf',dpi=420)
    plt.close(f)
def geometry():
    panels=[];rows=[]
    table=pd.concat([pd.read_csv(R/(s+'.csv'),low_memory=False) for s in
                ['extension/budgets','2026/runs','progressive/runs']],ignore_index=True)
    for name,title in [('apartment_2','Apartment 2'),('frl_apartment_5','FRL Apartment 5'),('hotel_0','Hotel 0')]:
        gt,tr,te=rig(name)
        cam=te[2]
        data=arrays(name,400)
        ims={'gt':render(gt,cam)[0]}
        scores={}
        vals=table[(table.scene==name)&(table.budget==400)&(pd.to_numeric(table.noise,errors='coerce')==2)&
                  (table.seed.isna()|(table.seed==1701))]
        assert len(vals)==11
        vals=vals.set_index('method')
        o,t=cam
        z=(t-o)/np.linalg.norm(t-o)
        a=np.cross(z,[0.,0.,1.]); a/=np.linalg.norm(a)
        b=np.cross(z,a)
        v,u=np.indices((480,640))
        rays=z+((u+.5-320)[...,None]*a+(v+.5-240)[...,None]*b)/(.62*640)
        rays/=np.linalg.norm(rays,axis=-1,keepdims=True)
        for m in NAMES[1:]:
            verts,faces=mesh(data[m])
            assert len(faces)==vals.at[m,'triangles']
            img,depth=render(scene_mesh(verts,faces),cam)
            valid=(depth>=150)&(depth<=8000)
            xyz=(o+depth[valid,None]*rays[valid]).astype('f')
            dist=gt.compute_distance(xyz,nthreads=2).numpy()
            red=valid.copy();red[valid]=dist>20
            img[red]=np.array([.92,.14,.08])*(.65+.35*img[red,0,None])
            ims[m]=img
            scores[m]=100*vals.at[m,'f1']
            rows.append((name,m,scores[m],valid.mean()*100,100*red.sum()/valid.sum()))
        panels.append((title,ims,scores))
        print(title,scores,flush=True)
    plate(1,panels,[(66,'#acb2b6','Reconstructed surface within 20 mm'),(240,'#db2318','Beyond 20 mm'),(339,'#121c26','No visible surface')])
    pd.DataFrame(rows,columns=['scene','method','f1','visible_pct','off_surface_pct']).to_csv(OUT/'meshes.csv',index=False)

def measured_view(ds,name):
    seven=ds=='seven'
    records=pd.read_csv(CASES)
    row,=records[(records.split==('dense' if seven else 'confirm'))&(records.unit==name)].itertuples()
    test=sensor(row)[1][1]
    if seven:
        with np.load(R/'extension'/f'coreset_{name}_1.npz') as z:
            data={m:z[m] for m in z.files}
        for folder,ms in [('2026',['flash','mfcm_u']),('progressive',['vpfs','vpfs_r'])]:
            with np.load(R/folder/'dense_seven'/f'{name}_0_400.npz') as z:
                data.update({m:z[m+'_1701'] for m in ms})
    else:data=arrays(name,400,0,ds)
    path=DATA/({'seven':'7Scenes/archives/unicorrn/7Scenes.zip','rgbd':'RGBDScenesV2/archives/unicorrn/RGBDScenesV2.zip','sixth':f'3RScan/{name}/sequence.zip'}[ds])
    with ZipFile(path) as arc:
        if ds=='sixth':
            count,_,_,scale,K=info(arc)
            assert scale==1000
            frame=frame_indices(row,count)[3]
            df=f'frame-{frame:06d}.depth.pgm'
            pf=f'frame-{frame:06d}.pose.txt'
        else:
            base=('7Scenes' if seven else 'RGBDScenesV2')+'/data/'+name+'/'
            K=np.loadtxt(io.BytesIO(arc.read(base+'camera-intrinsics.txt')))
            files=sorted(x for x in arc.namelist() if x.startswith(base+('seq-01/' if seven else '')+'depth_'))
            frame=frame_indices(row,len(files))[3]
            df=files[frame];pf=df.replace('/depth_','/pose_').replace('.png','.txt')
        D=cv2.imdecode(np.frombuffer(arc.read(df),np.uint8),-1)
        pose=np.loadtxt(io.BytesIO(arc.read(pf)))
    idx=(D>0)&(D<65535)
    o=pose[:3,3]*1000
    v,u=np.indices(D.shape)
    x=(np.stack([u,v,np.ones_like(v)],-1)@np.linalg.inv(K).T*D[...,None])@pose[:3,:3].T+o
    np.testing.assert_allclose(x[4:-4:8,4:-4:8][idx[4:-4:8,4:-4:8]],test[1],atol=1e-7,rtol=0)
    s=np.s_[1::2,1::2]
    mask=idx[s];pts=x[s][mask]
    depth=D[s].astype(float)
    lo,hi=np.percentile(depth[mask],[1,99])
    ref=plt.get_cmap('gray_r')(np.clip((depth-lo)/max(hi-lo,1),0,1))[...,:3]
    ref[~mask]=1
    ims={'gt':ref};scores={}
    for m in NAMES[1:]:
        z=data[m]
        _,j,d,total=interactions([(o,pts,None)],z[:,:3],z[:,3:],150)
        e=np.full(total,np.inf);np.minimum.at(e,j,d)
        mode=np.select([e< -20,np.isinf(e),e>20],[1,3,2],0)
        img=np.ones_like(ref)
        img[mask]=np.array([matplotlib.colors.to_rgb(c) for c in colors])[mode]
        ims[m]=img;scores[m]=100*(mode==0).mean()
    return ims,scores,frame,mask.sum()
def maps():
    panels=[];rows=[]
    for ds in ['rgbd','sixth','seven']:
        name='office' if ds=='seven' else pd.read_csv(R/'audit'/f'{ds}_views.csv').sort_values('overlap').scene.iloc[-1]
        title={'rgbd':'RGB-D Scenes v2, Scene '+name[-2:],'sixth':'3RScan, '+name[:8],'seven':'7-Scenes, Office'}[ds]
        ims,scores,frame,count=measured_view(ds,name)
        rows.extend((ds,name,frame,count,m,f) for m,f in scores.items())
        print(title,frame,count,scores,flush=True)
        panels.append((title,ims,scores))
    plate(2,panels,list(zip([77,150,216,274,338],colors+['white'],['Correct','Early','Late','Miss','Missing depth'])))
    pd.DataFrame(rows,columns=['dataset','scene','frame','rays','method','accuracy']).to_csv(OUT/'maps.csv',index=False)
if __name__=='__main__':
    import sys
    if 'maps' not in sys.argv:geometry()
    if 'geometry' not in sys.argv:maps()
