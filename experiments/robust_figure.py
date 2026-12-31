"""Matched test trajectories and a single reference surface under input perturbations."""
import numpy as np
import pandas as pd
from paper_panels import Sheet, NAMES, BLUE, RED, GOLD
from robustness import DEST, LEVELS, METHODS, TRIALS, folder
from regions import reference
from rig import rig, interactions

PANELS = [
    ("noise",2,"Reference geometry"), ("noise",10,"Range noise, 10 mm"),
    ("shift",20,"Translation, 20 mm"), ("rotation",2,"Rotation, 2°"),
    ("views",3,"Three views")
]
STYLES = {
    "fps": ("#101010", "s", "-"), "wlop": ("#00603b","^","--"),
    "wse": ("#ab4a06","v",":"), "wpd": ("#923bb6","D","-."),
    "fusion": ("#646464","x","-"), "lds": ("#0080aa","<","--"),
    "flash": ("#cc3388",">",":"), "mfcm_u": ("#594723","+","-."),
    "vpfs": (GOLD,"p","-"), "vpfs_r": (BLUE,"h","--"),
    "blocks": (RED,"o","-")
}


def maps():
    gt, _, te = rig("frl_apartment_2")
    (o,x,n),_,(depth,v,u) = reference(gt,te[1],(480,640))
    n[((x-o)*n).sum(1)>0] *= -1
    light = np.array([-.5,-.79,1.35])
    light /= np.linalg.norm(light)
    shade = .37+.52*np.clip(n@light,0,1)+.11*np.maximum(0,n[:,2])
    panels = []
    for kind, value, _ in PANELS:
        trials = TRIALS if kind in ("shift","rotation") else [0]
        hits = np.zeros(len(x),dtype=int)
        for t in trials:
            with np.load(folder(t)/f"frl_apartment_2_{kind}_{value}.npz") as z:
                a = z["blocks_0"]
            _, row, d, count = interactions([(o,x,None)],a[:,:3],a[:,3:],150)
            err = np.full(count,np.inf)
            np.minimum.at(err,row,d)
            hits += np.abs(err) <= 20
        rgb = np.ones((*depth.shape,3))
        rgb[v,u] = shade[:,None]
        correct = hits > len(trials)//2
        if not panels:
            baseline = correct
        for mask,color in [(baseline & ~correct,[.93,.08,.02]), (~baseline & correct,[.02,.28,.85])]:
            rgb[v[mask],u[mask]] = color
        panels.append(rgb[195:480, 50:620])
    return panels


def draw():
    df = pd.read_csv(DEST/"summary.csv")
    assert set(df.method)==set(METHODS)==set(STYLES)
    sheet = Sheet(516,249)
    for j, (img, (_,_,title)) in enumerate(zip(maps(),PANELS,strict=True)):
        x = 104*j
        sheet.text(x+50,5.5,title,9.2)
        sheet.image(x,11,100,50,img)
    titles = ["Range noise σ (mm)", "Translation σ (mm)", "Rotation (°)", "Input views"]
    handles = {}
    for j,(kind,levels) in enumerate(LEVELS.items()):
        for i,metric in enumerate(["correct","f1"]):
            data = df[df.kind==kind].pivot(index="level",columns="method",values=metric)
            assert data.index.tolist()==levels and np.isfinite(data).all().all()
            ax = sheet.axes(23+124*j,90+71*i,117,65)
            for method,(color,marker,ls) in STYLES.items():
                focus = method in ("vpfs_r","blocks")
                handles[method], = ax.plot(levels,data[method],label=NAMES[method],
                    lw=1.42 if focus else .88, ls=ls,color=color,marker=marker,
                    markersize=3.65 if focus else 3.2, markeredgewidth=.85,
                    markerfacecolor=color if method=="blocks" else "white")
            low, high = (10,80) if i==0 else (25,83)
            assert data.min().min() > low and data.max().max() < high
            ax.set_ylim(low,high)
            ax.set_yticks([20,40,60] if i==0 else [35,55,75])
            ax.set_xticks(levels,labels=[f"{v:g}".lstrip("0") if 0<v<1 else f"{v:g}" for v in levels])
            ax.set_xlim(-.04*(levels[-1]-levels[0])+levels[0],levels[-1]+.04*(levels[-1]-levels[0]))
            ax.tick_params(direction="in",length=1.8,pad=1.4,labelsize=8.6,
                           left=j==0,bottom=i==1,labelleft=j==0,labelbottom=i==1)
            ax.spines[["top","right"]].set_visible(False)
            ax.grid(axis="y",color="#bbbbbb",lw=.4,ls=(0,(2,2)))
            ax.set_axisbelow(True)
            if j==0:
                ax.set_ylabel(["First-hit acc. (%)","Mesh F1 (%)"][i],labelpad=1,fontsize=9.0)
            if i==1:
                ax.set_xlabel(titles[j],fontsize=9.0,labelpad=1)
    sheet.fig.legend(handles=list(handles.values()),ncol=6,loc="center",bbox_to_anchor=(.5,1-75.3/sheet.h),
                     fontsize=9.2,handlelength=2.55,handletextpad=.45,columnspacing=1.55,labelspacing=.25,frameon=False)
    sheet.export("Fig8")


if __name__=="__main__":
    draw()
