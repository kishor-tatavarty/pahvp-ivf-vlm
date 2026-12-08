import sys, re
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "/home/claude/scripts")
root = Path(sys.argv[1]); HEADS={"EXP":5,"ICM":4,"TE":4}
def lab(v,k):
    v=str(v).strip()
    if v=="ND": return 3
    try: x=int(float(v))
    except ValueError: return -1
    return x if 0<=x<k else -1
def sm(z): z=z-z.max(1,keepdims=True); e=np.exp(z); return e/e.sum(1,keepdims=True)
def fitT(z,y):
    b,bt=1e9,1
    for t in np.linspace(.3,5,95):
        p=sm(z/t); n=-np.log(p[np.arange(len(y)),y]+1e-12).mean()
        if n<b: b,bt=n,t
    return bt
def agree(s):
    s=str(s)
    if "/" in s:
        a,b=s.split("/"); return int(a)/int(b)
    return np.nan  # revised_cons
recs=[]
for d in sorted((root/"runs").glob("B_seed*")):
    df=pd.read_csv(d/"preds.csv",dtype=str,keep_default_na=False)
    cal,te=df[df.role=="calib"],df[df.role=="test"]
    for h,k in HEADS.items():
        cols=[f"{h}_logit{c}" for c in range(k)]
        yc=np.array([lab(v,k) for v in cal[h]]); zc=cal[cols].astype(float).values
        T=fitT(zc[yc>=0],yc[yc>=0])
        p=sm(te[cols].astype(float).values/T); y=np.array([lab(v,k) for v in te[h]])
        for i in range(len(te)):
            if y[i]<0: continue
            pr=p[i].argmax(); c=p[i].max()
            recs.append(dict(run=d.name,head=h,img=te.Image.iloc[i],y=y[i],pred=pr,conf=c,err=pr!=y[i],
                             agree=agree(te[f"{h}_Agreement_desc"].iloc[i]),
                             revised=te[f"{h}_Agreement_desc"].iloc[i]=="revised_cons"))
R=pd.DataFrame(recs)
R["dist"]=(R.pred-R.y).abs()
for h in HEADS:
    r=R[R["head"]==h]
    ce=r[(r.err)&(r.conf>=0.9)]; ok=r[~r.err]
    print(f"\n== {h} (arm B, 5 seeds pooled)  confident errors={len(ce)}  all errors={r.err.sum()}")
    print(" mean expert agreement: correct=%.2f  all-errors=%.2f  confident-errors=%.2f" % (ok.agree.mean(), r[r.err].agree.mean(), ce.agree.mean()))
    print(" share 'revised consensus' (experts initially split): correct=%.2f errors=%.2f conf-errors=%.2f" % (ok.revised.mean(), r[r.err].revised.mean(), ce.revised.mean()))
    print(" confident errors by (true->pred):", ce.groupby(["y","pred"]).size().to_dict())
    lo=r[r.agree<0.75]; hi=r[r.agree>=0.75]
    print(" error rate: agreement<0.75 = %.2f (n=%d) | >=0.75 = %.2f (n=%d)" % (lo.err.mean(),len(lo),hi.err.mean(),len(hi)))
    # same image confidently wrong in how many seeds
    print(" unique images among confident errors:", ce.img.nunique(), "| images wrong-confident in >=4 of 5 seeds:", (ce.groupby('img').size()>=4).sum())
