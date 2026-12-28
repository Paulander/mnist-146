"""Refit the classifier at a fixed layout with and without recurrent aggregation."""
from train import features, restrictions, encode, read, ROOT, Joint, np
from pathlib import Path
import argparse
import json

SEEDS=[882,883,884,885,886]
def run(images,labels,mode):
    y=np.frombuffer(labels,'u1')
    f=features(images,mode)
    a=f[:50000]
    # Normalize for optimization. Re-score on exact integer energy differences.
    fscaled=f/np.sqrt((a*a).mean())
    solver=Joint(fscaled,y,restrictions())
    exact=np.rint(f*2000).astype(np.int32)
    rows=[]
    for seed in SEEDS:
        r=np.random.default_rng(seed)
        gain=r.uniform(1.05,1.35)
        w=solver.init(r,gain,1500)
        for i in range(18):
            alpha=0 if i<11 else .45
            temp=.00042*((11-i)/11)**1.5 if i<11 else .00013*((17-i)/6)**1.5
            w,_=solver.step(w,r,gain*(1+alpha*.96),alpha,temp,1300,30,bs=18000 if i<11 else 35000,evals=10,disturb=.12)
        correct=(exact@(w>0).astype(np.int32)).argmax(1)==y
        rec=dict(seed=seed,training_correct=int(correct[:50000].sum()),validation_correct=int(correct[50000:].sum()),payload=encode(w).hex())
        rows.append(rec)
        print(mode,seed,rec['training_correct'],rec['validation_correct'],flush=True)
    return dict(validation_median=int(np.median([r['validation_correct'] for r in rows])),runs=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'data')
    p.add_argument('--download',action='store_true')
    p.add_argument('--mode',choices=['state','sum','reverse','all'],default='all')
    p.add_argument('--save',action='store_true')
    a=p.parse_args()
    x,y=read(a.data,a.download)
    for mode in (['state','sum','reverse'] if a.mode=='all' else [a.mode]):
        out=run(x,y,mode)
        if a.save:(ROOT/('refit_'+mode+'.json')).write_text(json.dumps(out,indent=2)+'\n')
