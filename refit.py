"""Refit each recurrence depth with the same seeds, optimizer and number of bits."""
import argparse, json, os
from pathlib import Path
os.environ['VECLIB_MAXIMUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
from ablate import read, feat, HERE, np
from binary import Binary, weighted, free_bits, report, bits

def run(x,y,passes):
    raw=np.concatenate([feat(a,passes).astype('f') for a in np.array_split(x,80)])
    raw/=np.sqrt((raw*raw).mean())
    f=weighted(raw,'rms')
    g=f[:50000].T@f[:50000]/50000
    det=np.log(np.linalg.eigvalsh(g+.02*np.eye(35))).mean()
    scale=float(np.clip(1.38*np.exp(-.4*(det+1.99)),.53,2.4))
    solver=Binary(f,y,free_bits(35,350))
    for seed in (10782,10783,10784,10785,10786):
        rng=np.random.default_rng(seed)
        gain=scale*rng.uniform(.9,1.1)
        w=solver.init(rng,gain,1450)
        for epoch in range(16):
            alpha=.0 if epoch<10 else .45
            temp=.00042*((10-epoch)/10)**1.5 if epoch<10 else .0001*((15-epoch)/5)**1.5
            w,_=solver.step(w,rng,gain*(1+alpha*.9),alpha,temp,1100,24,bs=16000 if epoch<10 else 33000)
        vals=report(raw,y,np.sign(w)*scale*1.12)
        yield dict(passes=passes,seed=seed,scale=gain,training_correct=round(float(vals[0])*50000),
                   validation_correct=round(float(vals[4])*10000),packed=bits(w))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=HERE/'data')
    p.add_argument('--download',action='store_true')
    p.add_argument('--passes',type=int,nargs='+',default=[0,1,2,4,6,8,10,12,14,16])
    a=p.parse_args()
    x,y=read(a.data,a.download)
    orig=json.loads((HERE/'refits.json').read_text())
    for count in a.passes:
        rows=list(run(x,y,count))
        expected=[r for r in orig['observations'] if r['passes']==count]
        same=all(z['packed']==v['packed'] for z,v in zip(rows,expected)) and len(expected)==5
        median=int(np.median([r['validation_correct'] for r in rows]))
        print(count,'passes, median validation',median,'of 10000, byte-identical fits',same,flush=True)
