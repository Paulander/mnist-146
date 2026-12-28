"""Refit the same 318-bit readout budget at different loop depths on training data only."""
import argparse
import json
import os
from pathlib import Path
os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
from model import Model, read, require, HERE, np
from binary import Binary, weighted, report, bits

DEPTHS = [0,1,3,5,7,8,9,10,11,13,15,17]
SEEDS = [10782,10783,10784,10785,10786]

def run(x,y,passes):
    c = Model(80,True)
    raw = c.make(x,passes,dtype='d',normalize=False).astype('f')
    raw /= np.sqrt((raw*raw).mean())
    f = weighted(raw,'rms')
    g = f[:50000].T@f[:50000]/50000
    det = np.log(np.linalg.eigvalsh(g+.02*np.eye(32))).mean()
    scale = float(np.clip(1.38*np.exp(-.4*(det+1.99)),.53,2.4))
    solver = Binary(f,y,c.fixed())
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        gain = scale*rng.uniform(.9,1.1)
        w = solver.init(rng,gain,1450)
        for epoch in range(16):
            alpha = .0 if epoch<10 else .45
            temp = .00042*((10-epoch)/10)**1.5 if epoch<10 else .0001*((15-epoch)/5)**1.5
            w,_ = solver.step(w,rng,gain*(1+alpha*.9),alpha,temp,1100,24,bs=16000 if epoch<10 else 33000)
        vals = report(raw,y,np.sign(w)*scale*1.12)
        yield dict(passes=passes,seed=seed,scale=gain,training_correct=round(float(vals[0])*50000),
                   validation_correct=round(float(vals[4])*10000),packed=bits(w))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=HERE/'data')
    parser.add_argument('--download',action='store_true')
    parser.add_argument('--passes',type=int,nargs='+',choices=DEPTHS,default=DEPTHS)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    x,y = read(args.data,args.download)
    observations = []
    medians = {}
    if args.output is None:
        expected = json.loads((HERE/'depth.json').read_text())
    for p in args.passes:
        rows = list(run(x,y,p))
        observations.extend(rows)
        medians[str(p)] = int(np.median([r['validation_correct'] for r in rows]))
        print(p,'passes, median validation',medians[str(p)],'of 10000',flush=True)
        if args.output is None:
            control = [row for row in expected['observations'] if row['passes']==p]
            require(len(rows)==len(control) and all(a['packed']==b['packed'] for a,b in zip(rows,control)),
                    'Readouts changed. BLAS or compiler differences can affect optimization.')
            require(medians[str(p)]==expected['medians'][str(p)],'Median changed')
    if args.output is not None:
        record = dict(medians=medians,observations=observations,fit_count=len(observations),
                      readout_bits=318,validation_n=10000)
        args.output.write_text(json.dumps(record,indent=2)+'\n')

if __name__=='__main__':
    main()
