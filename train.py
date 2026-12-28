"""Replay the last search from a recorded warm start using the training split alone."""
import argparse
import os
from pathlib import Path

os.environ['VECLIB_MAXIMUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from ablate import read, ROOT, require
from binary import Joint, bits, report, unpack, weighted

# 3 pairs in execution order. These are fixed during the final 450-bit search.
PAIRS = (115, 90, 64, 147, 119, 62)

def features(images,mode='state'):
    """The difference between the two available energies is sufficient to fit a bit."""
    data=np.frombuffer(images,'u1').reshape(-1,784)
    table=np.array(PAIRS).reshape(3,2)
    result=[]
    origin=np.array([112*r+5*c for r in range(5) for c in range(3)])
    indices=origin[:,None,None]+np.arange(7)[:,None]*28+np.arange(8)
    for begin in range(0,len(data),512):
        x=data[begin:begin+512].astype('i2')
        fixed=x[:,indices+118]
        def energy(b):
            diff=np.abs(fixed-x[:,indices+b]).sum(axis=3,dtype=np.int32)
            if mode=='sum':
                return diff.sum(2,dtype=np.int32)
            state=score=0
            for line in (range(6,-1,-1) if mode=='reverse' else range(7)):
                state=(state+diff[:,:,line]+1)//2
                score=score+state
            return score
        result.append(np.hstack([energy(b)-energy(a) for a,b in table]))
    return np.vstack(result).astype('f')/2000.

def restrictions():
    """The first eight bits come from RET, the last two from the first offset."""
    m=np.zeros(450,'f')
    m[:8]=np.unpackbits(np.array([0xc3],'u1'),bitorder='little').astype('f')*2-1
    m[-2:]=np.unpackbits(np.array([PAIRS[4]],'u1'),bitorder='little')[:2].astype('f')*2-1
    return m.reshape(10,45)[::-1].T.copy()

def encode(w):
    selectors=(w.T[::-1].ravel()>0).astype('u1')
    table=np.array(PAIRS,'u1').reshape(3,2)[::-1].ravel()
    require(np.array_equal(selectors[-2:],np.unpackbits(table,bitorder='little')[:2]),'Last two bits disagree')
    prefix=np.packbits(selectors[:-2],bitorder='little').tobytes()
    require(prefix[0]==0xc3,'First byte must be RET')
    return prefix+table.tobytes()

def replay(A,y,initial,stop=(9,-1),seed=80551):
    bank={}
    pattern=restrictions()
    def objective(rec):
        v=rec[1]
        return v[0]+.31*v[4]-.15*(v[1]+.3*v[5])-.19*(v[2]+.3*v[6])
    for u in range(stop[0]+1):
        r=np.random.default_rng(seed+u)
        kind=['raw','sqrt','rms','raw','l1','lmax','sqrt','raw'][u%8]
        s=r.uniform(.53,.71)
        F=weighted(A,kind) if kind!='raw' else A
        if kind!='raw':F=F*np.sqrt((A*A).mean())
        solver=Joint(F,y,pattern)
        top=sorted(bank.values(),key=lambda rec:-objective(rec))[:20]
        if u==0:
            V=unpack(initial,45)
        elif r.random()<.30:
            V=solver.init(r,s,1600)
        else:
            V=unpack(top[int(r.random()**2*len(top))][0],45)
            if r.random()<.7:
                U=unpack(top[int(r.random()**2*len(top))][0],45) if r.random()<.6 else unpack(initial,45)
                V=np.where(r.random((1,10))<r.uniform(.12,.70),U,V)
        maxnoise=float(10**r.uniform(-3.88,-3.12))
        peak=float(r.uniform(.39,.75))
        # Epoch -1 is the new or recombined genome, before any local search.
        for i in range(-1,23):
            t=i/22
            alpha=.0 if t<.50 else (.21 if t<.68 else peak)
            temp=maxnoise*((.55-t)/.55)**1.35 if t<.55 else maxnoise*.29*((1-t)/.45)**1.25
            group=1 if (u==0 or r.random()<.70) else 2
            if i==-1:
                V=np.where(pattern,pattern,np.sign(V))
            elif group==1:
                V,_=solver.step(V,r,s*(1+alpha*.96),alpha,temp,1550,34,bs=20000 if t<.53 else 42000,evals=12,disturb=.12)
            else:
                V,_=solver.pair(V,r,s*(1+alpha*.96),alpha,temp,1700,38,bs=16500 if t<.53 else 36000,evals=9,group=group,frac=r.uniform(.47,.86),guided=.77)
            h=bits(V)
            if h not in bank:
                bank[h]=(h,report(A,y,np.sign(V)*.72))
            if (u,i)==stop:
                return encode(V)
        print('Finished population step',u,'unique candidates',len(bank),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'data')
    p.add_argument('--download',action='store_true')
    a=p.parse_args()
    x,y=read(a.data,a.download)
    start=(ROOT/'initial.hex').read_text().strip()
    payload=replay(features(x),np.frombuffer(y,'u1'),start)
    print('Learned payload',payload.hex(),flush=True)
    require(payload==(ROOT/'classifier.bin').read_bytes()[82:],'Replay diverged. BLAS or floating-point tie ordering can change training.')
    print('All 62 bytes match.')
