"""Reproduce the selected training run, using only training IDX files.
The hand-chosen architecture and the eight selected displacements are fixed.
Floating point libraries and C++ tie ordering can affect the search path.
"""
import argparse
import ctypes as ct
import gzip
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import urllib.request

os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np

ROOT = Path(__file__).resolve().parent
TRAIN = {
    'train-images-idx3-ubyte.gz': '440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609',
    'train-labels-idx1-ubyte.gz': '3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c',
}
PAIRS = [(56,26), (58,55), (0,2), (81,0)]
N = 50000

def dataset(fetch):
    out = []
    for name, digest in TRAIN.items():
        path = ROOT/'data'/name
        if not path.exists() and fetch:
            url = 'https://storage.googleapis.com/cvdf-datasets/mnist/'+name
            with urllib.request.urlopen(url,timeout=60) as response:
                raw = response.read()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError('Bad download')
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(raw)
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError('Bad hash for '+name)
        out.append(gzip.decompress(raw))
    images,labels = out
    return np.frombuffer(images,'u1',offset=16).reshape(60000,784), np.frombuffer(labels,'u1',offset=8)

def features(x):
    # Each bit selects one of two sums. The difference is sufficient during
    # training because any term common to all ten logits cancels in argmax.
    start = np.array([32+140*i+6*j for i in range(4) for j in range(3)])
    ix = (start[:,None,None]+np.arange(8)[:,None]*28+np.arange(8)).reshape(12,64)
    output = np.empty((len(x),4,12),'f')
    for start in range(0,len(x),500):
        v = x[start:start+500].astype('i2')
        p = v[:,ix]
        for j,(a,b) in enumerate(PAIRS):
            output[start:start+len(v),j] = (abs(p-v[:,ix+b])-abs(p-v[:,ix+a])).sum(2)
    return output.reshape(-1,48)/2000

def search(H,g,scale,width,order,count=1):
    """Factor a quadratic objective into a sequence of squared residuals."""
    n = len(H)
    L = np.linalg.cholesky(H[order][:,order][::-1,::-1]).T[::-1,::-1].copy()
    target = np.linalg.solve(L.T,g[order]/scale)
    values = np.array([-1,1],'f')
    out = np.empty((count,n),'f')
    arrays = [values,L,target,out]
    if not all(a.flags.c_contiguous and a.dtype == np.float32 for a in arrays):
        raise ValueError('Expected contiguous float32 arrays')
    used = lib.beam(n,2,width,*[ct.c_void_p(a.ctypes.data) for a in arrays],count)
    return out[:used,np.argsort(order)]*scale

def initialize(A,y,G,ridge,rng,scale):
    Y = np.eye(10,dtype='f')[y]
    K = np.linalg.inv(G+np.eye(48,dtype='f')*(.0007*np.trace(G)/48))
    W = K@(A.T@Y)*7
    for _ in range(100):
        z = A@W
        z -= z.max(1,keepdims=True)
        np.exp(z,out=z)
        z /= z.sum(1,keepdims=True)
        W += 4*K@(A.T@(Y-z))
    order = np.argsort(np.linalg.inv(G+ridge).diagonal()*rng.uniform(.7,1.3,size=48))
    return np.stack([search(G+ridge,G@w,scale,2000,order)[0] for w in W.T],axis=1)

def stage(A,y,weights=None):
    """Condition on the other nine digits, approximate loss locally, then
    evaluate a shortlist against the actual loss. Replay the selected epochs."""
    refine = weights is not None
    scale, seed, width, count, epochs, schedule, temp = (
        (.94,5,1000,24,6,18,.00012) if refine else (.62,12,2000,40,21,35,.0004))
    rng = np.random.default_rng(seed)
    G = A.T@A
    ridge = np.eye(48,dtype='f')*(.0001*np.trace(G)/48)
    W = np.sign(weights)*scale if refine else initialize(A,y,G,ridge,rng,scale)
    z = A@W
    alpha = .48
    for epoch in range(epochs):
        noise = temp*(1-epoch/(schedule-1))**1.4
        for j in rng.permutation(10):
            alt = z.copy()
            alt[:,j] = -10000.
            target = (y==j).astype('f')
            if refine:
                mx = alt.max(1)
                offset = np.log(np.exp(alt-mx[:,None]).sum(1))+mx
                bad = (offset-alt[np.arange(N),y])*(1-target)
            else:
                offset = np.log(np.exp(alt).sum(1))
            u = W[:,j].copy()
            for step in range(rng.choice([1,1,1,2] if refine else [1,1,2,3])):
                scores = A@u-offset
                p = 1/(1+np.exp(-scores))
                if refine:
                    # Reduce the influence of large outlier losses.
                    weight = np.where(target==1,p,(1-p)*np.exp(-bad))
                    weight = np.maximum(.00001,weight)**(alpha*rng.uniform(.65,1.3))
                    g = A.T@((target-p)*weight)
                    H = A.T@(A*(weight*p*(1-p))[:,None])+ridge*.1+G*rng.uniform(.00001,.0002)
                    u += np.linalg.solve(H,g)*rng.uniform(.65,1.35)
                else:
                    g = A.T@(target-p)
                    H = A.T@(A*(p*(1-p))[:,None])+ridge*.1+G*rng.uniform(.00005,.00035)
                    u += np.linalg.solve(H,g)*(.8 if step==0 else .7)
            if rng.random() < (.6 if refine else .5):
                order = rng.permutation(48)
            else:
                spread = .65 if refine else .5
                order = np.argsort(np.linalg.inv(H).diagonal()*rng.uniform(1-spread,1+spread,size=48))
            candidates = np.vstack([W[:,j],search(H,H@u,scale,width,order,count)])
            def loss(logits,t,penalty):
                costs = np.log1p(np.exp(logits))-logits*t[:,None]
                if refine:
                    costs = -np.exp(-alpha*(costs+penalty[:,None]))
                return costs.mean(0)
            ids = rng.integers(N,size=4096)
            approx = loss(A[ids]@candidates.T-offset[ids,None],target[ids],bad[ids] if refine else None)
            shortlist = np.r_[0,np.argsort(approx[1:])[:8 if refine else 7]+1]
            costs = loss(A@candidates[shortlist].T-offset[:,None],target,bad if refine else None)
            pick = shortlist[(costs-noise*rng.gumbel(size=len(costs))).argmin()]
            if pick and np.any(W[:,j]!=candidates[pick]):
                W[:,j] = candidates[pick]
                z[:,j] = A@candidates[pick]
    return W

def main():
    global lib
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download',action='store_true')
    args = parser.parse_args()
    x,y = dataset(args.download)
    F = features(x)
    with tempfile.TemporaryDirectory() as tmp:
        so = Path(tmp)/'libbeam.so'
        flags = ['-dynamiclib'] if sys.platform=='darwin' else ['-shared','-fPIC']
        subprocess.run(['clang++','-O3','-ffast-math','-std=c++17',*flags,str(ROOT/'beam.cpp'),'-o',str(so)],check=True)
        lib = ct.CDLL(str(so))
        W = stage(F[:N],y[:N])
        W = stage(F[:N],y[:N],W)
    pred = (np.rint(F*2000).astype('i')@(W>0).astype('i')).argmax(1)
    print('Train',np.mean(pred[:N]==y[:N]),'Validation',np.mean(pred[N:]==y[N:]))
    packed = bytes(d+32 for pair in reversed(PAIRS) for d in pair)
    packed += np.packbits((W>0).T[::-1],bitorder='little').tobytes()
    print('Parameters',packed.hex())
    print('Identical to released parameters',packed==(ROOT/'classifier.bin').read_bytes()[-68:])

if __name__ == '__main__':
    main()
