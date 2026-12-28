"""Fit seven rounds of paired readout updates from the saved training population."""
from pathlib import Path
import os, subprocess, sys, tempfile, ctypes as ct, argparse
os.environ['VECLIB_MAXIMUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
from ablate import read, require, HERE, np
from binary import free_bits, unpack, weighted, search

def load_lib():
    with tempfile.TemporaryDirectory() as tmp:
        target=Path(tmp)/'duels.so'
        options=['-dynamiclib'] if sys.platform=='darwin' else ['-shared','-fPIC']
        subprocess.run(['c++','-std=c++17','-O3','-ffast-math',*options,str(HERE/'duels.cpp'),'-o',str(target)],check=True)
        return ct.CDLL(str(target))

library=load_lib()
def features(x):
    """Use single precision while fitting. Test inference uses the Jelly interpreter."""
    kernel=np.sin(np.outer(np.arange(1,8),np.arange(1,29))/10.).astype('f')[:,:24]
    arrays=[]
    for patch in np.array_split(x,1+len(x)//1024):
        u=patch.astype('f')
        for _ in range(8):
            u=(u[:,1:]+u[:,:-1]).transpose(0,2,1)
        u=np.sqrt(u).transpose(0,2,1)
        a=np.zeros_like(u)
        b=np.zeros_like(u)
        a[:,:-1]=u[:,:-1]-u[:,1:]
        b[:,:,:-1]=u[:,:,1:]-u[:,:,:-1]
        a[:,-1]=b[:,-1]
        b[:,-1]=0
        z=a+b*1j
        z=z*z
        data=kernel@np.stack([z.real,z.imag],1)@kernel.T
        arrays.append(np.stack([data[:,0],data[:,1]],-1).reshape(len(u),-1)[:,:35].copy())
    A=np.vstack(arrays)
    A/=float(np.sqrt(np.mean(np.abs(A)**2,dtype='d')))
    return A

def probs(X, W):
    P = X @ W
    P -= P.max(1, keepdims=True)
    np.exp(P, out=P)
    P /= P.sum(1, keepdims=True)
    return P

def margin(z, s, a, w, d, h, b):
    out = np.zeros(len(z), 'f')
    t = [np.ascontiguousarray(q, 'f') for q in (z, s, a, w)]
    assert t[0].shape == (len(z), len(s)) and len(a) == len(w) == len(s)
    ptr = lambda q: ct.c_void_p(q.ctypes.data)
    library.margin(len(s), len(z), *[ptr(q) for q in t], ct.c_float(1 / d), ct.c_float(h), ct.c_float(b), ptr(out))
    return out

def paired(A, B, Z, y, j, k, weight, width, slack, hard):
    assert width > slack >= 0 and hard >= 0 and (j != k)
    A = np.ascontiguousarray(A, 'f')
    B = np.ascontiguousarray(B, 'f')
    n, p = A.shape
    q = B.shape[1]
    assert len(y) == len(B) == len(Z) == n and len(weight) == n
    out = np.empty((p, q), 'f')
    t = np.where(y == j, 0, np.where(y == k, 1, 2)).astype('i')
    r = Z[np.arange(n), y].astype('f')
    U = Z.copy()
    U[:, [j, k]] = -1000000000.0
    U[np.arange(n), y] = -1000000000.0
    m = U.max(1).astype('f')
    weight = np.ascontiguousarray(weight, 'f')
    ptr = lambda x: ct.c_void_p(x.ctypes.data)
    code = library.duels(n, p, q, ptr(A), ptr(B), ptr(t), ptr(r), ptr(m), ptr(weight), ct.c_float(width), ct.c_float(slack), ct.c_float(hard), ptr(out))
    assert not code
    return out

class Propose:
    """Propose binary rows using conditional curvature, then compare pairs by margin."""

    def __init__(self, F, y, pattern=None, samples=50000):
        self.F = F
        self.y = y
        X = self.X = F[:samples].astype('f').copy()
        self.Y = np.eye(10, dtype='f')[y[:samples]]
        self.N = len(X)
        self.n = n = X.shape[1]
        D = X.astype('d')
        G = D.T @ D
        self.G = G.astype('f')
        reg = float(0.0001 * np.trace(G) / n)
        self.reg = np.eye(n, dtype='f') * reg
        self.pattern = pattern
        self.free = [np.flatnonzero(self.pattern[:, i] == 0) for i in range(10)]

    def rows(self, V, Z, c, r, bag, scale, alp, width, slack, hard, maxrows=40, repeat=2):
        ix = self.free[c]
        X = self.X
        N = self.N
        Y = self.y[:N]
        x = V[:, c]
        alt = Z.copy()
        alt[:, c] = -1000000000.0
        ma = alt.max(1)
        J = alt.argmax(1)
        t = self.Y[:, c]
        off = ma * scale + np.log(np.exp((alt - ma[:, None]) * scale).sum(1))
        bad = (off - Z[np.arange(N), Y] * scale) * (1.0 - t)
        variants = [x[None]]
        for i in range(repeat):
            ids = r.integers(N, size=17800)
            a = X[ids]
            u = x * scale
            if i and r.random() < 0.48:
                u = u + r.normal(size=self.n).astype('f') * r.uniform(0.06, 0.32)
            for _ in range(r.choice([1, 1, 2, 3])):
                p = 1.0 / (1.0 + np.exp(np.clip(off[ids] - a @ u, -75.0, 75.0)))
                prob = (t[ids] * p + (1.0 - t[ids]) * (1.0 - p)) * np.exp(-bad[ids])
                w = (prob + 1e-06) ** (alp * r.uniform(0.65, 1.16))
                g = a.T @ ((t[ids] - p) * w)
                H = a.T @ (a * (p * (1.0 - p) * w)[:, None]) + len(a) / N * (self.reg * 0.13 + self.G * r.uniform(1.5e-05, 0.00026))
                u += np.linalg.solve(H, g) * r.uniform(0.66, 1.12)
            g = H @ (u - scale * self.pattern[:, c])
            H = H[np.ix_(ix, ix)]
            order = r.permutation(len(ix)) if r.random() < 0.54 else np.argsort(np.linalg.inv(H).diagonal() * r.uniform(0.3, 1.7, size=len(ix)))
            vals = search(H, g[ix], scale, (-1.0, 1.0), 1750, 91, order)
            choices = np.broadcast_to(x, (len(vals), self.n)).copy()
            choices[:, ix] = np.sign(vals)
            variants.append(choices)
        if r.random() < 0.9:
            i1, i2 = np.triu_indices(len(ix))
            e = np.eye(len(ix), dtype='f')
            flips = np.maximum(e[i1], e[i2])
            v = x[ix] * (1.0 - 2.0 * flips)
            cost = (v @ H * v).sum(1) * 0.5 * scale - v @ g[ix]
            v1 = np.broadcast_to(x, (70, self.n)).copy()
            v1[:, ix] = v[np.argpartition(cost, 70)[:70]]
            variants.append(v1)
        rows = bag[c]
        if len(rows) > 190:
            rows = rows[np.r_[:80, r.choice(np.arange(80, len(rows)), 110, False)]]
        variants.append(rows)
        W = np.vstack(variants)
        ids = np.sort(np.unique(np.packbits(W > 0, axis=1), axis=0, return_index=True)[1])
        W = W[ids]
        sub = r.integers(N, size=8600)
        weight = ((J[sub] == Y[sub]) | t[sub].astype(bool)).astype('f')
        vals = margin(W @ X[sub].T, t[sub] * 2.0 - 1.0, ma[sub], weight, width, slack, hard)
        vals += r.gumbel(size=len(W)).astype('f') * r.uniform(0.0, 0.0007)
        p = np.argsort(-vals)
        ids = np.r_[0, p[:maxrows - 5], np.arange(1, min(9, len(W)))]
        keep = ids[np.sort(np.unique(ids, return_index=True)[1])][:maxrows]
        return W[keep]

    def improve(self, V, r, scale, alp, nz, bag, width=1.3, slack=0.37, hard=0.2, maxrows=40, repeat=2):
        X = self.X
        N = self.N
        Y = self.y[:N]
        V = np.sign(V).copy()
        Z = X @ V
        P = probs(X, V * scale)
        C = P.T @ P
        rest = list(r.permutation(10))
        ch = 0
        weights = r.uniform(0.88, 1.12, size=N).astype('f') if nz else np.ones(N, 'f')
        while rest:
            j = rest.pop()
            if len(rest) > 1 and r.random() < 0.79:
                p = C[j, rest] ** r.uniform(0.7, 3.0)
                k = rest.pop(r.choice(len(rest), p=p / p.sum()))
            else:
                k = rest.pop()
            A = self.rows(V, Z, j, r, bag, scale, alp, width, slack, hard, maxrows, repeat)
            B = self.rows(V, Z, k, r, bag, scale, alp, width, slack, hard, maxrows, repeat)
            ZA = X @ A.T
            ZB = X @ B.T
            S = paired(ZA, ZB, Z, Y, j, k, weights, width, slack, hard)
            if nz:
                S += r.gumbel(size=S.shape) * nz
            a, b = np.unravel_index(S.argmax(), S.shape)
            if a:
                V[:, j] = A[a]
                Z[:, j] = ZA[:, a]
                ch += 1
            if b:
                V[:, k] = B[b]
                Z[:, k] = ZB[:, b]
                ch += 1
        return (V, ch)

def encode(w):
    digits=(w.T.ravel()>0).astype(int)
    require(digits[0]==1 and len(digits)==350,'Expected 350 bits')
    n=int(''.join(map(str,digits)),2)
    raw=[]
    while n:
        n,d=divmod(n-1,250)
        raw.append(d)
    return bytes(raw[::-1])

def replay(x,y):
    # First line ranks the resampling pool. Other lines encode earlier sign matrices.
    lines=(HERE/'population.txt').read_text().splitlines()
    X=np.stack([unpack(b,35) for b in lines[1:]])
    take=list(map(int,lines[0].split()))
    bag=[]
    for j in range(10):
        sub=X[:,:,j]
        first=np.unique(sub,axis=0,return_index=True)[1]
        bag.append(sub[np.sort(first)])
    A=features(x)
    G=A[:50000].astype('d').T@A[:50000].astype('d')/50000
    det=np.log(np.linalg.eigvalsh(G+.02*np.eye(len(G)))).mean()
    scale=float(np.clip(1.38*np.exp(-.4*(det+1.99)),.53,2.4))
    rng=np.random.default_rng(839461)
    kind=rng.choice(['sqrt','l1','rms','raw','raw','raw','l1','sqrt','inv'])
    F=weighted(A,kind)
    gain=scale*rng.uniform(.71,.99)
    solver=Propose(F,y,free_bits(35,350))
    def pick():
        return X[take[int(rng.random()**2.5*len(take))]].copy()
    V=pick()
    if rng.random()<.8:
        V=np.where(rng.random((1,10))<rng.uniform(.21,.6),pick(),V)
    noise=float(10**rng.uniform(-3.64,-2.95))
    hard=rng.uniform(.08,1.1)
    slack=rng.uniform(.06,.50)
    hi=rng.uniform(2.4,4.7)
    lo=rng.uniform(.19,.89)
    for epoch in range(7):
        t=epoch/10
        width=hi*(1.-t)**1.17+lo
        alpha=0. if epoch<3 else .24
        V,num=solver.improve(V,rng,gain*(1+alpha*.85),alpha,noise*(1-t)**1.2,bag,
                             width,slack*(1.-t),hard*t**2,maxrows=38 if epoch<6 else 48,
                             repeat=1 if epoch<5 else 2)
        print(epoch+1,'changed rows',num,'correct on fitting split',int(((A[:50000]@V).argmax(1)==y[:50000]).sum()),flush=True)
    return V

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=HERE/'data')
    p.add_argument('--download',action='store_true')
    a=p.parse_args()
    w=replay(*read(a.data,a.download))
    raw=encode(w)
    print('Packed literal',raw.hex())
    require(raw==(HERE/'eight.jelly').read_bytes()[32:76],'Training replay diverged. BLAS differences can affect optimization.')
    print('All 44 bytes of the weight literal matched.')
