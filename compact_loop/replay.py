"""Fit two 310-bit readouts with matching seeds, starts and search budgets."""
import argparse
import os
os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
from shared import ROOT,HERE,NETWORK,encode,np,read,sha,require
from train import initial, grade2, scale0, report, weighted, unpack, bits, gather, Propose
from train import change, changes, relative, make_cost, choose, json, asdict, Path
from refine import shifted_features

def feedback_features(A,V,d):
    if not d:return A
    B=A.copy()
    B[:,:10]+=(A@((V+1.)*.5))/d
    return B

def effective(V,d):
    if not d:return V
    # In signed coordinates the common term is irrelevant to argmax and loss.
    return V+((V+1.)*.5)@(V[:10]/d)

def measure(A,y,V,scale,d):
    return report(A,y,effective(np.sign(V),d)*scale)

def stage2(c, g, A, y, D, d, steps=12):
    """Rerank candidates by the joint top-one margin of pairs of digits."""
    s0 = scale0(A)
    for run in range(steps):
        seed = 809157 + g * 300 + run
        r = np.random.default_rng(seed)
        kind = r.choice(['sqrt', 'l1', 'rms', 'raw', 'raw', 'raw', 'l1', 'sqrt', 'inv'])
        F = weighted(A, kind)
        s = s0 * r.uniform(0.71, 0.99)
        B = Propose(F, y, c.fixed())
        bag = gather(D, c)
        top = sorted(D.values(), key=grade2, reverse=True)[:50]

        def pick():
            return unpack(top[int(r.random() ** 2.5 * len(top))][4], c.N)
        V = pick()
        if run and r.random() < 0.8:
            V = np.where(r.random((1, 10)) < r.uniform(0.21, 0.6), pick(), V)
        nz = float(10 ** r.uniform(-3.64, -2.95))
        hard = r.uniform(0.08, 1.1)
        slack = r.uniform(0.06, 0.5)
        hi = r.uniform(2.4, 4.7)
        lo = r.uniform(0.19, 0.89)
        for epoch in range(11):
            t = epoch / 10
            width = hi * (1.0 - t) ** 1.17 + lo
            al = 0.0 if epoch < 3 else 0.24 if epoch < 7 else 0.55
            B.X = feedback_features(F[:50000],np.sign(V),d)
            V, ch = B.improve(V, r, s * (1 + al * 0.85), al, nz * (1 - t) ** 1.2, bag, width, slack * (1.0 - t), hard * t ** 2, maxrows=38 if epoch < 6 else 48, repeat=1 if epoch < 5 else 2)
            b = bits(V)
            if b in D:
                continue
            L = measure(A, y, V, s0 * 1.12, d)
            z = [asdict(c), {}, c.bitcount, [seed, run, epoch, str(kind), s, nz, hard, slack, hi, lo], b, L.tolist()]
            D[b] = z

def stage3(c, g, A, y, D, d, rounds=18, width0=112, start=0):
    """Select ten rows together using the weighted cost of pairwise errors."""
    base = scale0(A)
    pat = c.fixed()
    for epoch in range(start, rounds + start):
        seed = 256733 + g * 701 + epoch
        r = np.random.default_rng(seed)
        kind = str(r.choice(['sqrt', 'l1', 'rms', 'inv', 'raw', 'raw', 'raw']))
        F = weighted(A, kind)[:50000]
        scale = base * r.uniform(0.7, 0.97)
        S = Propose(F, y, pat)
        best = sorted(D.values(), key=grade2, reverse=True)
        W0 = unpack(best[int(r.random() ** 3 * min(70, len(D)))][4], c.N)
        width = float(10 ** r.uniform(-0.48, 0.61))
        slack = width * r.uniform(0.0, 0.48)
        hard = float(r.uniform(0.03, 0.52))
        k = width0
        bag = gather(D, c)
        width2 = max(width, 1.66)
        V = W0.copy()
        if r.random() < 0.54:
            W1 = unpack(best[int(r.random() ** 2 * 0.3 * len(D))][4], c.N)
            V = np.where(r.random((1, 10)) < r.uniform(0.13, 0.74), W1, W0)
        F = feedback_features(F,V,d)
        S.X = F
        Z = F @ V
        nopt = int(k * r.uniform(0.36, 0.86))
        ww = []
        for j in range(10):
            alt = S.rows(V, Z, j, r, bag, scale, r.uniform(0.0, 0.42), width2, slack, hard, maxrows=nopt, repeat=2)
            pool = bag[j]
            front = pool[:r.integers(k // 5, k // 2)]
            order = np.argsort(np.arange(len(pool)) * r.uniform(0.0, 1.0, len(pool)) ** 2)
            q = np.vstack((W0[:, j], front, alt, pool[order]))
            q = q[np.sort(np.unique(q, axis=0, return_index=True)[1])]
            if len(q) < k:
                q = np.concatenate((q, q[r.integers(len(q), size=k - len(q))]))
            ww.append(q[:k])
        W = np.stack(ww)
        idx = np.arange(len(F))
        alpha = r.uniform(0.35, 2.1)
        weight = relative(F, y, W0, r.uniform(0.75, 3.8), r, alpha, idx)
        C = make_cost(F, y[idx], W, weight, width, slack, hard)
        z, cost = choose(C, r, 260, 55, hot=r.uniform(0.0006, 0.0023))
        z = z[np.argsort(cost)]
        z = z[np.sort(np.unique(z, axis=0, return_index=True)[1])]
        for line in z[:38]:
            v = W[np.arange(10), line].T.copy()
            h = bits(v)
            if h in D:
                continue
            assert not ((pat != 0) & (pat != v)).any()
            L = measure(A, y, v, base * 1.12, d)
            node = [asdict(c), {}, c.bitcount, [g, epoch, seed, kind, width, slack, hard, alpha, line.tolist()], h, L.tolist()]
            D[h] = node

def rank(c, D, x, y, d):
    """Score the shortlist on small transformations of training and validation images."""
    n = 4200
    rng = np.random.default_rng(411281)
    J = np.r_[rng.choice(50000, n, False), 50000 + rng.choice(10000, n, False)]
    F = np.stack([c.make(change(x[J], delta)) for delta in changes()])
    y = y[J]
    limit = 110
    ds = sorted(D.values(), key=grade2, reverse=True)[:limit]
    if len(ds) > limit // 2:
        ds += [z for z in sorted(D.values(), key=lambda z: z[-1][4] - 0.11 * z[-1][5], reverse=True)[:28] if z not in ds]
    W = np.stack([effective(unpack(z[4], c.N),d) for z in ds])
    allacc = []
    for A in F:
        pred = (A @ W).argmax(2)
        allacc.append((pred == y).reshape(len(ds), 2, n).mean(-1))
    M = np.asarray(allacc)

    def q(z, j):
        v = z[-1]
        tr, va = M[:, j].mean(0)
        return float(v[0] + 0.43 * v[4] + 0.23 * tr + 0.22 * va - 0.082 * (v[1] + 0.5 * v[5]) - 0.22 * (v[2] + 0.5 * v[6]))
    rows = sorted([(q(z, j), z, M[:, j].tolist()) for j, z in enumerate(ds)], key=lambda p: -p[0])
    return rows


def reinforce(c,g,A,y,views,D,d,rounds=20):
    """Refine the best digit combinations on mixtures of raw and perturbed samples."""
    base = scale0(A)
    for run in range(rounds):
        seed = 804257 + g * 200 + run
        rng = np.random.default_rng(seed)
        kind = str(rng.choice(['sqrt','l1','rms','sqrt','raw','raw','raw','inv']))
        view_id = int(rng.integers(len(views)))
        fraction = rng.uniform(.10,.51)
        train = A.copy()
        idx = np.flatnonzero(rng.random(50000)<fraction)
        train[idx] = views[view_id,idx]
        F = weighted(train,kind)
        solver = Propose(F,y,c.fixed())
        s = base*rng.uniform(.68,1.)
        bank = gather(D,c)
        front = sorted(D.values(),key=grade2,reverse=True)[:110]
        def pick():
            return unpack(front[int(len(front)*rng.random()**2.5)][4],c.N)
        V = pick()
        if rng.random()<.78:
            V = np.where(rng.random((1,10))<rng.uniform(.14,.66),pick(),V)
        noise = float(10**rng.uniform(-3.9,-3.02))
        hard = rng.uniform(.16,.95)
        slack = rng.uniform(.11,.47)
        hi,lo = rng.uniform(2.4,4.6),rng.uniform(.20,.80)
        for epoch in range(10):
            t = epoch/9
            width = hi*(1.-t)**1.17+lo
            alpha = .0 if epoch<3 else (.24 if epoch<6 else .55)
            solver.X = feedback_features(F[:50000],np.sign(V),d)
            V,_ = solver.improve(V,rng,s*(1+alpha*.85),alpha,noise*(1.-t)**1.2,bank,width,
                                 min(slack*(1.-t),width*.71),hard*t*t,maxrows=41 if epoch<5 else 50,
                                 repeat=1 if epoch<5 else 2)
            h = bits(V)
            if h in D:
                continue
            L = measure(A,y,V,base*1.12,d)
            D[h] = [asdict(c),{},c.bitcount,[g,'augment',seed,run,epoch,kind,view_id,fraction],h,L.tolist()]



def run(data,download,sizes):
    c=NETWORK
    g=503
    x,y=read(data,download)
    A=c.make(x)
    trace=json.loads((HERE/'locked.json').read_text())
    def check(pool,stage,entry):
        actual = [len(pool), sha(''.join(pool).encode())]
        require(entry['stages'][stage]==actual,'Different candidates at '+stage)
        print(stage,len(pool),'candidates matched',flush=True)
    starts=initial(c,g,A,y,10)
    views=shifted_features(c,x)
    for size in sizes:
        d=16 if size==86 else 0
        meta=trace['entries'][str(size)]
        print('Replaying',size,'bytes',flush=True)
        D={k:list(z) for k,z in starts.items()}
        scale=scale0(A)*1.12
        if d:
            for z in D.values():
                z[-1]=measure(A,y,unpack(z[4],c.N),scale,d).tolist()
        check(D,'init',meta)
        stage2(c,g,A,y,D,d)
        check(D,'paired',meta)
        stage3(c,g,A,y,D,d)
        check(D,'graph',meta)
        first=rank(c,D,x,y,d)[0]
        reinforce(c,g,A,y,views,D,d)
        check(D,'augmented',meta)
        stage3(c,g,A,y,D,d,rounds=24,width0=148,start=18)
        check(D,'mixed',meta)
        last=rank(c,D,x,y,d)[0]
        winner=max([first,last],key=lambda item:item[0])
        W=(unpack(winner[1][4],c.N)+1.)*.5
        raw=encode(W,size)
        require(abs(winner[0]-meta['selection_score'])<1.e-8,'Different selection score')
        require(raw.hex()==meta['hex'],'Different result')
        print(size,'bytes reproduced',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--download',action='store_true')
    p.add_argument('--data',type=Path,default=ROOT/'data')
    p.add_argument('--sizes',type=int,nargs='+',choices=(79,86),default=[79,86])
    args=p.parse_args()
    run(args.data,args.download,args.sizes)
