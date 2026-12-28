"""Recreate the search from the training archives, starting with no learned weights."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
from time import monotonic
os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
from model import Model, read, require, HERE, sha, np
from binary import bits, unpack, weighted, report
from optimize import BankFit, Propose, gather, relative, make_cost, choose

def scale0(A):
    G = A[:50000].astype('d').T @ A[:50000].astype('d') / 50000
    det = np.log(np.linalg.eigvalsh(G + 0.02 * np.eye(len(G)))).mean()
    return float(np.clip(1.38 * np.exp(-0.4 * (det + 1.99)), 0.53, 2.4))

def grade2(z):
    v = z[-1]
    return v[0] + 0.31 * v[4] - 0.095 * (v[1] + 0.3 * v[5]) - 0.23 * (v[2] + 0.32 * v[6])

def initial(c, g, A, y, tot):
    """Fit from random starts and recombine earlier digit rows."""
    scale = scale0(A)
    pat = c.fixed()
    D = {}
    for run in range(tot):
        seed = 347860 + g * 1000 + run
        r = np.random.default_rng(seed)
        kind = r.choice(['sqrt', 'raw', 'l1', 'rms', 'sqrt', 'raw', 'raw', 'l1', 'inv'])
        F = weighted(A, kind)
        s = scale * r.uniform(0.7, 1.08)
        B = BankFit(F, y, pat)
        top = sorted(D.values(), key=grade2, reverse=True)[:50]

        def pick():
            return unpack(top[int(r.random() ** 2 * len(top))][4], c.N)
        if not top or r.random() < 0.21:
            V = B.init(r, s, 1700)
        else:
            V = pick()
            U = pick() if r.random() < 0.76 else B.init(r, s, 1120)
            if r.random() < 0.69:
                V = np.where(r.random((1, 10)) < r.uniform(0.12, 0.7), U, V)
            if r.random() < 0.22:
                V = np.where(r.random((c.N, 1)) < r.uniform(0.05, 0.4), U, V)
        nz = float(10 ** r.uniform(-3.85, -3.04))
        hi = r.uniform(0.36, 0.79)
        hard = r.uniform(0.05, 0.92)
        slack = r.uniform(0.0, 0.44)
        ratio = r.uniform(0.47, 0.87)
        bag = gather(D, c) if D else None
        mode = int(r.choice([0, 1, 1, 2]))
        for i in range(20):
            t = i / 19
            alpha = 0.0 if i < 8 else 0.24 if i < 13 else hi
            temp = nz * (1 - i / 9) ** 1.37 if i < 9 else nz * 0.26 * ((19 - i) / 10) ** 1.4
            if i >= 6 and bag and (i >= 16 or (mode and r.random() < mode * 0.32)):
                V = B.passdb(V, r, s * (1 + alpha * 0.88), alpha, temp, bag, width=1600, keep=80, mag=2.83 - 2.49 * t, ratio=ratio * (0.3 + 0.7 * t), sh=slack * (1 - t), hard=hard * t)
            elif i >= 3 and r.random() < 0.23:
                V, ch = B.pair(V, r, s * (1 + alpha * 0.94), alpha, temp, 1950, 38, bs=17000 if t < 0.53 else 30000, evals=10, group=2, frac=r.uniform(0.42, 0.9), guided=0.71)
            else:
                V, ch = B.step(V, r, s * (1 + alpha * 0.94), alpha, temp, 1570, 35, bs=18000 if t < 0.53 else 41000, evals=12, disturb=0.13)
            b = bits(V)
            if b in D:
                continue
            L = report(A, y, np.sign(V) * scale * 1.12)
            z = [asdict(c), {}, c.bitcount, [g, seed, run, i, str(kind), s, nz, hi, hard, slack, ratio, mode], b, L.tolist()]
            D[b] = z
    return D

def pairs(c, g, A, y, D, steps=28):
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
            V, ch = B.improve(V, r, s * (1 + al * 0.85), al, nz * (1 - t) ** 1.2, bag, width, slack * (1.0 - t), hard * t ** 2, maxrows=38 if epoch < 6 else 48, repeat=1 if epoch < 5 else 2)
            b = bits(V)
            if b in D:
                continue
            L = report(A, y, np.sign(V) * s0 * 1.12)
            z = [asdict(c), {}, c.bitcount, [seed, run, epoch, str(kind), s, nz, hard, slack, hi, lo], b, L.tolist()]
            D[b] = z

def graph_search(c, g, A, y, D, rounds=52, width0=128, start=0):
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
            L = report(A, y, v * base * 1.12)
            node = [asdict(c), {}, c.bitcount, [g, epoch, seed, kind, width, slack, hard, alpha, line.tolist()], h, L.tolist()]
            D[h] = node

def change(A, v):
    h, w = A.shape[-2:]
    yy, xx = np.mgrid[:h, :w].astype('f') - 13.5
    dx, dy, skew, turn, sy, sx = v
    y = yy * (1.0 + sy) + turn * xx + dy + 13.5
    x = xx * (1.0 + sx) + (skew - turn) * yy + dx + 13.5
    i = np.floor(y).astype('i')
    j = np.floor(x).astype('i')
    fy = y - i
    fx = x - j

    def piece(i, j, coeff):
        mask = (i >= 0) & (i < h) & (j >= 0) & (j < w)
        return A[:, i.clip(0, h - 1), j.clip(0, w - 1)] * (mask * coeff)[None].astype('f')
    return np.rint(piece(i, j, (1.0 - fy) * (1.0 - fx)) + piece(i + 1, j, fy * (1.0 - fx)) + piece(i, j + 1, (1.0 - fy) * fx) + piece(i + 1, j + 1, fy * fx)).clip(0, 255).astype('u1')

def changes():
    for dx, dy in ((0.42, 0), (-0.42, 0), (0, 0.42), (0, -0.42)):
        yield (dx, dy, 0, 0, 0, 0)
    for s in (-1, 1):
        yield (0, 0, s * 0.081, 0, 0, 0)
        yield (0, 0, 0, s * 0.048, 0, 0)
        yield (0, 0, 0, 0, s * 0.055, -s * 0.055)

def select(c, D, x, y):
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
    W = np.stack([unpack(z[4], c.N) for z in ds])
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

def replay(run,x,y):
    audit = json.loads((HERE/'selection.json').read_text())[str(run)]
    c = Model(audit['program_bytes'],audit['balanced'])
    a = c.make(x)
    print('Run',run,'from scratch',c,flush=True)
    t = monotonic()
    def summary(stage, pool):
        digest=sha(''.join(pool).encode())
        print(stage,len(pool),'candidates',digest,'seconds',round(monotonic()-t,1),flush=True)
        return digest
    pool = initial(c,run,a,y,24 if c.balanced else 25)
    summary('Initial',pool)
    pairs(c,run,a,y,pool)
    summary('Paired',pool)
    graph_search(c,run,a,y,pool)
    digest=summary('All',pool)
    outcome = select(c,pool,x,y)
    score,z,robustness=outcome[0]
    program=c.encode(unpack(z[4],c.N))
    print('Best rank score',score,'SHA-256',sha(program),flush=True)
    require(audit['best_weight_bits']==z[4] and abs(audit['rank_score']-score)<1e-8, 'Selected fit changed. BLAS or C++ library differences may affect optimization.')
    require(audit['pool_digest']==digest and audit['pool']==len(pool), 'The optimization path changed')
    print('Full population and selected fit matched',flush=True)
    return score,program

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=HERE/'data')
    p.add_argument('--download',action='store_true')
    p.add_argument('--sizes',nargs='+',type=int,choices=(84,85,86),default=[84,85,86])
    p.add_argument('--all-layouts',action='store_true',help='Also rerun the alternate layouts at 85 and 86 bytes.')
    a=p.parse_args()
    x,y=read(a.data,a.download)
    frozen=json.loads((HERE/'frozen.json').read_text())['entries']
    for size in a.sizes:
        runs={84:[342],85:[341,361],86:[340,360]}[size] if a.all_layouts else [frozen[str(size)]['run']]
        score,program=max((replay(run,x,y) for run in runs),key=lambda p:p[0])
        require(program==(HERE/f'digit{size}.jelly').read_bytes(), 'Program bytes changed')
        print(size,'bytes, every byte reproduced.',flush=True)
