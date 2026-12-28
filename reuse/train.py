"""Fit each readout from scratch with the same seeds and budget for one and two passes."""
import argparse
import json
import os
from pathlib import Path
import time
os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
from model import Network, np, read, require, HERE, sha
from binary import Binary, search, weighted, bits, unpack, ce

def soft(x):
    t = x - x.max(1, keepdims=True)
    e = np.exp(t)
    return e / e.sum(1, keepdims=True)

def score(X, y, W, c, s=1):
    return np.r_[ce(c.scores(X[:50000], W) * s, y[:50000]), ce(c.scores(X[50000:], W) * s, y[50000:])]

def grade(z):
    l = z[-1]
    return l[0] + 0.31 * l[4] - 0.095 * (l[1] + 0.3 * l[5]) - 0.23 * (l[2] + 0.32 * l[6])

def curvature(c, F, y, W, j, diag, s, al, rg):
    """Gradient and curvature of the tied softmax fit with a fixed diagonal bit."""
    n, d = F.shape
    a = abs(c.scale)
    t2 = 2.0 * float(np.sign(c.scale))
    H = F @ W
    G = H * a if c.passes == 2 else np.zeros_like(H)
    Z = F[:, :10] / a + t2 * H + G @ W[:10] if c.passes == 2 else F[:, :10] * (2.0 / a) + t2 * H
    pp = soft(Z * s)
    t = (y == j).astype('f')
    p = pp[:, j].copy()
    weight = (pp[np.arange(n), y] + 1e-08) ** al
    coef = W[j].copy() * a if c.passes == 2 else np.zeros(10, dtype=W.dtype)
    coef[j] = diag * a + t2 if c.passes == 2 else t2
    q = pp @ coef
    r = F.T @ (weight * (coef[y] - q))
    r[:10] += G.T @ (weight * (t - p))
    B = F.T @ (F * (weight * (pp @ coef ** 2 - q * q))[:, None])
    B[:10, :10] += G.T @ (G * (weight * p * (1 - p))[:, None])
    v = F.T @ (G * (weight * p * (coef[j] - q))[:, None])
    B[:, :10] += v
    B[:10, :] += v.T
    B += np.eye(d, dtype='f') * (np.trace(B) / d * rg + 0.002)
    return (B, r / s)

def proposals(c, X, y, W, j, s, al, r, sub=14700, mx=36, repeat=1):
    """Search both possible diagonal bits and include all feasible one-bit moves."""
    x = W[:, j].copy()
    n, d = X.shape
    opts = [x[None]]
    for it in range(repeat):
        ids = r.integers(n, size=sub)
        F = X[ids]
        Y = y[ids]
        v = W.copy()
        for k in [int(x[j])] if j == 0 else [int(x[j]), 1 - int(x[j])]:
            v[j, j] = k
            ix = np.r_[:j, j + 1:d]
            B, rhs = curvature(c, F, Y, v, j, k, s, al, 10.0 ** r.uniform(-3.3, -1.7))
            M = B[np.ix_(ix, ix)]
            g = M @ x[ix] + rhs[ix]
            order = r.permutation(len(ix)) if r.random() < 0.54 else np.argsort(np.linalg.inv(M).diagonal() * r.uniform(0.3, 1.7, size=len(ix)))
            vals = search(M, g, 1.0, (0.0, 1.0), 1300, mx, order)
            choices = np.tile(x, (len(vals), 1))
            choices[:, ix] = vals
            choices[:, j] = k
            opts.append(choices)
            if it == 0:
                flips = np.tile(v[:, j], (len(ix), 1))
                flips[np.arange(len(ix)), ix] = 1 - x[ix]
                opts.append(flips)
    Q = np.vstack(opts)
    return Q[np.sort(np.unique(Q, axis=0, return_index=True)[1])]

def ranked(c, X, y, W, U, j, s, alpha, width=2.0, hard=0.0):
    """Group rival scores by whether their readout uses hidden state j."""
    n = len(X)
    a = abs(c.scale)
    t2 = 2.0 * float(np.sign(c.scale))
    H = X @ W
    G = H * a if c.passes == 2 else np.zeros_like(H)
    Z = X[:, :10] / a + t2 * H + G @ W[:10] if c.passes == 2 else X[:, :10] * (2.0 / a) + t2 * H
    H2 = U @ X.T
    dh = a * (H2 - H[:, j]) if c.passes == 2 else np.zeros_like(H2)
    new = U[:, :10] @ G.T + U[:, j, None] * dh + t2 * H2 + (X[:, j] / a if c.passes == 2 else X[:, j] * (2.0 / a))
    m0 = W[j] == 0
    m1 = ~m0
    m0[j] = m1[j] = False
    if width:
        target = Z[np.arange(n), y]
        shifted = Z.copy()
        shifted[np.arange(n), y] = -100000000.0
        z0 = shifted[:, m0].max(1, initial=-100000000.0)
        z1 = shifted[:, m1].max(1, initial=-100000000.0)
        difference = np.where(y == j, new, target + dh * W[j, y]) - np.maximum(np.maximum(z0, z1 + dh), np.where(y == j, -100000000.0, new))
        m = np.clip((difference - width * 0.12) / width, -1, 1)
        return (m * (1.5 - 0.5 * m * m) + hard * np.sign(difference)).mean(1)
    else:
        z = Z * s
        z -= z.max(1, keepdims=True)
        den = np.exp(z)
        z0 = np.log(den[:, m0].sum(1) + 1e-36)
        z1 = np.log(den[:, m1].sum(1) + 1e-36)
        new = new * s - (Z * s).max(1)
        v1 = z1 + dh * s
        val = np.where(y == j, new, z[np.arange(n), y] + dh * s * W[j, y])
        u = np.maximum(np.maximum(z0, v1), new)
        cost = np.log(np.exp(v1 - u) + np.exp(z0 - u) + np.exp(new - u)) + u - val
        if alpha:
            cost = -np.exp(-alpha * cost) / alpha
        return -cost.mean(1)

def improve(c, X, y, W, r, s, alp, nz, width, hard, bag=None):
    X = X[:50000]
    y = y[:50000]
    N = len(X)
    ch = 0
    W = W.copy()
    for j in r.permutation(10):
        U = proposals(c, X, y, W, j, s, alp, r)
        if bag:
            z = np.vstack([U, bag[j]])
            U = z[np.sort(np.unique(z, axis=0, return_index=True)[1])]
        ids = r.integers(N, size=4350)
        first = ranked(c, X[ids], y[ids], W, U, j, s, alp, width, hard)
        fav = np.r_[0, np.argsort(-first[1:])[:12] + 1, 1, 2, 3]
        U = U[fav]
        v = ranked(c, X, y, W, U, j, s, alp, width, hard)
        idx = (v + r.gumbel(size=len(v)) * nz).argmax()
        if idx and np.any(U[idx] != W[:, j]):
            W[:, j] = U[idx]
            ch += 1
    return (W, ch)

def initialize(c, V, y, r):
    pat = np.zeros((c.length, 10), 'f')
    pat[0, 0] = 1.0
    F = V[:50000]
    G = F.astype('d').T @ F.astype('d') / len(F)
    base = float(np.clip(1.38 * np.exp(-0.4 * (np.log(np.linalg.eigvalsh(G + 0.02 * np.eye(len(G)))).mean() + 1.99)), 0.53, 2.4))
    fit = Binary(V, y, pat)
    gain = base * r.uniform(0.8, 1.08)
    w = fit.init(r, gain, 1480)
    for t in range(7):
        w, _ = fit.step(w, r, gain, 0.0 if t < 5 else 0.22, 0.0003 * (1 - t / 6) ** 1.5, 1450, 29, bs=26000)
    return (w > 0).astype('f')

def go(g, passes, x, y, starts=9, epochs=17):
    c = Network(length=45, passes=passes)
    F = c.features(x)
    X = F.astype('f')
    X /= np.sqrt((X * X).mean())
    best = {}
    winners = []
    for k in range(starts):
        seed = 860113 + g * 200 + k
        r = np.random.default_rng(seed)
        kind = ['sqrt', 'raw', 'rms', 'sqrt', 'l1', 'raw', 'sqrt', 'l1'][k % 8]
        V = weighted(X, kind)
        t = time.monotonic()
        s0 = 1.05
        bag = None
        if best:
            front = sorted(best.values(), key=grade, reverse=True)[:110]
            hold = np.stack([(unpack(node[-2], c.length) + 1) * 0.5 for node in front])
            bag = [np.unique(hold[:, :, j], axis=0) for j in range(10)]
        if k % 4 == 0 or k % 4 == 1:
            W = initialize(c, V, y, r)
        else:
            W = hold[int(r.random() ** 3 * min(28, len(hold)))].copy()
            if k % 4 == 2:
                flip = r.random(W.shape) < r.uniform(0.035, 0.13)
                W[flip] = 1 - W[flip]
                W[0, 0] = 1
            else:
                U = initialize(c, V, y, r)
                W = np.where(r.random((1, 10)) < r.uniform(0.12, 0.49), U, W)
        for e in range(epochs):
            t0 = e / (epochs - 1)
            s = s0 * (0.73 + 0.61 * t0)
            al = 0 if t0 < 0.42 else 0.23 if t0 < 0.65 else 0.47
            width = 0.0 if t0 < 0.61 else 0.76 + (1 - t0) * 8.0
            nz = 0.00061 * (1.0 - t0) ** 1.5
            W, ch = improve(c, V, y, W, r, s, al, nz, width, t0 * 0.44, bag)
            h = bits(W)
            if h in best:
                continue
            L = score(X, y, W, c, s0)
            z = [g, k, seed, kind, e, h, L.tolist()]
            best[h] = z
        top = max(best.values(), key=grade)
        selected = max((step for step in best.values() if step[1] == k), key=grade)
        winners.append(dict(seed=seed, fit=round(selected[-1][0] * 50000), validation=round(selected[-1][4] * 10000), packed=selected[-2]))
        print(g, k, round(time.monotonic() - t, 1), len(best), np.array(top[-1])[[0, 4, 1, 5, 2, 6]].round(5), flush=True)
    h = top[-2]
    W = (unpack(h, c.length) + 1) * 0.5
    states = list(c.states(F, W, 12))
    assert np.allclose(states[passes - 1], c.scores(F, W) * c.scale * passes * 0.5)
    raw = c.encode(W)

    def accuracy(a):
        pr = a.argmax(1)
        return [int((pr[:50000] == y[:50000]).sum()), int((pr[50000:] == y[50000:]).sum())]
    summary = dict(program_sha256=sha(raw), bytes=len(raw), passes=passes, selector_bits=10 * c.length, width=c.length, search=g, epochs=epochs, starts=starts, unique=len(best), digest=sha(''.join(best).encode()), selection=top, refits=winners, depth_scores=[accuracy(v) for v in states])
    print(len(raw), 'bytes', sha(raw), 'fit and validation', summary['depth_scores'][passes - 1], flush=True)
    return (summary, raw)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=HERE / 'data')
    p.add_argument('--download', action='store_true')
    p.add_argument('--passes', type=int, nargs='+', choices=(1,2), default=[1,2])
    args = p.parse_args()
    x, y = read(args.data, args.download)
    for count in args.passes:
        size = 99 + count*2
        expected = json.loads((HERE / f'fit{size}.json').read_text())
        audit,raw = go(2, count, x, y)
        require(audit == expected, 'Candidate order, scores or weights changed. Check BLAS and compiler versions.')
        require(raw == (HERE / f'digit{size}.jelly').read_bytes(), 'Program bytes changed')
        print(size, 'bytes reproduced from the two training archives.')
