"""Training only. Propose binary readouts and optimize the interactions between digit pairs."""
import ctypes as ct
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
from binary import Binary, search, unpack

def compile_lib(stem):
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / (stem + '.so')
        flags = ['-dynamiclib'] if sys.platform == 'darwin' else ['-shared', '-fPIC']
        subprocess.run(['c++','-std=c++17','-O3','-ffast-math',*flags,str(Path(__file__).with_name(stem+'.cpp')),'-o',str(target)],check=True)
        return ct.CDLL(str(target))

library = compile_lib('duels')
graph = compile_lib('rowgraph')

def probs(X, W):
    P = X @ W
    P -= P.max(1, keepdims=True)
    np.exp(P, out=P)
    P /= P.sum(1, keepdims=True)
    return P

def logsum(z):
    m = z.max(1)
    return np.log(np.exp(z - m[:, None]).sum(1)) + m

class Joint(Binary):
    """Conditional binary least squares for two digits at once."""

    def pair(self, V, r, scale, alpha, temp, beam=2400, k=38, bs=17500, evals=10, group=2, frac=1.0, guided=0.0, aug=False, probe=None):
        X, Y, N = (self.X, self.Y, self.N)
        V = scale * np.where(self.pattern, self.pattern, np.sign(V))
        Z = X @ V
        ch = 0
        perm = r.permutation(10)
        if group > 1 and guided and (r.random() < guided):
            prop = Z.copy()
            prop -= prop.max(1, keepdims=True)
            np.exp(prop, out=prop)
            prop /= prop.sum(1, keepdims=True)
            M = prop.T @ prop
            assigned = []
            while len(assigned) < 10:
                j = next((j for j in perm if j not in assigned))
                assigned.append(j)
                for _ in range(group - 1):
                    if len(assigned) >= 10:
                        break
                    w = M[j].copy()
                    w[assigned] = 0
                    w = w ** r.uniform(0.7, 3)
                    assigned.append(r.choice(10, p=w / w.sum()))
            perm = np.array(assigned)
        for start in range(0, 10, group):
            j = perm[start:start + group]
            m = len(j)
            n = self.n
            alt = Z.copy()
            alt[:, j] = -100000000.0
            off = logsum(alt)
            T = Y[:, j].copy()
            base = (1 - T.sum(1)) * (off - Z[np.arange(N), self.y[:N]])
            if probe is None:
                ids = r.integers(N, size=bs) if bs < N else slice(None)
            else:
                ids = r.choice(N, bs, p=probe / probe.sum())
            a = X[ids]
            t = T[ids]
            o = off[ids]
            bad = base[ids]
            if aug:
                a = a + r.normal(size=a.shape).astype('f') * r.uniform(0.0, 0.015) * np.sqrt((a * a).mean(0))
            g0 = V[:, j].copy()
            u = g0.copy()
            pattern = self.pattern[:, j].T.ravel()
            free = pattern == 0.0
            if frac < 1:
                free &= r.random(n * m) < frac
            ix = np.flatnonzero(free)
            if len(ix) < 3:
                continue
            nnew = int(r.choice([1, 1, 1, 2, 2, 3]))
            if r.random() < 0.14:
                u += r.normal(size=u.shape).astype('f') * r.uniform(0.07, 0.28)
            for it in range(nnew):
                logits = a @ u - o[:, None]
                mx = np.maximum(logits.max(1), 0)
                p = np.exp(logits - mx[:, None])
                den = np.exp(-mx) + p.sum(1)
                p /= den[:, None]
                if alpha:
                    cross = np.maximum(0, np.log(den) + mx + bad - (logits * t).sum(1))
                    w = np.exp(-alpha * r.uniform(0.64, 1.08) * cross)
                else:
                    w = np.ones(len(a), 'f')
                grad = (a.T @ ((t - p) * w[:, None])).T.ravel()
                H = np.empty((m, n, m, n), 'f')
                reg = len(a) / N * (self.reg * r.uniform(0.08, 0.3) + self.G * r.uniform(1.5e-05, 0.00026))
                for k0 in range(m):
                    for i in range(k0 + 1):
                        ww = w * p[:, i] * ((i == k0) - p[:, k0])
                        R = a.T @ (a * ww[:, None])
                        if i == k0:
                            R += reg
                        H[i, :, k0, :] = R
                        H[k0, :, i, :] = R.T
                H = H.reshape(m * n, m * n)
                b = u.T.ravel() - g0.T.ravel()
                h = H @ b + grad * r.uniform(0.76, 1.19)
                Q = H[np.ix_(ix, ix)]
                if it < nnew - 1:
                    md = np.zeros(n * m, 'f')
                    md[ix] = np.linalg.solve(Q, h[ix])
                    u = g0 + md.reshape(m, n).T
            rhs = h[ix] + Q @ g0.T.ravel()[ix]
            r0 = r.random()
            if r0 < 0.27:
                order = r.permutation(len(ix))
            elif r0 < 0.6:
                order = np.argsort(np.linalg.inv(Q).diagonal() * r.uniform(0.2, 1.8, len(ix)))
            elif r0 < 0.89:
                order = np.argsort(r.random(n)[ix % n])
            else:
                order = np.argsort(-Q.diagonal() * r.uniform(0.3, 1.7, len(ix)))
            choices = search(Q, rhs, scale, (-1.0, 1.0), beam, k, order)
            opts = np.tile(g0.T.ravel(), (1 + len(choices), 1))
            opts[1:, ix] = choices
            opts = opts.reshape(-1, m, n)

            def score(ids, opts):
                v = X[ids] @ opts.reshape(-1, n).T
                v = v.reshape(len(v), len(opts), m) - off[ids, None, None]
                z = np.maximum(v.max(2), 0)
                loss = np.log(np.exp(-z) + np.exp(v - z[:, :, None]).sum(2)) + z - (v * T[ids, None, :]).sum(2) + base[ids, None]
                if alpha:
                    loss = -np.exp(-alpha * loss) / alpha
                return loss.mean(0, dtype='d')
            if len(opts) > evals:
                ids = r.integers(N, size=4000)
                v = score(ids, opts)
                opts = opts[np.r_[0, np.argsort(v[1:])[:evals] + 1]]
            v = score(slice(None), opts)
            pick = (v - temp * r.gumbel(size=len(v))).argmin()
            if pick and np.any(opts[pick] != g0.T):
                V[:, j] = opts[pick].T
                Z[:, j] = X @ V[:, j]
                ch += 1
        return (V, ch)

def margin(z, s, a, w, d, h, b):
    out = np.zeros(len(z), 'f')
    t = [np.ascontiguousarray(q, 'f') for q in (z, s, a, w)]
    assert t[0].shape == (len(z), len(s)) and len(a) == len(w) == len(s)
    ptr = lambda q: ct.c_void_p(q.ctypes.data)
    library.margin(len(s), len(z), *[ptr(q) for q in t], ct.c_float(1 / d), ct.c_float(h), ct.c_float(b), ptr(out))
    return out

def grade(z):
    l = z[-1]
    return l[0] + 0.31 * l[4] - 0.125 * (l[1] + 0.3 * l[5]) - 0.18 * (l[2] + 0.3 * l[6])

def gather(D, c):
    X = np.stack([unpack(z[4], c.N) for z in sorted(D.values(), key=grade, reverse=True)])

    def ordered(x):
        return x[np.sort(np.unique(x, axis=0, return_index=True)[1])]
    return [ordered(X[:, :, j]) for j in range(10)]

class BankFit(Joint):
    """Reconsider earlier rows in addition to the local beam candidates."""

    def passdb(self, V, r, s, alp, temp, bag, width=1600, keep=80, mag=2.0, ratio=0.5, sh=0.25, hard=0.0):
        V = np.sign(V).copy()
        X = self.X
        Y = self.Y
        N = self.N
        z = X @ V
        for j in r.permutation(10):
            ix = self.free[j]
            t = Y[:, j].copy()
            alt = z * s
            alt[:, j] = -100000000.0
            best = alt.argmax(1)
            ma = alt[np.arange(N), best]
            off = np.log(np.exp(alt - ma[:, None]).sum(1)) + ma
            bad = (off - alt[np.arange(N), self.y[:N]]) * (1 - t)
            sub = r.integers(N, size=21000)
            a = X[sub]
            u = s * V[:, j]
            step = 1 if r.random() < 0.54 else 2
            for it in range(step):
                p = 1.0 / (1.0 + np.exp(np.clip(off[sub] - a @ u, -75.0, 75.0)))
                if alp:
                    prob = (t[sub] * p + (1.0 - t[sub]) * (1.0 - p)) * np.exp(-bad[sub])
                    w = (prob + 1e-06) ** (alp * r.uniform(0.65, 1.2))
                else:
                    w = 1.0
                g = a.T @ ((t[sub] - p) * w)
                H = a.T @ (a * (p * (1 - p) * w)[:, None]) + 0.42 * (self.reg * 0.13 + self.G * r.uniform(1.5e-05, 0.00026))
                u += np.linalg.solve(H, g) * r.uniform(0.66, 1.12)
            g = H @ (u - s * self.pattern[:, j])
            H = H[np.ix_(ix, ix)]
            order = r.permutation(len(ix)) if r.random() < 0.54 else np.argsort(np.linalg.inv(H).diagonal() * r.uniform(0.3, 1.7, size=len(ix)))
            vals = search(H, g[ix], s, (-1.0, 1.0), width, keep, order)
            choices = np.broadcast_to(V[:, j], (len(vals), self.n)).copy()
            choices[:, ix] = np.sign(vals)
            others = bag[j].copy()
            if len(others) > 300:
                others = others[np.r_[:160, r.choice(np.arange(160, len(others)), 140, False)]]
            W = np.vstack([V[:, j], choices, others])
            Z = W @ X[sub[:6500]].T
            weight = ((best == self.y[:N]) | t.astype(bool)).astype('f')
            sign = t * 2 - 1
            slack = float(sh * r.uniform(0.5, 1.3))
            delta = float(mag * r.uniform(0.77, 1.22))
            raw = ma / s
            sc = margin(Z, sign[sub[:6500]], raw[sub[:6500]], weight[sub[:6500]], delta, slack, hard)
            ids = np.r_[0, np.argsort(-sc[1:])[:24] + 1, np.arange(1, min(11, len(vals)))]
            W = W[ids[np.sort(np.unique(W[ids], axis=0, return_index=True)[1])]]
            scores = W @ X.T
            m = margin(scores, sign, raw, weight, delta, slack, hard)
            a = scores * s - off
            loss = np.log1p(np.exp(-abs(a))) + np.maximum(0, a) - a * t
            if alp:
                loss = -np.exp(-alp * (loss + bad)) / alp
            v = loss.mean(1)
            cost = (1.0 - ratio) * (v - v[0]) - ratio * (m - m[0]) / (1 + hard)
            k = (cost - r.gumbel(size=len(cost)) * temp).argmin()
            if k:
                V[:, j] = W[k]
                z[:, j] = scores[k]
        return V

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

class Propose(BankFit):
    """Generate candidate rows with curvature, earlier fits and one- or two-bit moves."""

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
ptr = lambda a: ct.c_void_p(a.ctypes.data)

def make_cost(F, y, W, weights, width, slack, hard):
    n = len(F)
    k = W.shape[1]
    assert len(y) == len(weights) == n and W.shape == (10, k, F.shape[1])
    C = np.empty((10, 10, k, k), 'f')
    J = np.ascontiguousarray(y, 'i')
    weights = np.ascontiguousarray(weights, 'f')
    S = np.ascontiguousarray(F @ W.reshape(10 * k, -1).T, 'f')
    rc = graph.build_graph(n, k, ptr(S), ptr(J), ptr(weights), ct.c_float(width), ct.c_float(slack), ct.c_float(hard), ptr(C))
    assert not rc
    return C

def choose(C, r, num=160, steps=62, hot=0.0012, end=1.6e-05):
    k = C.shape[-1]
    ix = r.integers(k, size=(num, 10), dtype='i')
    ix[:2] = 0
    out = np.empty_like(ix)
    cost = np.empty(num, 'f')
    rc = graph.solve_graph(k, num, steps, ptr(C), ptr(ix), int(r.integers(1 << 30)), ct.c_float(hot), ct.c_float(end), ptr(out), ptr(cost))
    assert not rc
    return (out, cost)

def relative(A, y, V, width, r, alpha, idx):
    z = A[idx] @ V
    m = z - z[np.arange(len(z)), y[idx], None]
    m[np.arange(len(z)), y[idx]] = -1000000000.0
    p = (m / width).clip(-1, 1)
    count = (0.5 * (1 + p * (1.5 - 0.5 * p * p))).sum(1)
    w = np.maximum(count, 1.0) ** (-alpha)
    if r.random() < 0.54:
        w *= r.uniform(0.67, 1.33, len(idx))
    return w / w.mean()
