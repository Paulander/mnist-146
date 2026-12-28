"""Training utilities shared by the reproduction scripts. No inference path imports this."""
import ctypes as ct
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

def load_beam():
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / 'beam.so'
        flags = ['-dynamiclib'] if sys.platform == 'darwin' else ['-shared', '-fPIC']
        subprocess.run(['c++', '-O3', '-std=c++17', *flags, str(Path(__file__).with_name('beam.cpp')), '-o', str(binary)], check=True)
        return ct.CDLL(str(binary))

lib = load_beam()

def search(H, g, scale, values, beam=1000, k=1, order=None):
    """Factor H in reverse and score the partial assignments in triangular order."""
    n = len(H)
    if order is None:
        order = np.arange(n)
    L = np.linalg.cholesky(H[order][:, order][::-1, ::-1]).T[::-1, ::-1].copy()
    target = np.linalg.solve(L.T, g[order] / scale)
    vals = np.array(values, 'f')
    out = np.empty((k, n), 'f')
    t = lib.beam(n, len(vals), beam, *[ct.c_void_p(a.ctypes.data) for a in [vals, L, target, out]], k)
    return out[:t, np.argsort(order)] * scale

def free_bits(n, bits, first=True):
    pattern = np.zeros((n, 10), 'f')
    if first:
        pattern[0, 0] = 1.0
    pattern[bits - 9 * n:, 9] = -1.0
    return pattern

def bits(W):
    return np.packbits(W.T.ravel() > 0).tobytes().hex()

def unpack(h, n):
    return (np.unpackbits(np.frombuffer(bytes.fromhex(h), 'u1'))[:10 * n].astype('f') * 2 - 1).reshape(10, n).T.copy()

def ce(z, t):
    z = z - z.max(1, keepdims=True)
    u = np.log(np.exp(z).sum(1)) - z[np.arange(len(t)), t]
    return np.array([np.mean(z.argmax(1) == t), u.mean(), (-np.expm1(-0.45 * u)).mean(), np.minimum(u, 1.0).mean()])

def report(A, y, W):
    z = A @ W
    return np.r_[ce(z[:50000], y[:50000]), ce(z[50000:], y[50000:])]

class Binary:
    """Fit one digit at a time with a conditional softmax loss and binary least squares."""

    def __init__(self, F, y, pattern=None, samples=50000):
        self.F = F
        self.y = y
        X = F[:samples].copy()
        self.X = X
        self.Y = np.eye(10, dtype='f')[y[:samples]]
        self.N = len(X)
        self.n = n = X.shape[1]
        G = X.T @ X
        self.G = G
        self.reg = I = np.eye(n, dtype='f') * (0.0001 * np.trace(G) / n)
        self.K = np.linalg.inv(G + 3 * I)
        self.W = K = self.K @ (X.T @ self.Y) * 10
        for i in range(75):
            z = X @ self.W
            z -= z.max(1, keepdims=True)
            np.exp(z, out=z)
            z /= z.sum(1, keepdims=True)
            self.W += 5 * self.K @ (X.T @ (self.Y - z))
        self.pattern = np.zeros_like(self.W) if pattern is None else pattern
        self.free = [np.flatnonzero(self.pattern[:, i] == 0) for i in range(10)]

    def init(self, r, s, beam=1500):
        V = self.pattern * s
        for j, ix in enumerate(self.free):
            H = (self.G + self.reg)[np.ix_(ix, ix)]
            order = np.argsort(np.linalg.inv(H).diagonal() * r.uniform(0.35, 1.65, size=len(ix)))
            V[ix, j] = search(H, (self.G @ (self.W[:, j] - V[:, j]))[ix], s, (-1, 1), beam, order=order)[0]
        return V

    def step(self, V, r, scale, alpha, temp, beam, k, bs=12000, evals=10, disturb=0.0):
        X, Y, N = (self.X, self.Y, self.N)
        V = scale * np.where(self.pattern, self.pattern, np.sign(V))
        Z = X @ V
        ch = 0
        for j in r.permutation(10):
            ix = self.free[j]
            if not len(ix):
                continue
            alt = Z.copy()
            alt[:, j] = -100000000.0
            mx = alt.max(1)
            off = np.log(np.exp(alt - mx[:, None]).sum(1)) + mx
            t = Y[:, j]
            if alpha > 0:
                bad = (off - alt[np.arange(N), self.y[:N]]) * (1 - t)
            else:
                bad = None
            u = V[:, j].copy()
            if bs >= N:
                ids = slice(None)
                a = X
                factor = 1.0
            else:
                ids = r.integers(N, size=bs)
                a = X[ids]
                factor = bs / N
            if disturb > 0 and r.random() < disturb:
                u += r.normal(size=self.n).astype('f') * r.uniform(0.08, 0.35)
            for it in range(r.choice([1, 1, 1, 2, 2, 3])):
                s = a @ u - off[ids]
                p = 1.0 / (1.0 + np.exp(np.clip(-s, -75.0, 75.0)))
                if alpha:
                    prob = (t[ids] * p + (1.0 - t[ids]) * (1.0 - p)) * np.exp(-bad[ids])
                    w = (prob + 1e-06) ** (alpha * r.uniform(0.65, 1.2))
                else:
                    w = 1.0
                g = a.T @ ((t[ids] - p) * w)
                H = a.T @ (a * (p * (1 - p) * w)[:, None]) + factor * (self.reg * 0.13 + self.G * r.uniform(1.5e-05, 0.00026))
                u += np.linalg.solve(H, g) * r.uniform(0.68, 1.1)
            g = H @ (u - scale * self.pattern[:, j])
            H = H[np.ix_(ix, ix)]
            order = r.permutation(len(ix)) if r.random() < 0.54 else np.argsort(np.linalg.inv(H).diagonal() * r.uniform(0.3, 1.7, size=len(ix)))
            choices = search(H, g[ix], scale, (-1.0, 1.0), beam, k, order)
            opts = np.tile(V[:, j], (len(choices) + 1, 1))
            opts[1:, ix] = choices

            def scoring(ids, opts):
                a = X[ids] @ opts.T - off[ids, None]
                v = np.log1p(np.exp(-abs(a))) + np.maximum(0, a) - a * t[ids, None]
                if alpha:
                    v = -np.exp(-alpha * (v + bad[ids, None])) / alpha
                return v.mean(0)
            if len(opts) > evals:
                ids = r.integers(N, size=3584)
                v = scoring(ids, opts)
                opts = opts[np.r_[0, np.argsort(v[1:])[:evals] + 1]]
            v = scoring(slice(None), opts)
            k0 = (v - temp * r.gumbel(size=len(v))).argmin()
            if k0 and np.any(opts[k0] != V[:, j]):
                V[:, j] = opts[k0]
                Z[:, j] = X @ V[:, j]
                ch += 1
        return (V, ch)

def weighted(F, kind):
    if kind == 'raw':
        return F
    if kind == 'p0':
        d = np.abs(F[:, 0])
    elif kind == 'l1':
        d = np.abs(F).sum(1)
    elif kind == 'rms':
        d = np.sqrt((F * F).mean(1))
    elif kind == 'p10':
        d = np.abs(F[:, 0]) + np.abs(F[:, 10])
    elif kind == 'p15':
        d = np.abs(F[:, 0]) + np.abs(F[:, 15])
    elif kind == 'lmax':
        d = np.abs(F).max(1)
    elif kind == 'sqrt':
        d = (F * F).mean(1) ** 0.25
    elif kind == 'inv':
        d = (F * F).mean(1) ** (-0.3)
    elif kind == 'large':
        d = (F * F).mean(1) ** 0.7
    else:
        raise ValueError(kind)
    a = F / (d / np.mean(d)).clip(0.25, 3.0)[:, None]
    return a / np.sqrt((a * a).mean())

def logsum(z):
    m = z.max(1)
    return np.log(np.exp(z - m[:, None]).sum(1)) + m

class Joint(Binary):
    """Occasionally fit two or more competing digits in one Newton step."""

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

