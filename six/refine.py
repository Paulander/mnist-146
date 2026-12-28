"""Extra fitting passes with perturbed training images. The official test archives are never opened."""
from train import np, Model, HERE, read, require, scale0, grade2, change, select, pairs, graph_search
from train import report, weighted, bits, unpack, gather, Propose, asdict, monotonic, sha, json

def shifted_features(c,x):
    rng = np.random.default_rng(90736)
    views = []
    for amount in (.72,1.12):
        pieces = []
        for u in np.array_split(x[:50000],200):
            dx,dy,k,t,aspect = rng.uniform(-amount, amount, 5)*np.array([.36,.36,.069,.043,.053])
            pieces.append(change(u,(dx,dy,k,t,aspect,-aspect)))
        views.append(c.make(np.vstack(pieces)))
    return np.stack(views)

def reinforce(c,g,A,y,views,D,rounds=30):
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
            V,_ = solver.improve(V,rng,s*(1+alpha*.85),alpha,noise*(1.-t)**1.2,bank,width,
                                 min(slack*(1.-t),width*.71),hard*t*t,maxrows=41 if epoch<5 else 50,
                                 repeat=1 if epoch<5 else 2)
            h = bits(V)
            if h in D:
                continue
            L = report(A,y,np.sign(V)*base*1.12)
            D[h] = [asdict(c),{},c.bitcount,[g,'augment',seed,run,epoch,kind,view_id,fraction],h,L.tolist()]

def finish(c,g,A,x,y,D,views=None,graph_rounds=24):
    start = monotonic()
    def stage(key):
        v = max(D.values(),key=grade2)[-1]
        print(g,key,len(D),sha(''.join(D).encode()),np.asarray(v)[[0,4,1,5]].round(6),round(monotonic()-start,1),flush=True)
    stage('starting')
    if views is None:
        views = shifted_features(c,x)
    reinforce(c,g,A,y,views,D)
    stage('augmented')
    graph_search(c,g,A,y,D,rounds=graph_rounds,width0=146,start=52)
    stage('recombined')
    return select(c,D,x,y)
