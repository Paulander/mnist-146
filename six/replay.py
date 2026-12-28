"""Reproduce the short programs using only the two training archives."""
import argparse
from train import HERE, Path, Model, read, require, initial, pairs, graph_search, select, unpack, sha, json
from refine import finish

def replay(g,x,y):
    published=json.loads((HERE/'selection.json').read_text())[str(g)]
    c=Model(published['bytes'],published['balanced'])
    print('Run',g,c,flush=True)
    A=c.make(x)
    def check(i):
        pair=[len(D),sha(''.join(D).encode())]
        print('Stage',i+1,'candidates and digest',pair,flush=True)
        require(pair==published['stages'][i], 'Optimization path changed. Check BLAS and compiler versions.')
    D=initial(c,g,A,y,published['starts'])
    check(0)
    pairs(c,g,A,y,D)
    check(1)
    graph_search(c,g,A,y,D)
    check(2)
    ranking=select(c,D,x,y)
    require(abs(ranking[0][0]-published['initial_best'])<1e-8, 'Initial selection changed')
    if len(published['stages'])==4:
        improved=finish(c,g,A,x,y,D)
        check(3)
        ranking=sorted(improved+ranking,key=lambda v:-v[0])
    score,row,aug=ranking[0]
    require(len(ranking)==published['shortlist'] and abs(published['rank_score']-score)<1e-8, 'Ranking changed')
    require(row[4]==published['winner'], 'Readout changed')
    return score,c.encode(unpack(row[4],c.N))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=HERE/'data')
    p.add_argument('--download',action='store_true')
    p.add_argument('--all-layouts',action='store_true')
    p.add_argument('--sizes',nargs='+',type=int,choices=(80,81,82,83),default=[80,81,82,83])
    args=p.parse_args()
    x,y=read(args.data,args.download)
    lock=json.loads((HERE/'frozen.json').read_text())['entries']
    for n in args.sizes:
        base=378+2*(83-n)
        cases=[base,base+1] if args.all_layouts else [lock[str(n)]['run']]
        _,raw=max([replay(g,x,y) for g in cases],key=lambda z:z[0])
        require(raw==(HERE/f'digit{n}.jelly').read_bytes(), 'Program changed')
        print(n,'bytes, every byte reproduced.',flush=True)
