"""Cross-check the small matched pair with scalar C, NumPy and optionally Jelly."""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import tempfile

os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
from shared import ROOT, HERE, NETWORK, read, require, np, sha, scores, decode
from model import TRAIN

SIZES = (79,86)
TEST = {
    't10k-images-idx3-ubyte.gz':'8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6',
    't10k-labels-idx1-ubyte.gz':'f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6',
}

def programs():
    lock = json.loads((HERE/'locked.json').read_text())
    output = {}
    for n in SIZES:
        meta = lock['entries'][str(n)]
        raw = (HERE/f'digit{n}.jelly').read_bytes()
        require(len(raw)==n and raw.hex()==meta['hex'] and sha(raw)==meta['sha256'],'Bytecode changed')
        output[n] = raw
    return output

def initialize(location):
    global texts, evaluate
    sys.path.insert(0,str(location.resolve()))
    import jelly
    texts = []
    for n,raw in programs().items():
        text = ''.join(jelly.code_page[i] for i in raw)
        require(text==(HERE/f'digit{n}.utf8').read_text(),'Jelly source mismatch')
        texts.append(text)
    evaluate = jelly.jelly_eval

def batch(data):
    guesses = bytearray()
    for i in range(0,len(data),784):
        rows = [list(data[j:j+28]) for j in range(i,i+784,28)]
        for source in texts:
            a = evaluate(source,[rows])
            require(type(a)==list and len(a)==1 and 0<=a[0]<10,'Invalid Jelly prediction')
            guesses.append(a[0])
    return bytes(guesses)

def jelly_check(location,workers,X,ref):
    require((location/'jelly/interpreter.py').is_file(), 'Supply a Jelly checkout')
    blocks = [b.tobytes() for b in np.array_split(X,len(X)//10)]
    seen = 0
    with mp.get_context('spawn').Pool(workers,initializer=initialize,initargs=(location,)) as pool:
        for response in pool.imap(batch,blocks):
            size = len(response)
            require(response==ref[seen:seen+size],'Jelly mismatch near '+str(seen//2))
            seen += size
            if seen%10000==0:
                print(seen//2,'images through both programs',flush=True)
    require(seen==len(ref),'Missing predictions')

def compare(y,before,after):
    return {'corrected':int(((before!=y)&(after==y)).sum()),
            'new_mistakes':int(((before==y)&(after!=y)).sum()),
            'changed':int((before!=after).sum())}

def check(images,labels,binary,official=False):
    F = NETWORK.make(images,normalize=False,dtype='d')
    weights = {k:decode(b) for k,b in programs().items()}
    report = {'count':len(labels),'entries':{}}
    guesses = []
    for n,W in weights.items():
        z = scores(F,W,n==86)
        require(np.all((z==z.max(1,keepdims=True)).sum(1)==1),'Non-unique NumPy winner')
        p = z.argmax(1).astype('u1')
        c = subprocess.run([str(binary),str(HERE/f'digit{n}.jelly')],input=images.tobytes(),
                           stdout=subprocess.PIPE,check=True)
        require(c.stdout==p.tobytes(),'C and NumPy disagree')
        if official:
            require((HERE/f'predictions{n}.bin').read_bytes()==c.stdout,'Published predictions differ')
        hits = int((p==labels).sum())
        print(n,'bytes',hits,'of',len(p),sha(c.stdout),flush=True)
        report['entries'][str(n)] = {'correct':hits,'predictions_sha256':sha(c.stdout)}
        guesses.append(p)
    before = (F@weights[86]).argmax(1)
    report['separate_control_to_two_pass'] = compare(labels,*guesses)
    report['first_pass_of_86_correct'] = int((before==labels).sum())
    report['same_matrix_first_to_second'] = compare(labels,before,guesses[1])
    return report,np.stack(guesses,axis=1).tobytes()

def verify(args):
    with tempfile.TemporaryDirectory() as work:
        binary = Path(work)/'check'
        subprocess.run(['cc','-std=c11','-O3',str(HERE/'check.c'),'-o',str(binary),'-lm'],check=True)
        reports = json.loads((HERE/'results.json').read_text())
        def one(name,x,y):
            result,predictions = check(x,y,binary,name=='test')
            require(result==reports[name],'Report differs on '+name)
            if args.jelly and name in ('test','qmnist50k'):
                jelly_check(args.jelly,args.workers,x,predictions)
        one('test',*read(args.data,args.download,TEST,10000))
        if args.extra:
            sys.path.insert(0,str(ROOT/'extra'))
            from qcheck import qmnist
            one('qmnist50k',*qmnist(args.extra,args.download))
        if args.training:
            x,y = read(args.data,args.download,TRAIN,60000)
            one('fitting',x[:50000],y[:50000])
            one('validation',x[50000:],y[50000:])
    print('All checks passed.')

if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--download',action='store_true')
    p.add_argument('--data',type=Path,default=ROOT/'data')
    p.add_argument('--training',action='store_true')
    p.add_argument('--extra',type=Path,metavar='QMNIST_DIR')
    p.add_argument('--jelly',type=Path,metavar='JELLY_DIR')
    p.add_argument('--workers',type=int,default=4)
    args = p.parse_args()
    require(args.workers>0,'Choose at least one worker')
    verify(args)
