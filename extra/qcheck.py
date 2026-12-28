"""Evaluate the same locked Jelly files on QMNIST50K using the original interpreter."""
import argparse
import gzip
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import struct
import sys
import time
import urllib.request

os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = 'https://raw.githubusercontent.com/facebookresearch/qmnist/master/'
QFILES = {
    'qmnist-test-images-idx3-ubyte.gz': '43fc22bf7498b8fc98de98369d72f752d0deabc280a43a7bcc364ab19e57b375',
    'qmnist-test-labels-idx2-int.gz': '9fbcbe594c3766fdf4f0b15c5165dc0d1e57ac604e01422608bb72c906030d06',
}
PROGRAMS = {80:'six', 81:'six', 82:'six', 83:'six', 84:'.', 85:'.', 86:'.', 101:'reuse', 103:'reuse'}
FOCUS = (80,85,101,103)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(body):
    return hashlib.sha256(body).hexdigest()


def read_file(path, url, expected, download):
    if not path.exists():
        if not download:
            raise FileNotFoundError(f'{path} is missing. Specify --download or --data PATH.')
        path.parent.mkdir(parents=True,exist_ok=True)
        with urllib.request.urlopen(url,timeout=240) as r:
            body = r.read()
        require(sha(body)==expected, f'Wrong checksum downloading {path.name}')
        path.write_bytes(body)
    else:
        body = path.read_bytes()
        require(sha(body)==expected, f'Wrong checksum for {path.name}')
    return body


def qmnist(data, download):
    x,y = [gzip.decompress(read_file(data/name, BASE+name, h, download)) for name,h in QFILES.items()]
    require(struct.unpack('>4I',x[:16])==(2051,60000,28,28), 'Bad QMNIST images')
    require(struct.unpack('>3I',y[:12])==(3074,60000,8), 'Bad QMNIST labels')
    images = np.frombuffer(x,'u1',offset=16).reshape(60000,28,28)
    labels = np.frombuffer(y,'>i4',offset=12).reshape(60000,8)[:,0]
    require(np.all((0<=labels)&(labels<10)), 'Invalid label')
    return images[10000:],labels[10000:].astype('u1')


def program(root,n):
    folder = root / PROGRAMS[n]
    meta = json.loads((folder/'frozen.json').read_text())['entries'][str(n)]
    raw = (folder/f'digit{n}.jelly').read_bytes()
    require(len(raw)==n and sha(raw)==meta['sha256'], f'Bad program {n}')
    return raw,meta


def initialize(sizes, root, jelly_dir):
    sys.path.insert(0,str(jelly_dir.resolve()))
    import jelly
    global evaluate,codes
    evaluate = jelly.jelly_eval
    codes = [''.join(jelly.code_page[i] for i in program(root,n)[0]) for n in sizes]


def batch(b):
    ans = bytearray()
    for i in range(0,len(b),784):
        rows = [list(b[k:k+28]) for k in range(i,i+784,28)]
        for code in codes:
            guess = evaluate(code,[rows])
            require(type(guess)==list and len(guess)==1 and 0<=guess[0]<10, 'No unique winner')
            ans.append(guess[0])
    return bytes(ans)


def run(args):
    x,y = qmnist(args.data,args.download)
    start = time.monotonic()
    data = bytearray()
    blocks = [v.tobytes() for v in np.array_split(x,2500)]
    with mp.get_context('spawn').Pool(args.workers,initializer=initialize,initargs=(args.sizes,args.root,args.jelly)) as pool:
        for i,b in enumerate(pool.imap(batch,blocks),1):
            data.extend(b)
            if i%250==0:
                print(i*20,'of 50000 images through Jelly, seconds',round(time.monotonic()-start,1),flush=True)
    preds = np.frombuffer(data,'u1').reshape(len(y),len(args.sizes))
    for j,n in enumerate(args.sizes):
        p = preds[:,j]
        count = int((p==y).sum())
        digest = sha(p.tobytes())
        print(n,'bytes, Jelly',count,'/ 50000',f'{count/500:.3f}%',digest,flush=True)
        if args.out:
            args.out.mkdir(exist_ok=True,parents=True)
            (args.out/f'q{n}.bin').write_bytes(p.tobytes())
        else:
            report = json.loads((HERE/'transfer.json').read_text())
            row = report['sets']['qmnist50k']['entries'][str(n)]
            require(row['correct']==count and row['predictions_sha256']==digest,'Reference mismatch')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE.parent)
    p.add_argument('--jelly',type=Path,default=HERE.parent/'jellylanguage')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--sizes',type=int,nargs='+',choices=tuple(PROGRAMS),default=list(FOCUS))
    p.add_argument('--data',type=Path,default=HERE.parent/'data')
    p.add_argument('--download',action='store_true')
    p.add_argument('--out',type=Path,help='write prediction bytes instead of checking the report')
    args = p.parse_args()
    require(args.workers>0 and len(args.sizes)==len(set(args.sizes)), 'Invalid arguments')
    require((args.jelly/'jelly/interpreter.py').is_file(), 'Supply a Jelly interpreter checkout')
    run(args)
