"""Reproduce the head-to-head counts from a supplied copy of Wang's 87-byte program."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import sys
import qcheck
from qcheck import HERE, sha, require, np
from transfer import readouts

REFERENCE = '60f0d7dd5820321effd9f48296dc5451a19fa3ed17cecadae2c4931827a5af19'
PREDICTIONS = '450403eff5b4cf83c3a3e27b885dcd62be207fd90a93a35cbb7128dcc67d175b'


def initialize(source,path):
    sys.path.insert(0,str(path.resolve()))
    import jelly
    qcheck.evaluate = jelly.jelly_eval
    qcheck.codes = [source]


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path,help='exact source in UTF-8 or Jelly code page')
    p.add_argument('--root',type=Path,default=HERE.parent)
    p.add_argument('--jelly',type=Path,default=HERE.parent/'jellylanguage')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--data',type=Path,default=HERE.parent/'data')
    p.add_argument('--download',action='store_true')
    args=p.parse_args()
    require((args.jelly/'jelly/interpreter.py').is_file(), 'Supply a Jelly interpreter checkout')
    sys.path.insert(0,str(args.jelly.resolve()))
    import jelly
    b=args.source.read_bytes()
    if sha(b)!=REFERENCE:
        b=bytes(jelly.code_page.index(c) for c in b.decode('utf-8').rstrip('\r\n'))
    require(len(b)==87 and sha(b)==REFERENCE,'The supplied program differs from the reference')
    text=''.join(jelly.code_page[k] for k in b)
    _,seven=readouts(args.root)
    sha_data=json.loads((args.root/'results.json').read_text())['data_sha256']
    x,y=seven.read(args.data,args.download,sha_data,10000)
    with mp.get_context('spawn').Pool(args.workers,initializer=initialize,initargs=(text,args.jelly)) as pool:
        pred=b''.join(pool.imap(qcheck.batch,[block.tobytes() for block in np.array_split(x,500)]))
    require(sha(pred)==PREDICTIONS,'Different reference predictions')
    ok=np.frombuffer(pred,'u1')==y
    print(87,int(ok.sum()),'of 10000')
    for n in (80,82,85):
        folder=args.root/qcheck.PROGRAMS[n]
        code=(folder/f'predictions{n}.bin').read_bytes()
        meta=json.loads((folder/'results.json').read_text())['entries'][str(n)]
        require(sha(code)==meta['predictions_sha256'],'Different published predictions')
        other=np.frombuffer(code,'u1')==y
        print(n,int(other.sum()),'of 10000, corrected',int((~ok&other).sum()),'new misses',int((ok&~other).sum()))
