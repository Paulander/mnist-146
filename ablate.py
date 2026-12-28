"""Measure fixed and refitted loop counts without using the official test data."""
import argparse, gzip, hashlib, json, struct
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
from verify import require, sha
import urllib.request
TRAIN={
    'train-images-idx3-ubyte.gz':'440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609',
    'train-labels-idx1-ubyte.gz':'3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c',
}
def read(directory,fetch=False):
    data=[]
    for name,digest in TRAIN.items():
        path=directory/name
        if not path.exists() and fetch:
            with urllib.request.urlopen('https://storage.googleapis.com/cvdf-datasets/mnist/'+name,timeout=60) as f:
                raw=f.read()
            require(sha(raw)==digest,'Download checksum mismatch for '+name)
            directory.mkdir(parents=True,exist_ok=True)
            path.write_bytes(raw)
        raw=path.read_bytes()
        require(sha(raw)==digest,'Wrong hash for '+name)
        data.append(gzip.decompress(raw))
    images,labels=data
    require(struct.unpack('>4I',images[:16])==(2051,60000,28,28) and len(images)==47040016,'Invalid images')
    require(struct.unpack('>2I',labels[:8])==(2049,60000) and len(labels)==60008,'Invalid labels')
    return np.frombuffer(images,'u1',offset=16).reshape(60000,28,28),np.frombuffer(labels,'u1',offset=8)

def weights():
    b=(HERE/'eight.jelly').read_bytes()
    assert hashlib.sha256(b).hexdigest()==json.loads((HERE/'frozen.json').read_text())['sha256']
    num=0
    for v in b[b.index(254)+1:b.index(253,b.index(254)+1)]:
        num=num*250+v+1
    return np.array([int(bit) for bit in bin(num)[2:].ljust(350,'0')]).reshape(10,35).T

def feat(x,depth):
    x=x.astype(np.float64)
    for _ in range(depth):
        x=(x[:,1:]+x[:,:-1]).swapaxes(1,2)
    if depth%2==0:
        x=x.swapaxes(1,2)
    x=np.sqrt(x)
    a=np.zeros_like(x)
    b=np.zeros_like(x)
    a[:,:-1]=-np.diff(x,axis=1)
    b[:,:,:-1]=np.diff(x,axis=2)
    a[:,-1]=b[:,-1]
    b[:,-1]=0
    f=np.stack([a*a-b*b,2*a*b],axis=1)
    left=np.sin(np.outer(np.arange(1,4),np.arange(1,x.shape[1]+1))/10)
    right=np.sin(np.outer(np.arange(1,8),np.arange(1,x.shape[2]+1))/10)
    return (left@f@right.T).transpose(0,2,3,1).reshape(len(x),42)[:,:35]

def compare(directory,download=False):
    x,y=read(directory,download)
    W=weights()
    x,y=x[50000:],y[50000:]
    rows=[]
    for depth in (0,1,2,4,6,8,10,12,14,16):
        features=np.vstack([feat(a,depth) for a in np.array_split(x,25)])
        correct=int(np.sum((features@W).argmax(1)==y))
        print(depth,correct,flush=True)
        rows.append(dict(passes=depth,validation_correct=correct,examples=len(y)))
    assert rows[5]['validation_correct']==json.loads((HERE/'frozen.json').read_text())['validation_correct']
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=Path('data'))
    p.add_argument('--save',action='store_true')
    p.add_argument('--download',action='store_true')
    a=p.parse_args()
    rows=compare(a.data,a.download)
    if a.save:
        (HERE/'ablation.json').write_text(json.dumps(rows,indent=2)+'\n')
