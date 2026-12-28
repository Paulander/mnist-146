"""Measure the 142-byte assembly model through an independent C port and optionally native ARM64."""
import argparse
import io
import json
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import zipfile
from qcheck import HERE, np, read_file, qmnist, require, sha
from transfer import CORRUPT, MOVES, ZIP_SHA256, readouts


def run(args,tmp):
    model = args.root / 'apple'
    blob = model/'classifier.bin'
    require(sha(blob.read_bytes())=='3df6c65a9321ec654a248bd32d20a64d7973d1e9ba161a562cb24b92109ae0fd', 'Wrong IA-32 binary')
    require(sha((model/'arm64.bin').read_bytes())=='67a640a67b438447e50969ff4f124f74cb5ff80f31b33811ec5943f00c5485d6', 'Wrong ARM64 binary')
    exe = tmp/'native'
    native = ['-DNATIVE_ARM64',model/'arm64.s'] if args.arm else []
    subprocess.run(['cc','-std=c11','-O3',model/'check.c',*native,'-o',exe],check=True)
    records = {}
    def measure(name,x,y):
        a,b = tmp/'x',tmp/'y'
        require(x.shape==(len(y),28,28) and x.dtype==y.dtype==np.uint8,'Invalid input')
        a.write_bytes(struct.pack('>4I',2051,len(y),28,28)+x.tobytes())
        b.write_bytes(struct.pack('>2I',2049,len(y))+y.tobytes())
        verify = [model/'predictions.bin',model/'scores.bin'] if name=='test' else []
        s = subprocess.check_output([exe,blob,a,b,*verify],text=True)
        if args.arm:
            require('native ARM64 agree on' in s, 'Native assembly was not run')
        n,size = map(int,re.search(r'Correct ([0-9]+)/([0-9]+)',s).groups())
        require(size==len(y),'Count mismatch')
        records[name] = dict(correct=n,images=size)
        print(name,s.splitlines()[0],flush=True)

    def combine(name,names):
        records[name] = {k:sum(records[x][k] for x in names) for k in ('correct','images')}
        print(name,records[name],flush=True)

    _,seven = readouts(args.root)
    x,y = seven.read(args.mnist,args.download,json.loads((model/'results.json').read_text())['data_sha256'],10000)
    measure('test',x,y)
    measure('qmnist50k',*qmnist(args.data,args.download))
    measure('train',*seven.read(args.mnist,args.download))
    aligned = np.pad(x,((0,0),(1,1),(1,1)))
    for name,dy,dx in MOVES:
        measure(name,aligned[:,1-dy:29-dy,1-dx:29-dx],y)
    combine('shifted',[m[0] for m in MOVES])
    body = read_file(args.data/'mnist_c.zip',CORRUPT,ZIP_SHA256,args.download)
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        names = sorted(n for n in z.namelist() if n.endswith('/test_images.npy') and 'identity' not in n)
        require(len(names)==15,'Expected 15 corruptions')
        for path in names:
            image = np.load(io.BytesIO(z.read(path)),allow_pickle=False)
            labels = np.load(io.BytesIO(z.read(path.replace('images','labels'))),allow_pickle=False)
            require(image.shape==(10000,28,28,1) and np.array_equal(labels.reshape(-1),y),'Unexpected MNIST-C data')
            measure('mnist-c/'+path.split('/')[-2],image[...,0],y)
    combine('mnist-c',[k for k in records if k.startswith('mnist-c/')])
    return records


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE.parent)
    p.add_argument('--data',type=Path,default=HERE.parent/'data')
    p.add_argument('--mnist',type=Path)
    p.add_argument('--download',action='store_true')
    p.add_argument('--arm',action='store_true',help='check every label and winning score on a native ARM64 machine')
    p.add_argument('--out',type=Path,help='write a new report instead of checking the recorded results')
    args=p.parse_args()
    args.mnist=args.mnist or args.data
    with tempfile.TemporaryDirectory() as d:
        result=run(args,Path(d).resolve())
    if args.out:
        args.out.write_text(json.dumps(result,indent=2)+'\n')
    else:
        require(result==json.loads((HERE/'native.json').read_text()),'Machine code counts changed')
        print('All counts matched.')
