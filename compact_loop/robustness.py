"""Evaluate the 310-bit models on shifted and corrupted test digits."""
import io
import zipfile
from verify import ROOT, HERE, TEST, read, require, np, Path, check, sha
import argparse
import json
import sys
import subprocess
import tempfile
sys.path.insert(0,str(ROOT/'extra'))
from transfer import CORRUPT, ZIP_SHA256, MOVES, read_file


def run(data, extra, download, binary):
    x,y = read(data,download,TEST,10000)
    sets = {}
    def score(name,image):
        sets[name],raw = check(image,y,binary)
        return raw
    def collect(name,blocks):
        predictions = np.frombuffer(b''.join(blocks),'u1').reshape(-1,2)
        target = np.tile(y,len(blocks))
        values = {}
        for j,size in enumerate(('79','86')):
            p = predictions[:,j]
            values[size] = dict(correct=int((p==target).sum()),predictions_sha256=sha(p.tobytes()))
        sets[name] = dict(count=len(target),entries=values)
        print(name,sets[name],flush=True)

    padded = np.pad(x,((0,0),(1,1),(1,1)))
    collect('shifted',[score(name,padded[:,1-dy:29-dy,1-dx:29-dx]) for name,dy,dx in MOVES])
    body = read_file(extra/'mnist_c.zip',CORRUPT,ZIP_SHA256,download)
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        names = sorted(n for n in z.namelist() if n.endswith('/test_images.npy') and 'identity' not in n)
        require(len(names)==15,'Expected 15 corruptions')
        batches = []
        for path in names:
            image = np.load(io.BytesIO(z.read(path)),allow_pickle=False)
            labels = np.load(io.BytesIO(z.read(path.replace('images','labels'))),allow_pickle=False)
            require(image.shape==(10000,28,28,1) and np.array_equal(labels.reshape(-1),y),'Unexpected MNIST-C data')
            batches.append(score('mnist-c/'+path.split('/')[-2],image[...,0]))
        collect('mnist-c',batches)
    return sets


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--download',action='store_true')
    p.add_argument('--data',type=Path,default=ROOT/'data')
    p.add_argument('--extra',type=Path,help='MNIST-C archive folder, defaults to --data')
    p.add_argument('--out',type=Path,help='Write a new report instead of comparing to the published one')
    args=p.parse_args()
    with tempfile.TemporaryDirectory() as work:
        binary = Path(work)/'check'
        subprocess.run(['cc','-std=c11','-O3',str(HERE/'check.c'),'-o',str(binary),'-lm'],check=True)
        report = run(args.data,args.extra or args.data,args.download,binary)
    if args.out:
        args.out.write_text(json.dumps(report,indent=2)+'\n')
    else:
        require(report==json.loads((HERE/'robustness.json').read_text()),'Report mismatch')
        print('All checks passed.')
