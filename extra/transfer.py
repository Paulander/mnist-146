"""Measure the locked programs on new handwriting, translated images and MNIST-C."""
import argparse
import gzip
import io
import json
from pathlib import Path
import struct
import subprocess
import importlib.util
import sys
import tempfile
import zipfile
from qcheck import HERE, PROGRAMS, QFILES, np, program, qmnist, read_file, require, sha

MNIST = 'https://storage.googleapis.com/cvdf-datasets/mnist/'
CORRUPT = 'https://zenodo.org/records/3239543/files/mnist_c.zip?download=1'
ZIP_SHA256 = 'af9ee8c6a815870c7fdde5af84c7bf8db0bcfa1f41056db83871037fba70e493'
MOVES = (('right',0,1),('left',0,-1),('down',1,0),('up',-1,0))


def readouts(root):
    def module(where):
        name = 'readout_' + where.name
        spec = importlib.util.spec_from_file_location(name,where/'model.py')
        obj = importlib.util.module_from_spec(spec)
        sys.modules[name] = obj
        spec.loader.exec_module(obj)
        return obj
    seven = module(root)
    six = module(root/'six')
    Network = module(root/'reuse').Network
    rows = {}
    for n in PROGRAMS:
        raw,meta = program(root,n)
        if n>100:
            net = Network(length=45,passes=meta['passes'])
        else:
            net = (six if n<84 else seven).Model(n,meta['balanced'])
        rows[n] = (net,net.decode(raw))
    return rows,seven


def predict(images, rows):
    # The six-frequency projection is the upper left square of the seven-frequency one.
    parts = {n:[] for n in rows}
    kernel = np.sin(np.outer(np.arange(1,8),np.arange(1,25))/10)
    for x in np.array_split(images,1+len(images)//700):
        u = x.astype(np.float64)
        for _ in range(9):
            u = u.transpose(0,2,1)
            u = u[:,1:] + u[:,:-1]
        u = np.sqrt(u)
        a = np.zeros_like(u)
        b = a.copy()
        a[:,:-1] = u[:,:-1]-u[:,1:]
        b[:,:,:-1] = u[:,:,1:]-u[:,:,:-1]
        a[:,-1] = b[:,-1]
        b[:,-1] = 0
        q = kernel[:,:23] @ np.stack((a*a-b*b,2*a*b),axis=1) @ kernel.T
        table = q.transpose(0,2,3,1)
        six = table[:,:3,:6].reshape(len(x),-1)
        seven = table[:,:4].reshape(len(x),-1)
        for n,(net,w) in rows.items():
            if n>100:
                logits = list(net.states(seven[:,:45],w,net.passes))[-1]
            else:
                logits = (six if n<84 else seven)[:,:net.N] @ w
            require(np.isfinite(logits).all(), 'Bad scores')
            require(np.all((logits==logits.max(1,keepdims=True)).sum(1)==1), f'Tie for {n} bytes')
            parts[n].append(logits.argmax(1).astype('u1'))
    return {n:np.concatenate(seq) for n,seq in parts.items()}


def build_checks(root,scratch):
    for folder in sorted(set(PROGRAMS.values())):
        exe = scratch / ('verify-'+(folder if folder!='.' else 'seven'))
        subprocess.run(['cc','-O3','-std=c11',root/folder/'check.c','-o',exe,'-lm'],check=True)


def check_c(root,tmp,images,labels,pred):
    a,b,p = [tmp/k for k in ('images','labels','predictions')]
    require(len(images)%10000==0 and len(labels)==len(images), 'Expected groups of 10,000')
    for start in range(0,len(images),10000):
        block = slice(start,start+10000)
        a.write_bytes(struct.pack('>4I',2051,10000,28,28)+images[block].tobytes())
        b.write_bytes(struct.pack('>2I',2049,10000)+labels[block].tobytes())
        for n,s in pred.items():
            p.write_bytes(s[block].tobytes())
            folder = PROGRAMS[n]
            exe = tmp / ('verify-'+(folder if folder!='.' else 'seven'))
            subprocess.run([exe,root/folder/f'digit{n}.jelly',a,b,p],stdout=subprocess.DEVNULL,check=True)


def summary(pred,labels):
    def compare(a,b):
        x,y = pred[a]==labels,pred[b]==labels
        fixed = int((~x&y).sum())
        missed = int((x&~y).sum())
        return {'corrected':fixed,'new_errors':missed,'net':fixed-missed}
    return {'images':len(labels),'entries':{str(n):{'correct':int((pred[n]==labels).sum()),
            'predictions_sha256':sha(pred[n].tobytes())} for n in PROGRAMS},
            '101_to_103':compare(101,103),'80_to_85':compare(80,85)}


def run(args,scratch):
    root = args.root.resolve()
    rows,seven = readouts(root)
    if args.c:
        build_checks(root,scratch)
    test_codes = json.loads((root/'results.json').read_text())['data_sha256']
    report = {'sources':{**QFILES,**test_codes,**seven.TRAIN,'mnist_c.zip':ZIP_SHA256},
              'programs':{str(n):sha(program(root,n)[0]) for n in rows},'sets':{}}
    def record(name,pred,y):
        entry = summary(pred,y)
        report['sets'][name] = entry
        print(name,len(y),*[v['correct'] for v in entry['entries'].values()],flush=True)
    def score(name,x,y):
        require(x.dtype==np.uint8 and y.dtype==np.uint8 and x.shape==(len(y),28,28), 'Bad input')
        p = predict(x,rows)
        record(name,p,y)
        if args.c:
            check_c(root,scratch,x,y,p)
        return p
    print('Set, images, correct in byte order',*rows,flush=True)
    qx,qy = qmnist(args.data,args.download)
    qp = score('qmnist50k',qx,qy)
    if args.qpred:
        args.qpred.mkdir(parents=True,exist_ok=True)
        for n,pred in qp.items():
            (args.qpred/f'q{n}.bin').write_bytes(pred.tobytes())
    x,y = seven.read(args.mnist,args.download,test_codes,10000)
    test = score('test',x,y)
    for n,p in test.items():
        require(p.tobytes()==(root/PROGRAMS[n]/f'predictions{n}.bin').read_bytes(), 'Test predictions changed')
    xx,yy = seven.read(args.mnist,args.download)
    train = score('train',xx,yy)
    for n,p in train.items():
        meta = program(root,n)[1]
        require(int((p[:50000]==yy[:50000]).sum())==meta['training_correct'] and
                int((p[50000:]==yy[50000:]).sum())==meta['validation_correct'], f'Fit counts changed for {n}')
    aligned = np.pad(x,((0,0),(1,1),(1,1)))
    shifts = [score(name,aligned[:,1-dy:29-dy,1-dx:29-dx],y) for name,dy,dx in MOVES]
    record('shifted',{n:np.concatenate([p[n] for p in shifts]) for n in rows},np.tile(y,len(shifts)))
    body = read_file(args.data/'mnist_c.zip',CORRUPT,ZIP_SHA256,args.download)
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        names = sorted(n for n in z.namelist() if n.endswith('/test_images.npy') and 'identity' not in n)
        require(len(names)==15,'Expected 15 corruptions')
        batches = []
        for path in names:
            image = np.load(io.BytesIO(z.read(path)),allow_pickle=False)
            labels = np.load(io.BytesIO(z.read(path.replace('images','labels'))),allow_pickle=False)
            require(image.shape==(10000,28,28,1) and np.array_equal(labels.reshape(-1),y),'Unexpected MNIST-C data')
            batches.append(score('mnist-c/'+path.split('/')[-2],image[...,0],y))
        record('mnist-c',{n:np.concatenate([p[n] for p in batches]) for n in rows},np.tile(y,len(batches)))
    return report


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE.parent)
    p.add_argument('--data',type=Path,default=HERE.parent/'data',help='directory for QMNIST and MNIST-C archives')
    p.add_argument('--mnist',type=Path,help='directory for MNIST gzip files, defaults to --data')
    p.add_argument('--download',action='store_true')
    p.add_argument('--c',action='store_true',help='also verify every prediction using the three C ports')
    p.add_argument('--qpred',type=Path,help='save QMNIST prediction arrays')
    p.add_argument('--out',type=Path,help='write a new report instead of checking the published one')
    args = p.parse_args()
    args.mnist = args.mnist or args.data
    with tempfile.TemporaryDirectory() as d:
        result = run(args,Path(d).resolve())
    if args.out:
        args.out.write_text(json.dumps(result,indent=2)+'\n')
    else:
        require(result==json.loads((HERE/'transfer.json').read_text()), 'Report changed')
        print('All scores, comparisons and prediction hashes matched.')
