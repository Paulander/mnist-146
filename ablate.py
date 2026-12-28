"""Fixed-mask recurrence ablations on the validation portion of the training split."""
from pathlib import Path
import argparse, gzip, json, struct
from verify import ROOT, BASE, sha, require, reference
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
            with urllib.request.urlopen(BASE+name,timeout=60) as f:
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
    return images[16:],labels[8:]
def experiment(directory,download=False):
    x,y=read(directory,download)
    blob=(ROOT/'classifier.bin').read_bytes()
    out={'training_sha256':TRAIN,'classifier_sha256':sha(blob),'validation_size':10000}
    for mode in ('state','sum','reverse'):
        pred,_=reference(blob,x if mode=='state' else x[50000*784:],mode)
        if mode=='state':
            out['training_correct']=sum(a==b for a,b in zip(pred[:50000],y[:50000]))
        out[mode+'_validation_correct']=sum(a==b for a,b in zip(pred[-10000:],y[50000:]))
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'data')
    p.add_argument('--download',action='store_true')
    p.add_argument('--save',action='store_true')
    a=p.parse_args()
    res=experiment(a.data,a.download)
    print(json.dumps(res,indent=2))
    if a.save:(ROOT/'ablation.json').write_text(json.dumps(res,indent=2)+'\n')
