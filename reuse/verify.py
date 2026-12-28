"""Run each frozen classifier in Jelly and check every prediction against NumPy."""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
from model import Network, HERE, read, require, sha, np

TEST = {
    't10k-images-idx3-ubyte.gz': '8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6',
    't10k-labels-idx1-ubyte.gz': 'f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6',
}

def programs(sizes, interpreter):
    sys.path.insert(0,str(interpreter.resolve()))
    import jelly
    frozen = json.loads((HERE/'frozen.json').read_text())
    rows = []
    for size in sizes:
        meta = frozen['entries'][str(size)]
        model = Network(meta['width'],meta['passes'])
        blob = (HERE / f'digit{size}.jelly').read_bytes()
        require(len(blob)==size and sha(blob)==meta['sha256'], 'Classifier changed')
        src = ''.join(jelly.code_page[b] for b in blob)
        require(src==(HERE / f'digit{size}.utf8').read_text(), 'Transcription mismatch')
        weights = model.decode(blob)
        require(model.encode(weights)==blob, 'Incorrect literal round trip')
        rows.append((model,src,weights))
    return jelly,rows,frozen

def initialize(sizes, interpreter):
    global evaluate, sources
    jelly,rows,_ = programs(sizes,interpreter)
    evaluate = jelly.jelly_eval
    sources = [src for _,src,_ in rows]

def batch(pixels):
    out = bytearray()
    for i in range(0,len(pixels),784):
        rows = [list(pixels[j:j+28]) for j in range(i,i+784,28)]
        for source in sources:
            pred = evaluate(source,[rows])
            require(type(pred)==list and len(pred)==1 and 0<=pred[0]<10, 'No unique winner')
            out.append(pred[0])
    return bytes(out)

def run(args):
    jelly,rows,frozen = programs(args.sizes,args.jelly)
    images,labels = read(args.data,args.download,TEST,10000)
    features = Network().features(images)
    reference = []
    for model,_,weights in rows:
        states = list(model.states(features,weights,model.passes))
        scores = states[-1]
        expanded = model.scores(features,weights) * (model.passes / 4)
        require(np.allclose(scores,expanded,rtol=1e-10,atol=1e-5),'Expanded formula mismatch')
        require(np.all((scores==scores.max(1,keepdims=True)).sum(1)==1),'NumPy tie')
        reference.append(scores.argmax(1))
    ref = np.asarray(reference,dtype='u1').T.copy()
    if args.reference_only:
        for i,size in enumerate(args.sizes):
            print(size,'bytes, NumPy only',int((ref[:,i]==labels).sum()),'of',len(labels))
        return
    blocks = [b.tobytes() for b in np.array_split(images,1000)]
    expected = ref.tobytes()
    pred = bytearray()
    start = time.monotonic()
    with mp.get_context('spawn').Pool(args.workers,initializer=initialize,initargs=(args.sizes,args.jelly)) as pool:
        for i,response in enumerate(pool.imap(batch,blocks),1):
            k = len(pred)
            require(response==expected[k:k+len(response)], 'Interpreter mismatch near index '+str((i-1)*10))
            pred.extend(response)
            if i%100==0:
                print(i*10,'images checked in all selected programs, seconds',round(time.monotonic()-start,1),flush=True)
    require(pred==expected,'Invalid prediction count')
    result = {'engine':'Jelly','jelly_commit':frozen['jelly_commit'],'images':len(labels),
              'data_sha256':TEST,'entries':{}}
    answers = np.frombuffer(pred,'u1').reshape(len(labels),-1)
    for i,size in enumerate(args.sizes):
        y = answers[:,i]
        matrix = np.bincount(labels*10+y,minlength=100).reshape(10,10)
        num = int((y==labels).sum())
        stats = dict(program_sha256=frozen['entries'][str(size)]['sha256'],bytes=size,correct=num,
                     accuracy=num/len(labels),reference_disagreements=0,non_unique_winners=0,
                     predictions_sha256=sha(y.tobytes()),confusion=matrix.tolist())
        result['entries'][str(size)] = stats
        path = HERE / f'predictions{size}.bin'
        if args.save:
            path.write_bytes(y.tobytes())
        else:
            require(path.read_bytes()==y.tobytes(),'Prediction file did not match')
        print(size,'bytes, Jelly',num,'of',len(labels),'%.2f%%'%(num/100),flush=True)
    path = HERE/'results.json'
    if args.save:
        require(set(result['entries'])==set(frozen['entries']), 'Save all sizes together')
        path.write_text(json.dumps(result,indent=2)+'\n')
    else:
        expected_report = json.loads(path.read_text())
        expected_report['entries'] = {str(s):expected_report['entries'][str(s)] for s in args.sizes}
        require(result==expected_report,'Published report did not match')

if __name__=='__main__':
    sizes = list(map(int,json.loads((HERE/"frozen.json").read_text())["entries"]))
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=HERE/'data')
    p.add_argument('--jelly',type=Path,default=HERE/'jellylanguage')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--sizes',type=int,nargs='+',choices=sizes,default=sizes)
    p.add_argument('--download',action='store_true')
    p.add_argument('--reference-only',action='store_true')
    p.add_argument('--save',action='store_true')
    args = p.parse_args()
    require(len(set(args.sizes))==len(args.sizes) and args.workers>0,'Invalid arguments')
    require(not args.save or sorted(args.sizes)==sorted(sizes), 'Save all sizes together')
    run(args)
