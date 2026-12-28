"""Run the frozen program one image at a time in the unmodified Jelly interpreter."""
import argparse
import gzip
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import struct
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
DIGESTS = {
    't10k-images-idx3-ubyte.gz': '8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6',
    't10k-labels-idx1-ubyte.gz': 'f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6',
}
MIRROR = 'https://storage.googleapis.com/cvdf-datasets/mnist/'
def sha(b):
    return hashlib.sha256(b).hexdigest()

def require(ok, message):
    if not ok:
        raise ValueError(message)

def read_data(directory, download):
    raw = []
    for name, digest in DIGESTS.items():
        path = directory / name
        if not path.exists() and download:
            data = urllib.request.urlopen(MIRROR+name, timeout=60).read()
            require(sha(data) == digest, 'Unexpected download for ' + name)
            directory.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        data = path.read_bytes()
        require(sha(data) == digest, 'Unexpected file ' + name)
        raw.append(gzip.decompress(data))
    x, y = raw
    require(struct.unpack('>4I', x[:16]) == (2051,10000,28,28) and len(x)==7840016, 'Bad image data')
    require(struct.unpack('>2I', y[:8]) == (2049,10000) and len(y)==10008, 'Bad labels')
    return x[16:], y[8:]

def load_program(interpreter):
    sys.path.insert(0, str(interpreter.resolve()))
    import jelly
    blob = (ROOT / 'eight.jelly').read_bytes()
    meta = json.loads((ROOT / 'frozen.json').read_text())
    require(len(blob)==meta['size']==85 and sha(blob)==meta['sha256'], 'Program changed')
    source = ''.join(jelly.code_page[b] for b in blob)
    require(source==(ROOT/'eight.utf8').read_text(), 'Transcription does not match')
    return jelly, source, blob, meta

def initialize(interpreter):
    global evaluate, program
    jelly, program, _, _ = load_program(interpreter)
    evaluate = jelly.jelly_eval

def read_batch(pixels):
    out = bytearray()
    for i in range(0, len(pixels), 784):
        rows = [list(pixels[j:j+28]) for j in range(i,i+784,28)]
        result = evaluate(program, [rows])
        require(type(result)==list and len(result)==1 and 0<=result[0]<10, 'No unique winner')
        out.append(result[0])
    return bytes(out)

def reference(images, blob):
    """Independent double precision array computation using only the fitted bytes."""
    import numpy as np
    # The left and right quote tokens surround the bijective base-250 numeral.
    start = blob.index(254)+1
    end = blob.index(253, start)
    require(end-start==44, 'Literal length mismatch')
    number = 0
    for b in blob[start:end]:
        require(b<250, 'Invalid digit')
        number = number*250 + b+1
    bits = bin(number)[2:]
    require(len(bits)==350, 'Expected 350 bits')
    w = np.array(list(map(int,bits)),dtype=np.float64).reshape(10,35)
    x = np.frombuffer(images,'u1').reshape(-1,28,28)
    output = []
    for chunk in np.array_split(x,20):
        u = chunk.astype(np.float64)
        # Four row sums and four column sums, each pass ending with a transpose.
        for _ in range(8):
            u = (u[:,1:,:]+u[:,:-1,:]).transpose(0,2,1)
        u = np.sqrt(u).transpose(0,2,1)
        # Jelly preserves the real scalar at the unmatched end of each vector.
        h = np.zeros_like(u)
        v = np.zeros_like(u)
        h[:,:-1] = -np.diff(u,axis=1)
        v[:,:,:-1] = np.diff(u,axis=2)
        h[:,-1,:] = v[:,-1,:]
        v[:,-1,:] = 0
        # Square h + i v and retain both parts of the complex sine coefficients.
        tensor = np.stack([h*h-v*v,2*h*v],axis=1)
        kernel = np.sin(np.outer(np.arange(1,8),np.arange(1,25))/10)
        values = kernel @ tensor @ kernel.T
        features = values.transpose(0,2,3,1).reshape(len(u),-1)
        scores = features[:,:35] @ w.T
        require(np.all((scores==scores.max(1,keepdims=True)).sum(1)==1), 'Tie')
        output.append(scores.argmax(1).astype('u1').tobytes())
    return b''.join(output)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'data')
    parser.add_argument('--jelly', type=Path, default=ROOT/'jellylanguage')
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--save', action='store_true')
    parser.add_argument('--reference-only', action='store_true')
    args = parser.parse_args()
    jelly, source, blob, meta = load_program(args.jelly)
    images, labels = read_data(args.data, args.download)
    print('Program', len(blob), sha(blob), flush=True)
    ref = reference(images, blob)
    if args.reference_only:
        print('Array reference only', sum(p==q for p,q in zip(ref,labels)), 'of', len(labels))
        return
    blocks = [images[i:i+10*784] for i in range(0,len(images),10*784)]
    start = time.monotonic()
    predictions = bytearray()
    with mp.get_context('spawn').Pool(args.workers, initializer=initialize, initargs=(args.jelly,)) as pool:
        for response in pool.imap(read_batch,blocks):
            n = len(predictions)
            require(response==ref[n:n+len(response)], 'Mismatch near image '+str(n))
            predictions.extend(response)
            if len(predictions)%1000==0:
                print(len(predictions),'checked, elapsed seconds',round(time.monotonic()-start,1),flush=True)
    require(len(predictions)==len(labels)==10000 and predictions==ref,'Wrong prediction count')
    correct = sum(p==q for p,q in zip(predictions,labels))
    matrix = [[0]*10 for _ in range(10)]
    for p,q in zip(predictions, labels):
        matrix[q][p] += 1
    result = dict(program_sha256=sha(blob), bytes=len(blob), engine='Jelly', jelly_commit=meta['jelly_commit'],
                  images=len(labels),correct=correct, accuracy=correct/len(labels), reference_disagreements=0,
                  data_sha256=DIGESTS,predictions_sha256=sha(predictions),confusion=matrix)
    print('Jelly', correct, 'of',len(labels), '%.2f%%'%(correct/100),flush=True)
    if not args.save:
        require(predictions == (ROOT/'predictions.bin').read_bytes(), 'Shipped predictions do not match')
        require(result == json.loads((ROOT/'results.json').read_text()), 'Shipped report does not match')
    if args.save:
        (ROOT/'predictions.bin').write_bytes(predictions)
        (ROOT/'results.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':
    main()
