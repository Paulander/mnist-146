"""Run the raw x86 function on canonical MNIST. No labels are mapped in the guest."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import struct
import urllib.request

ROOT = Path(__file__).resolve().parent
HASHES = {
    't10k-images-idx3-ubyte.gz': '8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6',
    't10k-labels-idx1-ubyte.gz': 'f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6',
}
BLOB_SHA = 'edab948cb600ae8710cd8f9b61d675e43a1975270f1bc14a00d572e2f02c70ec'
BASE = 'https://storage.googleapis.com/cvdf-datasets/mnist/'
def require(value, message):
    if not value:
        raise ValueError(message)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def dataset(fetch=False):
    data = []
    for name, digest in HASHES.items():
        path = ROOT / 'data' / name
        if not path.exists() and fetch:
            with urllib.request.urlopen(BASE+name, timeout=60) as response:
                raw = response.read()
            require(sha(raw) == digest, 'Bad download ' + name)
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(raw)
        raw = path.read_bytes()
        require(sha(raw) == digest, 'File hash mismatch ' + name)
        data.append(gzip.decompress(raw))
    images, labels = data
    require(struct.unpack('>4I',images[:16]) == (2051,10000,28,28) and len(images)==7840016, 'Bad image IDX')
    require(struct.unpack('>2I',labels[:8]) == (2049,10000) and len(labels)==10008, 'Bad label IDX')
    return images[16:], labels[8:]

def reference(blob, images):
    """Independent array computation. Factor the 480 block sums into 8 shared shift maps."""
    import numpy as np
    x = np.frombuffer(images, dtype=np.uint8).reshape(-1,28,28).astype(np.int16)
    masks = np.unpackbits(np.frombuffer(blob[-60:], dtype=np.uint8), bitorder='little')
    masks = masks.reshape(10,4,12)[::-1]
    starts = np.array([[32+140*i+6*j for j in range(3)] for i in range(4)]).ravel()
    pixels = (starts[:,None,None]+np.arange(8)[:,None]*28+np.arange(8)).reshape(12,64)
    shifts = np.frombuffer(blob[-68:-60],dtype=np.uint8).astype(int).reshape(4,2)[::-1] - 32
    require((pixels.min()+shifts.min() >= 0) and (pixels.max()+shifts.max()<784), 'Window exceeds image')
    logits = np.zeros((len(x),10),dtype=np.int32)
    for begin in range(0,len(x),500):
        v=x[begin:begin+500].reshape(-1,784)
        anchor=v[:,pixels]
        block=logits[begin:begin+len(v)]
        for c, pair in enumerate(shifts):
            a,b=[np.abs(anchor-v[:,pixels+d]).sum(2,dtype=np.int32) for d in pair]
            block += a.sum(1,keepdims=True,dtype=np.int32)+(b-a)@masks[:,c].T
    return logits.argmax(1).tolist(), logits.max(1).tolist()

def emulate(blob, images):
    from unicorn import Uc, UC_ARCH_X86, UC_MODE_32, UC_PROT_READ, UC_PROT_EXEC, UC_PROT_WRITE
    from unicorn import x86_const as r
    cpu=Uc(UC_ARCH_X86,UC_MODE_32)
    code, image, stack, stop=0x10000,0x20000,0x30000,0x10800
    cpu.mem_map(code,4096,UC_PROT_READ|UC_PROT_EXEC)
    cpu.mem_map(image,4096,UC_PROT_READ)
    cpu.mem_map(stack,4096,UC_PROT_READ|UC_PROT_WRITE)
    cpu.mem_write(code,blob)
    sp=stack+2048
    cpu.mem_write(sp,struct.pack('<I',stop))
    pred, scores=[],[]
    for i in range(len(images)//784):
        cpu.mem_write(image,images[784*i:784*(i+1)])
        # Vary scratch registers, including the sign bit of EAX.
        for j,reg in enumerate([r.UC_X86_REG_EAX,r.UC_X86_REG_ECX,r.UC_X86_REG_EDX,
                                r.UC_X86_REG_EBP,r.UC_X86_REG_EDI]):
            cpu.reg_write(reg, (0x9e3779b9*(i+1+j)) & 0xffffffff)
        cpu.reg_write(r.UC_X86_REG_ESI,image)
        cpu.reg_write(r.UC_X86_REG_EBX,code+len(blob)-70)
        cpu.reg_write(r.UC_X86_REG_ESP,sp)
        cpu.emu_start(code,stop)
        require(cpu.reg_read(r.UC_X86_REG_EIP)==stop and cpu.reg_read(r.UC_X86_REG_ESP)==sp+4,'Bad return')
        pred.append(cpu.reg_read(r.UC_X86_REG_EDI))
        scores.append(cpu.reg_read(r.UC_X86_REG_EDX))
    return pred,scores

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download',action='store_true',help='fetch missing test files and verify their hashes')
    parser.add_argument('--save',action='store_true',help='write results.json and predictions.bin')
    parser.add_argument('--reference-only',action='store_true',help='skip x86 execution')
    args=parser.parse_args()
    blob=(ROOT/'classifier.bin').read_bytes()
    require(len(blob)==146 and sha(blob)==BLOB_SHA,'Unexpected classifier')
    images, labels=dataset(args.download)
    ref, rs=reference(blob,images)
    if args.reference_only:
        print('Reference only',sum(a==b for a,b in zip(ref,labels)),'/ 10000')
        return
    pred,scores=emulate(blob,images)
    require(pred==ref and scores==rs,'Machine code or score mismatch')
    cm=[[0]*10 for _ in range(10)]
    for actual,guess in zip(labels,pred):
        cm[actual][guess]+=1
    correct=sum(cm[i][i] for i in range(10))
    result=dict(bytes=len(blob),code_bytes=len(blob)-68,offset_bytes=8,mask_bytes=60,
                classifier_sha256=sha(blob),dataset_sha256=HASHES,
                predictions_sha256=sha(bytes(pred)),test_images=len(pred),correct=correct,
                accuracy_percent=correct/100,reference_digit_and_score_matches=len(pred),
                confusion_matrix_actual_rows_predicted_columns=cm)
    print(json.dumps(result,indent=2))
    if args.save:
        (ROOT/'predictions.bin').write_bytes(bytes(pred))
        (ROOT/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    require(correct>=9526 and len(blob)<147,'Missed target')

if __name__=='__main__':
    main()
