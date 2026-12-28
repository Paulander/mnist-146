"""Verify the frozen IA-32 routine and its independent recurrence on canonical MNIST."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import struct
import urllib.request

ROOT=Path(__file__).resolve().parent
BASE='https://storage.googleapis.com/cvdf-datasets/mnist/'
HASHES={
    't10k-images-idx3-ubyte.gz':'8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6',
    't10k-labels-idx1-ubyte.gz':'f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6',
}
def require(ok,msg):
    if not ok:
        raise ValueError(msg)
def sha(b):
    return hashlib.sha256(b).hexdigest()
def dataset(directory,fetch=False,extract=False):
    data=[]
    for name,digest in HASHES.items():
        path=directory/name
        if not path.exists() and fetch:
            with urllib.request.urlopen(BASE+name,timeout=60) as f:
                raw=f.read()
            require(sha(raw)==digest,'Download checksum mismatch for '+name)
            directory.mkdir(parents=True,exist_ok=True)
            path.write_bytes(raw)
        raw=path.read_bytes()
        require(sha(raw)==digest,'Wrong hash for '+name)
        body=gzip.decompress(raw)
        if extract:
            target=path.with_suffix('')
            if target.exists():
                require(target.read_bytes()==body,'Existing raw IDX differs for '+name)
            else:
                target.write_bytes(body)
        data.append(body)
    x,y=data
    require(struct.unpack('>4I',x[:16])==(2051,10000,28,28) and len(x)==7840016,'Invalid image IDX')
    require(struct.unpack('>2I',y[:8])==(2049,10000) and len(y)==10008,'Invalid label IDX')
    return x[16:],y[8:]

def reference(blob, images, mode='state'):
    """Integer array operations. Decode selectors, evaluate both choices, then select."""
    import numpy as np
    x=np.frombuffer(images,'u1').reshape(-1,784).astype(np.int16)
    bits=np.unpackbits(np.frombuffer(blob[80:137],'u1'),bitorder='little')[:450]
    bits=bits.reshape(10,3,15)[::-1]
    offsets=np.frombuffer(blob[136:],'u1').astype(int).reshape(3,2)
    starts=np.array([112*r+5*c for r in range(5) for c in range(3)])
    indices=starts[:,None,None]+np.arange(7)[:,None]*28+np.arange(8)
    require(max(offsets.max(),118)+indices.max()<784,'Read outside image')
    out=np.zeros((len(x),10),np.int32)
    for begin in range(0,len(x),500):
        v=x[begin:begin+500]
        anchor=v[:,indices+118]
        def energy(d):
            diffs=np.abs(anchor-v[:,indices+d]).sum(3,dtype=np.int32)
            if mode=='sum':
                return diffs.sum(2,dtype=np.int32)
            h=total=0
            for line in (range(6,-1,-1) if mode=='reverse' else range(7)):
                h=(h+diffs[:,:,line]+1)//2
                total=total+h
            return total
        for c,pair in enumerate(offsets):
            a,b=(energy(d) for d in pair)
            out[begin:begin+len(v)] += a.sum(1,keepdims=True,dtype=np.int32)+(b-a)@bits[:,c].T
    return out.argmax(1).tolist(),out.max(1).tolist()

def emulate(blob, images, arm=False):
    import unicorn as uc
    if arm:
        from unicorn import arm64_const as r
        cpu=uc.Uc(uc.UC_ARCH_ARM64,uc.UC_MODE_ARM)
    else:
        from unicorn import x86_const as r
        cpu=uc.Uc(uc.UC_ARCH_X86,uc.UC_MODE_32)
    code,image,stack,stop=0x10000,0x20000,0x30000,0x10800
    cpu.mem_map(code,4096,uc.UC_PROT_READ|uc.UC_PROT_EXEC)
    cpu.mem_map(image,4096,uc.UC_PROT_READ)
    cpu.mem_map(stack,4096,uc.UC_PROT_READ|uc.UC_PROT_WRITE)
    cpu.mem_write(code,blob)
    sp=stack+2048
    cpu.mem_write(sp,struct.pack('<I',stop))
    pred,scores=[],[]
    for i in range(len(images)//784):
        cpu.mem_write(image,images[784*i:784*(i+1)])
        if arm:
            cpu.reg_write(r.UC_ARM64_REG_X0,image)
            cpu.reg_write(r.UC_ARM64_REG_LR,stop)
            cpu.emu_start(code,stop,count=80000)
            require(cpu.reg_read(r.UC_ARM64_REG_PC)==stop,'Bad ARM return')
            v=cpu.reg_read(r.UC_ARM64_REG_X0)
            pred.append(v&0xffffffff)
            scores.append(v>>32)
        else:
            for j,reg in enumerate([r.UC_X86_REG_EAX,r.UC_X86_REG_ECX,r.UC_X86_REG_EDX,
                                    r.UC_X86_REG_EBP,r.UC_X86_REG_ESI]):
                cpu.reg_write(reg,(0x9e3779b9*(i+1+j))&0xffffffff)
            cpu.reg_write(r.UC_X86_REG_EFLAGS,2)   # standard clear direction flag
            cpu.reg_write(r.UC_X86_REG_EDI,image)
            cpu.reg_write(r.UC_X86_REG_EBX,code+80)
            cpu.reg_write(r.UC_X86_REG_ESP,sp)
            cpu.emu_start(code,stop,count=80000)
            require(cpu.reg_read(r.UC_X86_REG_EIP)==stop and cpu.reg_read(r.UC_X86_REG_ESP)==sp+4,'Bad x86 return')
            pred.append(cpu.reg_read(r.UC_X86_REG_ESI))
            scores.append(cpu.reg_read(r.UC_X86_REG_EDX))
    return pred,scores

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'data')
    parser.add_argument('--download',action='store_true')
    parser.add_argument('--extract',action='store_true',help='write raw IDX files for the C check')
    parser.add_argument('--save',action='store_true')
    parser.add_argument('--arm',action='store_true',help='emulate the independent AArch64 implementation too')
    parser.add_argument('--reference-only',action='store_true')
    args=parser.parse_args()
    meta=json.loads((ROOT/'frozen.json').read_text())
    blob=(ROOT/'classifier.bin').read_bytes()
    ablob=(ROOT/'arm64.bin').read_bytes()
    require(len(blob)==142 and sha(blob)==meta['x86_sha256'],'Unexpected x86 routine')
    require(len(ablob)==206 and sha(ablob)==meta['arm64_sha256'],'Unexpected ARM routine')
    # Compare each selector and decoded displacement across the two packing formats.
    require(blob[80]==195,'Missing RET')
    packed = int.from_bytes(blob[80:137], 'little')
    words = struct.unpack('<30H',ablob[140:200])
    for i,word in enumerate(words):
        expected = 0x8000 | ((packed >> (15*i)) & 0x7fff)
        require(word==expected, 'Wrong ARM64 selector group')
    original = bytes(309-ablob[204-2*c+b] for c in range(3) for b in (0,1))
    require(original==blob[136:],'Wrong ARM64 displacements')
    images,labels=dataset(args.data,args.download,args.extract)
    ref,rs=reference(blob,images)
    if args.reference_only:
        print('NumPy reference',sum(a==b for a,b in zip(ref,labels)),'/ 10000')
        return
    pred,scores=emulate(blob,images)
    require((pred,scores)==(ref,rs),'x86 or reference mismatch')
    print('All x86 digits and scores agree with the independent NumPy computation.',flush=True)
    if args.arm:
        require(emulate(ablob,images,True)==(ref,rs),'ARM64 or reference mismatch')
        print('All AArch64 digits and scores agree.',flush=True)
    cm=[[0]*10 for _ in range(10)]
    for y,p in zip(labels,pred):
        cm[y][p]+=1
    correct=sum(cm[i][i] for i in range(10))
    raw=bytes(pred)
    sr=struct.pack('<10000I',*scores)
    result=dict(x86_bytes=len(blob),x86_sha256=sha(blob),arm64_bytes=len(ablob),arm64_sha256=sha(ablob),
                data_sha256=HASHES,predictions_sha256=sha(raw),scores_sha256=sha(sr),test_images=len(pred),
                correct=correct,accuracy_percent=correct/100,reference_digit_and_score_matches=len(pred),
                confusion_matrix_actual_rows_predicted_columns=cm)
    if args.arm:result['emulated_arm64_digit_and_score_matches']=len(pred)
    print(correct,'/ 10000',f'{correct/100:.2f}%',flush=True)
    for name,payload in [('predictions.bin',raw),('scores.bin',sr)]:
        path=ROOT/name
        if path.exists():require(path.read_bytes()==payload,'Saved file disagrees with '+name)
        if args.save:path.write_bytes(payload)
    report=ROOT/'results.json'
    if args.save:
        require(args.arm,'Include both emulators when writing the report')
        report.write_text(json.dumps(result,indent=2)+'\n')
    else:
        expected=json.loads(report.read_text())
        if not args.arm:
            expected.pop('emulated_arm64_digit_and_score_matches')
        require(result==expected,'Unexpected verification results')

if __name__=='__main__':main()
