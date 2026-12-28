"""Check both routines on synthetic boundary inputs, independently of MNIST labels."""
from pathlib import Path
import struct
import numpy as np
import unicorn as uc
from unicorn import x86_const as x, arm64_const as a
from verify import reference, require, ROOT

def inspect(arm,blob,images,expected):
    cpu=uc.Uc(uc.UC_ARCH_ARM64,uc.UC_MODE_ARM) if arm else uc.Uc(uc.UC_ARCH_X86,uc.UC_MODE_32)
    code,img,stack,stop=0x10000,0x20000,0x30000,0x10f00
    sp=stack+2048
    cpu.mem_map(code,4096,uc.UC_PROT_READ|uc.UC_PROT_EXEC)
    cpu.mem_map(img,4096,uc.UC_PROT_READ)
    cpu.mem_map(stack,4096,uc.UC_PROT_READ|uc.UC_PROT_WRITE)
    cpu.mem_write(code,blob)
    cpu.mem_write(sp,struct.pack('<I',stop))
    ranges=[[code,code+len(blob)],[img,img+784]]
    if not arm:
        ranges.append([sp-44,sp+4])
    bounds=[[hi,lo] for lo,hi in ranges]
    def trace(cpu,access,addr,size,value,data):
        for j,(lo,hi) in enumerate(ranges):
            if lo<=addr and addr+size<=hi:
                require(access==uc.UC_MEM_READ or (j==2 and addr+size<=sp),'Unexpected store')
                bounds[j][0]=min(bounds[j][0],addr)
                bounds[j][1]=max(bounds[j][1],addr+size)
                return
        raise AssertionError('Access outside routine, input or stack')
    hook=cpu.hook_add(uc.UC_HOOK_MEM_READ|uc.UC_HOOK_MEM_WRITE,trace)
    rng=np.random.default_rng(74422)
    for k,pixels in enumerate(images):
        if k==4:
            cpu.hook_del(hook)
        cpu.mem_write(img,pixels.tobytes())
        if arm:
            for j in range(1,18):
                cpu.reg_write(a.UC_ARM64_REG_X0+j,int(rng.bit_generator.random_raw()))
            for j in range(4):
                cpu.reg_write(a.UC_ARM64_REG_Q0+j,int.from_bytes(rng.bytes(16),'little'))
            cpu.reg_write(a.UC_ARM64_REG_X0,img)
            cpu.reg_write(a.UC_ARM64_REG_LR,stop)
            cpu.emu_start(code,stop,count=80000)
            require(cpu.reg_read(a.UC_ARM64_REG_PC)==stop,'ARM64 did not return')
            ret=cpu.reg_read(a.UC_ARM64_REG_X0)
            out=ret&0xffffffff,ret>>32
        else:
            for reg in (x.UC_X86_REG_EAX,x.UC_X86_REG_ECX,x.UC_X86_REG_EDX,x.UC_X86_REG_EBP,x.UC_X86_REG_ESI):
                cpu.reg_write(reg,int(rng.integers(1<<32)))
            cpu.reg_write(x.UC_X86_REG_EFLAGS,2)
            cpu.reg_write(x.UC_X86_REG_EDI,img)
            cpu.reg_write(x.UC_X86_REG_EBX,code+80)
            cpu.reg_write(x.UC_X86_REG_ESP,sp)
            cpu.emu_start(code,stop,count=80000)
            require(cpu.reg_read(x.UC_X86_REG_EIP)==stop and cpu.reg_read(x.UC_X86_REG_ESP)==sp+4,'x86 did not return')
            out=cpu.reg_read(x.UC_X86_REG_ESI),cpu.reg_read(x.UC_X86_REG_EDX)
        require(out==expected[k],f'Unexpected answer on synthetic image {k}')
    print('ARM64' if arm else 'IA-32',len(images),'exact predictions and scores')
    print('Observed data access ranges on the first four inputs, upper bounds excluded')
    for origin,tag,(lo,hi) in zip([code,img,sp],['program','image','stack'],bounds):
        print(' ',tag,lo-origin,hi-origin)

def main():
    rng=np.random.default_rng(8536)
    grid=np.indices((28,28))
    images=np.vstack([np.zeros((1,784),'u1'),np.full((1,784),255,'u1'),
                      (grid.reshape(2,-1)%2*255).astype('u1'),np.eye(784,dtype='u1')*255,
                      rng.integers(256,size=(128,784),dtype='u1')])
    x86=(ROOT/'classifier.bin').read_bytes()
    arm=(ROOT/'arm64.bin').read_bytes()
    expected=list(zip(*reference(x86,images.tobytes())))
    require(expected[:2]==[(0,0),(0,0)],'Tie rule on constant images')
    inspect(False,x86,images,expected)
    inspect(True,arm,images,expected)
if __name__=='__main__':main()
