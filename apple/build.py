"""Reassemble the two standalone readers. Count the sole allocated ELF section."""
from pathlib import Path
import hashlib, struct, subprocess, tempfile
ROOT=Path(__file__).resolve().parent
def assemble(source, arch):
    target, cpu, elftype = ('i386-linux-gnu',3,1) if arch=='x86' else ('aarch64-linux-gnu',183,2)
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'reader.o'
        subprocess.run(['clang','-target',target,'-c',source,'-o',str(path)],check=True,cwd=ROOT)
        elf=path.read_bytes()
    if elf[:6]!=b'\x7fELF'+bytes((elftype,1)) or struct.unpack_from('<H',elf,18)[0]!=cpu:
        raise ValueError('Wrong ELF format')
    if elftype==1:
        off=struct.unpack_from('<I',elf,32)[0]
        size,count,strings=struct.unpack_from('<3H',elf,46)
        fmt='<10I'
    else:
        off=struct.unpack_from('<Q',elf,40)[0]
        size,count,strings=struct.unpack_from('<3H',elf,58)
        fmt='<IIQQQQIIQQ'
    table=[struct.unpack_from(fmt,elf,off+size*i) for i in range(count)]
    def content(section):
        return elf[section[4]:section[4]+section[5]]
    names=content(table[strings])
    alloc=[s for s in table if s[2]&2 and s[5]]
    if len(alloc)!=1 or names[alloc[0][0]:].split(b'\0')[0]!=b'.text':
        raise ValueError('Unexpected allocated sections')
    if any(s[1] in (4,9) and s[5] for s in table):
        raise ValueError('Unresolved relocation')
    return content(alloc[0])
def main():
    for source,path,arch in [('classifier.s','classifier.bin','x86'),('arm64.s','arm64.bin','arm64')]:
        blob=assemble(source,arch)
        if (ROOT/path).exists() and (ROOT/path).read_bytes()!=blob:
            raise ValueError('Rebuild differs from '+path)
        (ROOT/path).write_bytes(blob)
        print(path,len(blob),hashlib.sha256(blob).hexdigest())
if __name__=='__main__':main()
