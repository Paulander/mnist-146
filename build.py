"""Assemble the entire .text with clang. No linking, postprocessing or stripping code."""
from pathlib import Path
import hashlib
import struct
import subprocess
import tempfile

def assemble(path):
    with tempfile.TemporaryDirectory() as tmp:
        obj = Path(tmp) / 'classifier.o'
        subprocess.run(['clang','-target','i386-unknown-linux','-c',str(path),'-o',str(obj)],check=True)
        elf = obj.read_bytes()
    if elf[:6] != b'\x7fELF\x01\x01' or struct.unpack_from('<H',elf,18)[0] != 3:
        raise ValueError('Expected an i386 little-endian ELF32 object')
    off = struct.unpack_from('<I',elf,32)[0]
    size, count, strings = struct.unpack_from('<HHH',elf,46)
    table = [struct.unpack_from('<10I',elf,off+size*i) for i in range(count)]
    def content(section):
        return elf[section[4]:section[4]+section[5]]
    names = content(table[strings])
    alloc = [s for s in table if s[2] & 2 and s[5]]
    if len(alloc) != 1 or names[alloc[0][0]:].split(b'\0')[0] != b'.text':
        raise ValueError('Expected exactly one nonempty allocated section, .text')
    if any(s[1] in (4,9) and s[5] for s in table):
        raise ValueError('Unresolved relocation')
    return content(alloc[0])

if __name__ == '__main__':
    here = Path(__file__).resolve().parent
    blob = assemble(here / 'classifier.s')
    (here / 'classifier.bin').write_bytes(blob)
    print(len(blob), 'bytes', hashlib.sha256(blob).hexdigest())
