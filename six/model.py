"""Reproduce the nine-step filter, sine coefficients and Jelly readout encoding."""
from dataclasses import dataclass
from pathlib import Path
import gzip
import hashlib
import struct
import urllib.request
import numpy as np

HERE = Path(__file__).resolve().parent
HEAD = bytes.fromhex("5a2b962439000a095f9616d849820989111f361c850d53e90c098a0d6909")
EVEN = bytes.fromhex("421e7385e9464dfd")
MIRROR = 'https://storage.googleapis.com/cvdf-datasets/mnist/'
TRAIN = {
    'train-images-idx3-ubyte.gz': '440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609',
    'train-labels-idx1-ubyte.gz': '3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c',
}

def sha(data):
    return hashlib.sha256(data).hexdigest()

def require(ok, message):
    if not ok:
        raise ValueError(message)

def read(directory, fetch=False, hashes=TRAIN, count=60000):
    data = []
    for name, digest in hashes.items():
        path = directory / name
        if not path.exists() and fetch:
            with urllib.request.urlopen(MIRROR + name, timeout=60) as f:
                raw = f.read()
            require(sha(raw)==digest, 'Download checksum mismatch for '+name)
            directory.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        raw = path.read_bytes()
        require(sha(raw)==digest, 'Wrong hash for '+name)
        data.append(gzip.decompress(raw))
    images, labels = data
    require(struct.unpack('>4I', images[:16])==(2051,count,28,28) and len(images)==16+784*count, 'Invalid images')
    require(struct.unpack('>2I', labels[:8])==(2049,count) and len(labels)==8+count, 'Invalid labels')
    return np.frombuffer(images,'u1',offset=16).reshape(count,28,28), np.frombuffer(labels,'u1',offset=8)

@dataclass(frozen=True)
class Model:
    size: int
    balanced: bool = False

    @property
    def N(self):
        return (self.bitcount + 9) // 10

    @property
    def bitcount(self):
        return 8*(self.size-40)-2

    @property
    def tail(self):
        if self.balanced:
            return EVEN
        return b'Bs'+str(self.N).encode('ascii')+bytes.fromhex('e9464dfd')

    def lengths(self):
        n = self.bitcount
        if self.balanced:
            return [n//10 + int(j < n%10) for j in range(10)]
        return [self.N]*9 + [n-9*self.N]

    def fixed(self):
        # 0 denotes a free sign. The leading 1 and every truncated position are fixed.
        pattern = np.zeros((self.N,10),'f')
        pattern[0,0] = 1
        for j,k in enumerate(self.lengths()):
            pattern[k:,j] = -1
        return pattern

    def encode(self, w):
        require(w.shape==(self.N,10), 'Bad readout shape')
        packed = self.fixed()
        require(np.all((packed==0) | (packed==np.sign(w))), 'Invalid readout')
        bits = np.concatenate([w[:k,j]>0 for j,k in enumerate(self.lengths())])
        value = int(''.join(map(str,bits.astype(int))),2)
        digits = []
        while value:
            value,r = divmod(value-1,250)
            digits.append(r)
        require(len(digits)==self.size-40, 'Unexpected literal size')
        return HEAD + bytes([254,*digits[::-1],253]) + self.tail

    def decode(self, raw):
        require(len(raw)==self.size and raw[:31]==HEAD+bytes([254]) and
                raw[-9:]==bytes([253])+self.tail, 'Wrong program')
        value = 0
        for b in raw[31:-9]:
            require(b<250, 'Invalid literal')
            value = value*250 + b + 1
        bits = bin(value)[2:]
        require(len(bits)==self.bitcount, 'Wrong number of bits')
        readout = np.zeros((self.N,10))
        pos = 0
        for j,k in enumerate(self.lengths()):
            readout[:k,j] = list(map(int,bits[pos:pos+k]))
            pos += k
        require(pos==len(bits), 'Unused bits')
        return readout

    def features(self, x, passes=9, dtype='d'):
        # Match the transpose-and-add pair in Z+Ɲ. The extra transpose at even
        # depths keeps the two axes in the same order during the control runs.
        u = x.astype(dtype)
        for _ in range(passes):
            u = u.transpose(0,2,1)
            u = u[:,1:] + u[:,:-1]
        if passes%2==0:
            u = u.transpose(0,2,1)
        u = np.sqrt(u)
        a = np.zeros_like(u)
        b = np.zeros_like(u)
        a[:,:-1] = u[:,:-1]-u[:,1:]
        b[:,:,:-1] = u[:,:,1:]-u[:,:,:-1]
        # An unmatched difference remains real. The empty corner contributes zero.
        a[:,-1] = b[:,-1]
        b[:,-1] = 0
        z = a + b*1j
        z = z*z
        kernel = np.sin(np.outer(np.arange(1,7), np.arange(1,29))/10.).astype(dtype)
        q = kernel[:,:u.shape[1]] @ np.stack([z.real,z.imag],1) @ kernel[:,:u.shape[2]].T
        return np.stack([q[:,0],q[:,1]],-1).reshape(len(x),-1)[:,:self.N].copy()

    def make(self, x, passes=9, dtype='f', normalize=True):
        a = np.vstack([self.features(b,passes,dtype) for b in np.array_split(x,1+len(x)//1024)])
        if normalize:
            a /= float(np.sqrt(np.mean(np.abs(a)**2,dtype='d')))
        return a
