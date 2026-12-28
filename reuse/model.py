"""A learned update on the first ten coordinates of a fixed image representation."""
from dataclasses import dataclass
from pathlib import Path
import gzip
import hashlib
import struct
import urllib.request
import numpy as np

HERE = Path(__file__).resolve().parent
HEAD = bytes.fromhex("5a2b962439000a095f9616d849820989111f371c850d53e90c098a0d694609fe")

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
class Network:
    length: int = 45
    passes: int = 2
    n: int = 7
    depth: int = 9
    scale: float = .5

    @property
    def suffix(self):
        repeat = bytes.fromhex("098a") if self.passes==2 else b""
        return bytes([253])+b"Bs"+str(self.length).encode()+bytes.fromhex("e9482b")+repeat+bytes.fromhex("ed854dfd")

    def encode(self, W):
        require(W.shape==(self.length,10) and W[0,0]==1 and np.all((W==0)|(W==1)), "Invalid selector matrix")
        v = int("".join(map(str,W.T.ravel().astype(int))),2)
        digits = []
        while v:
            v,r = divmod(v-1,250)
            digits.append(r)
        return HEAD+bytes(digits[::-1])+self.suffix

    def decode(self, raw):
        require(raw.startswith(HEAD) and raw.endswith(self.suffix), "Unexpected prefix or suffix")
        num = 0
        for b in raw[len(HEAD):-len(self.suffix)]:
            require(b<250, "Invalid digit in literal")
            num = 250*num + b + 1
        require(num.bit_length()==self.length*10, "Invalid selector count")
        W = np.array(list(map(int,bin(num)[2:])),dtype='f').reshape(10,self.length).T.copy()
        require(self.encode(W)==raw, "Encoding did not round-trip")
        return W
    def states(self, X, W, count):
        """The tail remains part of the state at every update."""
        h = X.copy()
        for step in range(count):
            h[:,:10] += self.scale*(h@W)
            yield h[:,:10].copy()
    def scores(self,X,W):
        """The same recurrence expanded for optimization, scaled to comparable logits."""
        H = X@W
        if self.passes==1:
            return X[:,:10]*(2./abs(self.scale))+2.*H
        return X[:,:10]/abs(self.scale)+np.sign(self.scale)*2.*H+abs(self.scale)*(H@W[:10])

    def features(self, x):
        """Nine transpose-and-add steps, doubled stroke angles and two sine projections."""
        out = []
        K = np.sin(np.outer(np.arange(1,self.n+1),np.arange(1,29))*.1)
        for block in np.array_split(x,1+len(x)//1000):
            u = block.astype('d')
            for _ in range(self.depth):
                u = u.swapaxes(1,2)
                u = u[:,1:]+u[:,:-1]
            u = np.sqrt(u)
            a = np.zeros_like(u)
            b = a.copy()
            a[:,:-1] = u[:,:-1]-u[:,1:]
            b[:,:,:-1] = u[:,:,1:]-u[:,:,:-1]
            a[:,-1] = b[:,-1]
            b[:,-1] = 0.
            z = (a+b*1j)**2
            q = K[:,:u.shape[1]]@np.stack([z.real,z.imag],1)@K[:,:u.shape[2]].T
            out.append(np.stack([q[:,0],q[:,1]],-1).reshape(len(u),-1)[:,:self.length].copy())
        return np.vstack(out)
