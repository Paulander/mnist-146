"""31 features, 10 digit nodes and one 310-bit matrix, with optional feedback."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'six'))
from model import Model, read, require, np, sha

NETWORK = Model(79,False)
HEAD = bytes.fromhex("5a2b962439000a095f9616d849820989111f361c850d53e90c098a0d69")
PREFIX = {79:HEAD+bytes.fromhex('09fe'), 86:HEAD+bytes.fromhex('4609fe')}
SUFFIX = {79:bytes.fromhex('fd42733331e9464dfd'), 86:bytes.fromhex('fd4273063331e91c842b0908e94dfd')}

def encode(W, size):
    raw = NETWORK.encode(W*2.-1)
    return PREFIX[size] + raw[31:-9] + SUFFIX[size]

def decode(raw):
    n = len(raw)
    require(n in PREFIX and raw.startswith(PREFIX[n]) and raw.endswith(SUFFIX[n]),'Unexpected bytecode')
    w = NETWORK.decode(PREFIX[79]+raw[len(PREFIX[n]):-len(SUFFIX[n])]+SUFFIX[79])
    require(encode(w,n)==raw,'Readout encoding did not round-trip')
    return w

def scores(X,W,repeat):
    H = X.copy()
    first = H @ W
    if not repeat:
        return first
    H[:,:10] += first / 16.
    second = H @ W
    require(np.allclose(second,first + (first @ W[:10])/16.,rtol=1.e-9,atol=.00001),'Expansion mismatch')
    return second
