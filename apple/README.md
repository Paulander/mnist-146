# 206 bytes on Apple Silicon

**9,553 of 10,000 official MNIST test digits correct, or 95.53%.** This hand-written AArch64 function runs natively on Apple Silicon. The [142-byte IA-32 function](classifier.bin) uses the same model. Each binary contains all its instructions and weights. Both take one raw 784-byte grayscale image and return the winning digit and score. There are no calls to an external interpreter or library.

[ARM64 source](arm64.s) · [206-byte binary](arm64.bin) · [IA-32 source](classifier.s) · [Scalar C](check.c) · [Test report](results.json) · [Training and ablations](https://github.com/Paulander/mnist-146/tree/6af65813b073b142bad51efa0d764ff8a98784c1)

| Implementation | Instructions in bytes | Model storage | Shared bytes | Total |
|---|---:|---:|---:|---:|
| IA-32 | 81 | 62 | 1 | **142 B** |
| ARM64 | 140 | 66 | 0 | **206 B** |

On IA-32, the return instruction also stores eight selection bits. On ARM64, 35 four-byte instructions precede 30 halfwords of selectors and six bytes of displacements. The counts exclude file headers, caller, input and evaluation harness. The ARM64 entry requires **eight-byte alignment**. The first byte of the file is the first instruction. No leading or trailing padding is counted or required when loaded at that alignment.

## The loop

For each digit, 45 learned bits select displacements for a grid of patches, 15 patches in each of three channels. At the start of each patch the hidden state is zero. For each of its seven lines, let `d` be the sum of eight absolute pixel differences between the reference line and the selected line.

```c
state = (state + d + 1) >> 1;
score += state;
```

Each line contributes to subsequent states, so early lines affect more terms in the score. The displacement choices are learned. The averaging rule is fixed. Ties go to the smaller digit. All calculations are integer operations.

## How the ARM64 version lost 20 bytes

The [earlier ARM64 implementation](https://github.com/Paulander/mnist-146/blob/6af65813b073b142bad51efa0d764ff8a98784c1/arm64.s) spent 164 bytes on instructions and 62 on data. This version uses six fewer instructions and four extra data bytes.

1. **One halfword per channel.** Each group of 15 selector bits has a high bit set. After 15 right shifts the remaining value is exactly 1. Subtracting that value shifted left by 32 decrements the digit counter. The digit occupies the high word of the accumulator while the low word starts at zero.
2. **One pointer serves three purposes.** A biased patch pointer sits 309 bytes ahead of the patch base. The reference line starts 191 bytes behind it. Advancing by 28 bytes crosses the biased pointer on exactly the seventh load and leaves a pointer five bytes ahead of it. That gives the line count and the next horizontal position. A carry every third patch selects the next row with a stride of 102 from the last column. Two five-byte steps plus 102 give the 112-byte vertical stride.
3. **Pair addresses count the channels.** The offset table starts at byte 200. Its pairs are in reverse order. An inserted low bit chooses one byte in each pair. The pointer starts at byte 204. After each subtraction of two, the low three address bits are 2 or 3, then 0 or 1, then 6 or 7. Bit 2 stops the loop after the third pair. The offsets are stored as 309 minus the actual displacement.

The [verification script](verify.py) reconstructs all 450 switches and all six displacements, checks the machine code hashes and compares every predicted digit and winning score. The model was fixed before this repacking. Its MNIST result was already known. The [training code and recorded starting point](https://github.com/Paulander/mnist-146/tree/6af65813b073b142bad51efa0d764ff8a98784c1) cover the final optimization of the IA-32 payload.

## Reproduce

Run from the `apple` directory. Python 3, NumPy and Clang suffice for the native comparison on little-endian ARM64.

```sh
python3 -m pip install numpy==2.3.5
python3 build.py
wc -c arm64.bin classifier.bin
python3 verify.py --download --extract --reference-only
cc -std=c11 -O3 -DNATIVE_ARM64 check.c arm64.s -o check
./check classifier.bin data/t10k-images-idx3-ubyte data/t10k-labels-idx1-ubyte predictions.bin scores.bin
```

The C harness reads the IA-32 payload to calculate its own reference. The ARM64 routine receives only the image pointer in x0. It returns the digit in the low word of x0 and its score in the high word. The only other data it reads are in its own 206 bytes. For a portable C check, replace the compilation command with `cc -std=c11 -O3 check.c -o check`.

The following commands also check both raw binaries in Unicorn. The IA-32 entry expects EDI to point to the image and EBX to point to byte 80 of the routine, a clear direction flag and a stack with 44 bytes of scratch space. It returns the digit in ESI and the score in EDX. It clobbers registers and MMX state.

```sh
python3 -m pip install -r requirements.txt
python3 verify.py --download --arm
python3 audit.py
```

The native ARM64 routine, both emulated binaries, scalar C and NumPy agreed on every official test prediction and score. The emulators also matched NumPy on 916 synthetic inputs, including all 784 single-pixel images. The first four synthetic tests trace all data accesses. The ARM64 code read only its 66-byte payload and input bytes within the range 62 to 780 inclusive.

For [additional tests](../extra/README.md) I also compared native ARM64 and scalar C on all 310,000 inputs in the combined evaluation, including QMNIST50K and 15 kinds of MNIST-C corruption.
