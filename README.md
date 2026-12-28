# MNIST in 146 bytes

**9,537 correct out of 10,000 (95.37%)** on the standard MNIST test split. The result is from executing the 32-bit x86 bytes in [classifier.bin](classifier.bin) in Unicorn 2.1.4. The independent NumPy implementation matched every digit and winning score. A separate [C implementation](check.c) also matched every digit.

| Component | Byte range, inclusive | Bytes |
|---|---:|---:|
| Instructions including initialization, winner selection and return | 0–77 | 78 |
| Four pairs of pixel offsets | 78–85 | 8 |
| 48 learned bits per digit × 10 digits | 86–145 | 60 |
| **Complete routine** | **0–145** | **146** |

SHA-256 of the entire routine is `edab948cb600ae8710cd8f9b61d675e43a1975270f1bc14a00d572e2f02c70ec`.

## What was measured

The size is the complete, relocation-free machine code and embedded data. It excludes executable headers, the caller, input pixels, test harness and training software. All model-specific constants are inside the 146 bytes. The function calls no library. It has no separate weights file and does its own feature extraction on the original 784 image bytes.

The [Solstice Emporium reply](https://x.com/SolsticeEm73365/status/2137307196853739661) reports 147 **Python source** bytes. I reproduced 9,526 correct using NumPy 2.3.5 with one float64 image per invocation. Both classifiers got 9,247 right, only this assembly routine got 290 right, only the Python one got 279 right, and both missed 184. That is an 11-image gain on this benchmark. The byte counts use different representations. This comparison does not establish a world record or a statistically reliable advantage on new data.

## Reproduce the result

Run the commands in this directory. Python 3.12, NumPy 2.3.5, Unicorn 2.1.4 and Apple Clang were used on an Apple Silicon Mac. A Python environment with those dependencies can run the shipped binary directly.

```sh
python3 -m pip install -r requirements.txt
python3 verify.py --download
```

The optional `--download` fetches missing files from the [Google-hosted MNIST mirror](https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz). Omit it if both test gzip files are in `data/`. The verifier checks the SHA-256 digests and IDX headers, then runs the routine once per image. Scratch register contents vary on every call. Only the image, the routine and a stack are mapped in the guest. The caller reads the returned digit and score before comparing with the reference and labels. The verifier fails if there is any score or prediction discrepancy.

* [results.json](results.json) contains the hashes, count and confusion matrix. Rows are true classes.
* [predictions.bin](predictions.bin) contains 10,000 predicted digits, one unsigned byte per image in test order.
* `python3 verify.py --save` regenerates both output files.
* `python3 verify.py --reference-only` skips the emulator if JIT memory mapping is unavailable. This mode checks the mathematical model only.

Reassemble from [classifier.s](classifier.s) with Clang. The build extracts the complete allocated section and rejects unresolved relocations or extra allocated sections.

```sh
python3 build.py
wc -c classifier.bin
python3 verify.py
```

For a portable C cross-check, run the following after downloading the files.

```sh
gzip -dc data/t10k-images-idx3-ubyte.gz > data/t10k-images-idx3-ubyte
gzip -dc data/t10k-labels-idx1-ubyte.gz > data/t10k-labels-idx1-ubyte
cc -std=c11 -O3 check.c -o check
./check data/t10k-images-idx3-ubyte data/t10k-labels-idx1-ubyte
```

## How it works

The model measures the change in brightness when a small image patch is shifted. An 8×8 patch over a vertical stroke often changes more under a horizontal shift than a vertical one. These local comparisons capture stroke orientation and position.

The routine processes four rows and three columns of overlapping 8×8 patches. The upper-left pixel of each patch is at `(1 + 5*row, 4 + 6*column)` in zero-based row and column coordinates. For each of four channels, each digit has one bit that selects which neighboring patch to compare. The displacements below are relative to the patch origin.

| Channel in execution order | Bit 0 (down, right) | Bit 1 (down, right) |
|---|---|---|
| 1 | (2, 0) | (1, −2) |
| 2 | (2, 2) | (2, −1) |
| 3 | (0, 0) | (0, 2) |
| 4 | (3, −3) | (0, 0) |

For each selected patch pair, `PSADBW` sums absolute differences between eight unsigned pixel pairs at a time. Eight rows give a block score. The digit score is the sum of its 48 block scores. The largest score wins and ties go to the smaller digit. A zero shift contributes zero. All accesses stay within the 28×28 input. The maximum possible score is 48 × 64 × 255 = 783,360, which fits easily in a signed 32-bit accumulator.

The equivalent linear model has a 10×48 binary weight matrix. If two possible block scores are A and B, a bit w selects `A + w*(B-A)`. The sum of the A terms is identical for every class, so training can use only the 48 differences. Inference computes the selected sums directly. The masks are packed least-significant bit first, starting with digit 9.

## Training and model selection

The assembly and feature layout were hand-written. The bit masks were learned. I compared feature layouts and offset pairs using only the 60,000 training examples, with the first 50,000 for fitting and the final 10,000 for validation. The selected model scored 95.04% and 95.84% on those two subsets respectively. I froze the selected parameters before testing this classifier. Subsequent code-size and calling-convention changes kept the parameters and predictions fixed.

[train.py](train.py) and [beam.cpp](beam.cpp) replay the selected fit with the chosen geometry and offsets. The trainer starts from real-valued linear weights and uses a beam search to approximate binary least squares. It refines each digit against the other nine using the local curvature of the classification loss, then downweights outliers. The script replays the selected checkpoints, not the full exploratory search. It reads only the training split.

```sh
python3 train.py --download
```

The replay regenerated all 68 parameter bytes on the original system. Other BLAS implementations, C++ tie ordering and floating-point rounding can change the optimization path. Inference uses only integer arithmetic. Rebuilding and verifying the published model requires no retraining.

## Calling convention

The binary is a callable IA-32 routine for a flat 32-bit address space with MMX and the SSE `PSADBW` instruction. It uses `PUSHAD`, so run it in 32-bit mode. Its custom register interface is as follows.

| Register | Meaning |
|---|---|
| ESI on entry | Address of the first raw pixel, 28×28 unsigned bytes in row-major order |
| EBX on entry | Address of the assembly label `base`, exactly `classifier.bin + 76` |
| EDI on return | Predicted digit 0–9 |
| EDX on return | Winning score |

Call the first byte with a valid stack and 44 bytes of scratch space below the return address. The `base` label is two bytes before the offset table so that the 1-based channel counter can index it directly. No scratch registers need to be initialized. The function clobbers EAX, ECX, EDX, EDI, EBP, flags and MMX state. The caller must handle the x87/MMX transition before using x87 again.

[native.s](native.s) is an optional cdecl adapter for a 32-bit Linux environment with a multilib toolchain. It saves registers and executes `EMMS` after the call. I assembled this adapter on macOS. The measured result used the raw function in Unicorn, not a native Linux process.

```sh
cc -m32 -no-pie -O3 -DNATIVE_X86 check.c native.s classifier.s -o check32
./check32 data/t10k-images-idx3-ubyte data/t10k-labels-idx1-ubyte
```
