# 144 bytes of recurrent x86 code and weights

**9,553 correct out of 10,000 (95.53%) on the official MNIST test set.** The [144-byte IA-32 function](classifier.bin) takes 784 raw grayscale pixels and returns a digit and its score. It uses no external functions, model tables, preprocessing, or test labels.

The same model also runs [natively on Apple Silicon](arm64.s) in 254 bytes. The two assembled routines, a scalar C implementation and an independent NumPy computation agreed on every test prediction and winning score. The IA-32 result came from Unicorn emulation. The AArch64 implementation ran on the Mac and in Unicorn.

[Assembly](classifier.s) · [Test results](results.json) · [All 10,000 predictions](predictions.bin) · [Winning scores](scores.bin) · [Training replay](train.py)

## What fits

| Contents | Inclusive byte range | Occupied bytes |
|---|---:|---:|
| IA-32 instructions through RET | 0–82 | 83 |
| Remaining selection bits before the offsets | 83–137 | 55 |
| Three pairs of byte offsets | 138–143 | 6 |
| Complete routine | 0–143 | **144** |

The 450 selection bits start at byte 82. The RET instruction is 0xC3, so its eight bits also encode the first eight choices. The two low bits of the first offset finish the last two choices. Training respects both constraints. This leaves 440 independently adjustable selector bits for a fixed choice of offsets.

The 62-byte payload is bytes 82–143. AArch64 uses the same payload after 192 bytes of instructions. The size of either routine includes all its inference code and parameters. Executable headers, caller, input pixels, test and training software are outside the count.

SHA-256 of [classifier.bin](classifier.bin) is `94338a1e3bd2d30e6ffa8957c8d342f776a7fda12f821b1135376cb444abd68e`.

## A single state carried across rows

The reader compares overlapping 7 × 8 patches. The sum of eight absolute pixel differences on the current line is `d`. At the start of each patch the state is zero. Each row runs the same update.

```c
state = (state + d + 1) >> 1;
score += state;
```

The MMX instruction PAVGW computes that rounded average. The next iteration consumes the previous state. This is a fixed recurrent filter. The learned bits select which image patches supply the signal. There is no trained recurrent matrix. With rounding ignored, carrying the state forward is equivalent to weighting early rows more heavily than late rows.

Each digit uses three channels on a grid of five rows and three columns, giving 45 patch comparisons. The base address for grid position `(r,c)` is `112*r + 5*c`. A patch's line `t` begins a further `28*t` bytes in. Add the fixed reference offset of 118 and compare that group of pixels with the group at the selected offset below.

| Channel in execution order | Bit 0 | Bit 1 |
|---|---:|---:|
| First | 115 | 90 |
| Second | 64 | 147 |
| Third | 119 | 62 |

The selectors run least-significant bit first, digit 9 through 0, then channel, row and column. The smallest digit wins ties. All pixel indices are at most 780. The maximum possible score is 642,600, below the signed 32-bit limit.

## Does the loop help?

These measurements use the final 10,000 examples of the **training** split. Each column uses the same layout, offsets and number of learned bits.

| Aggregation | Frozen masks | Median of five fresh fits |
|---|---:|---:|
| Recurrent, top to bottom | 95.88% | 95.22% |
| Plain sum of the seven row differences | 95.00% | 95.11% |
| Recurrent, bottom to top | 93.48% | 94.73% |

Changing only the filter cost 88 correct predictions when switching to a plain sum. After separate refits the median gap narrowed to 11 images. The layout and offsets were selected for the forward recurrence. These small comparisons support a modest benefit in this layout. They do not establish that recurrence generally improves accuracy.

[Ablation data](ablation.json) · [Forward fits](refit_state.json) · [Sum fits](refit_sum.json) · [Reverse fits](refit_reverse.json)

## Reproduce the result

Run from the directory containing this README. Tested with Python 3.12, NumPy 2.3.5, Unicorn 2.1.4 and Apple Clang. To use the shipped binaries, run the following.

```sh
python3 -m pip install -r requirements.txt
python3 verify.py --download --extract --arm
```

[verify.py](verify.py) downloads the canonical test gzip files from the Google-hosted MNIST mirror, verifies their SHA-256 digests and IDX headers, and evaluates each test image in a fresh call. The emulator has only the function, a pixel page and a stack. The verifier checks the return, all digits and every winning score. It also checks the saved predictions and scores byte for byte. Omit `--download` for preexisting files in `data/`. Add `--save` to rewrite the result files. Where JIT memory is unavailable, `--reference-only` checks the NumPy model separately.

To rebuild, [build.py](build.py) extracts the complete allocated section of each Clang object, rejects unresolved relocations and checks byte identity with the shipped routines.

```sh
python3 build.py
wc -c classifier.bin arm64.bin
```

To run the native AArch64 assembly and the C check together on Apple Silicon or a little-endian AArch64 Linux machine, use the uncompressed files from `--extract`.

```sh
cc -std=c11 -O3 -DNATIVE_ARM64 check.c arm64.s -o check
./check classifier.bin data/t10k-images-idx3-ubyte data/t10k-labels-idx1-ubyte predictions.bin scores.bin
```

For a portable C check, replace the compilation command with `cc -std=c11 -O3 check.c -o check`. The predictions are unsigned bytes in test order. Scores are unsigned 32-bit little-endian integers.

## Training and selection

I hand-wrote the feature extractor and inference routines. I searched patch layouts, offset pairs and selection bits on the 60,000 training images. The first 50,000 were used to fit weights and the last 10,000 to compare candidates. The chosen integer routine got 47,636 and 9,588 correct on these subsets. I [froze the two binaries](frozen.json) before their official test run. Previous experiments on this benchmark include the earlier 146-byte classifier and an 86-byte Jelly prototype.

```sh
python3 ablate.py --download
python3 refit.py
python3 train.py
```

The last command replays the final optimization from [a recorded starting point](initial.hex). It uses the chosen offsets and an earlier candidate's bit masks. The earlier exploration of layouts and the initial masks is outside the replay. The optimizer fits real weights, uses a beam search to approximate binary least squares, then refines individual digits and groups of competing digits against a conditional classification loss. The winning checkpoint is a recombination before local refinement, marked as epoch −1. Replay regenerated all 62 payload bytes on the original Mac. BLAS differences or floating-point tie ordering can change training. Inference uses only integer arithmetic.

## Calling conventions

The IA-32 routine requires MMX and SSE integer operations. Point EDI to a 784-byte image, set EBX to `classifier + 136`, and enter at byte zero with a clear direction flag and a stack with 44 bytes of scratch space below the return address. ESI returns the digit, EDX the score. Treat general registers, flags and MMX state as clobbered. A caller using x87 next should issue EMMS. SCASD advances the image pointer by four bytes, and INC adds the fifth. The comparison result is discarded.

The AArch64 function `digit144` takes the image pointer in x0 and returns the digit in the low 32 bits of x0 and the winning score in the high 32 bits.

## Comparison

The [earlier x86 model](https://github.com/Paulander/mnist-146/tree/main) got 9,537 right. Both got 9,312 right, only this one got 241 right, only the previous one got 225 right, and both missed 222. The net change is 16 test images. The two models also use different patch layouts and masks.

[Wang's 87-byte Jelly post](https://x.com/wangyenjen/status/2137519864122359994) reports 95.06%. [Solstice's 89-byte post](https://x.com/SolsticeEm73365/status/2137418730401599770) reports 95.28%. The Jelly entry counts interpreted source. This branch counts complete machine-code routines and makes no overall size-record claim.
