# Eight passes in 85 bytes

The [complete Jelly program](eight.jelly) classified **9,521 of 10,000 official MNIST test images correctly (95.21%)**. The Jelly interpreter, a separate NumPy calculation and a native C implementation agreed on every prediction. The input is one unmodified 28 × 28 matrix of grayscale bytes. The output is the index of the highest scoring digit, counted from zero.

```text
+ƝZ$8¡½Zµ_ƝæịI²µ⁹×þ7÷⁵ÆSḋ€µ⁺Æiµ“|Ä⁵Ḷ⁹EȦ*Ṣ7ṇ&ẉ¡KB¹ṂƬṪṅĿÑœỵçZẋXƤƈ)sḋ/¡kȦḶ=ḷḄµk’Bs35ḋFM’
```

[Wang’s post](https://x.com/wangyenjen/status/2137519864122359994) reports 87 Jelly bytes and 95.06%. This version saves two bytes and gets 15 more test digits right. It falls five images short of 95.26%. [Solstice’s 89-byte version](https://x.com/SolsticeEm73365/status/2137418730401599770) reports 95.28%. These are comparisons to specific posts.

## What the loop buys

Starting from the original image, add adjacent rows and transpose the sum. Feed that result back through the same operation eight times in total. The state shrinks from 28 × 28 to 24 × 24. Each output now sees a 5 × 5 neighborhood of the original, with binomial weights 1, 4, 6, 4, 1 along each axis. The loop expresses that calculation in six Jelly bytes, `+ƝZ$8¡`.

Take a square root and transpose once more. Represent two perpendicular differences as one complex number, `a + ib`. Squaring gives `(a² − b²) + i(2ab)`. Both components stay the same if the gradient reverses, so the two edges of a stroke can reinforce each other. At a boundary, Jelly keeps the unmatched difference as a real value. The bottom-right corner contributes zero.

Use the same sine projection on both axes, with entries `sin(i × j / 10)` for frequencies 1 through 7 and positions beginning at 1. The projection uses a mapped dot product, `ḋ€`. It avoids the one-byte wrapper needed by the previous table-based version. Split each coefficient into its real and imaginary parts, flatten in row order and keep the first 35 numbers. Score each digit by adding its selected features.

The smoothing rule and projection are fixed. The learned part is ten binary rows of 35 selectors. This builds on the gradient and sine projection in the [87-byte reference](https://x.com/wangyenjen/status/2137519864122359994). The recurrence, complex square and packed binary readout work together here.

## Byte count

| Portion | Jelly bytes |
|---|---:|
| Eight updates, gradient, square and projections | 31 |
| Weight literal including its two delimiters | 46 |
| Unpacking, dot products and winner selection | 8 |
| **Total** | **85** |

The 44 literal digits encode a 350-bit integer in bijective base 250. Its first bit is 1. The 85-byte measurement uses Jelly’s single-byte code page, including every weight. The [UTF-8 transcription](eight.utf8) takes 164 bytes. The interpreter, input and evaluation tools are external. For a separate, self-contained machine-code entry see the [142-byte x86 classifier and 226-byte ARM64 port](https://github.com/Paulander/mnist-146/tree/parity).

## Does repetition help?

For each depth, fit new readouts using the same five seeds, the first 50,000 training images, 350 bits and 16 optimization epochs. Keep the final image orientation consistent. Compare the median performance on the last 10,000 **training** images. The program length can change across depths.

| Passes | Median validation accuracy |
|---:|---:|
| 0 | 92.51% |
| 1 | 92.73% |
| 2 | 93.88% |
| 4 | 94.72% |
| 6 | 94.85% |
| 8 | 94.95% |
| 10 | 95.01% |
| 12 | 94.64% |
| 14 | 94.50% |
| 16 | 93.47% |

Eight passes add 222 correct validation predictions over one pass at the median. Ten passes score six more than eight. By sixteen the median falls by 154 relative to ten. See [all 50 refits](refits.json). Changing the number of passes while keeping the final weights fixed [also changes accuracy](ablation.json), partly because those weights were fitted to a specific filter.

## Training and selection

A longer search produced the published weights. A beam search proposed binary readouts and a paired update scored changes to two digits together. Model selection used the fitting and validation splits, loss and [sensitivity to small perturbations](sensitivity.json) of training images. The final shortlist included eleven architectures. The selected model got **47,482/50,000** on the fitting split and **9,595/10,000** on validation. Validation was used repeatedly for selection.

The [frozen model](frozen.json) was initially evaluated in an 86-byte encoding. The 85-byte program changes only how the projection is expressed and gives identical predictions on all 10,000 test images. Earlier, distinct classifiers were evaluated on the same public benchmark, including a nine-pass experiment at 94.77%. The fitting code uses only training archives.

## Verify

Use Python 3.12 with NumPy and an unmodified checkout of the [Jelly interpreter](https://github.com/DennisMitchell/jellylanguage/tree/70c9fd93ab009c05dc396f8cc091f72b212fb188). Run these commands from this directory.

```sh
python3 -m pip install numpy==2.3.5
git clone https://github.com/DennisMitchell/jellylanguage.git
git -C jellylanguage checkout 70c9fd93ab009c05dc396f8cc091f72b212fb188
wc -c eight.jelly
python3 verify.py --download --workers 4
```

[verify.py](verify.py) checks the source bytes and transcription, verifies the hashes of both official test archives, runs the exact program on each image separately, checks for ties and compares every prediction against an independent NumPy computation and the saved [predictions](predictions.bin) and [report](results.json). Supply an existing checkout with `--jelly PATH` and an existing directory of gzip archives with `--data PATH`. The interpreter code is loaded directly from the checkout. The C check reads the same program and uncompressed IDX files.

```sh
gzip -dc data/t10k-images-idx3-ubyte.gz > data/t10k-images-idx3-ubyte
gzip -dc data/t10k-labels-idx1-ubyte.gz > data/t10k-labels-idx1-ubyte
cc -std=c11 -O3 check.c -o check -lm
./check eight.jelly data/t10k-images-idx3-ubyte data/t10k-labels-idx1-ubyte predictions.bin
```

The final seven optimization rounds can be replayed from the saved [population of earlier fits](population.txt). The replay checks every byte of the resulting weight literal. It omits the earlier architecture search and the generation of that population. Refitting the depth controls also needs a C++17 compiler. The exact readouts reproduced with Python 3.12 and NumPy 2.3.5 on Apple Silicon. Other floating-point libraries can break optimization ties differently.

```sh
python3 train.py --download
python3 ablate.py
python3 refit.py
```
