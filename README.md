# Nine passes in 84 bytes

**The 84-byte Jelly program gets 9,536 of 10,000 official MNIST test digits right. The 85-byte version gets 9,570.** Code and learned weights are included. Each program takes a single 28 × 28 matrix of raw grayscale bytes. Its output is a one-element list containing the winning digit, 0 to 9, on every image in this test.

| Program | Correct | Test accuracy | Misses | Predictions |
|---|---:|---:|---:|---|
| [84 bytes](digit84.jelly) | 9,536 | **95.36%** | 464 | [Raw digits](predictions84.bin) |
| [85 bytes](digit85.jelly) | 9,570 | **95.70%** | 430 | [Raw digits](predictions85.bin) |
| [86 bytes](digit86.jelly) | 9,558 | **95.58%** | 442 | [Raw digits](predictions86.bin) |

All 30,000 predictions matched in the unmodified Jelly interpreter, NumPy and a separate C implementation. Every test image had a unique winner. [Results and confusion matrices](results.json) · [Frozen program hashes](frozen.json) · [Training and selection](selection.json)

[Yen-Jen Wang’s post](https://x.com/wangyenjen/status/2137519864122359994) reports 87 Jelly bytes and 95.06%. The 84-byte entry saves three bytes and gets 30 more images right. It also exceeds the 95.28% reported for [Solstice’s 89-byte entry](https://x.com/SolsticeEm73365/status/2137418730401599770). These comparisons cover the two linked posts.

## Complete 84-byte program

```text
Z+Ɲ$9¡½µ_ƝæịI²µ⁹×þ7÷⁵ÆSḋ€µ⁺Æiµ“|ṣṪİ7:UỵṂ⁶Ḳ`@¦J⁷ĖṘ%2¤-~ĿẋḟḅhRxµṪṇ(RĊ³vȦaỊ²Ȯʋ’Bs35ḋFM’
```

The measured files use [Jelly’s single-byte code page](https://github.com/DennisMitchell/jellylanguage/tree/70c9fd93ab009c05dc396f8cc091f72b212fb188). The readable UTF-8 versions occupy [159](digit84.utf8), [164](digit85.utf8) and [174](digit86.utf8) bytes. The byte counts exclude the interpreter, input, training software and verification programs. Some bytes look like line breaks or other control characters in a text editor. Use the raw files as stored. For a machine-code comparison, see the [142-byte x86 classifier and 226-byte native ARM64 port](https://github.com/Paulander/mnist-146/tree/parity).

## Where the bytes go

| Part | 84 B | 85 B | 86 B |
|---|---:|---:|---:|
| Image update, gradient and two projections | 30 | 30 | 30 |
| Encoded number including both quotes | 46 | 47 | 48 |
| Decode, score and choose the winner | 8 | 8 | 8 |
| Number of selector bits | 350 | 358 | 366 |
| Number of features used | 35 | 36 | 37 |

1. **Repeat one local rule.** `Z+Ɲ$9¡` transposes the matrix and sums neighboring rows. The result becomes the input to the next pass. After nine passes the state has 23 rows and 24 columns. This is equivalent to smoothing each 5 × 6 neighborhood with binomial weights along both axes, then transposing. The [C check](check.c) computes that convolution directly. The six-byte loop has no learned parameters.
2. **Encode stroke orientation.** Take square roots. At each position form two perpendicular differences, `a = u[i,j] − u[i+1,j]` and `b = u[i,j+1] − u[i,j]`. Square the complex number `a + ib` to get `(a² − b²) + i(2ab)`. Both components are unchanged if both differences reverse sign. Opposite edges of a stroke can reinforce each other. When only one difference exists, Jelly keeps it as a real value. The missing corner contributes zero.
3. **Reuse one projection.** Project onto `sin(i × j / 10)`, with positions starting at 1 and frequencies 1 through 7. Use the same operation on the other axis. The mapped dot product conjugates the signal twice. Flatten the resulting 7 × 7 table in row order, interleaving real and imaginary parts. This builds on the gradient and sine projection in Wang’s program.
4. **Read the learned bits.** Each byte between the quotes is a bijective base-250 digit. Update the integer with `n = 250n + byte + 1` and expand it in binary. The first bit is 1. The ten rows select which features to add for each digit. The largest sum wins.

The 84-byte entry uses ten rows of 35 bits. At 85 bytes there are nine rows of 36 and a last row of 34. At 86 bytes the even split gives six rows of 37 and four of 36. A short row ignores the trailing features.

The 85-byte fit corrects 160 mistakes from the 84-byte fit and introduces 126 new ones. The resulting gain of 34 is specific to these independently fitted classifiers. The extra byte at 86 did not improve the test score.

## Did looping help?

With a fixed 350-bit readout budget, the median rose from **93.63% at one pass to 95.18% at nine**. That is 155 additional correct classifications on 10,000 validation images. Seven passes came within five images of nine. By 17 passes the median fell to 93.32%.

Each depth got the same five seeds and 16 optimization epochs per seed. The image was kept in the same orientation before extracting gradients, with an extra transpose at even depths. The readouts were refitted separately on the first 50,000 training examples. This smaller, controlled experiment is separate from the longer search that produced the entries above. [All 60 fits](depth.json) · [Refit script](depth.py)

| Passes | Median correct out of 10,000 | Validation accuracy |
|---:|---:|---:|
| 0 | 9,251 | 92.51% |
| 1 | 9,363 | 93.63% |
| 3 | 9,434 | 94.34% |
| 5 | 9,499 | 94.99% |
| 7 | 9,513 | 95.13% |
| 8 | 9,495 | 94.95% |
| 9 | 9,518 | 95.18% |
| 10 | 9,501 | 95.01% |
| 11 | 9,505 | 95.05% |
| 13 | 9,441 | 94.41% |
| 15 | 9,423 | 94.23% |
| 17 | 9,332 | 93.32% |

## How the programs were chosen

All fitting uses the official 60,000-image **training split**. The first 50,000 provide the optimization examples. The last 10,000 provide validation scores and help rank candidates. This validation set has been reused, so its score can overstate performance on new data.

| Jelly bytes | Fitting | Validation | Official test |
|---:|---:|---:|---:|
| 84 | 47,513 / 50,000 | 9,590 / 10,000 | 9,536 / 10,000 |
| 85 | 47,578 / 50,000 | 9,615 / 10,000 | 9,570 / 10,000 |
| 86 | 47,645 / 50,000 | 9,602 / 10,000 | 9,558 / 10,000 |

The search began with binary least squares and a beam of possible rows. The next stage optimized two digit rows together using the margin between the correct digit and the strongest rival. The last stage built a cost for each pair of candidate rows and searched for ten compatible rows. Shortlisted fits were scored on accuracy, loss and sensitivity to ten small translations, skews, rotations or changes in aspect ratio.

This experiment compared five combinations of size and row layout, totaling 5,251 distinct fits across those runs. One program per byte count was [frozen](frozen.json) before the joint official test run. All three scores are shown. Other models in the project had already been evaluated on the public test set, including the [earlier eight-pass version](https://github.com/Paulander/mnist-146/tree/eight). The model search only loads the training archives.

## Verify all three entries

Run these commands from this directory. The reference environment used Python 3.12, NumPy 2.3.5 and Apple Silicon. The verification script checks the hashes of the two test archives, the programs and their UTF-8 transcriptions. It executes each program separately on every image and compares the predictions and confusion matrices against the published files.

```sh
python3 -m pip install numpy==2.3.5
git clone https://github.com/DennisMitchell/jellylanguage.git
git -C jellylanguage checkout 70c9fd93ab009c05dc396f8cc091f72b212fb188
wc -c digit*.jelly
python3 verify.py --download --workers 4
```

An existing interpreter checkout can be passed with `--jelly PATH` and an existing directory of gzip archives with `--data PATH`. To verify just the shortest entry, add `--sizes 84`. An individual image can be passed as a Python-style list of lists to `PYTHONPATH=jellylanguage python3 -m jelly f digit84.jelly "$image"`.

For the independent scalar C comparison, keep the same working directory.

```sh
gzip -dc data/t10k-images-idx3-ubyte.gz > data/t10k-images-idx3-ubyte
gzip -dc data/t10k-labels-idx1-ubyte.gz > data/t10k-labels-idx1-ubyte
cc -std=c11 -O3 check.c -o check -lm
for n in 84 85 86
do
  ./check "digit$n.jelly" data/t10k-images-idx3-ubyte data/t10k-labels-idx1-ubyte "predictions$n.bin" || exit 1
done
```

## Train from scratch

The training scripts require a C++17 compiler. The first command fits the three selected layouts, starting without saved weights. Add `--all-layouts` to compare the two alternative splits as well. The second command independently repeats the depth controls.

```sh
python3 train.py --download
python3 depth.py
```

On the reference machine, a second run from scratch reproduced the ordered candidate hashes for all five layouts, their selected weights and every byte of the three published programs. The 60 depth refits also matched. The training scripts build the C++ helpers with `-O3 -ffast-math`. Changing these flags can change the optimization path.

The code covers these five final searches and the depth experiment. Earlier exploration of architectures and training methods is outside the replay. Other BLAS implementations, C++ libraries or compilers may break close optimization ties differently. Inference uses only the bytes of each program.
