# MNIST in 80 bytes

**9,526 of 10,000 test digits correct.** The [80-byte Jelly program](six/digit80.jelly) hits 95.26% with the trained weights inside the code. The [85-byte version](digit85.jelly) reaches **95.70%**. Each takes a single 28 × 28 matrix of raw grayscale bytes.

```text
Z+Ɲ$9¡½µ_ƝæịI²µ⁹×þ6÷⁵ÆSḋ€µ⁺Æiµ“Ʋạ~RɓỌÑ¥ct<ȯ}-ĠɼlÄƭ7Ż¹H Uċ¹ƭ%@ḥƈḟ÷ỴḶẇ)ʂƓ’Bœs⁵ḋFM’
```

[Copy the exact text](six/digit80.utf8) · [See the 80-byte breakdown](six/README.md) · [Run the C check](check_all.py) · [Inspect all 10,000 guesses](six/predictions80.bin)

The space in `H U` is part of the model. The raw program uses [Jelly’s single-byte code page](https://github.com/DennisMitchell/jellylanguage/tree/70c9fd93ab009c05dc396f8cc091f72b212fb188). The text above takes 150 bytes in UTF-8. The size excludes the interpreter, input and evaluation harness. The [machine-code experiment](apple/README.md) gets 95.53% in 142 bytes of IA-32 or **206 bytes of native ARM64**, including its weights.

## Additional handwriting

On the 50,000 extra [QMNIST](https://github.com/facebookresearch/qmnist) digits the 80-byte program got **94.57%** and the 85-byte program got **95.19%**. The 103-byte two-pass model got 549 more correct than its separately fitted one-pass control. [Additional scores for the original nine programs and native ARM64](extra/README.md) · [310-bit comparison](compact_loop/README.md)

## Two ways to reuse computation

- **Repeat a fixed operation.** All eleven programs spend six bytes on a loop that repeatedly transposes the image and sums adjacent rows. After nine passes, the classifier extracts stroke orientations and scores the digit. With 318 readout bits and five fits per depth, the median validation accuracy rose from 93.39% at one pass to 95.23% at nine. [Depth experiment](six/README.md#did-nine-passes-help)
- **Repeat a learned operation.** The 103-byte experiment feeds ten scores back into the same 450 binary weights. A second update costs two code bytes. It corrected 233 mistakes and made 165 new ones compared with a separately fitted one-pass model, a net gain of 68. [Learned recurrence and control](reuse/README.md)

## Can the learned loop fit below 87 bytes?

Yes. With 310 bits the [86-byte feedback experiment](compact_loop) ran its matrix twice and got **94.94%**. The separately fitted [79-byte one-pass control](compact_loop/digit79.jelly) got **95.22%**, four correct answers short of 95.26%. On 50,000 additional digits the two programs finished one answer apart. At this smaller budget the extra pass offered no clear benefit. Both models use the same fixed nine-pass filter as the other entries.

## Results on the official test split

| Program | Correct / 10,000 | Accuracy | Misses | Predictions |
|---|---:|---:|---:|---|
| [79 B · one pass](compact_loop/digit79.jelly) | 9,522 | 95.22% | 478 | [Digits](compact_loop/predictions79.bin) |
| [80 B](six/digit80.jelly) | 9,526 | **95.26%** | 474 | [Digits](six/predictions80.bin) |
| [81 B](six/digit81.jelly) | 9,509 | 95.09% | 491 | [Digits](six/predictions81.bin) |
| [82 B](six/digit82.jelly) | 9,548 | 95.48% | 452 | [Digits](six/predictions82.bin) |
| [83 B](six/digit83.jelly) | 9,554 | 95.54% | 446 | [Digits](six/predictions83.bin) |
| [84 B](digit84.jelly) | 9,536 | 95.36% | 464 | [Digits](predictions84.bin) |
| [85 B](digit85.jelly) | 9,570 | **95.70%** | 430 | [Digits](predictions85.bin) |
| [86 B · one pass](digit86.jelly) | 9,558 | 95.58% | 442 | [Digits](predictions86.bin) |
| [86 B · two passes](compact_loop/digit86.jelly) | 9,494 | 94.94% | 506 | [Digits](compact_loop/predictions86.bin) |
| [101 B · one pass](reuse/digit101.jelly) | 9,474 | 94.74% | 526 | [Digits](reuse/predictions101.bin) |
| [103 B · two passes](reuse/digit103.jelly) | 9,542 | **95.42%** | 458 | [Digits](reuse/predictions103.bin) |

The unmodified Jelly interpreter, NumPy and independent scalar C implementations agreed on every prediction. Each Jelly output was a one-element list containing a digit from 0 to 9, with no tied winners. The prediction files contain one unsigned byte per image in official test order.

[Yen-Jen Wang](https://x.com/wangyenjen/status/2137519864122359994) reported 87 bytes at 95.06%. I [reran that program](extra/README.md#direct-comparison-with-the-linked-87-byte-program) in the same interpreter and got 9,506 correct. The 80-byte result saves seven bytes and gets 20 more right. The later 79-byte control saves eight bytes and gets 16 more right. [Solstice](https://x.com/SolsticeEm73365/status/2137418730401599770) reported 89 bytes at 95.28%. The 80-byte entry trails it by two correct answers. The 82-byte entry gets 20 more right in seven fewer bytes. These comparisons cover the two linked posts.

I [committed six programs as hex](https://github.com/Paulander/mnist-146/blob/c816c9dd52a06aa24b1ee4fcef183a69bcba2a4f/comparison.json) before their joint test. The table reports all six, including the 81-byte miss and the 101-byte control. The 84–86 byte single-pass entries and earlier experiments had already been tested on this public split. I [locked the later 310-bit pair](https://github.com/Paulander/mnist-146/blob/f106a1350490932705e18633641522e7a30a31c1/compact_loop/locked.json) before testing those two together. Fitting and model selection used only the official training archives. Training losses use the first 50,000 examples. The last 10,000 informed model selection repeatedly, and global feature scaling during training uses all 60,000 images. These are benchmark scores on a known dataset.

## Reproduce the results

For a quick check, run this from a copy of the `transpose` branch with Python 3 and a C11 compiler.

```sh
python3 check_all.py --download
```

This downloads the two test archives if needed, verifies their SHA-256 hashes, builds the C checks in a temporary directory, reads each raw program and compares all 110,000 guesses plus the nine confusion matrices in the original comparison. It also checks the two pre-test commitments, including the [smaller pair](compact_loop/locked.json). Supply `--data PATH` for a directory containing the two gzip archives. The C check is a port. Use the command below to run the actual Jelly code.

For the full check in Jelly and NumPy as well, run these additional commands in the same directory.

```sh
python3 -m pip install numpy==2.3.5
git clone https://github.com/DennisMitchell/jellylanguage.git
git -C jellylanguage checkout 70c9fd93ab009c05dc396f8cc091f72b212fb188
python3 check_all.py --download --jelly jellylanguage --workers 4
```

| Experiments | Method and training instructions | Full test results |
|---|---|---|
| 79 and 86 bytes | [310 bits with and without feedback](compact_loop/README.md) | [Report](compact_loop/results.json) |
| 80 to 83 bytes | [Six frequencies and 318–342 bits](six/README.md) | [Report](six/results.json) |
| 84 to 86 bytes | [Seven frequencies and 350–366 bits](#where-the-bytes-go) | [Report](results.json) |
| 101 and 103 bytes | [One or two passes with 450 bits](reuse/README.md) | [Report](reuse/results.json) |

## 84 through 86 bytes

These three entries use seven sine frequencies per axis and a single binary readout. Their files live in this directory. The smaller models and the learned recurrence have their own directories.

## Complete 84-byte program

```text
Z+Ɲ$9¡½µ_ƝæịI²µ⁹×þ7÷⁵ÆSḋ€µ⁺Æiµ“|ṣṪİ7:UỵṂ⁶Ḳ`@¦J⁷ĖṘ%2¤-~ĿẋḟḅhRxµṪṇ(RĊ³vȦaỊ²Ȯʋ’Bs35ḋFM’
```

The measured files use [Jelly’s single-byte code page](https://github.com/DennisMitchell/jellylanguage/tree/70c9fd93ab009c05dc396f8cc091f72b212fb188). The readable UTF-8 versions occupy [159](digit84.utf8), [164](digit85.utf8) and [174](digit86.utf8) bytes. The byte counts exclude the interpreter, input, training software and verification programs. Some bytes look like line breaks or other control characters in a text editor. Use the raw files as stored. For a machine-code comparison, see the [142-byte x86 classifier and 206-byte native ARM64 port](apple/README.md).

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

## Did looping help at 84 bytes?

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

## How the 84–86 byte programs were chosen

All fitting uses the official 60,000-image **training split**. The first 50,000 provide the optimization examples. The last 10,000 provide validation scores and help rank candidates. The global training scale also uses all 60,000 training images. This validation set has been reused, so its score can overstate performance on new data.

| Jelly bytes | Fitting | Validation | Official test |
|---:|---:|---:|---:|
| 84 | 47,513 / 50,000 | 9,590 / 10,000 | 9,536 / 10,000 |
| 85 | 47,578 / 50,000 | 9,615 / 10,000 | 9,570 / 10,000 |
| 86 | 47,645 / 50,000 | 9,602 / 10,000 | 9,558 / 10,000 |

The search began with binary least squares and a beam of possible rows. The next stage optimized two digit rows together using the margin between the correct digit and the strongest rival. The last stage built a cost for each pair of candidate rows and searched for ten compatible rows. Shortlisted fits were scored on accuracy, loss and sensitivity to ten small translations, skews, rotations or changes in aspect ratio.

This experiment compared five combinations of size and row layout, totaling 5,251 distinct fits across those runs. One program per byte count was [frozen](frozen.json) before the joint official test run. All three scores are shown. Other models in the project had already been evaluated on the public test set, including the [earlier eight-pass version](https://github.com/Paulander/mnist-146/tree/eight). The model search only loads the training archives.

## Verify the 84–86 byte entries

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

## Train the 84–86 byte entries from scratch

The training scripts require a C++17 compiler. The first command fits the three selected layouts, starting without saved weights. Add `--all-layouts` to compare the two alternative splits as well. The second command independently repeats the depth controls.

```sh
python3 train.py --download
python3 depth.py
```

On the reference machine, a second run from scratch reproduced the ordered candidate hashes for all five layouts, their selected weights and every byte of the three published programs. The 60 depth refits also matched. The training scripts build the C++ helpers with `-O3 -ffast-math`. Changing these flags can change the optimization path.

The code covers these five final searches and the depth experiment. Earlier exploration of architectures and training methods is outside the replay. Other BLAS implementations, C++ libraries or compilers may break close optimization ties differently. Inference uses only the bytes of each program.
