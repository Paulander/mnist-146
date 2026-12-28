# 80 bytes, weights included

**9,526 of 10,000 official MNIST test digits correct.** That is exactly **95.26%**. The model accepts a 28 × 28 matrix of raw grayscale bytes. Its complete [80-byte program](digit80.jelly) runs in the standard Jelly interpreter.

```text
Z+Ɲ$9¡½µ_ƝæịI²µ⁹×þ6÷⁵ÆSḋ€µ⁺Æiµ“Ʋạ~RɓỌÑ¥ct<ȯ}-ĠɼlÄƭ7Ż¹H Uċ¹ƭ%@ḥƈḟ÷ỴḶẇ)ʂƓ’Bœs⁵ḋFM’
```

[Readable source](digit80.utf8) · [Test report and confusion matrices](results.json) · [Training and validation](selection.json) · [Independent C implementation](check.c)

I [committed the six new programs in hex](https://github.com/Paulander/mnist-146/blob/c816c9dd52a06aa24b1ee4fcef183a69bcba2a4f/comparison.json) before this joint test. Four measure smaller sizes. The [other two](../reuse) compare one and two passes of the same kind of learned layer. Earlier programs in this repository had already been tested on the public split.

| Code and weights | Selector bits | Fitting / 50,000 | Validation / 10,000 | Official test / 10,000 | Accuracy | Predictions |
|---|---:|---:|---:|---:|---:|---|
| [80 B](digit80.jelly) | 318 | 47,328 | 9,574 | 9,526 | **95.26%** | [Digits](predictions80.bin) |
| [81 B](digit81.jelly) | 326 | 47,394 | 9,598 | 9,509 | 95.09% | [Digits](predictions81.bin) |
| [82 B](digit82.jelly) | 334 | 47,458 | 9,581 | 9,548 | 95.48% | [Digits](predictions82.bin) |
| [83 B](digit83.jelly) | 342 | 47,518 | 9,593 | 9,554 | **95.54%** | [Digits](predictions83.bin) |

All four had a unique winner for every test image. Jelly, NumPy and C matched on all 40,000 predictions. The 81-byte program missed the 95.26% target by 17 digits. The table shows every frozen entry, including that miss.

## How it fits

Jelly uses a single-byte code page. The 80-byte entry occupies 150 bytes in UTF-8. Its weights are an integer literal inside the program. All image transformations and scoring operations are in the file. The program needs no external weights or test-time training. The interpreter, input and evaluation harness are outside the byte count.

| Bytes | Purpose |
|---:|---|
| 30 | Smooth the image, extract stroke orientations and project them along two axes |
| 42 | Store a 318-bit integer in 40 bijective base-250 digits plus two delimiters |
| 8 | Expand the bits, split them into ten rows, compute the scores and return the winning index |

`Z+Ɲ$9¡` repeats the same six-byte loop. Every pass transposes the image and sums adjacent rows. After nine passes the resulting 23 × 24 matrix is a transposed binomial smoothing of the original. The C check computes the same result with a 5 × 6 convolution.

Take the square root, combine perpendicular differences as a complex number and square it. Opposite sides of a stroke now have the same orientation. The [full derivation](../README.md#where-the-bytes-go) also specifies how the ragged edges work. These four programs project both axes onto **six** sine frequencies, with coefficients `sin(i × j / 10)` for frequency i and position j, both starting at one. Flatten the 6 × 6 output, interleaving real and imaginary parts. The shortest model uses the first 32 features.

Each bit picks one feature to include in a digit score. At 80 bytes, `Bœs⁵` makes eight 32-bit rows followed by two 31-bit rows. At 81 bytes, `Bs33` makes nine 33-bit rows and a 29-bit row. At 82 and 83 bytes the balanced split gives four rows of 34 and six of 33, or two of 35 and eight of 34. A shorter row ignores trailing features. `M’` returns the indices of maxima minus one. Every tested result was a singleton containing the digit.

## Did nine passes help?

At the same 318-bit readout budget, the median rose from **93.39% at one pass to 95.23% at nine**. That is a gain of 184 correct answers on the 10,000 validation digits. With 17 passes the median dropped to 92.88%.

I refitted the readout at each depth with the same five seeds and 16 optimization epochs per seed. An extra transpose at even depths fixed the orientation for comparison. These smaller fits are separate from the longer search that produced the four entries above. [All 60 fits](depth.json) · [Refit script](depth.py)

| Passes | Median correct / 10,000 | Validation accuracy |
|---:|---:|---:|
| 0 | 9,256 | 92.56% |
| 1 | 9,339 | 93.39% |
| 3 | 9,413 | 94.13% |
| 5 | 9,472 | 94.72% |
| 7 | 9,474 | 94.74% |
| 8 | 9,483 | 94.83% |
| 9 | 9,523 | 95.23% |
| 10 | 9,489 | 94.89% |
| 11 | 9,483 | 94.83% |
| 13 | 9,440 | 94.40% |
| 15 | 9,379 | 93.79% |
| 17 | 9,288 | 92.88% |

## How the choices were made

The training scripts read only the official training archives. I fitted on images 0 through 49,999 and used the remaining 10,000 for comparing models, including sensitivity to small image transforms. The overall feature scale for training uses all 60,000 training images. Validation was reused during exploration. Its accuracy can overstate performance on new data.

For each size I tried fixed-width rows and balanced rows, with 22 starts, 28 rounds of two-row search and 52 rounds of joint selection across all ten digits. For the balanced 82- and 83-byte layouts I also ran a refinement on perturbed training images. The [selection trace](selection.json) covers the eight six-frequency searches, with 7,070 candidates counted across them. Some fits recur in different searches.

For each length the highest ranking score won. The score combines accuracy, loss and accuracy under ten small shifts, changes in aspect ratio, rotations and skews. Ties favor the fixed-width split. The 81-byte layouts tied. Earlier exploration, including a seven-frequency front end, is outside this replay.

## Verify the programs

From this directory, the following commands run the interpreter on 10,000 images for each program and compare all predictions, hashes and confusion matrices against the published files. The reference environment used Python 3.12.16 and NumPy 2.3.5 on Apple Silicon.

```sh
python3 -m pip install numpy==2.3.5
git clone https://github.com/DennisMitchell/jellylanguage.git
git -C jellylanguage checkout 70c9fd93ab009c05dc396f8cc091f72b212fb188
wc -c digit*.jelly
python3 verify.py --download --workers 4
```

For just the shortest entry, add `--sizes 80`. Pass `--jelly PATH` for a local interpreter checkout and `--data PATH` for an existing directory of gzip archives. To run one image, use `PYTHONPATH=jellylanguage python3 -m jelly f digit80.jelly "$image"` with a Python-style list of lists.

The independent C check reads the raw programs and decompressed IDX files.

```sh
gzip -dc data/t10k-images-idx3-ubyte.gz > data/t10k-images-idx3-ubyte
gzip -dc data/t10k-labels-idx1-ubyte.gz > data/t10k-labels-idx1-ubyte
cc -std=c11 -O3 check.c -o check -lm
for n in 80 81 82 83
do
  ./check "digit$n.jelly" data/t10k-images-idx3-ubyte data/t10k-labels-idx1-ubyte "predictions$n.bin" || exit 1
done
```

## Repeat the fits

Training needs a C++17 compiler. The first command repeats the four selected searches. Add `--all-layouts` for all eight, or `--sizes 80` for the shortest entry only. The second command repeats the depth controls.

```sh
python3 replay.py --download
python3 depth.py
```

A second run reproduced the sequence of candidates at every stage in all eight layouts, the selected 80–83 byte files and all 60 depth refits.

The code checks hashes after each optimization stage. Floating-point libraries, C++ libraries and compiler flags can affect close training decisions. Inference and verification use only the published program bytes.
