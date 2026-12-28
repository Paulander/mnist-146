# Reusing 450 learned bits

**One pass got 9,474 right. Two passes got 9,542.** These programs take the same raw MNIST input, use the same features and store one binary matrix each. The two-pass program applies its own matrix twice. The second update costs two bytes of code and no additional weights.

| Program | Updates | Fitting / 50,000 | Validation / 10,000 | Test / 10,000 | Accuracy | Predictions |
|---|---:|---:|---:|---:|---:|---|
| [101 B](digit101.jelly) | 1 | 46,972 | 9,511 | 9,474 | 94.74% | [Digits](predictions101.bin) |
| [103 B](digit103.jelly) | 2 | 47,529 | 9,586 | 9,542 | **95.42%** | [Digits](predictions103.bin) |

The two-pass fit corrected 233 mistakes and introduced 165 new ones, a net improvement of **68 digits**. Both fits were selected on the training split and [committed before their joint test](https://github.com/Paulander/mnist-146/blob/c816c9dd52a06aa24b1ee4fcef183a69bcba2a4f/comparison.json). Every test image had a unique winner. Jelly, NumPy and independent C matched on all 20,000 predictions. [Reports, hashes and confusion matrices](results.json)

## Complete two-pass program

```text
Z+Ɲ$9¡½µ_ƝæịI²µ⁹×þ7÷⁵ÆSḋ€µ⁺ÆiFµ“µɦḌhĖÆOM⁹ṃɗẠḟ#5gẈỴĖWɗmJ§)ḞỵĖQdTƘʠXṬøÇ;}/ṢỤⱮn'£kɲÑZÞĠḞẆ ɓ?’Bs45ḋH+µ⁺ḣ⁵M’
```

[Readable two-pass source](digit103.utf8) · [Readable one-pass source](digit101.utf8) · [Reference model](model.py) · [Scalar C implementation](check.c)

The measured versions use Jelly’s single-byte code page. The two-pass transcription occupies 194 bytes in UTF-8. Sizes include code and weights and exclude the interpreter, input and harness.

| Part | One pass | Two passes |
|---|---:|---:|
| Image transform, projection and flattening | 31 | 31 |
| 57 bijective base-250 digits plus two quotes | 59 | 59 |
| Readout, update and winning index | 11 | 13 |
| **Total bytes** | **101** | **103** |

## What feeds back

Compute the [same seven-frequency transform](../README.md#where-the-bytes-go) used by the 84–86 byte classifiers. Both versions first run nine fixed image updates, extract stroke orientations and project them along two axes. Keep the first 45 real-valued features as a column vector. Decode the integer literal into a 10 × 45 binary matrix in row order. The first bit is 1. The two programs have different fitted matrices.

```python
h = features[:45].copy()
for _ in range(passes):
    h[:10] += 0.5 * (W @ h)
digit = h[:10].argmax()
```

All ten coordinates update together. The other 35 stay unchanged. On the second pass the first ten inputs to the matrix already contain information from all 45 original features.

In `Bs45ḋH+µ⁺ḣ⁵M’`, the first four bytes split the bits into 45-column rows. The dot product, halving and addition form the update. Jelly carries the unmatched tail through the addition. The two bytes `µ⁺` repeat the update. The last four bytes keep the first ten scores and return the zero-based indices of the maxima. The unabridged Jelly state can also retain later features, which are never read.

The image transform is nonlinear. The learned update is linear in its input, so it can also be expanded into one matrix. If `A = W[:, :10]`, the two-pass output is `h[:10] + W @ h + 0.25 * A @ (W @ h)` using the initial state. The product term gives a richer set of coefficients with the same stored bits. The verifier checks this expansion against the literal loop on all 10,000 images.

## A third pass hurts

The comparison above uses a separately trained control. A different experiment keeps the **two-pass weights fixed** and varies how many times they run. These figures are on the validation set.

| Updates | Correct / 10,000 | Validation accuracy |
|---:|---:|---:|
| 1 | 7,428 | 74.28% |
| 2 | 9,586 | 95.86% |
| 3 | 8,438 | 84.38% |
| 4 | 5,289 | 52.89% |
| 5 | 2,643 | 26.43% |
| 6 | 1,982 | 19.82% |
| 7 | 1,829 | 18.29% |
| 8 | 1,675 | 16.75% |
| 9 | 1,602 | 16.02% |
| 10 | 1,560 | 15.60% |
| 11 | 1,520 | 15.20% |
| 12 | 1,481 | 14.81% |

Stopping the two-pass fit early gives 74.28% on validation. The separately trained single-pass model gets 95.11% there. Extra passes also hurt. The fitted depth matters. [All 12 depths for two-pass weights](fit103.json) · [Single-pass weights](fit101.json)

## Training and selection

The two training archives supply the first 50,000 examples for fitting and the remaining 10,000 for validation. The overall feature scale for training uses all 60,000 training images. Each model gets the same nine seeds, 17 epochs per start and 450-bit budget. The search begins with binary least squares and proposes new rows using derivatives of the objective with the shared weights. It evaluates changes in both passes together. Later starts can reuse or perturb earlier candidates, so the starts are correlated.

The ranking combines accuracy, cross-entropy and a bounded loss on fitting and validation data. The [training code](train.py) records the order of the 140 distinct one-pass and 139 distinct two-pass candidates by digest. The median validation accuracy across the nine selected starts was 95.02% for one pass and 95.64% for two. Validation was reused during exploration. This comparison tests one architecture under one search budget.

## Reproduce

From this directory, the following runs both programs through Jelly and NumPy. Use `--sizes 103` to check just the recurrent one. To reuse local files, pass `--data PATH` for the gzip archives and `--jelly PATH` for the interpreter.

```sh
python3 -m pip install numpy==2.3.5
git clone https://github.com/DennisMitchell/jellylanguage.git
git -C jellylanguage checkout 70c9fd93ab009c05dc396f8cc091f72b212fb188
wc -c digit*.jelly
python3 verify.py --download --workers 4
```

For the independent scalar C implementation, use the same working directory.

```sh
gzip -dc data/t10k-images-idx3-ubyte.gz > data/t10k-images-idx3-ubyte
gzip -dc data/t10k-labels-idx1-ubyte.gz > data/t10k-labels-idx1-ubyte
cc -std=c11 -O3 check.c -o check -lm
for n in 101 103
do
  ./check "digit$n.jelly" data/t10k-images-idx3-ubyte data/t10k-labels-idx1-ubyte "predictions$n.bin" || exit 1
done
```

To repeat both fits from the training archives, use a C++17 compiler and run the following command. Add `--passes 2` for the two-pass fit alone.

```sh
python3 train.py --download
```

A separate rerun from the training archives reproduced both candidate sequences, the selected programs and the scores at every depth.

The reference environment used Python 3.12.16 and NumPy 2.3.5 on Apple Silicon. BLAS, compiler and standard library differences can change close optimization decisions. Inference uses only the raw program bytes.
