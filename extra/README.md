# Do the extra 68 correct answers hold up?

**Yes, on additional handwriting.** On the 50,000 extra QMNIST images, running the same learned matrix twice got **47,425** correct. The separately fitted one-pass control got **46,876**. The two-pass model corrected 1,371 errors and introduced 822, a net gain of 549. Both have 450 selector bits.

For a small classifier that scores above 95% on both handwriting sets, the [85-byte program](../digit85.jelly) got **95.70% on MNIST** and **95.19% on QMNIST50K**. The [80-byte version](../six/digit80.jelly) reached 95.26% and 94.57%, respectively.

[Full counts and prediction hashes](transfer.json) · [Native counts](native.json) · [Learned update](../reuse/README.md) · [Prior commit with the complete programs](https://github.com/Paulander/mnist-146/tree/5390efdec4a1132d5a563c6784ecd4f3abc3d199)

## Benchmarks

The columns follow the [MNIST byte golf bench scoring script](https://github.com/paperpaper886/mnist-byte-golf-bench/blob/abf78a74ea49c3f716be7eda59d958af8590953f/bench.py). These are local results. The linked leaderboard is maintained independently.

| Program | MNIST test | QMNIST50K | MNIST-C | MNIST train | Shifted |
|---|---:|---:|---:|---:|---:|
| [Jelly · 80 B](../six/digit80.jelly) | 95.26% | 94.57% | 80.70% | 94.84% | 92.76% |
| [Jelly · 81 B](../six/digit81.jelly) | 95.09% | 94.71% | 80.29% | 94.99% | 92.60% |
| [Jelly · 82 B](../six/digit82.jelly) | 95.48% | 94.81% | 80.63% | 95.07% | 92.79% |
| [Jelly · 83 B](../six/digit83.jelly) | 95.54% | 94.86% | 81.48% | 95.19% | 93.09% |
| [Jelly · 84 B](../digit84.jelly) | 95.36% | 94.89% | 80.99% | 95.17% | 92.98% |
| [Jelly · 85 B](../digit85.jelly) | 95.70% | 95.19% | 81.52% | 95.32% | 93.59% |
| [Jelly · 86 B](../digit86.jelly) | 95.58% | 95.11% | 80.68% | 95.41% | 93.43% |
| [Jelly · 101 B](../reuse/digit101.jelly) | 94.74% | 93.75% | 76.61% | 94.14% | 91.27% |
| [Jelly · 103 B](../reuse/digit103.jelly) | 95.42% | 94.85% | 78.61% | 95.19% | 92.83% |
| [ARM64 · 206 B](../apple/README.md) | 95.53% | 95.08% | 82.50% | 95.37% | 93.29% |

- **MNIST test** uses the official 10,000 test examples. MNIST train includes all 60,000 training examples and therefore includes both fitting and validation data.
- **[QMNIST50K](https://github.com/facebookresearch/qmnist)** uses rows 10,000 through 59,999 of the QMNIST test file. The first 10,000 correspond to the existing MNIST test images and are excluded. This is the additional handwriting check. I published the selected Jelly programs before downloading these images.
- **[MNIST-C](https://zenodo.org/records/3239543)** uses the 15 non-identity test corruptions. Each has 10,000 examples. The total accuracy is also the mean across corruptions.
- **Shifted** uses four one-pixel translations of each MNIST test image, right, left, down and up, with zero padding. Both shifted and corrupted images are transformations of the original test digits.

## What changes with learned feedback?

Each comparison below uses the same two fitted models, with a matched training budget and separate weights. Neither model was adapted to any of these evaluation sets.

| Set | Examples | One pass | Two passes | Corrected | New errors | Net |
|---|---:|---:|---:|---:|---:|---:|
| MNIST test | 10,000 | 9,474 | 9,542 | 233 | 165 | +68 |
| QMNIST50K | 50,000 | 46,876 | 47,425 | 1,371 | 822 | +549 |
| Shifted | 40,000 | 36,507 | 37,133 | 1,517 | 891 | +626 |
| MNIST-C | 150,000 | 114,913 | 117,916 | 11,525 | 8,522 | +3,003 |

On the 15 corruptions the two-pass model improved on ten and lost ground on five. The largest gain was on glass blur, with 1,016 extra correct answers. Stripes were the biggest loss, with 255 fewer correct. The 85-byte program with a single binary readout still leads this pair on all four sets. Reusing the matrix helps this specific residual architecture. Model size and accuracy also depend on how the image is represented.

<details>
<summary>Accuracy for each corruption</summary>

| Corruption | 80 B | 85 B | 101 B | 103 B | ARM64 |
|---|---:|---:|---:|---:|---:|
| Brightness | 94.64% | 95.26% | 94.81% | 94.85% | 95.09% |
| Canny edges | 89.62% | 89.27% | 81.38% | 87.39% | 81.86% |
| Dotted line | 89.53% | 89.04% | 87.96% | 87.92% | 93.68% |
| Fog | 90.81% | 92.26% | 91.49% | 91.35% | 94.96% |
| Glass blur | 87.64% | 87.57% | 75.98% | 86.14% | 76.45% |
| Impulse noise | 86.49% | 86.52% | 82.32% | 85.66% | 87.53% |
| Motion blur | 78.65% | 78.49% | 73.65% | 72.48% | 87.19% |
| Rotate | 77.97% | 80.26% | 74.66% | 79.13% | 76.82% |
| Scale | 66.01% | 74.99% | 74.65% | 72.15% | 83.89% |
| Shear | 87.48% | 88.46% | 83.43% | 87.01% | 86.61% |
| Shot noise | 94.37% | 94.61% | 93.53% | 94.34% | 89.28% |
| Spatter | 90.38% | 91.09% | 89.44% | 90.50% | 91.53% |
| Stripe | 59.89% | 56.12% | 38.73% | 36.18% | 65.98% |
| Translate | 33.15% | 36.32% | 28.32% | 32.41% | 38.39% |
| Zigzag | 83.93% | 82.48% | 78.78% | 81.65% | 88.18% |

</details>

## Direct comparison with the linked 87-byte program

The code from [Yen-Jen Wang’s post](https://x.com/wangyenjen/status/2137519864122359994) produced **9,506 correct** when I reran it in the same Jelly interpreter on the same 10,000 images. Its program SHA-256 is `60f0d7dd5820321effd9f48296dc5451a19fa3ed17cecadae2c4931827a5af19`. The table compares each program with that exact result.

| Jelly size | Correct | Corrected | New errors | Net |
|---|---:|---:|---:|---:|
| 80 B | 9,526 | 247 | 227 | +20 |
| 82 B | 9,548 | 274 | 232 | +42 |
| 85 B | 9,570 | 275 | 211 | +64 |

These differences describe the fixed test set. In particular, the 20-digit gain is small compared with the number of predictions that changed.

## What was actually executed?

- I ran the unmodified Jelly interpreter on every official test image for each of the nine programs, and again on the extra 50,000 QMNIST images for 80, 85, 101 and 103 bytes. Every winner was unique. Each of the 200,000 additional Jelly predictions agreed with the two reference implementations.
- For every entry and every column I ran a NumPy implementation and an independent scalar C implementation. The C code decodes the frozen program bytes and directly evaluates the binomial convolution. All 2,790,000 results matched exactly. The report hashes predictions as one unsigned byte per image in the order used for each evaluation.
- I also ran the [206-byte ARM64 program](../apple/arm64.s) natively on Apple Silicon. Its digit and winning score matched the separate integer C implementation on all 310,000 inputs. This is the same model as the 142-byte IA-32 function. I ran IA-32 in an emulator on the official test set.

## Reproduce

From the repository root, the following verifies the entire table with NumPy and C. The first run needs a C11 compiler and roughly 270 MB of downloads if no data are cached. Data remain in the local `data` directory. You can point both commands at a cache using `--data PATH`.

```sh
python3 -m pip install numpy==2.3.5
python3 extra/transfer.py --download --c
python3 extra/native.py --download
```

Add `--arm` to the second evaluation on a little-endian ARM64 machine to execute the assembly alongside C. For a faster preliminary check of the Jelly models, omit `--c`. Both versions verify the prediction hashes for every split and every corruption.

For the additional Jelly check, use the [pinned checkout](../README.md#reproduce-the-results) in `jellylanguage`.

```sh
python3 extra/qcheck.py --download --workers 4
```

This runs the 80-, 85-, 101- and 103-byte programs directly on all 50,000 distinct additional images. Add `--sizes 80` for the shortest program only.

For the 87-byte comparison, supply just the source from Wang’s post as a UTF-8 file or in Jelly’s code page. The script checks the exact published digest before evaluation.

```sh
python3 extra/wang.py --download --workers 4 wang.utf8
```

MNIST is by Yann LeCun, Corinna Cortes and Christopher J. C. Burges. QMNIST is by Chhavi Yadav and Léon Bottou. MNIST-C is by Norman Mu and Justin Gilmer. The datasets remain with their original publishers.
