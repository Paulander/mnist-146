# Does feedback still help with 310 bits?

**The 79-byte one-pass model wins on the MNIST test split.** It classified 9,522 digits correctly. The 86-byte model ran the same learned matrix twice and got 9,494. On the extra 50,000 QMNIST images, they finished one digit apart.

The 79-byte result uses eight fewer bytes and gets 16 more MNIST digits right than [Wang’s 87-byte submission](https://x.com/wangyenjen/status/2137519864122359994). It falls four digits short of 95.26%. The [80-byte entry](../six) reaches that target exactly.

## Matched comparison

| Data | One pass · 79 B | Two passes · 86 B | Change in correct answers |
|---|---:|---:|---:|
| Fitting · 50,000 | 47,255 | 47,169 | −86 |
| Validation · 10,000 | 9,545 | 9,560 | +15 |
| MNIST test · 10,000 | **9,522 (95.22%)** | **9,494 (94.94%)** | −28 |
| QMNIST50K · 50,000 | 47,214 (94.428%) | 47,213 (94.426%) | −1 |
| Shifted · 40,000 | 36,977 | 37,006 | +29 |
| MNIST-C · 150,000 | 120,119 | 120,143 | +24 |

I [committed the two complete programs as hex](https://github.com/Paulander/mnist-146/blob/f106a1350490932705e18633641522e7a30a31c1/compact_loop/locked.json) before running them on the test and additional handwriting sets. The scores above include both entries. Earlier experiments had already used these public benchmarks. The weights and selection procedure used the original training files only.

The validation ranking reversed on the official test. The two-pass fit fixed 166 mistakes from the separately fitted control and introduced 194. The additional [QMNIST](https://github.com/facebookresearch/qmnist) examples exclude the first 10,000 overlapping digits. Here it fixed 991 mistakes and introduced 992. These two fits give little evidence for a general advantage at this size.

Stopping the two-pass model early answers a different question. Holding its weights fixed, the second pass improved its score from 9,486 to 9,494 on MNIST, and from 47,096 to 47,213 on QMNIST50K. Comparing with a retrained control changes the conclusion. In the [larger 450-bit experiment](../reuse), two passes beat a separately fitted control by 68 MNIST and 549 QMNIST digits. The larger model also uses a different representation and update rule, so the results do not isolate the effect of adding bits.

[Results and prediction hashes](results.json) · [Per-corruption results](robustness.json) · [How the extra sets are constructed](../extra) · [79-byte predictions](predictions79.bin) · [86-byte predictions](predictions86.bin)

## One filter, two readouts

The models share the [six-frequency image transform](../six/README.md#how-it-fits). They apply one transpose-and-add rule nine times, encode stroke orientations, then project along both axes. Both use the first 31 real values from the result. Each model stores a different binary matrix with 10 rows and 31 columns.

**[79 bytes](digit79.jelly)** · [Copy as text](digit79.utf8)

```text
Z+Ɲ$9¡½µ_ƝæịI²µ⁹×þ6÷⁵ÆSḋ€µ⁺Æiµ“nḥṖq3ġv€5gjL(V¤2ḅṇ¿M ḣḟZ⁽³_ĊiƇPñ×⁶⁽ⱮṪṄ'’Bs31ḋFM’
```

**[86 bytes](digit86.jelly)** · [Copy as text](digit86.utf8)

```text
Z+Ɲ$9¡½µ_ƝæịI²µ⁹×þ6÷⁵ÆSḋ€µ⁺ÆiFµ“dṡ&YɓuHỊ(⁹Ụ`ẉḍW¡þḂƁṛṃK¬€NṘAṛỤḷḤÑ×tėƬj⁻?’Bs©31ḋ÷⁴+µ®ḋM’
```

Spaces inside both literals matter. Each file uses Jelly’s single-byte code page. The UTF-8 transcriptions occupy 148 and 170 bytes respectively. The byte counts include all code and weights and exclude the interpreter, input and harness. The 86-byte entry here differs from the [86-byte single-pass program in the parent directory](../digit86.jelly).

| Part | One pass | Two passes |
|---|---:|---:|
| Image transform, including the final flatten on the two-pass path | 30 B | 31 B |
| 39 base-250 digits plus two delimiters | 41 B | 41 B |
| Decode, score and return the winning index | 8 B | 14 B |

The two-pass version stores the decoded matrix in Jelly’s register with `©`, before any read of that register. It first scores the image. Then it adds a sixteenth of each score to the corresponding entry of the feature vector. The last 21 entries remain unchanged. The second dot product reads the same matrix with `®`. In pseudocode, for a column vector of features and the two-pass weight matrix,

```python
h = features[:31].copy()
first = W @ h
h[:10] += first / 16
second = W @ h
digit = second.argmax()
```

The feedback is linear after the nonlinear image transform. The [reference implementation](shared.py) also checks the equivalent expression `second = first + W[:, :10] @ first / 16`. Jelly returns a list containing the zero-based winning digit. All test winners were unique.

## Verification

The unmodified Jelly interpreter, NumPy and an [independent C readout](check.c) agreed on every prediction for both official test and extra handwriting sets. The C program also performs the image transform with a direct binomial convolution. C and NumPy agreed on all 620,000 predictions across the six rows above. Shifted and corrupted examples derive from the original test digits.

From the root of the `transpose` branch, with a C11 compiler available,

```sh
python3 -m pip install numpy==2.3.5
python3 compact_loop/verify.py --download --training --extra data
python3 compact_loop/robustness.py --download
```

For the actual Jelly programs, use the [interpreter checkout](../README.md#reproduce-the-results) from the parent README. Omit `--extra data` to run only the official 10,000 test digits.

```sh
python3 compact_loop/verify.py --download --jelly jellylanguage --workers 4 --extra data
```

## Repeat the fits

Both models start with the same ten training runs and 139 distinct candidates. Their subsequent searches use the same seeds and budgets. For the two-pass model, each proposal round computes the hidden state using the current matrix. Ranking a proposed matrix evaluates both passes with that matrix. The comparison uses 12 rounds of paired search, 18 rounds of row recombination, 20 rounds mixing perturbed training images and another 24 rounds of recombination. Each fit keeps the higher robustness score from the two recombination checkpoints.

The fitting loss uses the first 50,000 training digits. Model selection repeatedly used the final 10,000 training digits, including small image transformations. The feature scale for training uses all 60,000. During exploration I also tried uneven row lengths, other feedback scales and nonlinear gates. The published pair uses the same fixed-width 31-column layout throughout.

```sh
python3 compact_loop/replay.py --download
```

This needs a C++17 compiler. The [training replay](replay.py) checks five ordered candidate digests for each model and each final byte. The reference environment is Python 3.12.16 and NumPy 2.3.5 on Apple Silicon. Other numerical libraries can change close training decisions.
