# F637 · Protecting a shared reader with a summary of old activity

[Stored matrix, fitted readers and answers](/home/user/data/research/llm-fundamentals/exp_00637/001_moments/) · [Plan](../tasks/00625-e5-moments.md) · [Campaign](../../MEMORY_SIX_HOURS.md)

**Retention passed. New learning fell short.** Saving a 528,392-byte
matrix of joint activity preserved 112 of the original 118 complete
ownership panels, versus zero with the same fitting procedure and no
protection. It also raised new correct answers from zero to 885 of 1,024.
Only 46 complete new panels passed, below the required 60. Even the
unprotected fit reached just 41. This leaves open whether the fixed
features or the way we read them limits learning.

| Fit | Old kept / 118 | New panels / 128 | New answers / 1,024 | Old Byte kept / 116 | Old Byte kept through both changes / 118 |
|---|---:|---:|---:|---:|---:|
| Original frozen | 118 | 0 | 0 | 116 | 114 |
| F636 full network update | 0 | 101 | 992 | 0 | 0 |
| Zero | 0 | 41 | 852 | 0 | 0 |
| Diagonal | 108 | 20 | 830 | 108 | 112 |
| Full | **112** | **46** | **885** | **113** | **113** |

[F636](../00636-e5-drift/README.md) updated both layers over 4,096
steps. It gives context only. The three new fits share frozen hidden
features, an exact linear solve and one set of incoming transcription
targets. Only the penalty changes. None of them needs the identity of
the old or new cast to choose a reader. They still receive an address.

## What we stored

Take the frozen [F627](../00627-e5-reader/README.md) projection through
its 256 GELU outputs. Append one constant for the bias. With the old
training activations H, store **C = HᵀH / 2,688**. An entry measures how
often two features have large signed products. We made C retrospectively
from old training records, in a separate process before the new fit.
The fit receives the initial network and C, then reads only incoming
training examples. It uses no old questions, answers or replay.

For a proposed change D to the last weight matrix, the mean squared
change in predictions over the old training set, summed across the
10,240 outputs, is exactly **trace(Dᵀ C D)** while the hidden features
stay frozen. Full adds that cost to the new training error. Diagonal
uses only 257 individual second moments (2,056 bytes if stored alone).
Zero removes the old penalty. All three use identical isotropic ridge
damping of 0.00001131175 for the weight and bias change. See the
[solver](../dev/e5_memory/moments.py) and the equations in the plan.

| Fit | New train normalized MSE | Old training output change | Measured penalty | CPU solve s |
|---|---:|---:|---:|---:|
| Zero | 0.04126 | 12.73183 | 0 | 0.263 |
| Diagonal | 0.14035 | 0.48567 | 0.31813 | 0.271 |
| Full | 0.08145 | 0.12165 | 0.12165 | 0.265 |

The initial new training error was 2.89406. Full cut mean old change
by about 105 times versus Zero. Old raw panel accuracy increased 87.50
percentage points (paired 95% interval +72.80 to +99.12). Against
Diagonal its +3.12 point old advantage was uncertain (−0.86 to +8.20).
On New, Full gained 20.31 points against Diagonal (+9.63 to +31.82),
and 3.91 against Zero (−8.90 to +18.80). There is no clear evidence
that the full statistic is necessary to protect this particular task.
Intervals use 20,000 shared draws of 24 original unordered name pairs
with seed 637. These are repeated open tests, one frozen feature map.

## Which part of the test failed?

A panel requires all eight owners across two verbs, two actor orders
and before versus after. F636 text solved 119 Old and 120 New panels.
New acquisition required at least 70% correct answers, half the same
text panels, 16 net new panels and positive lower bounds over initial,
fixed-order and unrelated predictions. Full passed everything except
the half-text requirement. The initial projection and both damaged
controls solved zero new panels. Old survival required 107 original
wins on both storage paths and 90% of 116 previous Byte wins on Byte.

Kept, lost, gained and changes in panel accuracy use each cast's
starting raw predictions. Text and Byte count intersections with
their respective starting successes. There are 96 distinct panels.

| Cell | Path | Answers | Panels | Kept | Lost | Gained | Text | Byte | Distinct | Change, pp [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| old | RawZero | 0 | 0 | 0 | 118 | 0 | 0 | — | 0 | -92.19 [-100.00, -79.20] |
| old | ByteZero | 0 | 0 | 0 | 118 | 0 | 0 | 0 | 0 | -92.19 [-100.00, -79.20] |
| old | RawFull | 1008 | 112 | 112 | 6 | 0 | 112 | — | 86 | -4.69 [-11.97, +0.00] |
| old | ByteFull | 1009 | 113 | 113 | 5 | 0 | 113 | 113 | 87 | -3.91 [-11.02, +0.00] |
| old | RawDiagonal | 997 | 108 | 108 | 10 | 0 | 108 | — | 82 | -7.81 [-16.39, -0.91] |
| old | ByteDiagonal | 1001 | 112 | 112 | 6 | 0 | 112 | 108 | 83 | -4.69 [-10.66, +0.00] |
| new | RawZero | 852 | 41 | 0 | 0 | 41 | 41 | — | 32 | +32.03 [+17.97, +46.76] |
| new | ByteZero | 845 | 43 | 0 | 0 | 43 | 43 | 0 | 35 | +33.59 [+18.49, +50.00] |
| new | RawFull | 885 | 46 | 0 | 0 | 46 | 46 | — | 37 | +35.94 [+21.24, +51.49] |
| new | ByteFull | 880 | 41 | 0 | 0 | 41 | 41 | 0 | 35 | +32.03 [+18.66, +46.61] |
| new | RawDiagonal | 830 | 20 | 0 | 0 | 20 | 20 | — | 17 | +15.62 [+4.44, +29.86] |
| new | ByteDiagonal | 825 | 20 | 0 | 0 | 20 | 20 | 0 | 17 | +15.62 [+4.44, +29.86] |

**A clue for the next test.** With Full, choosing the nearest word
from the shared training vocabulary at each position recovered all
five varying tokens on 346 of 384 New events and every Old event.
The reader instead received the continuous predictions. Compare
those recovered words directly against the continuous positions and
a deliberately changed name. Never look up the original test tokens
to repair a prediction.

<details>
<summary>Role and transcription checks</summary>

Each role, verb and paired column has 512 trials. Fwd is gave or
handed, Inv is received or took. The lexical diagnostics count events
out of 384. Fixed order and unrelated count complete panels.

| Cell | Path | Before | After | Fwd | Inv | Both orders | Both times | Ties | First | Verb | Color | Prep | Last | Exact | Fixed | Unrelated |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| old | RawZero | 0 | 0 | 0 | 0 | 0 | 0 | 14 | 0 | 0 | 382 | 192 | 0 | 0 | 0 | 0 |
| old | ByteZero | 0 | 0 | 0 | 0 | 0 | 0 | 17 | 0 | 0 | 384 | 192 | 0 | 0 | 0 | 0 |
| old | RawFull | 512 | 496 | 512 | 496 | 496 | 496 | 2 | 384 | 384 | 384 | 384 | 384 | 384 | 0 | 0 |
| old | ByteFull | 512 | 497 | 512 | 497 | 497 | 497 | 1 | 384 | 384 | 384 | 384 | 384 | 384 | 0 | 0 |
| old | RawDiagonal | 512 | 485 | 512 | 485 | 492 | 485 | 4 | 384 | 384 | 384 | 384 | 384 | 384 | 0 | 0 |
| old | ByteDiagonal | 512 | 489 | 512 | 489 | 496 | 489 | 1 | 384 | 384 | 384 | 384 | 384 | 384 | 0 | 0 |
| new | RawZero | 415 | 437 | 426 | 426 | 369 | 340 | 6 | 319 | 384 | 384 | 384 | 369 | 308 | 0 | 0 |
| new | ByteZero | 411 | 434 | 424 | 421 | 364 | 338 | 15 | 323 | 384 | 384 | 384 | 366 | 309 | 0 | 0 |
| new | RawFull | 431 | 454 | 432 | 453 | 390 | 373 | 11 | 349 | 384 | 384 | 384 | 376 | 346 | 0 | 0 |
| new | ByteFull | 430 | 450 | 431 | 449 | 383 | 369 | 9 | 345 | 384 | 384 | 384 | 377 | 342 | 0 | 0 |
| new | RawDiagonal | 380 | 450 | 407 | 423 | 332 | 330 | 8 | 339 | 384 | 384 | 384 | 376 | 331 | 0 | 0 |
| new | ByteDiagonal | 374 | 451 | 402 | 423 | 326 | 326 | 11 | 337 | 384 | 384 | 384 | 376 | 329 | 0 | 0 |

</details>

## Verification and limits

The first admission attempt stopped before fitting. It looked for
checkpoint-specific address keys where F636 stored one shared address.
The [corrected gate](../dev/e5_memory/moments_gate.py) compared that
shared address and both leading logits per checkpoint on a fresh run.
All 15 checks passed. The old matrix was symmetric with minimum
eigenvalue 0.0000386. Direct prediction change matched the matrix
calculation within 6.3×10⁻¹⁶ relative error during setup. Breaking
feature alignment changed the selected contrast by 38.11%.
Building C took 0.069 s. Its stored file occupies 528,520 bytes.
Each candidate has the original 11,320,320 bytes of tensors.
The reader evaluation used one RTX 3090 with 6,658,710,016 peak
allocated bytes.

Only the 2,631,680 output weights and biases changed. The independent
[math audit](../dev/e5_memory/moments_math.py) used the original
training records after the fits to check direct old output changes
and the deployed matrices against an augmented QR solve. Relative
normal-equation residuals were below 1.4×10⁻¹⁵ before deployment and
4.7×10⁻⁸ after float32 casting. The [answer audit](../dev/e5_memory/moments_audit.py)
rechecked tokens, addresses, interventions, panel decisions and
intervals separately. No closed exam. Preserving training outputs
alone gives no guarantee for a changing feature extractor or new
grammar.

## Reproduce

Plan `ca470578`, solver `bf99af4a`, corrected gate and
[answer run](../dev/e5_memory/moments_run.py) `c9be1e29`,
audits `23b959ba`. Development tests passed before and after.
Use the F627, F634, F635 and F636 archives and Qwen cache, then run

```sh
make -C llm-fundamentals/00637-e5-moments all OUT="$(mktemp -d)"
```
