# F558 · Can a cautious memory reader beat adaptive local prediction?

**Primary and refresh tests passed** · [Plan](../tasks/00546-recsa-protected.md) · [Checks](../tasks/00546-recsa-protected.json)

Test fixed-grid retrieval and conservative protection on fresh
open TinyStories histories, with the F543 distractor positions.

[Source](../dev/recsa_protected.py) · [Story selection](../dev/recsa_protected_source.py)
· [Search](../dev/recsa_protected_index.py) · [Scores](../dev/recsa_protected_score.py)
· [Tests](../dev/test_recsa_protected.py) · [Audit](../dev/audit558.py)
· Source `cbb9ac84` · Tag `exp/00558`

**The retrieved passage saved .07115 bits per subword over a
reader that already adapts its context length.** On these 2,048
fresh interrupted stories the saving fell to .00186 when the
real source disappeared. On intact stories it lost .00146
against adaptive local and .00440 against the original 512-ID
reader. Both met the .005 safety threshold.

| Bits per predicted subword, lower is better | Interrupted | Removed | Intact |
|---|---:|---:|---:|
| Local512 | 2.91772 | 2.91772 | 2.47412 |
| Local96 | 2.77813 | 2.77813 | 2.62397 |
| Local32 | 2.92153 | 2.92153 | 2.92153 |
| Local, adaptive | 2.74291 | 2.74291 | 2.47706 |
| Retrieved prompt alone | 2.87870 | 3.24366 | 3.24366 |
| Protected, displaced read | 2.74255 | 2.74255 | 2.47854 |
| Protected, adjacent read | 2.73598 | 2.73598 | 2.47779 |
| Protected, carry across reads | 2.70801 | 2.74129 | 2.47842 |
| **Protected, refresh on each lookup** | **2.67176** | **2.74105** | **2.47852** |

The supplied address diagnostic, reading the last 128 tokens
before the gap along with 32 recent ones, cost 2.61058 on
Interrupted. It receives privileged information. It is a single
prompt and cannot bound a mixture.

### What the rule does

Four times per story the last 32 subwords query a similarity
tree over 1,024 regularly spaced snippets among the first 15,744
IDs. The original [word locator](../00534-recsa-words/README.md)
learned with a vocabulary list. The [fixed index](../00552-recsa-grid/README.md)
uses positions and visible text alone at query and indexing time.
The winning address opens a 128-token neighborhood in a fresh
prompt. The same DenseLong model supplies all four views.
The first 32 earlier tokens before each scored block are known,
and within a block predictions use the true preceding words.

* Local starts with 75% on the 512-token view and 25% on an
  equal mixture of the 96 and 32 recent tokens.
* Read chooses between 96 recent tokens and the retrieved prompt.
  Both start each new block with equal weight, as do the two
  short views within Local.
* Protected starts with 87.5% on Local and 12.5% on Read. Each
  mixture updates odds after each new word, in proportion to
  how well each option predicted it. The choice of Local versus
  Read and of the long versus short context persists across the
  four blocks.

### Checks against accidental improvements

Resampling 2,048 whole triplets 5,000 times put the interrupted
saving versus Local in [.06747, .07475]. The gain over displacing
the read was .07079 [.06704, .07444], and over adjacent text
.06422 [.06046, .06792]. Interrupted minus Removed was .06929
[.06562, .07288]. Refreshing trust when the address changed
saved .03625 [.03409, .03849] over carrying it. The old F556
short-context control cost .06620 more than Protected. The
different anchors and histories prevent attributing any change
between F556 and F558 to the prior alone.

| Interruption in subwords | Reads touching the earlier passage / 2,048 | Stories with any overlap / 512 | Saving vs Local |
|---:|---:|---:|---:|
| 3,072 | 1,416 | 488 | .07078 |
| 7,168 | 1,385 | 484 | .07071 |
| 11,264 | 1,432 | 487 | .06993 |
| 15,360 | 1,458 | 490 | .07316 |

The mean intact penalty against Local512 was .00440 [.00424,
.00453]. The remaining prior mass guarantees at most .00475
extra bits per subword averaged over these 128 predictions.
It harmed 2,036 of 2,048 intact stories versus Local. Even on
Interrupted, 430 stories lost probability and the largest
single-token loss versus Local was 10.66 bits.

The deployed four views would take 3,696 input positions and
512 output projections per story without caching plus four ×
126 similarity scores and the bank build. This estimates work,
without a speed claim. We reused identical lookups across
Removed and Intact for evaluation. Every target is scored with
the actual preceding text. The resets are aligned to the scored
window and the distractor locations repeat F543. This leaves
unannounced boundaries, generated continuations, realistic long
documents, more seeds and actual latency open.

### Reproduction

Use [Makefile](Makefile) with a fresh OUT on an RTX 4090.
Run `make test preflight`, inspect, then `make run verify`.
The pilot's supplied neighborhood beat its displacement by
.85862 bits per subword. Manual dense logits differed from
fused by .01965 mean and .17188 maximum in BF16. The setup
checked the original stories, cuts, filler spans, target suffix
exclusions, scalar searches and causal mutations. Fresh replay
matched. CPU reconstruction checked sample keys, every prompt,
prices, mixture probabilities, counts, limits and paired
intervals. Both development suites passed. The closed exam
stayed sealed.
