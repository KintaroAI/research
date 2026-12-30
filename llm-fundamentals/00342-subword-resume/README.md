# F342 · Which story resumed?

**Passed on one open panel** · [Plan](../tasks/00330-subword-resume.md)
· [Cases](../dev/resume_panel.py)
· [Selectors](../dev/resume_probe.py)
· [Study](../dev/subword_resume.py)
· [Tests](../dev/test_subword_resume.py)
· [Audit](../dev/audit342.py)
· [Independent transition check](../dev/transition342.py)
· Main source `3de268ae` · Additional audit `9f260e6f` · `exp/00342`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00342/001_resume/verified.json)
· [Transition checks](/home/user/data/research/llm-fundamentals/exp_00342/001_resume/transition.json)

**A simple text comparison reopened the right earlier passage in
7,538 of 8,192 trials**, saving 0.08247 bits per new subword against
using the last 96 subwords alone. The learned 48-byte keys found 75
more passages. Scoring how well each passage predicted the observed
suffix found all 8,192. Even its very first observed subword supplied
a strong clue. This makes the result specific to adjacent passages.

## A known source without planted clues

[F329](../00329-subword-recall/README.md) required a unique repeated word.
[F333](../00333-subword-wordindex/README.md) found relatively few
useful repeats on ordinary stories. Here take four unrelated stories.
Remember one 64-ID record from each in random arrival order. In four
independent trials resume each story once, observing its next 96 IDs.
Open one record, concatenate it to the protected suffix at contiguous
positions and predict the next 32 true IDs, using earlier true targets.
Change only the selector. Freeze the [F258 reader](../00258-subword-dense/README.md).
No story tag, planted clue or repeat requirement.

Globally shuffle trials independently of story and tie assignments.
The selector sees four ordered records and the observed suffix.
It receives no trial number, correct position or information about
previous decisions. For Swap alone supply an exchanged suffix for
ranking, then restore the actual suffix for prediction.

## Sources

Inspect 100,000 open TinyStories documents in shard 41. Exclude
70,220 short stories, 345 duplicates or previously used documents,
and 64 windows with blank lines. Of the remaining 29,371 candidates,
three overlapped training on a complete 64-ID record. One of those
also had a matching 96-ID query and 128-ID continuation. Take the
first 8,704 qualified windows. Each is a uniformly drawn 192-ID
interior span with material omitted on both sides. Shorter fragments
can recur. Reserve 512 stories for a pilot of 128 quartets.

## Pilot and assignment checks

On 512 pilot continuations, supplying the true source and reading
the uninterrupted 160 IDs cost 2.29560 bits per target, versus
2.44188 for the last arrival and 2.38815 for the suffix alone.
Savings of 0.14628 and 0.09254 exceeded the
[locked requirements](../tasks/00330-subword-resume.json) of 0.02
and zero. These stories stay out of the scored quartets.

The first permutation check mistakenly moved single 16-ID key
fragments as if each were a complete query. The corrected test moves
all six per query. Repeating the pilot produced identical losses
and all ranking signals, key bytes and choices followed a second
global shuffle exactly. Keeping 32 rows fixed and replacing the other
480 with one repeated row left those 32 unchanged. Changing later
inputs preserved the first target cost. Direct mixed reads reproduced
the corresponding fixed-record readouts.

## Which earlier passage helped?

Each of the 2,048 report quartets contributes four trials. Bits are
average negative log₂ probability per new ID, lower is better. The
first column of costs uses only the first **unseen** ID, immediately
after the 96 observed IDs. The last column includes all 262,144
teacher-forced predictions. Random is the expectation over all four
fixed choices. Located receives the answer address.

| Selector | Right record / 8,192 | % | First unseen, bits | All 32, bits |
|---|---:|---:|---:|---:|
| Suffix alone | — | — | 2.39312 | 2.41112 |
| Recent | 2,048 | 25.00 | 2.45686 | 2.47063 |
| Random | 2,048 | 25.00 | 2.46493 | 2.46902 |
| Swap | 2,027 | 24.74 | 2.45936 | 2.46779 |
| Index, three predicted IDs | 2,272 | 27.73 | 2.43889 | 2.46434 |
| Peak, all eligible IDs | 2,479 | 30.26 | 2.44637 | 2.45348 |
| **Trigram** | **7,538** | **92.02** | **2.30731** | **2.32865** |
| Sign, 384 bits | 7,613 | 92.93 | 2.31203 | 2.32817 |
| Float, 512 coordinates | 7,705 | 94.06 | 2.30333 | 2.32542 |
| Likelihood, all observed IDs | 8,192 | 100.00 | 2.29122 | 2.31250 |
| Located | 8,192 | 100.00 | 2.29122 | 2.31250 |

Trigram compares sets of case-folded character triples by Jaccard
overlap. It found 1,900, 1,857, 1,882 and 1,899 of 2,048 sources
at successive arrival positions. The query matters. Exchanging
queries left Swap at 24.74%. Opening the wrong record can hurt.
Even the all-vocabulary Peak control cost 0.04235 bits more than
keeping the suffix alone. Index found at least one eligible word
in just 2,423 trials and otherwise used Recent.

All six primary bounds passed. The 95% intervals resample whole
exchange pairs of quartets 5,000 times, preserving the four trials on
each bank and their exchanged partners.

| Trigram gain | Estimate | Paired 95% interval |
|---|---:|---:|
| Correct address over chance, points | 67.02 | 66.41 to 67.61 |
| Correct address over Swap, points | 67.27 | 66.14 to 68.40 |
| Bits saved over Recent | 0.14197 | 0.13797 to 0.14615 |
| Bits saved over Random | 0.14037 | 0.13714 to 0.14360 |
| Bits saved over Swap | 0.13913 | 0.13456 to 0.14365 |
| Bits saved over Suffix | 0.08247 | 0.07919 to 0.08587 |

The learned keys are descriptive comparisons. Sign gained 0.92
address points over Trigram (0.15 to 1.65), Float 2.04 (1.32 to
2.77). Sign saved only 0.00048 bits per new ID over Trigram.
A higher address rate offers limited additional value here.

## Why did scoring the observed suffix find every record?

A post hoc check found that the join itself supplied a strong signal.
After each candidate record, ask how probable a specific **already
observed** subword is. An ID costing 2.29 bits after its own record
on average cost 19.58 after unrelated records. A choice between
four such contexts is much easier than guessing the next ID among
10,000 possibilities. With the original forward shape the latter
succeeded only 4,897 times (59.78%).

| Observed IDs priced from the beginning of the query | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 96 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Strict address wins | 7,923 | 8,116 | 8,168 | 8,183 | 8,191 | 8,192 | 8,192 | 8,192 |

We investigated the surprising first-ID result separately.

* Rebuild all 8,192 sequences from the source documents. Joined
  token pieces reconstruct the original UTF-8 bytes exactly, using
  disjoint slices. No adjacent IDs repeated at the join. Removing
  the 38 joins inside probable words (ASCII letters on both sides)
  left 7,885 wins in 8,154 trials.
* Compute one distribution per record in reverse order. Replace all
  31 following input IDs with zeros. Index that distribution by
  each of the four query starts. This reproduced all 32,768 first
  costs exactly. All 146 pairs of queries beginning with the same
  ID had identical costs under each candidate. Independent nested
  loops also reproduced all 196,608 observed costs in 128 quartets.
* Removing all 31 placeholders before the forward changed some
  BF16 scores by up to 0.2925 bits and gave 7,921 wins. An explicit
  FP32 attention implementation with a triangular mask and no
  placeholders gave 7,922. Single-record and batched FP32 checks
  both gave 125/128 with maximum cost difference below 0.00005 bits.
* In FP32, reading the preceding logit gave 3,363 wins. Keeping
  the correct logit and scoring the next ID one position late gave
  3,395. Shuffling observed IDs gave 2,074. Randomly regrouping
  the records gave 7,908 wins with four candidates, 7,085 with
  sixteen and 5,611 with sixty-four. Forming groups of four with
  identical final record IDs gave 5,099 wins in 6,388 eligible
  trials. These changed banks are diagnostics on the same cases.

These checks support a local continuation advantage. Very different
stories and directly adjacent spans make poor evidence about older
memories with intervening events. A paired test can move the record
32 IDs earlier while keeping the observed suffix and targets fixed.

## Cost and reproducibility

The 352 visible IDs take 616 bytes packed at 14 bits or 704 bytes
as uint16, including the protected suffix. The selected 160 IDs take
280 or 320 bytes. Sign adds 192 bytes per bank, Float adds 4,096
in FP16. Both keep the original text. The learned selectors add
6,768,384 tree and 525,312 projection parameters to the 6,764,544
parameter reader. The shared sign projection takes 786,432 bytes
at FP32 and the two centers take 8,192 at FP64.

Across 8,192 trials, generating both keys took 3.87 s for the
records and 10.57 s for the queries. Scanning both took 0.018 s.
Trigram took 2.72 s on CPU. The one-pass suffix forecast for
Index and Peak took 0.89 s, plus 6.38 s for lexical checks and
ranking. Likelihood took 11.43 s for twelve reader passes per
trial, three groups of 32 observed IDs per record. A final selected
Trigram read took 1.12 s across the panel. The RTX 4090 was shared
with another task. This study peaked at 1,290 MiB in samples during
main scoring. Batched times include temporary conversions and
use evaluation caches. They do not establish an online speedup.

Eleven unit tests passed. GPU replay matched the frozen outputs.
An independent CPU check verified source selection, addresses,
reader aggregation, intervals and the decision. The additional
transition audit originally overwrote the prefix-length table in
its diagnostic JSON with the BF16-only entry. Separate field names
retain both and every earlier value reproduced. The closed exam
stayed sealed.

Use a fresh output directory, the [Makefile](Makefile), the open
TinyStories shards, `DATA` pointing to the archived studies and
`CACHE` pointing to the [F257 cache](../00257-subword-corpus/README.md).

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test prepare preflight
```

Check the [gates](../tasks/00330-subword-resume.json) against
`$OUT/setup.json` before scoring.

```sh
make run verify transition
make transition
cmp "$OUT/scores.json" "$OUT/verified.json"
```
