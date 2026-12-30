# F389 · Frozen retrieval at unannounced distances in a rolling bank

**Success** · [Plan](../tasks/00377-subword-streambank.md)
· [Schedule](../dev/streambank_plan.py)
· [Scoring](../dev/streambank_probe.py)
· [Study](../dev/subword_streambank.py)
· [Tests](../dev/test_subword_streambank.py)
· [CPU check](../dev/audit389.py)
· Sources `5a3bcfdb`, `ebab872e`, `cd51ebe7` · `exp/00389`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00389/001_streambank/verified.json)

**A reader checking two passages helped at all three hidden
distances.** A policy trained with 96 missing subwords saved
0.01954 bits per new subword when the passages were adjacent,
0.01402 at gap 32 and 0.01353 at gap 96. It still helped when
6,144 to 10,653 other records had arrived since the write.

Two limitations emerged. First, the earlier **85% retention**
result relative to checking four records did not transfer to
adjacent text. Two retained 83.31% there. Second, rebuilding
the index for every wave took much longer than answering the
questions. Index maintenance matters to any practical use.

## The registered test

At **each gap**, Two needed to save at least 0.010 bits per new
subword when the source was available, with a positive lower
bound. With the source absent, extra cost over recent text alone
had to stay below 0.005 bits including the upper bound. All three
passed, although opening an unrelated record still caused a
small average loss.

| Gap | Present savings | Paired 95% interval | Missing extra cost | Paired 95% interval |
|---:|---:|---:|---:|---:|
| 0 | +0.019539 | +0.017196 to +0.021860 | +0.001512 | +0.000733 to +0.002285 |
| 32 | +0.014016 | +0.012116 to +0.016006 | +0.001444 | +0.000760 to +0.002162 |
| 96 | +0.013529 | +0.011382 to +0.015738 | +0.000980 | +0.000324 to +0.001647 |

The 5,000 paired bootstrap draws use seed 3893. The sampling unit
is one of 3,840 stories. Each draw keeps all three distances
and both bank trials of each story together. Banks, fitted rules
and the write schedule remain fixed. All further contrasts are
descriptive with unadjusted intervals.

## Three hidden distances, six writing waves

Reuse [F386](../00386-subword-confirm/README.md)'s 3,840 open
stories. Within each 288-subword window, the query is always
the same 96 observed IDs and the targets are always the same
following 32. The only retained record from that story has
64 subwords.

| Gap | Stored positions | Positions absent between record and query | Query | Targets |
|---|---|---|---|---|
| 0 | 97–160 | None | 161–256 | 257–288 |
| 32 | 65–128 | 129–160 | 161–256 | 257–288 |
| 96 | 1–64 | 65–160 | 161–256 | 257–288 |

At gap zero the record is adjacent to the query in the
original story. Thousands of unrelated records can still have
arrived in memory since the write. Missing text within a story
and elapsed writes in the bank are different variables.

Start two 24,576-record banks with the same unrelated stories.
Append only to the newest end, evicting the oldest records.
In each of four waves, each bank receives 480 older passages
plus 3,072 new distractors in random order. The distractors
are common to both banks. The active stories differ. The last
two waves add 3,072 shared distractors each and no active stories.
The 43,008 distractors come from F376 and F386's open report
panels.

Each query is asked on both banks after its writing wave or two
waves later, in equal proportions. Its record is available in
one bank and absent in the other. Within each bank, query order
is shuffled independently at each wave. No query or prediction
is written back. The subjects of the questions are known to the
scorer only.

* Randomly balance source bank, writing wave, delay and gap.
  Equal numbers of questions from all three gaps occur in every
  report wave. No gap is announced to either search or reader.
* Reset to the same initial bank twice and rotate each story's
  gap through all three values. The query, order of events and
  address of each story stay fixed. **Each run sees one version
  per story.** The other two offsets cannot compete for selection.
* Rebuild both indexes using only the current live records at
  each wave. Store all choices before computing any continuation
  costs. Keep the same frozen models in evaluation mode with no
  state transferred between queries or replays.

## One decision rule across distances

The [F386 rules](../00386-subword-confirm/README.md#calibrate-away-from-these-stories)
keep their original coefficients and refusal thresholds from
[F360](../00360-subword-longrecall/README.md)'s gap-96 trials.
There is no fitting here.

* **Two** and **Four** use the [F370](../00370-subword-offset/README.md)
  Random model trained at gap 96. Search its balanced tree,
  keeping at most 64 branches at each level.
* **Rare2** and **Rare4** use literal subwords and adjacent
  pairs containing letters. For the 16 least frequent matching
  keys, inspect the first 15 posting entries per key at most.
  Score the resulting candidates by inverse document frequency
  of all shared keys. The oldest matching addresses come first
  in these lists because the live bank is chronological.
* Each search returns four records. Price only the first two
  or all four with the frozen [F258 reader](../00258-subword-dense/README.md).
  The winner minimizes the cost of predicting the observed
  query. Choose the earlier rank for ties. Accept based on the
  winner's savings on the final 64 query IDs over their recent
  prefix and its lead over the runner-up on all 96.
* **Joint4** and **Initial4** keep Four's winner. Add the winner's
  cosine similarity and margin over the best remaining similarity
  to the refusal rule. Use trained and untrained keys, respectively.

Acceptance places the winner immediately before the query.
Refusal keeps just the query, called **Suffix**. Costs are bits
per new subword, revealing earlier true targets at prediction
time. **Located** prepends the known true record. **Full** sees
all 256 preceding subwords, including any hidden text.

## How much of the opportunity survived?

Suffix cost 2.415509 bits per new subword. Full cost 2.289934.
For each gap compare Two's savings against the savings from
being handed the right passage, or against checking four records
on the same learned shortlist.

| Gap | Located cost | Two vs Located | Two vs Four | Two savings minus 85% of Four | Paired 95% interval |
|---:|---:|---:|---:|---:|---:|
| 0 | 2.338625 | 25.41% | 83.31% | −0.000397 | −0.001578 to +0.000740 |
| 32 | 2.344390 | 19.71% | 92.14% | +0.001086 | +0.000065 to +0.002148 |
| 96 | 2.336304 | 17.08% | 96.11% | +0.001564 | +0.000455 to +0.002706 |

Two used 41.87%, 41.91% and 41.92% fewer logical reader positions
than Four at the three gaps. At zero gap Four opened 229 more
correct passages than Two. The net increase fell to 69 at gap 32
and 30 at gap 96. The zero-gap point missed the retention floor,
with the interval spanning both sides.

### Retrieval, selection and refusal

Each row covers 3,840 source-present and 3,840 missing trials.
Found counts correct records among the two or four priced.
Won counts correct winners before refusal. Right and Wrong count
opened passages on present trials. Missing counts openings in
the other bank. Positive Extra means a cost increase. Forced
shows present savings if the winner is always used.

| Method | Gap | Found | Won | Right | Wrong | Missing | Saved | Extra | Forced |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Two | 0 | 1,360 | 1,360 | 1,241 | 115 | 208 | +0.019539 | +0.001512 | −0.011144 |
| Two | 32 | 1,317 | 1,267 | 893 | 104 | 186 | +0.014016 | +0.001444 | −0.013388 |
| Two | 96 | 1,331 | 1,239 | 768 | 130 | 179 | +0.013529 | +0.000980 | −0.012383 |
| Four | 0 | 1,565 | 1,565 | 1,470 | 94 | 201 | +0.023454 | +0.001107 | −0.000911 |
| Four | 32 | 1,537 | 1,428 | 962 | 107 | 190 | +0.015212 | +0.001428 | −0.005189 |
| Four | 96 | 1,538 | 1,327 | 798 | 114 | 189 | +0.014076 | +0.000656 | −0.004997 |
| Rare2 | 0 | 1,278 | 1,278 | 1,157 | 95 | 170 | +0.019374 | +0.001696 | −0.014402 |
| Rare2 | 32 | 1,111 | 1,082 | 757 | 107 | 155 | +0.011335 | +0.001474 | −0.020162 |
| Rare2 | 96 | 858 | 826 | 559 | 128 | 143 | +0.010057 | +0.000862 | −0.025535 |
| Rare4 | 0 | 1,522 | 1,521 | 1,417 | 76 | 135 | +0.023545 | +0.001053 | −0.004541 |
| Rare4 | 32 | 1,343 | 1,268 | 832 | 103 | 138 | +0.013031 | +0.001063 | −0.011828 |
| Rare4 | 96 | 1,081 | 968 | 620 | 113 | 133 | +0.011437 | +0.000585 | −0.016822 |

At zero gap the correct record won every time it appeared
on the learned shortlist. The reader can score a direct
continuation. No subword position overlaps between the record
and query. At gap 96 Two lost 92 candidates during pricing
and another 471 at refusal.

Similar coverage counts do not mean finding the same records.
Two found 1,360 sources at gap 0 and 1,331 at gap 96. Only
650 stories were common to those two sets and just 452 were
found at all three gaps. Only 201 stories had a correct passage
accepted at every gap.

## When did learned search beat literal lookup?

The two-check tree gained only 0.00016 bits over Rare2 at
gap zero. At 32 and 96 its advantage was larger, with positive
lower bounds. The four-check comparison had a positive lower
bound at gap 96 only.

| Comparison | Gap | Coverage gain in points | Paired 95% interval | Present bits saved | Paired 95% interval |
|---|---:|---:|---:|---:|---:|
| Two vs Rare2 | 0 | +2.14 | +0.31 to +4.01 | +0.000164 | −0.002469 to +0.002785 |
| Two vs Rare2 | 32 | +5.36 | +3.52 to +7.24 | +0.002681 | +0.000464 to +0.004852 |
| Two vs Rare2 | 96 | +12.32 | +10.52 to +14.11 | +0.003472 | +0.001223 to +0.005671 |
| Four vs Rare4 | 0 | +1.12 | −0.73 to +3.12 | −0.000091 | −0.002919 to +0.002615 |
| Four vs Rare4 | 32 | +5.05 | +3.20 to +6.98 | +0.002181 | −0.000085 to +0.004324 |
| Four vs Rare4 | 96 | +11.90 | +10.03 to +13.72 | +0.002639 | +0.000507 to +0.004909 |

At gap 96 on F386's static banks the savings over Rare2 were
0.00213 with the interval including zero. We reuse those queries
and change their neighbors, address order and timing. These are
two measurements on the same stories. Capping the posting lists
in chronological order favors older records on common literal
matches. This design does not isolate the effect of that bias.

### What changed with intervening writes?

Each delay group has 1,920 different stories. In the first,
10–3,548 records arrived since the source, including later writes
in the same wave. In the delayed group the range was 6,144–10,653.
A shortcut taking the newest two or four records never found the
source. The table uses the same frozen decisions at both delays.

| Gap | Method | Found now | Found later | Saved now | Saved later | Extra now | Extra later |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | Two | 681 | 679 | +0.019914 | +0.019163 | +0.001310 | +0.001713 |
| 0 | Rare2 | 656 | 622 | +0.021559 | +0.017189 | +0.001749 | +0.001643 |
| 32 | Two | 658 | 659 | +0.014241 | +0.013791 | +0.000741 | +0.002146 |
| 32 | Rare2 | 569 | 542 | +0.012591 | +0.010079 | +0.001570 | +0.001378 |
| 96 | Two | 651 | 680 | +0.014051 | +0.013007 | +0.001083 | +0.000877 |
| 96 | Rare2 | 453 | 405 | +0.010715 | +0.009399 | +0.001415 | +0.000310 |

The two groups are randomized, but they have different stories.
The study only asks questions while the true record is still live.
It cannot establish recall after eviction.

### Do trained keys also improve refusal?

At gap zero Joint4 reduced missing harm relative to Four by
0.000876 bits but saved 0.001674 fewer bits when the correct
record was available. It accepted 1,391 correct winners compared
with Four's 1,470. At the longer gaps, the intervals for both
changes include zero. The advantage over Initial4 on missing
cases in F386 did not clearly recur here.

| Joint4 vs | Gap | Present gain | Paired 95% interval | Change in missing cost | Paired 95% interval |
|---|---:|---:|---:|---:|---:|
| Four | 0 | −0.001674 | −0.002610 to −0.000801 | −0.000876 | −0.001535 to −0.000214 |
| Four | 32 | −0.000525 | −0.001673 to +0.000641 | −0.000553 | −0.001247 to +0.000125 |
| Four | 96 | −0.000276 | −0.001529 to +0.000975 | −0.000342 | −0.000981 to +0.000277 |
| Initial4 | 0 | −0.000717 | −0.001561 to +0.000075 | −0.000027 | −0.000468 to +0.000448 |
| Initial4 | 32 | +0.000048 | −0.000896 to +0.001023 | −0.000014 | −0.000522 to +0.000498 |
| Initial4 | 96 | −0.001036 | −0.002224 to +0.000090 | −0.000083 | −0.000611 to +0.000452 |

## Cost of keeping the memory current

There were 18 waves across the three isolated replays. Each
wave rebuilt both banks for each search method. Each tree query
compared 1,022 branch summaries and 192 records. Rare consulted
80.49 posting entries on average, at most 228 of its 240 allowed.
It scored 72.49 distinct records on average and at most 220.
No shortlist needed extra arbitrary addresses.

Each tree index needs 10,583,552 packed bytes above the original
passages. Rare ranged from 5,534,720 to 5,568,060 bytes before
lookup overhead. Its optional row cache added 9,627,228 to
9,648,976 bytes in packed form. See [F386's accounting](../00386-subword-confirm/README.md#search-budget-and-storage).
The study retained the per-wave traces for verification. Only
one current index per bank is needed for search.

### Reader work

Totals cover 23,040 trials. Before the final read, two checks
cost 920 positions and four cost 1,682. This includes the
prefix reference. The final read costs 191 for an accepted
candidate and 127 for Suffix. Physical totals include padding
accepted and declined groups separately in each wave to batches
of 32.

| Method | Opens | Logical positions | Physical positions |
|---|---:|---:|---:|
| Two | 3,824 | 24,367,616 | 24,456,160 |
| Four | 4,125 | 41,943,360 | 42,033,120 |
| Rare2 | 3,271 | 24,332,224 | 24,421,344 |
| Rare4 | 3,567 | 41,907,648 | 41,998,272 |

Joint4 and Initial4 replayed the recorded outcomes. Their
logical position counts would be 41,918,528 and 41,937,408.

### Elapsed seconds

Each row charges one search per trial and all 36 index
rebuilds for that method. Ready includes query encoding, search,
pricing, reference, refusal, fetching, packing and the physical
conditional read. Total adds key encoding and construction plus
0.053 seconds to assemble the live records. Concurrent work on
the CPU and RTX 4090 can affect these batched measurements.

| Method | Build | Query | Search | Price | Reference | Decide | Read | Ready | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Two | 104.405 | 0.078 | 9.191 | 20.309 | 6.764 | 0.015 | 3.485 | 39.859 | 144.317 |
| Four | 104.405 | 0.078 | 9.191 | 40.279 | 6.748 | 0.021 | 3.472 | 59.808 | 164.266 |
| Rare2 | 91.155 | — | 19.199 | 20.200 | 6.745 | 0.015 | 3.444 | 49.617 | 140.825 |
| Rare4 | 91.155 | — | 19.199 | 40.230 | 6.758 | 0.021 | 3.455 | 69.682 | 160.890 |

Two cut reader positions by 41.90% versus Four. Including
search on ready indexes it took 33.35% less elapsed time.
**Charging the rebuilds cut that advantage to 12.14%.**
Rare2 then took 3.49 fewer seconds than Two.

Outside these totals, each forced read control took 3.37–3.43
seconds and the three references took 10.31 seconds together.
The original untrained key controls needed 0.901 seconds for
records and 0.063 for queries. Joint4 and Initial4 decisions
added 0.056 and 0.066 seconds. Main scoring took 431.7 seconds.
This measures periodic reconstruction of static indexes. It
cannot forecast the speed of incremental updates.

## Next steps

First check whether [F392](../00392-subword-donor/README.md)'s
two-view predictions improve the tradeoff across these hidden
distances. Keep these winners and decisions fixed. A separate
systems question is whether a small recent buffer and occasional
tree maintenance can preserve search quality while avoiding
the cost of rebuilding after each wave.

## Qualification and reproduction

This is a test of transfer using open material already studied.
The archived F376 and F386 source audits rechecked 54,016
distinct canonical documents, including offsets, boundaries and
exact F257 training exclusions. Selected distractors and all
active offsets had unique complete 64-ID sequences. Shorter
phrases can recur. Separate pilots used 256 active stories and
480 distractors in two 384-record banks.

Full saved 0.12685 bits relative to Suffix in the pilot. Located
saved 0.07436, 0.06972 and 0.07881 bits for gaps 0, 32 and 96.
All exceeded the required 0.02.

Two checks required attention before admission.

* In the [first replay](/home/user/data/research/llm-fundamentals/exp_00389/preflight-small.log),
  using 64 queries changed four similarity inputs by at most
  0.000000132. Two coordinates of the learned query keys
  differed from the original 512-row projection batches.
  Keeping the projection batch shape fixed by padding the last
  batch with copies of a current row recovered the exact keys.
  Padding rows never enter the search. Replaying the first 256
  queries per bank reproduced F386 rankings, decisions and costs
  for all six methods.
* A synthetic test found that the independent audit needed to
  compare nested search counters one wave at a time. We fixed
  the comparison and repeated the full qualification before
  admission. No threshold, input or policy changed.

All 62 tests passed. Checks covered chronological writes,
evictions, shuffled query order, isolated rotations, pairing,
exact self-matches, displaced queries, all-branch recovery,
per-candidate prices, causality and cost accounting. Physical
conditional reads agreed with replaying the choices against
Suffix and forced reads. Repetition matched every saved value.
An independent CPU audit reconstructed the schedule and all
live records, recomputed keys and rankings, checked visited
paths, counted decisions, positions and effects and reproduced
the intervals. The closed exam stayed sealed.

Use the [Makefile](Makefile) here with `DATA` pointing to the
fundamentals archives through F386 and `CACHE` to the F257 cache.
Keep the pinned open story source and use the original RTX 4090
in PCI bus order.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

Check the [gates](../tasks/00377-subword-streambank.json) against
`$OUT/setup.json` before continuing.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Verification includes the CPU audit. For the archived
[tables](/home/user/data/research/llm-fundamentals/exp_00389/recount.log)
and [paired counts](/home/user/data/research/llm-fundamentals/exp_00389/pairs.log)
export `t` pointing to the directory containing `001_streambank`
and `py` pointing to the study interpreter. Run
`bash "$t/recount.log"` and `bash "$t/pairs.log"`.
