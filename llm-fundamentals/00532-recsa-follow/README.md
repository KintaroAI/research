# F532 · Following an event reached more clues but rarely picked them

**Event and Time both missed.** [Plan](../tasks/00520-recsa-follow.md) ·
[Checks](../tasks/00520-recsa-follow.json) ·
[Lookup](../dev/recsa_links.py) · [Runner](../dev/recsa_follow.py) ·
[Tests](../dev/test_recsa_follow.py) · [CPU audit](../dev/audit532.py) ·
[Verified results](/home/user/data/research/llm-fundamentals/exp_00532/001_follow/verified.json)
· Source `6e963b57` · Tag `exp/00532`

**The first search reached the clue in 233 of 384 stories and
selected it in 141. Following distinctive words from the best
matches raised reach to 312 but selected the right clue only 150
times.** Looking for distinctive words from the question directly
gave 156. Even choosing the extra candidates at random gave 153.

## One budget, nine ways to use it

Use [F528](../00528-recsa-openings/README.md)'s 192 pairs of early
and later introductions in 16K contexts. Retrieve by cosine with
[F520](../00520-recsa-mining/README.md)'s frozen Hard locator.
A hit is any mention in the aligned group of eight containing the
earlier name. The masked search inputs agree across both edits.
When choosing among scored leaves, divide cosine by .07 and add
[F526](../00526-recsa-keyprior/README.md)'s stored passage score.

| Lookup | Distinct leaves | Reached | Top eight | First | Early | Later | Raw first |
|---|---:|---:|---:|---:|---:|---:|---:|
| Half | 9,656 | 233 | 222 | 141 | 91 | 50 | 124 |
| Wide | 25,843 | 302 | 271 | 151 | 99 | 52 | 135 |
| Parallel | 17,686 | 276 | 257 | 150 | 95 | 55 | 130 |
| Time | 63,416 | 309 | 267 | 140 | 91 | 49 | 126 |
| Shift | 63,416 | 262 | 243 | 146 | 96 | 50 | 129 |
| Event | 63,416 | 312 | 274 | 150 | 98 | 52 | 131 |
| Query | 63,416 | 319 | 280 | 156 | 103 | 53 | 133 |
| Broken | 63,416 | 267 | 242 | 147 | 96 | 51 | 127 |
| Random | 63,416 | 285 | 256 | 153 | 100 | 53 | 134 |

Distinct leaves are totals across all 384 banks. Raw first removes
the stored passage score only at final selection. Wide spends
280 vector scores on one content tree, Parallel spends 140 on that
tree and 140 on a shuffled one. Both use [F519](../00519-recsa-diversity/README.md)'s
beam and revisit rejected parents until the budget runs out.
Half stops after the 140-score content search. Each remaining
method keeps Half's candidates and scores 140 distinct additional
leaves, so a larger fraction of comparisons goes to actual records.

Time expands around the best eight hits, one step before and after
each in turn. Event looks up their rarest subwords in lists of other
mentions sharing those words. Query starts from the visible question
instead. Shift and Broken displace the seeds by half a bank. Random
uses a fixed permutation, also used to complete a short posting list.
Only the proposal stage changes. Every decision uses the real query.

## Changes against controls

Event gained 24 correct first choices and lost 15 versus Half.
Time gained 14 and lost 15. The two planned tests required a
net gain of 12 with a positive lower bound against each control.
Intervals use 5,000 paired draws of matched sets, seed 5321.

| Change in first choices | Wide | Parallel | Direct question | Displaced seeds |
|---|---:|---:|---:|---:|
| Event | −1 [−10, 8] | 0 [−9, 10] | −6 [−15, 3] | +3 [−9, 15] |
| Time | −11 [−21, −2] | −10 [−20, 1] | — | −6 [−17, 5] |

These stories require finding a name once. There may be no reason
to take two steps. A stronger test would separate a clue about an
event and the missing identity into two linked passages. Nothing
here measures the quality of a drafted continuation or the actual
reader.

## Work outside the vector budget

Every full method spent 107,520 comparisons against 244,954 in
a complete scan. The content tree stored 636,890 rows across
the banks, about 622 MiB of FP64 vectors in total, plus links and
orders. Parallel builds a second tree. Lexical lookup scanned
48 masked positions at each mention to construct lists. Keeping
only subwords appearing at 2–32 mentions left 382,296 lists with
2,734,521 entries, about 10.43 MiB as packed 32-bit row IDs plus
offsets and keys. Python storage is larger.

Event visited 83,310 entries and filled 24,656 of 53,760 additional
positions randomly. Query visited 33,760 and filled 26,320.
Time examined 135,594 local positions. Building a permutation
for the fallback is linear in bank size. Equal vector scores
cannot establish equal latency or streaming cost.

Run `make test preflight` then `make run verify` after admission
with F441 and F528 present, using a fresh OUT. The two-edit views,
original beam choices, full corrected winners, planted link and
cost checks passed. Fresh replay and a separate CPU reconstruction
of every tree walk, word and time lookup, ranking, resample and
verdict passed. Both development suites passed.
