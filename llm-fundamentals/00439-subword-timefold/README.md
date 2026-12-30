# F439 · Can one search key carry a passage and its predecessor?

**Both the single-key and hierarchy tests passed.**
[Plan](../tasks/00427-subword-timefold.md)
· [Gates](../tasks/00427-subword-timefold.json)
· [Index](../dev/timefold_index.py)
· [Study](../dev/subword_timefold.py)
· [Scoring](../dev/timefold_probe.py)
· [Tests](../dev/test_subword_timefold.py)
· [CPU audit](../dev/audit439.py)
· Source `08f3c9c8` · `exp/00439`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00439/001_timefold/verified.json)

**Build the tree from both halves of the passage.** With one stored
key and the same number of comparisons, the reader chose the right
source in **3,212 of 7,680 trials** (41.82%), up from 2,565
(33.40%) with a key from the later half alone. Next-subword
cost fell by **.006754 bits** relative to that baseline, about
0.28% of its cost. Using the sum throughout the hierarchy helped
more than changing only the final ranking.

## Use the same evidence in two places

[F432](../00432-subword-neighbor/README.md) stores one earlier
128-subword passage per record. It computes separate search keys
for its two halves. Call the final 64 subwords the anchor. A
query compares its visible text to the anchor, then can check
the preceding 64 subwords for supporting evidence. Doing both
improved prediction, but required a second key per record.

**The arithmetic works before seeing the query.** For unit
directions a and b from the two halves, and unit query q,
`q · a + q · b = q · (a + b)`. Add the two stored keys in
FP64 after normalization. Keep the sum in FP16. Keep its
magnitude for final ranking. Renormalizing changes the relative
weight of passages where the halves disagree. The hierarchy
still uses unit directions and normalized summaries.

Search a [batched similarity tree](../00426-subword-indexbatch/README.md)
at width 64, scoring 1,022 summaries. Spend 192 further scores as
follows. Break ties by physical address.

* **Wide** compares 192 anchor keys.
* **Back** compares both halves of the first 96 records. These
  first two methods reproduce F432.
* **Fold** uses the same anchor hierarchy as Wide. Rank all
  192 records by their stored sums. Discard the separate keys.
* **Broken** folds the unrelated predecessor from the next
  shuffled storage slot into each key. Keep the anchor hierarchy
  and exact text intact.
* **Regroup** leaves Fold's ranking unchanged given the same
  candidates. Rebuild the hierarchy from the summed keys to
  change which candidates reach the final comparison.

Keep the same 3,840 open TinyStories queries, the same two
24,576-record banks and the same 0- and 32-subword interruptions
as F432. Each story's true source is in only one bank. With
no timing or membership labels, retrieve from the 96 observed
subwords. Price the best two anchors with F258. The winner
contributes all 128 stored IDs to the retrieved view. Mix it
with recent text alone, starting at 75% for an accepted match
or 6.25% for a declined one according to the fixed F386 rule.
Update the mixture after each true answer. Score the next 32
subwords. All models and reader rules remain fixed.

## Retrieval and prediction

Pooled counts per 7,680 source-present trials. Reached counts
the true source among individually scored records, Finalist
among the two priced, and Winner after pricing. The last two
columns measure bits saved per new subword over the Recent cost
of 2.415509. Missing has another 7,680 trials.

| Search | Reached | Finalist | Winner | Present | Missing |
|---|---:|---:|---:|---:|---:|
| Wide | 4,359 | 2,621 | 2,565 | +0.029514 | +0.002296 |
| Back | 3,993 | 2,847 | 2,769 | +0.031568 | +0.002580 |
| Fold | 4,359 | 2,930 | 2,852 | +0.032652 | +0.002557 |
| Broken | 4,359 | 1,277 | 1,267 | +0.014840 | +0.001195 |
| Regroup | 5,284 | 3,293 | 3,212 | +0.036267 | +0.002472 |

Each row below has 3,840 present trials.

| Search | Gap | Reached | Finalist | Winner | Present | Missing |
|---|---:|---:|---:|---:|---:|---:|
| Wide | 0 | 2,193 | 1,325 | 1,325 | +0.031394 | +0.001940 |
| Wide | 32 | 2,166 | 1,296 | 1,240 | +0.027634 | +0.002651 |
| Back | 0 | 2,010 | 1,444 | 1,444 | +0.034305 | +0.002461 |
| Back | 32 | 1,983 | 1,403 | 1,325 | +0.028831 | +0.002699 |
| Fold | 0 | 2,193 | 1,485 | 1,485 | +0.035206 | +0.002212 |
| Fold | 32 | 2,166 | 1,445 | 1,367 | +0.030098 | +0.002902 |
| Broken | 0 | 2,193 | 640 | 640 | +0.015431 | +0.001175 |
| Broken | 32 | 2,166 | 637 | 627 | +0.014250 | +0.001216 |
| Regroup | 0 | 2,652 | 1,649 | 1,649 | +0.038293 | +0.002365 |
| Regroup | 32 | 2,632 | 1,644 | 1,563 | +0.034241 | +0.002579 |

## Paired comparisons

Difference in savings. Positive favors the first method.
Intervals use 5,000 paired resamples of stories, seed 4391,
keeping both gaps and both banks together.

| Difference | Present [95% interval] | Missing [95% interval] |
|---|---:|---:|
| Fold − Back | +0.001084 [+0.000577, +0.001601] | -0.000024 [-0.000313, +0.000244] |
| Fold − Broken | +0.017812 [+0.015808, +0.019865] | +0.001362 [+0.000741, +0.001983] |
| Fold − Recent | +0.032652 [+0.030375, +0.034996] | +0.002557 [+0.001909, +0.003213] |
| Fold − Wide | +0.003139 [+0.001820, +0.004504] | +0.000261 [-0.000274, +0.000793] |
| Regroup − Back | +0.004699 [+0.003237, +0.006099] | -0.000109 [-0.000555, +0.000332] |
| Regroup − Fold | +0.003615 [+0.002194, +0.004968] | -0.000085 [-0.000471, +0.000325] |
| Regroup − Recent | +0.036267 [+0.033867, +0.038717] | +0.002472 [+0.001843, +0.003137] |
| Regroup − Wide | +0.006754 [+0.005033, +0.008496] | +0.000176 [-0.000404, +0.000755] |

Finalist coverage differences in percentage points. Each count
cell gives added / lost **individual** finalists or winners with
the source present for the specified gap.

| Difference | Gap | Finalist change [95% interval] | Finalists added / lost | Winners added / lost |
|---|---:|---:|---:|---:|
| Fold − Wide | 0 | +4.17 [+3.10, +5.29] | 337 / 177 | 337 / 177 |
| Fold − Wide | 32 | +3.88 [+2.73, +5.05] | 338 / 189 | 329 / 202 |
| Fold − Back | 0 | +1.07 [+0.65, +1.51] | 55 / 14 | 55 / 14 |
| Fold − Back | 32 | +1.09 [+0.62, +1.56] | 65 / 23 | 66 / 24 |
| Fold − Broken | 0 | +22.01 [+20.55, +23.46] | 926 / 81 | 926 / 81 |
| Fold − Broken | 32 | +21.04 [+19.61, +22.50] | 898 / 90 | 851 / 111 |
| Regroup − Fold | 0 | +4.27 [+3.02, +5.44] | 370 / 206 | 370 / 206 |
| Regroup − Fold | 32 | +5.18 [+4.01, +6.41] | 390 / 191 | 388 / 192 |
| Regroup − Back | 0 | +5.34 [+4.06, +6.54] | 409 / 204 | 409 / 204 |
| Regroup − Back | 32 | +6.28 [+5.03, +7.53] | 435 / 194 | 432 / 194 |

Fold needed .001 bits or more over Wide with a positive lower
bound, a positive lower bound over Broken, and more than −.001
against Back including the lower bound. Regroup needed .001
over Fold with a positive lower bound. Each needed to preserve
finalist coverage within one point at **both gaps** including
the lower bounds, against Back and Fold respectively. Missing
savings and differences against the registered references had
to clear −.001 including lower bounds.

Both tests passed. Fold used the same 192 candidate records
as Wide and brought 309 additional true records into the two
finalist slots, net. Under exactly the same ranking rule, changing
the hierarchy then brought the source into reach 925 more times
net and added another 363 true finalists. This did displace
some previously correct records. Regroup added 760 true finalists
and lost 397 compared with Fold.

Of the 4,468 remaining incorrect selections by Regroup, 2,396
sources were outside the scored records, 1,991 reached scoring
but missed both finalist slots, and only 81 were finalists that
lost the price comparison. The corrected F432 reference saved
about .1117 bits per subword with the address supplied. Regroup
recovers about 32% of that benefit.

Rounding the sums to FP16 changed the ordered pair of finalists
on 23 of 15,360 Fold trials and 27 Regroup trials,
compared with two full comparisons on the same
visited records. This diagnostic does not test whether rounding
also affected the Regroup layout.

## Costs and scope

Every deployed method scores 1,214 vectors and spends 1,302
reader positions per query. That includes 920 positions for
two prices and their reference costs and 255 and 127 positions
for the two views.

| Stored per bank | Wide, Fold, Broken, Regroup | Back |
|---|---:|---:|
| Exact 16-bit text | 6,291,456 | 6,291,456 |
| FP16 passage vectors | 6,291,456 | 12,582,912 |
| FP16 node summaries | 4,193,792 | 4,193,792 |
| 32-bit addresses | 98,304 | 98,304 |
| Total bytes | 16,875,008 | 23,166,464 |

Fold removes 27.16% of Back's stored bytes. It still computes
both half keys. During construction these occupy another
12 MiB per bank before disposal. The sum uses 256-record
slabs, each FP64 half occupying 256 KiB. The common tree
builder also needs working memory. Totals above exclude all
temporary arrays, shared models and audit archives. The benchmark
keeps multiple variants in memory but Fold and Regroup search
only their designated arrays.

Observed CPU and shared RTX 4090 wall seconds for four bank
builds and 15,360 trials. Charge encoding, layout, addition and
query work where used. Views include packing and mixing. Exclude
input checks, offline exact-rank audits, analysis and disk I/O.
Shared use and fixed execution order preclude speed claims.

| Method | Build | Search | Price | Views | Total |
|---|---:|---:|---:|---:|---:|
| Wide | 0.793 | 5.985 | 17.835 | 4.421 | 29.033 |
| Back | 0.962 | 5.684 | 17.647 | 4.421 | 28.714 |
| Fold | 1.135 | 5.194 | 17.892 | 4.427 | 28.648 |
| Broken | 1.137 | 5.208 | 17.772 | 4.420 | 28.537 |
| Regroup | 1.038 | 5.180 | 17.869 | 4.430 | 28.518 |

These are the same open stories and fixed banks that motivated
the comparison. They leave longer gaps, fresh stories and
changes to the key model untested. A gain on missing trials can
reflect useful text from other stories.

The next test should repeat the comparison on different stories.
Keep the same fixed sums, separate true retrieval from prediction,
and require both present improvement and a missing-source guard.
Then check longer interruptions and whether the advantage survives
changing key precision.

## Reproduce

Use [the Makefile](Makefile) with the **corrected** F432
outputs and verified dependencies in `DATA`. Set a fresh
`OUT`. Run `make test preflight`, then `make run verify`
after checking the gates. GPU 1 uses PCI bus order. No training
or closed exam access.

Four tests passed, including ties, misaligned keys and a
constructed case where normalization reversed the desired order.
The supplied-address reference matched the recorded versions
with both gaps removed. Repeating the F432 pilot confirmed the
.02-bit separation from recent and wrong-source controls at
both gaps. Later target changes left first predictions unchanged.
Opening all branches reproduced exhaustive rankings under both
hierarchies. Both baseline paths matched every saved choice and
per-token cost. A separate process regenerated the arrays. The
CPU audit reconstructed both layouts, exact and rounded ranks,
prices, mixture updates, byte counts, paired intervals and
decisions.
