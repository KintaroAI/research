# F00046 · Can recent errors resolve conflicting endings?

**Complete · 2026-12-27** · [Plan](../tasks/00033-endings-in-context.md) · [Code](../dev/endings_in_context.py) · [Makefile](Makefile)

**Keep the cheaper memory for now.** On long visits, two frozen neural
snapshots recovered 91.77% and 91.78% of the extra loss on conflicting
Shakespeare endings. But replacing the old snapshot with counts saved
243 MiB and cost only 0.00132 and 0.00073 bits per character overall.
On short visits the cheaper system won outright.

[Inspect individual predictions](/home/user/data/research/llm-fundamentals/exp_00046/comparison.html) · [Results](/home/user/data/research/llm-fundamentals/exp_00046/summary.json) · [Independent checks](/home/user/data/research/llm-fundamentals/exp_00046/audit.json)

## What each predictor knows

Use [F00042](../00042-small-networks/README.md)'s seed 2742 bank of 20,000
independent networks. Each reads eight characters. The final four determine
which network predicts. **S4** is the bank after four passes on Shakespeare
(S). **G4** is its state after four further passes on GPT-4 TinyStories (G).
**Counts** pools the same eight passes, counting answers after each
four-character ending with 0.1 added per possible answer.

**Static** mixes the two neural distributions equally. **Pair** instead
adjusts the weights using previous prediction errors. **Hybrid** substitutes
Counts for S4 and uses its own past errors. Each adaptive mixture starts with
equal weights. It scores the next character before updating its belief about
G4 from the two probabilities assigned to the observed answer. The
[F00025 filter](../dev/two_paths.py) allows a 1/256 chance of changing branches
before each next prediction. Everything except these beliefs stays frozen.

Pair and Static read two networks per target. Hybrid reads one network and one
count row. Each bank occupies 299.91 MiB, the shared dispatch array 4.05 MiB
and Counts including row totals 56.76 MiB. That gives 603.88 MiB for Pair and
360.73 MiB for Hybrid in prediction arrays. These are storage requirements,
excluding temporary tensors. The three individual baselines read one network
or one count row.

## Whole streams

Use the [F00033](../00033-matched-writing/README.md) normalized open probes.
Each source contributes 65,536 letters and spaces in shuffled 128-character
blocks. Visits take variable lengths around 512 or 64 characters. Neighboring
visits may use different passages from the same source. Mirroring which source
goes first reuses the same texts. This changes the test order only.

Use the first eight characters once as context. Score every remaining character
with its actual preceding eight across all boundaries. No resets, updates,
labels or boundary hints. Each row covers 131,064 targets. Lower bits per
character are better. Positive savings favor Pair.

| Scale, first | S4 | G4 | Counts | Static | Hybrid | Pair | Pair savings vs Hybrid |
|---|---:|---:|---:|---:|---:|---:|---:|
| 512, S | 2.75007 | 2.53207 | 2.28817 | 2.25506 | 2.17925 | 2.17793 | +0.00132 |
| 512, G | 2.75298 | 2.53658 | 2.29048 | 2.25794 | 2.18199 | 2.18126 | +0.00073 |
| 64, S | 2.95092 | 2.84228 | 2.48656 | 2.48674 | 2.41058 | 2.45541 | −0.04483 |
| 64, G | 2.94686 | 2.84572 | 2.48889 | 2.48509 | 2.41233 | 2.45331 | −0.04097 |

Pair improved over G4 in both long orders so the short tests ran. It beat
Static by 0.07714 and 0.07667 on long visits. Its advantage over Hybrid
missed the required 0.02 in both orders. Pair helped on Shakespeare and
hurt on stories relative to Hybrid.

| Scale, first | S Pair | S Hybrid | G Pair | G Hybrid |
|---|---:|---:|---:|---:|
| 512, S | 2.6401 | 2.6937 | 1.7158 | 1.6649 |
| 512, G | 2.6441 | 2.6961 | 1.7184 | 1.6678 |
| 64, S | 2.8784 | 2.8892 | 2.0325 | 1.9320 |
| 64, G | 2.8757 | 2.8938 | 2.0309 | 1.9308 |

## Which endings improved?

For this analysis only, keep Shakespeare windows whose eight inputs and
answer stay inside one visit and one 128-character block. Sort them after
prediction by what G training contained. The table shows the long stream
starting on S. The viewer has all four breakdowns.

| Overlap with story training | Positions | S4 | G4 | Counts | Static | Hybrid | Pair |
|---|---:|---:|---:|---:|---:|---:|---:|
| No updates to this network | 3,833 | 3.6078 | 3.6078 | 3.3322 | 3.6078 | 3.2029 | 3.6078 |
| Same network only | 3,326 | 3.2106 | 3.3533 | 2.8045 | 3.2045 | 2.8361 | 3.2105 |
| Same four, different eight | 36,907 | 2.4185 | 3.0890 | 2.5594 | 2.4146 | 2.5494 | 2.3997 |
| Same eight, answer absent | 6,346 | 3.6718 | 5.9605 | 3.8964 | 3.9948 | 4.0585 | 3.8602 |
| Same eight, answer seen | 9,982 | 1.3813 | 1.1898 | 1.4096 | 1.1821 | 1.3234 | 1.2555 |

On conflicts, divide the loss saved against G4 by the loss G4 added over S4
on those same positions. Pair recovered 91.77% and 91.78% in the long
streams (6,346 and 6,359 conflicts), exceeding the 50% goal twice. Short
visits gave 91.30% and 90.98%. These percentages describe the reduction in
average log loss. Static alone recovered 85.89% and 85.83% on long
visits, and Counts alone recovered 90.19% and 90.32%. Only part of the
improvement can be attributed to temporal weighting. On compatible endings
Pair cost 0.0657 and 0.0667 against G4 in the long streams. Frequency and
difficulty can differ across groups.

## Why does the overall result differ?

The first eight predictions after a source switch were expensive. The same
problem appeared when two visits came from the same source. Each entry below
gives Pair / Hybrid. Later includes positions at least eight characters after
the latest actual source change. The same-source check is separate.

| Scale, first | First eight after change | Later | First eight after same-source splice |
|---|---:|---:|---:|
| 512, S | 4.4246 / 4.0537 | 2.1569 / 2.1609 | 4.4038 / 4.1991 |
| 512, G | 4.7840 / 4.3747 | 2.1631 / 2.1676 | 4.5363 / 4.2495 |
| 64, S | 4.6292 / 4.2386 | 2.3112 / 2.2891 | 4.5601 / 4.1809 |
| 64, G | 4.5965 / 4.2043 | 2.3130 / 2.2953 | 4.5141 / 4.2065 |

**Post-hoc check across both texts.** On intact windows Pair saved
0.02990 and 0.02983 in long streams. The 10,208 windows crossing a visit
or shuffled-block boundary (7.79%) cost it 0.33708 and 0.34376 apiece.
The two effects almost canceled. Short streams contained 23,602 such
windows (18.01%). Pair saved 0.02960 and 0.02879 on intact windows and
lost 0.38371 and 0.35862 on the rest. All windows remain in the decision.

Counts uses a shorter history and pools both texts. Either property could
help at artificial joins. A useful control would preserve text order inside
each source while keeping real source changes. One training seed and
rearrangements of the same open probes limit generalization. This experiment
shows access to knowledge saved at a known checkpoint. It leaves open how
to discover when to save it.

## Reproduction

Run `make test run verify page` here using the F00042 archive at `BASE`
and an output directory at `OUT`. Both default to the data folder. CPU only.
All 25 tests passed. The six pure-probe means matched F00042 within
0.000000013 bits per character. A second pass reproduced every saved array
and the summary exactly. The [independent audit](../dev/check_endings.py)
checked all 524,256 scored positions using raw string lookups, explicit
one-hot matrix multiplies in float64 and a separate probability recursion.
The largest individual neural score difference was 0.00002075 bits.
The offline viewer passed layout checks at 320, 390 and 1,080 pixels and
288 checks across streams, examples and slider positions.
