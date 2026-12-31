# F599 · Let a predicted name choose the next read

[Plan](../tasks/00587-memory-repair.md) · [Checks](../tasks/00587-memory-repair.json) · [Inspect both schedules](/home/user/data/research/2026-12-31-frozen/repair.html)

**A predicted owner recovered 77/128 complete scenes with updated schedules. The distilled helper and an exact join each solved 128. With replacement words they each solved 108.** Asking for the right record helped. The six learned coefficients beat the frozen teacher and shuffled labels on the planned metrics. We cannot claim the helper discovered the intended calculation. A two-choice shortcut could explain the perfect result.

## What the model had to do

First recover the owner from F598. The current cue specifies two objects and their boxes in changed wording. The first address uses F596's selected pairs. Only the returned four B word IDs tell us who has which box. A miss means abstain. In the two retry arms only, use the literal clause key on a miss.

Use the **unrestricted** predicted name as the next address. Each person has a Monday city and a Friday city. Their schedules are opposite. Write both in random order, then eight unrelated schedules using the same cities. Ask about both days. Exchange the two schedules and repeat. At each cutoff only records already written are eligible. This yields 5,120 immutable schedules per stream. Each record contains one name, two days and two cities as IDs, 100 KiB per stream at 32 bits per ID before index overhead. A wrong name can open the wrong schedule or none at all. The question supplies no candidate list.

The short readout inserts the five IDs into a fixed frame with the object and day. It sees the returned person's name and two calendar entries. It has no access to A, B or their English logs. One context at a time, no hidden state across calls. The program decides to ask two questions, the reader or helper decides which name to follow. The broader single-call control sees A, B and the most recent of the two relevant schedules. This control is given the relevant pair. Its oracle counterpart gets the true person's record.

## How the helper learned

Distill the frozen Qwen2.5-3B-Instruct reader on one question in each of 4,096 open training scenes. Qwen returned the right name 3,828 times. Keep the 4,058 predictions matching one available B name as clause targets. No true names, location labels or intermediate colors supplied to the optimization. The helper receives two lexical vectors per clause, a query embedding, two attention steps and the location of the output slot by design. The two object scores weight cosine similarities to the query. Four more coefficients weight the cross-clause cosines. Marginalize over which A clause was read and take the highest-probability B clause. Its second slot supplies the name.

Fit only those six values with full-batch Adam at 0.05 for 512 steps from zero, with the same examples also shuffled three ways. Loss before the last step was 0.194, versus 0.692 in the shuffled runs. The final vector was approximately (−30.74, −5.25, −5.00, −2.28, 3.71, −3.92). **Both query-to-object and color-to-color coefficients were negative.** In a binary task, avoiding the target item then avoiding its complement's box can return the target name. Test larger sets before interpreting a correct output as the intended computation.

## Outcomes

There are 4,096 decisions per stream. Owner is correct unrestricted name before calendar readout. The calls column counts nonempty second or broad prompts before sharing identical evaluations. Right path requires the correct first and current second record. Oracle controls supply the required record. City requires strictly higher logit than the other city. Unrestricted scores the first token against the full vocabulary. A strict answer needs the right path and city. Strict scenes require all 32 decisions across objects, assignments, visits, days and both versions. Opposite counts strict scenes with A and B ordered differently. Every miss counts against the score.

| Familiar | Owner /1,024 | Calls | Right path | City | Unrestricted | Strict | All 32 | Strict /128 | Opposite /66 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen name | 919 | 4052 | 3676 | 3676 | 3676 | 3676 | 77 | 77 | 24 |
| Fixed match | 1024 | 4096 | 4096 | 4096 | 4096 | 4096 | 128 | 128 | 66 |
| Match + retry | 1024 | 4096 | 4096 | 4096 | 4096 | 4096 | 128 | 128 | 66 |
| Six coefficients | 1024 | 4096 | 4096 | 4096 | 4096 | 4096 | 128 | 128 | 66 |
| Helper + retry | 1024 | 4096 | 4096 | 4096 | 4096 | 4096 | 128 | 128 | 66 |
| Shuffle 599 | 675 | 4096 | 2700 | 2700 | 2700 | 2700 | 11 | 11 | 3 |
| Shuffle 600 | 825 | 4096 | 3300 | 3300 | 3300 | 3300 | 37 | 37 | 7 |
| Shuffle 601 | 433 | 4096 | 1732 | 1732 | 1732 | 1732 | 0 | 0 | 0 |
| Same position | 496 | 4096 | 1984 | 1984 | 1984 | 1984 | 62 | 62 | 0 |
| Given correct owner | 1024 | 4096 | 4096 | 4096 | 4096 | 4096 | 128 | 128 | 66 |
| Old version | — | 4052 | 1838 | 2026 | 2026 | 1838 | 0 | 0 | 0 |
| Unrelated | — | 4096 | 0 | 2048 | 2048 | 0 | 0 | 0 | 0 |
| Recent related | — | 4096 | 2048 | 2048 | 2048 | 2048 | 0 | 0 | 0 |
| Broader read | — | 4096 | 2048 | 2044 | 2066 | 1821 | 0 | 0 | 0 |
| Broader, correct schedule | — | 4096 | 4096 | 3652 | 3672 | 3652 | 8 | 8 | 1 |

| Replacement | Owner /1,024 | Calls | Right path | City | Unrestricted | Strict | All 32 | Strict /128 | Opposite /66 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen name | 781 | 3688 | 3124 | 3123 | 3124 | 3123 | 61 | 61 | 12 |
| Fixed match | 904 | 3616 | 3616 | 3614 | 3614 | 3614 | 108 | 108 | 53 |
| Match + retry | 953 | 3812 | 3812 | 3810 | 3810 | 3810 | 108 | 108 | 53 |
| Six coefficients | 910 | 3668 | 3640 | 3638 | 3638 | 3638 | 108 | 108 | 53 |
| Helper + retry | 1009 | 4064 | 4036 | 4034 | 4034 | 4034 | 119 | 119 | 59 |
| Shuffle 599 | 620 | 3664 | 2480 | 2480 | 2481 | 2479 | 7 | 7 | 1 |
| Shuffle 600 | 591 | 3696 | 2364 | 2364 | 2365 | 2363 | 6 | 6 | 0 |
| Shuffle 601 | 455 | 3640 | 1820 | 1819 | 1819 | 1818 | 0 | 0 | 0 |
| Same position | 450 | 3616 | 1800 | 1802 | 1804 | 1800 | 55 | 55 | 0 |
| Given correct owner | 1024 | 4096 | 4096 | 4094 | 4094 | 4094 | 127 | 127 | 65 |
| Old version | — | 3688 | 1562 | 1843 | 1844 | 1562 | 0 | 0 | 0 |
| Unrelated | — | 3696 | 0 | 1848 | 1848 | 0 | 0 | 0 | 0 |
| Recent related | — | 3696 | 1848 | 1850 | 1852 | 1848 | 0 | 0 | 0 |
| Broader read | — | 3696 | 1848 | 1873 | 1898 | 1610 | 0 | 0 | 0 |
| Broader, correct schedule | — | 4096 | 4096 | 3568 | 3597 | 3568 | 5 | 5 | 1 |

* The familiar Qwen arm passed all primary thresholds with 89.75% strict rows, 60.16% complete and 36.36% opposite. Complete answer gains over each of old, unrelated, recent and broader were 60.16 percentage points (95% paired interval 51.56 to 68.75). With replacements the gain was 47.66 (39.06 to 56.25). Supplying the right name left only two errors over both streams. Supplying the right schedule to the broad prompt still left many incomplete scenes.
* Updating the record corrected 1,838 familiar answers and broke 188. The replacements were 1,561 and 281. An old swapped schedule can give the right city for a wrong owner. Freshness is useful even though it removes some accidental successes.
* The helper gained 10.25 points in owner accuracy (7.71 to 12.89) and 39.84 in complete strict scenes (31.25 to 48.44) over Qwen on familiar words. Against the shuffled mean the gains were 37.08 (35.74 to 38.41) and 87.50 (84.11 to 90.63). Against exact matching both gains were zero. Its mean confidence on emitted choices was 0.949, mean signed probability margin 0.898. The shuffled means by run fell between 0.513 and 0.519 confidence, −0.006 and 0.029 signed margin.
* With replacements, the helper gained 12.60 points in owner accuracy (9.86 to 15.53) and 36.72 in strict scenes (28.91 to 45.31) over Qwen. Against the shuffled mean the gains were 34.64 (32.13 to 37.14) and 80.99 (74.48 to 87.24). Compared with the fixed rule it gained six owner answers but no complete scenes. Literal retry yielded another 11 complete helper scenes. Confidence and signed margin were 0.942 and 0.868 without retry. Bootstrap intervals resample 128 scenes together across arms 5,000 times, seed 5990. These describe the sampled probes, with only one real training fit.

## Cost and checks

* The first address uses the unchanged F598 tree. A second lookup compares at most 13 familiar or 14 replacement nodes, means 11.47 and 11.45 for Qwen, over 2,048 and 1,848 requests shared between the days. Mean insertion visits 11.41 and 11.45. Two bounded latest-before reads, plus an optional extra first-key search on a miss. Fixed prompt sizes and balanced indexing give logarithmic archive work per decision. The index does not solve general semantic search.
* Qwen owner prompts use 37 positions on a hit, then 41 for a successful schedule read. The helper replaces the first Qwen pass with an embedding lookup and its six coefficients. A broad read occupies 52 positions. The number of record fetches is matched, the number of language-model calls and positions differs. The broad arm tests a specific prompt. More computation and a different format can affect the comparison.
* Exact duplicate prompts were scored once across controls. The evaluation ran 6,134 short and 6,144 broad distinct calls on familiar data and 5,812 and 5,944 on new words. Measured times on an RTX 4090 were 10.42 s for teacher examples, 2.59 s to fit all four variants and 87.05 s for the two full streams including the F598 replay. Peak evaluation allocation 7.44 GB.
* The first pilot exposed an uninitialized per-row output dictionary for a first-stage miss. Initializing it allowed both pilots to finish. The two day phrasings each read 1,024/1,024 supplied schedules correctly per vocabulary, so the declared tie break chose city first. Pilots got 247/256 and 189/256 owners. The latter is below the familiar-word threshold, so treat replacement results as diagnostic. Exact tokenization, schedule chronology and five damaged fixtures passed.
* Independently replayed every fitted coefficient, prediction, schedule, address and score. The CPU audit reconstructed both histories and all paired intervals and rejected 20 artificial corruptions. Chromium checked all paths in the offline schedule viewer. The reader and paired596 writer are frozen. Only open probes were used. No evidence here of self-directed queries, emergent arbitrary vocabulary or open-domain reasoning.

[First read and helper](../dev/memory_route.py) · [Schedules](../dev/memory_days.py) · [Second read](../dev/memory_readout.py) · [Decisions](../dev/memory_day_scores.py) · [Runner](../dev/memory_repair.py) · [CPU audit](../dev/memory_repair_audit.py) · [Files](/home/user/data/research/llm-fundamentals/exp_00599/001_repair/)

Use the F590 environment, F596 paired596 and the F598 canonical logs. Seeds 599 and 1599. Revision `bbb8950a`, integrated tag `exp/00599`. The CPU audit resolves F598 in the same family directory.

```sh
export OUT=$(mktemp -d "$HOME/data/research/llm-fundamentals/exp_00599/replay.XXXXXX")
make test pilot fit run verify audit
# With canonical outputs
make page
```
