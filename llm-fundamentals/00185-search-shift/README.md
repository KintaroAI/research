# F185 · One byte of local context gave two reliable distant readers

**Inconclusive on the unique advantage of adjacency · 29 December 2026** · Source `exp/00185` · Code `4c1c1015` · [Plan](../tasks/00173-search-shift.md) · [Verified results](/home/user/data/research/llm-fundamentals/exp_00185/001_shift/verified.json)

**Both one-byte readers answered every question correctly on both
probes.** This gives us two qualified full-attention models. The
two-byte control also reached perfection on start 1462, so the
claim that only the immediate neighbor works failed on that start.
The no-shift readers in [F184](../00184-search-bind/README.md)
never solved a complete group.

## Intervention and limits

For every byte, add half the embedding from one or two steps
earlier before adding positional information. Missing history is
zero. In `@A5`, the digit receives a contribution from A at delay
one and from @ at delay two. Both interventions affect the entire
prompt. Neither changes the parameter count, tied output weights
or inference vocabulary. Each starts from the corresponding
original F157 reader and runs the F184 2400-update curriculum.
The dense readers still have full causal attention.

Changing the input immediately disrupted next-byte prediction on
the old story validation row before adaptation. Its loss went from
0.739 / 0.726 to 3.813 / 4.224 bits/byte for delay one and 3.313 /
4.068 for delay two. Use these adapted copies to study access on the
synthetic task only. Natural-language quality after adaptation is
unknown. No closed exam.

## Results

All metrics use unrestricted byte prediction. Each of 96 groups
has two assignments and both possible questions. The fresh probe
uses new labels, placements and filler under the same distribution.

| Delay | Start | Report correct / 384 | Fresh correct / 384 | Complete groups report / fresh | Validation groups at steps 480 / 960 / 1440 / 1920 / 2400 |
|---:|---:|---:|---:|---:|---|
| None, F184 | 1461 | 183 | — | 0 / — | 0 / 0 / 0 / 0 / 0 |
| None, F184 | 1462 | 192 | — | 0 / — | 0 / 0 / 0 / 0 / 0 |
| One | 1461 | 384 | 384 | 96 / 96 | 56 / 96 / 96 / 96 / 96 |
| One | 1462 | 384 | 384 | 96 / 96 | 11 / 96 / 96 / 96 / 96 |
| Two | 1461 | 186 | 194 | 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| Two | 1462 | 384 | 384 | 96 / 96 | 0 / 0 / 85 / 93 / 96 |

The three qualified readers changed their answers on all 192
question changes and all 192 assignment swaps per probe. Both
control interventions, masking the records or restricting access
to neighboring blocks, gave zero complete groups for every start.
The failing delay-two reader still predicted one of the two digits
every time. It changed its answer to only 6/192 and 12/192 question
changes. Its report band counts were 70, 65 and 51 of 128. Its
fresh counts were 76, 61 and 57. Qualification required 116 per
band and 72 complete groups on each probe. Claiming an advantage
for adjacency required 20 points over delay two on both starts.
One start provided that gain.

## Checks and reuse

[Implementation](../dev/search_shift.py) · [Tests](../dev/test_search_shift.py) · [Makefile](Makefile).
Use F146 data, F157 original weights and the F184 archive. Run
`make test preflight`, review admission, then `make run verify`.
Reload a trained reader with `search_shift.restore(out, archive,
seed, delay=1)`. The input shift is part of the factory. Loading
only the weight file omits it.

Embedding arithmetic, unchanged prefixes and three deterministic
captured versus eager updates per start and delay matched exactly.
Changed suffixes moved logits by at least 22.41. Four tests and
the topic suite passed. Reloaded weights reproduced scores on both
probes. Independent comparisons checked checkpoint hashes, counts,
swaps and question changes. Next hold the qualified one-byte models
fixed and separate sparse prefix processing from the final lookup.
