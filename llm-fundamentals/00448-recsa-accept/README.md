# F448 · A gate that trusts recent text too much

**Both decisions negative.** [Plan](../tasks/00436-recsa-accept.md)
· [Checks](../tasks/00436-recsa-accept.json) · [Rule](../dev/recsa_trust.py)
· [Experiment](../dev/recsa_accept.py) · [Tests](../dev/test_recsa_accept.py)
· [Audit](../dev/audit448.py) · Source `cd42a408` · `exp/00448`
· [Scores](/home/user/data/research/llm-fundamentals/exp_00448/001_accept/verified.json)

**Soft preserved every intact win by count but gave up 44 of the
60 interrupted wins at 4K net.** A simple equal blend did better overall.
Neither retained 90% of the stronger view in both settings at both lengths.

## Reuse F445 unchanged

The recent and retrieved views from [F445](../00445-recsa-reread/README.md)
end in the same 32 visible IDs. Estimate how well each view explains
those actual IDs by next-token loss. Choose trusts the more likely
view. Soft assigns weights in proportion to the likelihoods. Equal
uses a 50/50 blend. Shift moves Soft's weights by half a panel.
Wrong averages recent predictions with a misplaced passage.

All mixtures combine probabilities before comparing the two names.
All choices use observed tokens only. Each name edit can lead to
different weights. Each win requires both edits to succeed.

| Extra text | Recent | Passage | Wrong | Equal | Choose | Soft | Shift |
|---|---:|---:|---:|---:|---:|---:|---:|
| Before, 4K | 85 | 62 | 88 | 82 | 85 | 85 | 85 |
| Between, 4K | 0 | 60 | 0 | 48 | 13 | 16 | 9 |
| Before, 16K | 85 | 63 | 82 | 78 | 85 | 85 | 85 |
| Between, 16K | 0 | 38 | 1 | 28 | 13 | 14 | 6 |

Out of 128. Combining placements and resampling whole stories, Soft
lost 29 net wins to Equal at 4K [−41, −17] and seven at 16K
[−18, 3]. Over Shift the gains were seven [−2, 16] and eight
[0, 16]. Paired 95% intervals use 5,000 draws with seed 4412.

## The observed suffix favored the original text

At both lengths only 34 of 256 interrupted inputs gave the copied
passage better suffix likelihood. None of the intact inputs did.
Mean passage weights on interrupted inputs were 13.58% and 13.26%.
The splice disrupts the connection to that suffix even when a
name in the fragment can settle the next question. Whole-suffix fit
is a poor test for whether a particular retrieved fact is useful.

The locator itself saw this suffix. The comparison measures fit to
known text. It is not an independent forecast of the suffix and does
not require the answer. Keep the two views separate and test a direct
comparison between the best recent and remote evidence.

## Verification

Use [Makefile](Makefile) on GPU 0 with F445 inputs, F146 CACHE and
a fresh OUT. Run `make test preflight`, inspect and admit, then
`make run verify`. All F445 score arrays reproduced exactly. Checked
the causal lag, suffix identity, synthetic forecasts and mixture limits.
Full fresh-process replay and independent CPU mixture, bootstrap and
decision audits passed. Both development suites passed. Frozen
readers, reused development stories and an exhaustive lookup followed
by multiple reads. No efficiency or new-story claim.
