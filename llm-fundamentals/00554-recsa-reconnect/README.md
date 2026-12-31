# F554 · A short local control can beat a successful read

**Both primary decisions negative.**
[Plan](../tasks/00542-recsa-reconnect.md) · [Checks](../tasks/00542-recsa-reconnect.json)
· [Reader](../dev/recsa_reconnect_read.py) · [Paired outcomes](../dev/recsa_reconnect_stats.py)
· [Scores](/home/user/data/research/llm-fundamentals/exp_00554/001_reconnect/verified.json)

Rereading a retrieved neighborhood alongside a long local forecast
saved .09405 bits per interrupted subword relative to the long
local forecast. It **lost .00781 on intact text**, exceeding the
.005 allowance. Simply looking back 96 subwords was better on
interrupted text than this mixture. That local alternative exposed
how much of the difficulty comes from retaining unrelated text.

## Same histories, same reader weights

Use all 2,048 [F543](../00543-recsa-continuous/README.md) story
triplets. Score all 128 targets in four blocks of 32, updating the
observed prompt with real earlier outcomes. F435 DenseLong weights
are fixed for every view. Each new block uses the F543 content-tree
address for the first question of that block. Only the four
corresponding lookups enter the policy. No knowledge of whether or
where the original story is present affects the forecast.

Tree reads a 128-ID window centered around the winning group,
then appends the most recent 32 IDs. It recomputes a short dense
prompt. Far shifts that window by half the valid range. Adjacent
uses the immediately preceding 128 IDs. The diagnostic Supplied
window ends at the actual older prefix boundary. It is available
on Interrupted only and is never part of the tested policy.

| Forecast, lower bits per subword are better | Interrupted | Removed | Intact |
|---|---:|---:|---:|
| F543 Age4 | 2.89491 | 2.89527 | 2.45338 |
| F543 Protected Tree | 2.87943 | 2.89066 | 2.45403 |
| Local32 | 2.89794 | 2.89794 | 2.89794 |
| Local96 | 2.75545 | 2.75545 | 2.60174 |
| Local512 | 2.89351 | 2.89351 | 2.45443 |
| Adjacent | 2.81536 | 2.81536 | 2.51924 |
| Tree | 2.95480 | 3.25552 | 3.25552 |
| Far | 3.41543 | 3.41479 | 3.41479 |
| Supplied | 2.58864 | — | — |
| Carry Adjacent | 2.81998 | 2.81998 | 2.45952 |
| Carry Far | 2.89939 | 2.89989 | 2.46225 |
| **Carry Tree** | **2.79946** | **2.89338** | **2.46225** |
| Reset Tree | 2.72991 | 2.85598 | 2.48392 |

The last 512 IDs before each block are identical between Removed
and Interrupted. The last 32 are identical across all three.
The distant banks for Removed and Intact are identical. These
constraints explain the exact matches for the respective controls.

## A bound and its failure

Carry starts at equal odds between Local512 and the second expert.
After each actual subword, the expert that assigned more probability
gains weight. At each refresh the same posterior carries over.
This costs at most one bit total beyond either expert over the
128 predictions. Reset pays up to one bit every 32 predictions.

Carry Tree saved .09405 [.08663, .10164] on Interrupted over
Local512, .02052 [.01371, .02779] over Carry Adjacent and .09993
[.09251, .10747] over Carry Far. Removing the true source reduced
the Local512 gain to .00013 [−.00148, .00191]. Carry Tree harmed
1,178 interrupted and 1,903 removed sequences. All 2,048 intact
stories lost probability. The average intact loss reached .00781,
essentially the full one-bit cost. Against F543 Protected Tree it
gained .07997 on Interrupted and lost .00822 on Intact. Both
intact safeguards failed. Intervals use 5,000 paired bootstrap
resamples by complete story.

The better interrupted result from resetting was secondary and
cost .02949 on intact text versus Local512. A stronger comparison
should let a local-only reader also switch timescales. Test a
separate trust weight for changing the context length and the
decision to add a distant memory. Start the latter below 50%
to reduce the maximum cost of a bad read.

## Checks

Use the [Makefile](Makefile) with fresh OUT on the RTX 4090.
Run `make test preflight`, inspect and admit, then `make run verify`.
The first qualification attempt selected the batch dimension
instead of the time dimension and stopped on inconsistent shapes.
The corrected reader passed causal checks. On 128 separate pilots,
supplying the correct prefix beat its displaced version by .83304
bits per ID. A manual attention calculation differed by .0201
mean absolute logit difference, .2031 maximum under BF16. Fresh
replay matched exactly. The CPU audit rebuilt all prompts, prices,
posterior bounds, intervals and decisions. Both suites passed.

The deployed pair would cost 2,936 dense input positions and 256
projections per 128-target story, plus four lookups. Interrupted
used 1,046,529 node scores over 8,192 lookups. The experiment
replayed archived choices, with no wall-clock claim. It uses a
fixed block schedule and a known evaluation reset. This is a
development sample with artificial gaps and teacher forcing.
