# F218 · Does the address search need a finer memory?

**29 December 2026** · [First selector](../00204-summary-query/README.md)
· [Crossed histories](../00200-summary-history/README.md)
· [Compression](../00198-summary-recursive/README.md)
· [Budget](../../TREE_RESEARCH.md)

F204's Rise4 found 16 strict old-name wins in 128 stories. Opening
four known positions gave 92. Was the selector looking at a poor
reconstruction? Give it a better index and leave its answering path
unchanged. Also try the same query on the entire raw old prefix to
see whether even that much detail is useful for this rule.

## Change only the input to the selector

Use the original F200 medium-gap stories, Dense 1461, the frozen
F190 and F198 Ordered codecs and the F204 cutoff. The decision time
is given. As in F204, erase everything from the second mention onward
before computing any selector input. The recent layer-two states
come from the original history and can carry old information. Cross
the two old and two recent sources independently.

For each completed 64-position old interval give the selector one
of three views, expanded in chronological order to the same length.

* **Root** decodes the single F198 Ordered message exactly as in F204.
* **Child** decodes all eight F190 messages that had gone into that
  root. Retain them at write time. They are never estimated from it.
* **Raw** reads every old layer-two state. Charge this diagnostic for
  the full scan as well as the eventual four-state reload.

Keep F204's provisional third layer, all eight heads in the two
upper layers and the same 17 causal queries. Rank every contiguous
four-position span by summed positive attention rise from the prior
16-query average to the final query (Rise4), final mass (Mass4), or
the prior average alone (Past4). Rectify before summing heads.
Resolve ties at the earliest start. Past pays the same read and
projection costs as the other rules. No selector gets a marked
location, story labels, token IDs or candidate strings.

Commit one address per old/recent crossing before scoring any
candidate. **Every live condition** then uses decoded Ordered roots
with only the four indicated exact states restored in place, the
same original recent stream and the same frozen upper layers. Reuse
the address for both candidates and every byte. In particular the
Child and Raw selector views never feed the final reader directly.

## Defend against a habit of reading the beginning

In the reused fixture 120 names fit on page one. Even the first
four positions contain 32. Compare the F204 first, last and random
four-state reads. Add an offline negative control to every Rise and
Mass condition. Transfer its **addresses only** to other prompts
with exactly the same old length. Preserve the full distribution of
chosen positions, separately in each crossing. The receiving prompt
still opens its own raw states in its own Ordered history.

Sort length groups, shuffle each with NumPy seed 218, pair adjacent
stories and leave the final three together when odd. Pass the next
member's four decisions cyclically within each group. No fixed points.
Make the permutation from cutoffs alone. This is an evaluation control
for positional habits, with dependence inside each pair or triple.
It controls the address distribution by cutoff. Exact decision
time and cues in recent states could still matter. Retain the F204
Raw, Ordered and Oracle4 readouts as reference points.

Report strict old-source wins over all four crossings, matched,
swapped and strict recent wins, signed influences in bits, counts
covering the entire first name in one or more and all four crossings,
and wins despite missing some or all of the bytes. Show actual
addresses, overlap with the Root choices, distance and first-page
bias. Break out first starts at 0, at 48, all others and outside
page one. These descriptive groups come from the known fixture.
Never use the first location in autonomous selection.

## Decision

Primary test of **useful detail** for ChildRise4. Require a positive
lower 95% limit on its strict win-rate gains over RootRise4, ChildPast4,
its transferred addresses, Early4, Last4 and Random4. Also require
positive lower limits for containing the entire first name in all
four crossings versus RootRise4, ChildPast4 and the transfer.
If any required point gain is nonpositive, call it negative. If
all point gains are positive but a lower limit fails, call it
inconclusive. Report separately whether it reaches F204's practical
targets of 80% of Oracle4's strict count and median old influence.

Use 5,000 shared bootstrap draws of whole pairs or triples with
replacement, seed 2181. Count each sampled story once per inclusion.
Report the same contrasts for RawRise4 and the Mass alternatives as
diagnostics, Raw versus Child, and Root versus its transferred and
stale choices. A gain restricted to raw access
implicates the compressed views for this query. Failure with raw
access would also implicate the query or decision time. Neither
outcome establishes that another decoder or selector cannot work.

## Admission, verification and budget

Pin the F204 setup, attention summaries and every result archive.
Match the same F200 metadata and reproduce its Children readout with
64 strict wins. Recover the nine F204 reference counts for the three
original four-position selectors, three fixed controls and Raw,
Ordered and Oracle4. Require their full score arrays and the Children
array within 0.000001 bits. Reproduce every original Rise4, Mass4
and Past4 address. Check prompt states before and after suffix erasure
within 0.00001 on all 128 stories. Compare all three views' causal
probabilities on the first two prompts with separately normalized
FP64 dot products within 0.00001. Test shifts, ties and transfers on
synthetic inputs. Stop on a failed check, nonfinite output or eight
minutes per command on the 3090. No training or closed exam.

Repeat all live conditions with the second F204 join and verify that
identical addresses give identical answers. Independently reconstruct
the transfers, rank spans from the saved per-head signals, score whole
names from logits, recount effects and locations and recompute the
paired comparisons and work. Charge retained raw archive, roots,
any child index, extra decoder passes, selection reads, four exact
states, addresses, CPU transfers, projections and attention. Separate
standalone costs from shared work in this measurement. One reader,
one reused development sample. The provisional and final dense passes
remain quadratic. No throughput or routine scaling claim.
