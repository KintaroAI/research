# F00121 · Which copy should learn after a partial repair?

**Plan · 28 December 2026** · [Report](../00121-teach-residual/README.md)

[F120](00108-map-residual.md) recovered a letter swap but
found the same map left a large residual when every fourth
passage also had reversed words. Keep that useful map. When
two copies start identical, can ordinary competition discover
who should learn this exception? Compare assigning by how much
one learner still struggles with assigning to whoever predicted
better. F119 is running on longer blocks with raw observations.

## Fixed opportunity and clocks

Use F120's first window for Partial, each order, seed 2701.
Require its saved evidence to show a stable beneficial map
and failure of the remaining-loss test. Use the map regardless
of the outcome of later practice. Use the earlier 256 ordinary
passages to set a single loss threshold, their mean plus three
sample standard deviations. Use a common frozen map for all
passages and arms, including evaluation. Two identical copies
start at F111 Most after 32,768 ordinary H passages, with their
optimizer states. The single control uses one. No other bank,
learned switch, replay or closed exam. The candidate location
and permission to try a second copy are supplied.

Start after F120's last source row in the F109 order. Take
12,288 new H passages. Exclude rows sharing any 48-byte
substring among ordinary, r/s, reversed, and r/s plus reversed
renderings with earlier ordinary H practice, selected F120
training material, older open tests, the retained F118 tests
in each form or another selected row. Skip forward and document
all removals before training. The first 8,192 passages have
r/s throughout, with words also reversed on exactly 2,048
positions sampled without replacement using Python
Random(1212701). The last 4,096 continue r/s alone. The
interleaving changes F120's predictable schedule. Never use
event flags, change time, test scores or source labels in
any decision. Keep each order and schedule paired.

## Practice once per real passage

Use the same 128 targets, inherited AdamW, 0.0001 effective rate
and 1.0 gradient clipping. CPU only. Both learners forecast
before either learns. Deploy the same equal-initial-weight
likelihood mixture over the final 96 targets, reweighting
after each character. Reset odds every passage. Measure the
two components as well as the mixture. Train only after all
targets are visible.

- **Hard** trains the second copy when the first learner's
  mean loss over the last 96 targets exceeds the fixed threshold.
  Otherwise train the first. Threshold and map stay unchanged.
- **Winner** trains the learner with the lower loss over
  all 128 targets. Ties go to the first as in F115.
- **Lag** pays the same forward cost and receives Hard's
  assignments delayed by one passage, initially training
  the first copy. This control depends on another run and
  preserves the total to within one update. It never sees a
  future assignment.
- **Single** trains the first learner alone. Its own ordinary
  forecast is deployed. No second forecast is charged.

## Checks and decision

Use the retained 506 paired H probes from F118, r/s and r/s
plus reversal. Check opening, 256, 2,048, 8,192 and 12,288.
No probe influences practice. Measure live loss on both types
through 8,192 and across the next 4,096, early and late costs,
assignment counts, first separation, retention and individual
capabilities. Report any cost on the majority and all failures
by order.

Require both orders separately for Hard. Require at least 0.03
bits per character gain on reversed passages by 8,192 against
opening. Allow at most +0.03 ordinary loss against opening at
8,192 and 12,288, and +0.03 reversal loss after 4,096 ordinary
passages against its own 8,192 score. At the end require at
most +0.03 on either test against Winner. Also require that
margin on each live phase and type against Winner. Only credit
targeting over matched practice if both orders beat Lag by
0.03 on final reversal and stay within +0.03 on final ordinary.
Test prioritizing residual loss over Winner separately, requiring
0.03 better final reversal or 0.03 better reversed live loss
and no primary comparison miss. A tie gives no reason to
prefer the new rule. Report any advantage of Single.

Stop on leaks, incompatible prior decisions or checkpoints,
duplicate practice, inconsistent optimizer clocks, nonfinite
losses or irreproducibility. Rerun from the reproduced F109,
F111 and F120 inputs, verify independently, and provide a
viewer and archives. This stress test uses a conspicuous
exception, one schedule and earlier text from the same source.
