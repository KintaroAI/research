# F00142 · How much trust should a returning challenger get?

**Plan · 28 December 2026** · [Report](../00142-reentry/README.md)

On first returns in [F141](00129-reopen.md), Error reopened
103 times without changing the solo winner. Resetting their
shares to equal may discard useful evidence.

## One change

Replay both saved F141 runs separately on CPU. Keep Error's
recorded routes, 16-target pause, independent eight-bit release,
forecasts, calibration and both readers' training fixed. At each
passage's first joint prediction use 50/50. On each reentry
after release assign 90% to the last solo reader and 10% to
the challenger. Update by each observed character's likelihood.
No sweeps, new data, training, timing or closed exam.

## Decisions before replay

Use F141's 96 paired episodes, twelve Twice pairs and eight draws
per pair. Exclude calibration and the first 32 targets. Compare
bits per character against Always, Second and Error. Require all
of the following at full precision.

* On **each seed** (2702, 2703), stay within +0.03 of Always on
  first returns, later returns, ordinary mixed stories and plain
  stories. Save at least 35% of Always's 256 reader forecasts
  on each full stream per seed, including catch-up.
* Pooled first returns must improve on Error. Allow at most
  +0.003 against Error on the full mixed stream.
* Beat Second on the last 64 targets averaged over all 96 joins
  in each direction. Also report the change against Error and
  separate cases where a released reader had to come back.
  Never reset at the join.

Stop on inconsistent inputs, control errors above 1e-9 bits,
changed work, failed independent verification or disagreement
across repeats. A miss rejects this candidate. A pass merits a
fresh test with measured costs. This retrospective test cannot
establish adoption. Keep the lab's benchmark separate.
