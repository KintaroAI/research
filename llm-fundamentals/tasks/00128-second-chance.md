# F00140 · Can a second invitation rescue an unexpected return?

**Plan · 28 December 2026** · [Report](../00140-second-chance/README.md)

[F139](../00139-sparse-return/README.md) found a useful quiet
reader. The two first Shakespeare passages that escaped invitation
were costly on the next 32 targets. Test that observation on
fresh material. Change only when a missed invitation can be
reconsidered. Any loss incurred before a second call stands.

## Fresh continuing streams

Repeat [F139's paired design](00127-sparse-return.md) from the
same twelve final F135 Twice pairs, eight draws each. Restore
both readers with their own weights, clocks and moments. No
F139 updates carry forward. Each episode has two 320-passage
continuations. After 64 common stories, replace one random
passage per 32 in one randomly selected lane with Shakespeare.
The other lane keeps its original stories. Use NumPy seeds
1402701 for TinyStories GPT-3.5 from shards 17 then 18 if
needed, 1402702 for Gutenberg Shakespeare, 1402800 plus
episode for schedule and 1402900 plus episode for timing.
Exclude every 48-byte span in F139's two lanes in addition to
all F139 history exclusions. Keep the closed exam sealed.

Hold learning common. Both readers predict all 128 targets of
each passage for training. Give the lower-loss reader one AdamW
step at 0.0001 and norm clip one, reader zero on ties. No
replay, resets within a continuation, condition, source or
switch information for the learner. Forecast rules share
pre-update losses. Evaluate targets 33–128, in bits per character.

## One extra opportunity

- Keep Always, Prefix and Invite from F139. Always mixes both
  readers with equal shares at target 33, reweighted only after
  observations. Prefix uses the better reader on targets 1–32
  throughout the suffix. Invite calls the second reader if
  the busier reader's first 32 targets cost more than its
  own historical mean plus one sample standard deviation.
  On invitation, mix until the prefix winner leads on the
  suffix by eight bits. Charge both for the crossing target.
- **Second** is identical to Invite if it called at 32.
  Otherwise use only the busy reader through target 64.
  If its loss on 33–64 exceeds the mean plus one sample
  standard deviation for those positions in the same last
  1,024 F135 training rows, run the quiet reader through
  all 64 targets. Keep the first 32 suffix forecasts unchanged.
  Apply the same agreement rule using 33–64 as the new
  prefix and equal starting shares at 65. Never consult a
  later observation before deciding. Pay 128 forecasts with
  no invitation, 160 plus shared targets on a first call or
  192 plus shared targets on a late call.
- **Blind** is an evaluation control. Among initial skips in
  each fitted pair's two lanes after warmup, randomly assign
  the same number of second calls as Second, without replacement.
  Score the exact expectation by weighting the late-call and
  no-call outcomes at this common probability on each skip.
  This matches the call count, not necessarily the duration.
  It uses aggregate counts after the run and never changes
  the learner. Count its expected work. Also show both single
  readers separately.

## Judgment before seeing new results

Follow F139's gates. Within each seed pool (six pairs, 48
first returns) require Second's mean excess versus Always
at most 0.03 separately on first returns, returns 2–8, mixed
stories and plain stories. Require Busy alone to lose over
0.03 on first returns in both seeds as a challenge check.
Require at least 35% fewer forecasts per seed and lane type
and at least 10% less measured aggregate prediction time per
lane type on both runs. Exclude the 64 common opening rows.

Separately ask if surprise directs the extra calls usefully.
Require lower pooled first-return loss than Invite and Blind,
and lower loss on all 768 returning passages combined than both.
If Invite missed no first returns, first-use rescue is untested.
Report per-seed effects, first and later omissions, remaining
loss before and after catch-up, extra calls on stories, and
matched story differences. These are few related starting
models. A directional win alone cannot establish durability.

Use one pinned CPU thread per worker. Time the four executable
rules in rotation over four rounds, warming with synthetic
characters. Use one random position per block and separately
the first return and matched control. Include prefix catch-up
and all 96 sequential suffix predictions in the time. Exclude
the separate training step and report it and fixed storage.
Compare actual cached dispatch to independent full-attention
scores within 0.0003 nats per target with identical decisions.
Verify paired histories, eligibility, training winners and costs.
Repeat from scratch. Stop as inconclusive on contamination,
nonfinite outputs, failed checks or differing deterministic
results. No threshold tuning on these episodes.
