# F00132 · Can two hard passages protect a first encounter with Shakespeare?

**Plan · 28 December 2026** · [Report](../00132-first-gradual/README.md)

[F127](00115-gradual-style.md) missed both gradual changes
with a rolling mean. [F130](00118-rare-passages.md) selected
a stricter test on individual passages using those same
histories. [F131](00119-twice.md) is testing the resulting
Twice rule during learning. Its new stories-only starts see
an abrupt arrival. Here test the missing combination, the
first Shakespeare encounter arriving gradually. Detecting
a new style and preserving it are separate outcomes.

## Two starts and one order

Use the [F128](00116-first-shakespeare.md) checkpoints at
32,768 GPT-3.5 TinyStories passages including AdamW moments
and clocks. These models trained from scratch on stories
only, seeds 2702 and 2703. Reuse the exact F127 Gradual
rows, 4,068 stories then 6,144 stories mixed with 2,048
Shakespeare passages, followed by 4,124 stories. The eight
blocks of 1,024 contain 32, 96, 160, 224, 288, 352, 416
and 480 Shakespeare passages respectively. Use F127's paired stories-only
Control. Its order differs from F128's, so run it anew on
each initial state. Record detections without acting.

Use Single, Permanent and Rolling from F125 and Twice from
F131 unchanged. No access to source, arrival, evaluation,
replay, other arms or the closed exam. Begin collecting
losses at the start of the 16,384 passages. Each passage
gets one update after its 128 predictions using the true
previous characters. Effective rate 0.0001, norm clip 1.
Single practices alone. Permanent starts with two identical
copies. The detectors keep one backup refreshed every 64
passages until promotion. Only after the decision does it
join, carrying its own weights and moments. When two readers
are active give the update to the better one over all 128
targets, first on ties. Mix their predictions causally from
equal initial shares on each 96-character suffix.

- Rolling compares the latest 32 suffix losses to the prior
  256. Require a mean strictly above the prior mean plus
  15/16 of its sample standard deviation.
- Twice checks each completed passage starting at 257. Both
  the first 32 and last 96 targets must each have loss above
  its own preceding 256 mean plus three sample standard
  deviations. Promote on the
  second such event in 128 passages.

## Decision before measuring

Keep the F131 criteria. Require both seeds separately for a
positive result. A false alarm on the paired plain stream
or before the first Shakespeare passage fails that seed. Require Twice to split after observing Shakespeare
and within 128 passages of mix onset. First arrival and
the counts by alarm and backup are for diagnosis only.

Using 506 open frozen passages per source at 0, 4,068, 4,324,
6,116, 12,260 and 16,384, require all of the following in bits
per character.

- Gain at least 0.03 on Shakespeare through mixing versus
  before mixing, lose at most 0.03 through return. Stories at
  both endpoints must stay within +0.03 of pre-mix.
- Finish at least 0.03 ahead of Single on Shakespeare and
  within +0.03 on stories. Match Permanent within +0.03 on
  both final scores. Match both baselines within +0.03 on
  live mixed stories, Shakespeare, total mix and the return.
- Require fewer live target forecasts than Permanent. Where
  Rolling passes the same timing and quality criteria, match
  it within +0.03 on those two final and four live losses.

Separate false alarms, misses, late decisions and learning
failures. Report checks, snapshots, backup age, switches,
updates by style, first and last 256 Shakespeare scores,
test and training forecast costs, optimizer storage and the
inherited pretraining cost. Seeds share passages and timing.
This schedule was used in F130 selection with different
starts, so this checks new histories only.

Stop on changed inputs, wrong initial states, shared 48-byte
fragments between rows, inconsistent predictions on common
histories, clock, assignment or budget mismatch,
nonfinite scores or a failed reproduction. Verify separately
and repeat from reproduced F127 and F128 inputs.
