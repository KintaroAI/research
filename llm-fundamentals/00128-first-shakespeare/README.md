# F00128 · Can a reader branch on its first encounter with Shakespeare?

**Complete · 28 December 2026** · Source `exp/00128` (`2519cede`) · [Plan](../tasks/00116-first-shakespeare.md) · [Training](../dev/first_play.py) · [Reproduce](Makefile)

**Yes on both new starts.** The alarm sounded 18 passages
into the mix. The moving reader learned almost all of
Shakespeare. After another 4,124 stories its pair's Shakespeare
loss rose **0.01252** on one seed and fell **0.00280** on the
other. A single reader lost 0.31448 and 0.31505 bits per
character. Final stories cost the pair 0.0090 and 0.0131
more than Single. Neither control raised an alarm.

[Watch the first split](/home/user/data/research/llm-fundamentals/exp_00128/001_first/comparison.html) · [Measurements](/home/user/data/research/llm-fundamentals/exp_00128/001_first/summary.json)

## What the reader had seen

Initialize two independent 562,176-parameter Transformers,
seeds 2702 and 2703. Teach each only the first 32,768
GPT-3.5 TinyStories passages from [F109](../00109-long-absence/README.md),
4,194,304 prediction targets apiece. Both model weights and
AdamW state continue into the test stream. No teacher, replay
or earlier checkpoint. Each update follows prediction of all
128 targets with norm clip 1 and effective rate 0.0001.

Use [F125 Fresh](../00125-rolling-loss/README.md). Start with
4,068 more stories. Interleave 2,048 Shakespeare passages
with 6,144 stories, then return to stories for 4,124. For the
matched control replace each Shakespeare passage with a story.
No source names or schedule cues. The 506 open tests per
source never update the learner. The closed exam stayed sealed.

Single always trains alone. Permanent starts with two
identical copies. Rolling replaces a snapshot every 64
passages and checks after every passage from 288. Promote
it if the latest 32 suffix losses average more than the
previous 256 plus 15/16 of their sample standard deviation.
Loss checks only every 64. A second reader starts forecasting
on the following passage. Reweight both forecasts after
each observed character from equal shares on each scored
96-target suffix. The reader with lower full passage loss
gets the only update. The moving reader takes ties.

## Acquisition and return

All losses in bits per character. First and Last each use
256 Shakespeare passages as they arrive. Mixed, Final and
Change use the frozen Shakespeare test at mix end and after
the return. Stories is the final frozen story test.

| Seed | Rule | First | Last | Mixed | Final | Change | Stories |
|---|---|---:|---:|---:|---:|---:|---:|
| 2702 | Single | 2.98342 | 2.75527 | 2.71537 | 3.02985 | +0.31448 | 1.65985 |
| 2702 | Permanent | 2.88869 | 2.56085 | 2.52481 | 2.53054 | +0.00573 | 1.68810 |
| 2702 | Loss | 2.85659 | 2.54962 | 2.51511 | 2.52894 | +0.01383 | 1.66930 |
| 2702 | Rolling | 2.85881 | 2.55035 | 2.51471 | 2.52723 | +0.01252 | 1.66884 |
| 2703 | Single | 2.98538 | 2.73844 | 2.70772 | 3.02278 | +0.31505 | 1.63301 |
| 2703 | Permanent | 2.86412 | 2.54686 | 2.51109 | 2.51680 | +0.00571 | 1.66137 |
| 2703 | Loss | 2.85886 | 2.53614 | 2.50433 | 2.50415 | −0.00018 | 1.64617 |
| 2703 | Rolling | 2.84602 | 2.53591 | 2.50372 | 2.50092 | −0.00280 | 1.64615 |

Rolling improved from 3.23133 and 3.22631 before the mix.
Its backup took 12 and six Shakespeare updates, 6,082 and
6,117 of 6,144 mixed stories and 4,116 of 4,124 returning
stories in both runs. The update recipient switched 3,137
and 3,123 times. Permanent's second copy took 23 Shakespeare
updates in one run and 2,038 in the other. The two paths
can exchange jobs.

Both automatic rules passed every 0.03 margin against Single
and Permanent including the live scores. Whole-mix Rolling
loss was 1.95238 and 1.93704 versus 2.01407 and 1.99841
alone. Loss split at 28 in both runs. This is the timing
where **both** clocks already worked in F125. This comparison
cannot establish that checking more frequently was needed.

Rolling made 3,671,296 live target forecasts, 12.47% fewer
than Permanent's 4,194,304. Loss made 3,670,016 and Single
2,097,152. Both alarms reserved space for two sets of
weights and moments. Each stream still took 16,384 updates.

Only two new starts and a single shared order. This shows
new acquisition on these texts. Comparison with F125 also
changes seed and prior training. Test less concentrated
arrivals, where [F127](../00127-gradual-style/README.md)
already missed changes with previously familiar styles.

## Reproduce

[Plan](../tasks/00116-first-shakespeare.md) `56224553`
preceded training. Use the F109 and F125 archives. Run
`make run page verify OUT=/tmp/first-a`, repeat in a new
directory, then `make compare OUT=/tmp/first-a REPEAT=/tmp/first-b`.

The [separate audit](../dev/verify_first_play.py)
[checked](/home/user/data/research/llm-fundamentals/exp_00128/full.log)
each random start, 48-byte exclusions, optimizer states,
sample forecasts in double precision, timing and scores.
Both pretraining runs and all ten continuations
[reproduced](/home/user/data/research/llm-fundamentals/exp_00128/compare.log).
[26 CPU tests](/home/user/data/research/llm-fundamentals/exp_00128/tests-after.log)
passed before and after. [Offline Chromium](/home/user/data/research/llm-fundamentals/exp_00128/browser.log)
checked 48 checkpoint views and 1,024 windows at six widths.

[Source hashes](/home/user/data/research/llm-fundamentals/exp_00128/source.sha256) · [Result hashes](/home/user/data/research/llm-fundamentals/exp_00128/results.sha256)
