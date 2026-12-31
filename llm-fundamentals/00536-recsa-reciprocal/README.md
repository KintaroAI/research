# F536 · Making every passage a valid answer did not improve selection

**Negative.** [Plan](../tasks/00524-recsa-reciprocal.md) ·
[Checks](../tasks/00524-recsa-reciprocal.json) · [Groups](../dev/recsa_reciprocal_data.py) ·
[Runner](../dev/recsa_reciprocal.py) · [Scoring](../dev/recsa_reciprocal_stats.py) ·
[Tests](../dev/test_recsa_reciprocal.py) · [CPU audit](../dev/audit536.py) ·
[Verified results](/home/user/data/research/llm-fundamentals/exp_00536/001_reciprocal/verified.json)
· Source `f328d6f6` · Tag `exp/00536`

Each of eight questions had a **different correct answer among the
same eight passages**. A fixed passage preference by itself can only
get one right. We hoped this would teach the extra scorer to use
the question. The base locator already solved 85–91% of held-out
training-style cases. On the actual shortlists the learned adjustments
made little difference. Using the wrong question in the extra step
was just as effective.

## What changed?

Use [F522](../00522-recsa-rerank/README.md)'s 65,536 masked pairs,
4,096 separate validation pairs and 471,809-parameter cross-encoder.
Within each split, randomly permute pairs into banks of 512.
Random groups consecutive eights. Cluster groups the most similar
source passages using a balanced binary tree. Only the frozen source
vectors influence the partition. Each question competes against
its seven neighbors' sources. Score with frozen Hard cosine divided
by .07 plus the output of the jointly trained passage and question
scorer. Both train on the same questions for 4,096 updates.

| Assignment | Raw validation | After training | Best validation step |
|---|---:|---:|---:|
| Random | 91.46% | 91.72% | 4,096 |
| Cluster | 85.35% | 85.50% | 4,096 |

Validation rows come from the respective training designs. They
do not measure competition against the best matches from an entire
archive. In [F533](../00533-recsa-branchread/README.md)'s matched
16K stories, only 235 of 384 lists contain any correct group.
Keep all eight original finalists and change only the final selection.
Age4 reads a single chosen group of eight at apparent distance 128.
A win requires correct preferences after both name edits. Both first
means each form wins across the entire 10,000-token vocabulary.

| Final selection | First group | Wins | Early | Later | Both first | Wins with exchanged question |
|---|---:|---:|---:|---:|---:|---:|
| Raw | 127 | 98 | 69 | 29 | 33 | — |
| F526 Key | 138 | 104 | 78 | 26 | 33 | — |
| F522 Joint | 143 | 107 | 81 | 26 | 35 | 106 |
| Random | 130 | 99 | 70 | 29 | 32 | 99 |
| Cluster | 125 | 97 | 69 | 28 | 31 | 99 |
| Cluster plus Key | 136 | 102 | 77 | 25 | 33 | 103 |

Only the extra scorer gets the exchanged question, 192 rows away in
the same position stratum. The tree, raw cosines and reader always
get the real question. Cluster changed wins by −1 [−5, 3] against Raw,
−2 [−6, 2] against its exchange and −2 [−5, 0] against Random.
Adding Key gave −2 [−6, 2] against Key alone. Joint gained nine
[1, 18] against Raw but just one [−5, 7] against its exchange.
Taking the extra adjustment alone gave 108 first-group hits for
Joint, 17 for Random and 16 for Cluster. The two one-to-one methods
lost most of the passage preference without adding useful interaction.

The tests required at least eight net wins against baseline and
exchange with positive paired lower bounds and no net loss on
Later. Intervals resample whole matched sets 5,000 times, seed 5282.
We used one seed and a previously opened panel. A stronger follow-up
would require genuinely confusing matches during training and
predict the effect of a passage on **already visible** text.

## Reproduction and checks

With F533 and its dependencies, F522 and a fresh OUT run
`make test preflight`, then `make run verify` after admission.
The first setup attempt assumed an inherited corpus digest. We
changed it to check both F522 and F528 against the corpus directly
before admission. All source positions and masked views, the pilot,
eight raw forecasts and planted tests passed. Each fit took about
22 seconds on the 3090. The 3,840 logical evaluations shared 620
distinct story and address readings. A fresh process replayed
the checkpoints and forecasts. An independent CPU audit checked
group formation, stored score application, rankings, forecast
consistency, resampling and decisions. Both development suites passed.
