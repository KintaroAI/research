# c/00062 · Should a candidate need 64 observations before it can win?

**Complete · 2026-12-28** · Source `c/00062` (`65c79452`) · [Plan](../tasks/00053-vote-age.md) · [Scoring](../dev/vote_age.py) · [Reproduce](Makefile)

**Waiting for 64 observations made the winners steadier but cost
transfer on both fresh streams.** On the four Early histories in
[C60](../00060-early-admission/README.md) it improved transfer
on every seed. On the new streams it delayed seven of eight
first successes. Keep ordinary voting.

[Compare each vote](/home/user/data/research/column/exp_00062/001_votes/comparison.html) · [Scores](/home/user/data/research/column/exp_00062/001_votes/summary.json) · [New histories](/home/user/data/research/column/exp_00062/001_votes/fresh.json.gz) · [Executed functions](/home/user/data/research/column/exp_00062/001_votes/functions.json.gz)

## Same slots, different winners

Four slots per cue hold candidate programs of quarter turns (A)
and reflections (B). Each trial gives a six-action path and one
success bit. Candidates compete on the correlation between their
occurrence counts and success, including absences. A slot starts
over at admission. **Early** replaces the weakest slot every 16
trials through trial 625, then keeps the residents. The readout
never changes who enters, learns or leaves.

Score three readouts every 16 trials through 1,280. **Ordinary**
lets all candidates compete. **Mature** requires 64 trials since
admission, including the first. **Mask** averages the outcomes
over every subset of that same size. When no slot qualifies, both
use Ordinary. This happened at 16, 32 and 48 for every cue.

Seeds 0–3 replay C60. Seeds 4 and 5 redraw paths, hidden starts
and candidate order on the same two sets of open tiles, cues and
frozen skills. We chose Early and 64 after seeing two temporary
losses in C60. Results on 4 and 5 test the rule on new exploration.

## Count both repairs and delayed wins

Test each winner g alone with the button reader C and in two longer
contexts, gAC and BgC. Raw transfer counts correct buttons in those
two contexts. Credit requires the exact target spelling as well.
An equivalent program can get the button right and earn zero credit.
With Early, the count matching length and effect equaled the exact
spelling count under each readout.

Each seed has 320 votes (four cues × 80 checkpoints), with 384
transfer answers per vote. The first three columns give credited
answers out of 122,880. Raw Δ is Mature minus Ordinary. Gains and
losses count votes where only one chose the target. Reversals
count transitions from right to wrong while the target stayed
in memory, Ordinary → Mature.

| Seed | Ordinary | Mature | Mask mean | Raw Δ | Gains / losses | Reversals |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 100,992 | 102,912 | 84,864 | +1,536 | 17 / 12 | 9 → 0 |
| 1 | 106,752 | 108,672 | 90,080 | +768 | 13 / 8 | 9 → 1 |
| 2 | 99,072 | 102,144 | 86,432 | +2,304 | 14 / 6 | 10 → 2 |
| 3 | 107,520 | 112,896 | 91,776 | +4,608 | 20 / 6 | 13 → 3 |
| 4 | 96,384 | 94,848 | 82,784 | −2,688 | 3 / 7 | 2 → 1 |
| 5 | 89,472 | 88,704 | 79,392 | −1,920 | 7 / 9 | 6 → 0 |

**All 16 losses on the fresh draws came before Mature's first win
for that cue.** It delayed six first wins by 48 trials and one by
16. On seed 4, cue q, Ordinary picked the correct BA at 224, 240
and 256 while Mature picked A. At 272 Mature finally used BA.
The 10 gains across both draws fell short of those 16 losses.
Mature beat Mask on every seed. Age carried useful information
even though excluding all younger candidates was too costly.

### Why the last checkpoint misses this

Credited transfer under Ordinary → Mature. The first row is out
of 6,144 per checkpoint, the second out of 3,072.

| Streams | 64 | 256 | 640 | 1,280 |
|---|---|---|---|---|
| C60 replay | 1,920 → 1,152 | 4,224 → 4,608 | 5,376 → 6,144 | 6,144 → 6,144 |
| Fresh draws | 384 → 384 | 1,536 → 1,152 | 2,304 → 2,688 | 3,072 → 3,072 |

At 640 on seed 0, Mature fixed both cases that motivated this test.
It chose AAB over a 16-trial A and BA over a 32-trial B. By 1,280
every Early slot was old enough to compete. All three readouts
necessarily agree there. Earlier differences remain costly.

## Other schedules and decision

On the new draws, Mature's credited transfer under **Merit**,
which spaces replacements 32 trials apart, fell by 1,152 and rose
by 1,152. With cyclic replacement it fell on both seeds at both
intervals. Under **Full**, the unrestricted bank counts prior
absences so ages agree and all three readouts matched throughout.

The Early adoption test required gains over both controls on each
stream with no raw or final transfer loss. The fresh streams met
the predeclared harm rule against Ordinary. They also met the
separate stability criterion. These stationary histories share
384 distinct probes and exact transformations. The many repeated
answers measure performance through time on each stream.

## Reproduction and checks

The Early audit checked 7,680 slot ages over 1,920 decisions. Mature
compared 6,154 candidates including fallback. The Mask calculation
covered 5,648 subsets. No extra labels or changes to candidate memory.
All tests used CPU Python 3.12.3 and NumPy 2.4.2. The closed exam
stayed sealed.

Run `make test verify` here, or `make run verify OUT=/tmp/c62-fresh`
with an unused path. Set `SOURCE` to [C37](/home/user/data/research/column/exp_00037/001_uneven/)
and `CONTROL` to [C60](/home/user/data/research/column/exp_00060/001_admission/)
if relocated.

- The [16 tests and run](/home/user/data/research/column/exp_00062/run.log) checked the age boundary, masks, delays and equivalent programs.
- A [separate recount](../dev/verify_vote_age.py) rebuilt the histories, ranked by exact correlations and used combinatorial subset counts. It [checked](/home/user/data/research/column/exp_00062/verify.log) 9,600 decisions per rule and every board, button and donor output across 90 spelling and tile-set combinations. This was a self-review.
- A [clean repeat](/home/user/data/research/column/exp_00062/repeat.log) reproduced the files byte for byte. [Browser checks](/home/user/data/research/column/exp_00062/browser.log) compared the [offline viewer](../dev/vote_age_page.py) with the archive across 720 settings at each of five widths.
