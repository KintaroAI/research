# column

**Current · 2026-12-29** · [c/00121](00121-selector-noise/README.md) · Complete. With 5% feedback noise, the selector tracked 24 possible maps and settled on the hidden change in 3–19 answers across four streams and 16 noise draws.
Self-organizing competitive categorization cell — a cortical minicolumn model.

## What

A small unsupervised module that maps a low-dimensional input to a probability
output with one dominant winner, learning online from the input stream using
local Hebbian update rules. The original cell learns without backpropagation.
[C113](00113-patch-logic/README.md) tests a separate supervised pair of tiny
attention cells with backpropagation from image comparisons.

## Setup

```bash
cd dev/
make setup              # creates venv, installs numpy + torch
source venv/bin/activate
make test               # 30 tests
```

## Usage

### Basic — create a cell, feed it data, get categories

```python
import torch
from column import SoftWTACell

# Create: 16 inputs, 8 output categories
cell = SoftWTACell(n_inputs=16, n_outputs=8)

# Feed one sample — returns probabilities over outputs
x = torch.randn(16)
probs = cell.forward(x)         # (8,) probability vector, sums to 1
winner = probs.argmax().item()  # dominant category

# Learn from the sample (Hebbian update)
winner, match_quality = cell.update(x)  # forward + update in one call
```

### Parameters

```python
cell = SoftWTACell(
    n_inputs=16,            # input dimensionality
    n_outputs=8,            # number of output categories
    temperature=0.5,        # softmax sharpness (lower = sharper winner)
    lr=0.05,                # Hebbian learning rate
    match_threshold=0.5,    # below this, recruit a dormant unit instead of updating winner
    usage_decay=0.99,       # EMA decay for usage counters (anti-collapse)
    temporal_mode=None,     # None, 'correlation', or 'streaming'
    streaming_decay=0.95,   # EMA decay for streaming mode projection stats
)
```

### Three temporal modes

**Instantaneous** (`temporal_mode=None`) — default, input is a single vector:
```python
cell = SoftWTACell(16, 8)
x = torch.randn(16)            # (n,)
winner, mq = cell.update(x)
```

**Correlation** (`temporal_mode='correlation'`) — input is an `(n, T)` trace,
similarity based on covariance structure. Best quality at small n, O(n²T):
```python
cell = SoftWTACell(16, 8, temporal_mode='correlation', match_threshold=0.1)
trace = torch.randn(16, 10)    # (n, T) — 10 timesteps of 16 channels
winner, mq = cell.update(trace)
```

**Streaming** (`temporal_mode='streaming'`) — accepts both `(n,)` and `(n, T)`.
Uses projection variance instead of covariance matrix. O(mn) per step, scales
to any n. Recommended for n > 30 or real-time use:
```python
cell = SoftWTACell(16, 8, temporal_mode='streaming', match_threshold=0.1,
                   streaming_decay=0.5)

# Single sample (needs temporal continuity — consecutive from same source)
x = torch.randn(16)            # (n,)
winner, mq = cell.update(x)

# Or a trace (project-first, no covariance matrix)
trace = torch.randn(16, 10)    # (n, T)
winner, mq = cell.update(trace)
```

**Which mode to use:**

| Condition | Mode |
|---|---|
| No temporal structure needed | Instantaneous |
| n ≤ T, best quality needed | Correlation |
| n > T, or real-time, or large n | Streaming |

**Recommended settings** (tested for 20 inputs, 4 outputs — scales to similar configs):

| Parameter | Instantaneous | Streaming (T=10) | Streaming (T=20) |
|---|---|---|---|
| temperature | 0.3 | 0.5 | 0.3 |
| lr | 0.05 | 0.05 | 0.05 |
| match_threshold | 0.5 | 0.1 | 0.1 |
| usage_decay | 0.99 | 0.99 | 0.99 |
| streaming_decay | — | 0.5 | 0.8 |

Rule of thumb: `streaming_decay ≈ 1 - 2/T` (effective window ≈ T/2).

**Sparse inputs are fine.** If you allocate 20 inputs but only 4 carry signal (rest
are zero), performance is identical to a 4-input cell. The dead channels contribute
nothing to the dot product. However, high-amplitude noise on unused channels will
hurt — keep them at zero or very low noise.

### Dynamic inputs — add/remove channels live

```python
cell = SoftWTACell(10, 4)
# ... train for a while ...

cell.extend_inputs(2)       # 10 → 12 inputs, zero disruption
cell.remove_inputs([0, 5])  # drop channels 0 and 5, re-normalize
```

### Save / load

```python
import torch

# Save
torch.save(cell.state_dict(), 'cell.pt')

# Load
state = torch.load('cell.pt')
cell = SoftWTACell.from_state_dict(state)
```

### CLI — train on synthetic data

```bash
# Instantaneous clusters
python main.py --n-inputs 16 --n-outputs 8 --frames 10000 \
  -o $(python output_name.py 1 baseline_16x8)

# Temporal correlation mode
python main.py --n-inputs 16 --n-outputs 4 --frames 5000 \
  --temporal-mode correlation --temporal-window 10 --match-threshold 0.1 \
  -o $(python output_name.py 2 temporal_test)
```

### Benchmarks

```bash
python benchmark.py -o output_dir          # Standard SQM (4 scenarios)
python benchmark_3d.py -o output_dir       # 3D movement directions
python benchmark_hierarchy.py              # Two-cell pipeline
python benchmark_multiscale.py             # Multi-scale temporal
python benchmark_residual.py               # Residual stacking
python benchmark_recurrent.py              # Recurrent ring
python benchmark_receptive.py              # Receptive field tiling
python benchmark_noise.py                  # Noise robustness
python benchmark_dynamic_inputs.py         # Dynamic input channels
python benchmark_composition.py            # Compositional logic
```

### Stacking cells

Cells can be composed in different architectures. The **wiring operation** between
cells determines what's solvable:

```python
# Transition matrix (exp 00005) — sequential patterns
winners_per_segment = [cell1.update(segment)[0] for segment in segments]
trans = compute_transition_matrix(winners_per_segment)
pattern = cell2.update(torch.from_numpy(trans.flatten()))

# Circular convolution (exp 00007) — modular arithmetic
pa = cell_a.forward(input_a)
pb = cell_b.forward(input_b)
conv = circular_conv(pa, pb)   # P(a+b mod n)
result = cell_c.update(conv)

# Multi-scale (exp 00014) — different time constants
cell_fast = SoftWTACell(n, m, temporal_mode='streaming', streaming_decay=0.3)
cell_slow = SoftWTACell(n, m, temporal_mode='streaming', streaming_decay=0.98)
# Both see same input; combined output separates multi-timescale patterns

# Receptive fields (exp 00016) — local features + combinations
local_cells = [SoftWTACell(group_size, k) for _ in range(n_groups)]
combo_cell = SoftWTACell(n_groups * k, m)
local_outs = [cell.forward(x[i*g:(i+1)*g]) for i, cell in enumerate(local_cells)]
result = combo_cell.update(torch.cat(local_outs))
```

## How it works

1. **Prototypes:** each output unit stores a prototype vector on the unit sphere
2. **Competition:** cosine similarity → softmax(temperature) → probability output
3. **Hebbian learning:** winner's prototype pulled toward input
4. **Anti-collapse:** usage counters (EMA) gate learning rate — frequent winners learn slower
5. **Recruitment:** poor matches redirect update to least-used unit at full LR
6. **Temporal:** streaming mode tracks projection variance via EMA; correlation mode
   computes full covariance. Both detect which input channels co-vary over time.

## Performance

| Mode | Time/step | Memory |
|---|---|---|
| Instantaneous | ~190 us (any size) | O(mn) — 272B to 256KB |
| Streaming | ~190 us (any size) | O(mn + m) |
| Correlation | 258 us (n=16) → 28ms (n=256) | O(mn + n²) |

Pure CPU, PyTorch. ~5,000 steps/s for instantaneous and streaming.

## Known limitations

- **Noise fragile:** high-amplitude noise on even 1-2 channels can collapse separation (exp 00009). Root cause: input normalization amplifies noisy channels.
- **Catastrophic forgetting:** switching tasks overwrites prototypes (exp 00008). Retraining is 10x faster though.
- **Relational composition:** can't learn "is a == b?" or sum mod 4 from prototype matching alone (exp 00006). Needs task-specific wiring (exp 00007).
- **match_threshold** must be calibrated per temporal mode: ~0.5 for instantaneous (cosine range), ~0.1 for correlation/streaming (variance-explained range).

## Benchmark results

### Standard (16 inputs, 4 outputs, 4 clusters)

| Scenario | NMI | Lock-in |
|---|---|---|
| Instantaneous clusters | 0.968 | 2000 frames |
| Temporal co-variation | 0.965 | 1000 frames |
| Distribution shift | 0.897 | 200 frames to recover |

### Stacking architectures (experiments 00013–00016)

| Architecture | Best NMI | vs Single cell | When useful |
|---|---|---|---|
| **Multi-scale temporal** | **0.276** | **+2.4x** (0.115) | Multi-timescale patterns |
| **Receptive fields** | **0.993** | **+2.0x** (0.500) | High-dim local structure |
| Residual stacking | 0.822 | +16% (0.711) | Capacity-constrained |
| Recurrent ring | 0.800 | -16% (0.950) | Negative result |

## Experiments

| # | Name | Key result |
|---|---|---|
| 00001 | Soft-WTA cell | Baseline implementation, NMI=0.875 on 8 clusters |
| 00002 | Temporal context | Correlation mode NMI=0.822 where instantaneous gets 0.003 |
| 00003 | SQM benchmark | Full evaluation suite, temporal converges 2x faster |
| 00004 | 3D movement | Direction categorization from position traces, NMI=0.70–0.78 |
| 00005 | Hierarchical stack | Two-cell pipeline for movement patterns, NMI=0.565 vs 0.328 alone |
| 00006 | Compositional logic | Negative result: relational tasks defeat prototype matching with outer product |
| 00007 | Composition wiring | Circular convolution + compare stats partially rescue composition (NMI 0.24–0.38) |
| 00008 | Catastrophic forgetting | Task B overwrites A (0.857→0.289), but retraining is 10x faster (500 vs 5000 frames) |
| 00009 | Noise robustness | 2 noisy channels (12%) drops NMI 1.0→0.14; low-amplitude noise (0.3) at 50% channels OK |
| 00010 | Dynamic inputs | Add/remove channels live — zero disruption, useful channels learned, noise ignored |
| 00011 | Performance | ~5k steps/s instant, ~4k corr (n≤16), 272B–256KB memory, pure CPU |
| 00012 | Streaming mode | O(mn) temporal via EMA projection variance — 9x faster than correlation at n=64 |
| 00013 | Residual stacking | 2×4 residual beats single m=4 by 16%, but single m=16 still wins if capacity available |
| 00014 | Multi-scale temporal | Two decay rates (0.3 + 0.98) give 2.4x NMI over best single scale |
| 00015 | Recurrent ring | Negative result: feedback loop amplifies errors, single cell wins |
| 00016 | Receptive fields | RF 8×4→4 gets 0.993 vs single 0.500 on 32D conjunctions; fragile configs |
| [00017](00017-order-branches/README.md) | Order-selected branches | Complete · Both rules stayed intact while timing bias drove joint accuracy to zero. Balanced cue timings restored 100% on all 106 timings. |
| [00018](00018-trace-saturation/README.md) | Saturating an order trace | Complete · Counting pair presence passed 541/541 biased timings. It failed when repetition itself signaled the rule. |
| [00019](00019-stable-directions/README.md) | Stable pair directions | Complete · One counterexample per block helped select a stable order relation. Without exceptions, paired accuracy fell from 72/72 to 24/72. |
| [00020](00020-wall-symbols/README.md) | A wall in one symbol | Complete · Four symbols let two cells communicate both hidden walls. One irrelevant bit cut accuracy from 100% to 75%. |
| [00021](00021-wall-credit/README.md) | Credit for a one-symbol message | Complete · One-bit feedback worked with fresh receivers. Old votes made a lossless code finish last in a continuous trial. |
| [00022](00022-cue-branches/README.md) | Cue order and an activity baseline | Complete · Using the other seven cells rejected four misleading proposals, raised hidden-rule accuracy from 62.5% to 75% and kept visible rules perfect. |
| [00023](00023-find-the-cue/README.md) | Which cue selects the branch? | Complete · A/B won all four searches over 15 cue pairs. The visible rules were perfect. Hiding one input triggered refusal and left the other rule intact. |
| [00024](00024-sparse-discovery/README.md) | Can sparse competition find the right branch? | Complete · A challenger let the correct rule take over in 1–4 observations when an early shortcut broke. Greedy needed 35–296. |
| [00025](00025-noisy-feedback/README.md) | Can a receiver survive bad feedback? | Complete · After 18 false bits, immediate rejection destroyed every receiver. Local votes survived at the cost of slower recovery. |
| [00026](00026-short-duels/README.md) | Can a prediction change before retiring a connection? | Complete · Short contests helped select the cue. Two clean runs missed the 64-scene recovery limit because the right cue still chose the wrong inputs. |
| [00027](00027-local-agreement/README.md) | Can repeated agreement reveal the right cells sooner? | Complete · The right inputs were available sooner but the wrong cue still won. Both clean shortcut runs missed the deadline. |
| [00028](00028-prioritize-challengers/README.md) | Should good predictions earn a challenger more turns? | Complete · Giving more turns to low-error rivals increased visible errors from 628 to 900. Stopped before harder tests. |
| [00029](00029-error-reserve/README.md) | Can a short error record protect an old rule? | Complete · Recovery sped up to 4–12 scenes on all eight shifts. One noisy run still made 94 extra errors overall. |
| [00030](00030-first-conflict/README.md) | Should the first contradiction displace a local connection? | Complete · Protection reduced the excess in one case to 49 but increased errors in 15 other comparisons. Only five of eight shortcuts passed. |
| [00031](00031-repeated-patches/README.md) | Should protection wait for repeated evidence? | Complete · Both fast warnings recovered in 2–10 updates on fresh seeds versus 46–151 for Votes. Selective protection added 116 acquisition errors. |
| [00032](00032-learned-neighbors/README.md) | Can learned links beat fixed and shuffled links after a shortcut breaks? | Complete · Two seeds with clean and noisy feedback. After the shortcut broke, six learned links made 130 errors in 8,192 predictions versus 2,165 with shuffled links. Raw scores matched final accuracy. Wide won over the full stream with 3.6 times as many pair calls. |
| [00033](00033-frozen-tiles/README.md) | Can a selector reuse frozen operations in new orders? | Complete · Two seeds, four unfamiliar orders. Frozen skills solved 1,536/1,536 trials on unfamiliar orders. The selector received symbol boundaries and two candidate groups. Every intermediate swap redirected the answer. |
| [00034](00034-four-links/README.md) | Does removing common activity protect useful senders with four places? | Complete · Two C32 seeds and both noise levels. Four links cut recovery errors to 105/8,192 from 130 adjusted or 136 raw. Both kept every original and copy. Wide still won on lifetime errors. |
| [00035](00035-balanced-groups/README.md) | Can success select either group independently of order? | Complete · Two seeds and eight balanced conditions. Final success selected both supplied groups on 6,144/6,144 longer forecasts across 384 tiles. First choice alone scored 50%. |
| [00036](00036-discover-groups/README.md) | Can success identify a useful group inside longer action sequences? | Complete · Two seeds, 1,280 trials per cue. At 256 trials per cue, pooling found 8/8 groups versus 6/8 separately. Both scored 3,072/3,072 on final transfer under exhaustive exploration. |
| [00037](00037-uneven-exploration/README.md) | Does group discovery survive random coverage? | Complete · Pooled found 8/8 at 256 and transferred 3,072/3,072 at 1,280. Separate tied by 640, then lost one group. Both seeds covered 63/64 paths by 256. |
| [00038](00038-limited-memory/README.md) | Can four candidates compete for a place as a reusable operation? | Complete · Replacing the lowest correlation matched 22 slots at 3,072/3,072, against 384 cyclically and 768 fixed. At trial 256 four slots found 4/8 groups versus 8/8. |
| [00039](00039-recursive-actions/README.md) | Can learned groups themselves become new actions? | Complete · Two seeds, three effects at two lengths. Recursive solved all 4,608 transfers, Flat 2,688, Shuffled zero. Only the half turn was new to both action sets. All hidden spans aligned with learned calls. |
| [00040](00040-group-boundaries/README.md) | Do learned boundaries help at equal sequence length? | Complete · Two C39 streams. Original versus recut found 12/12 versus 7/12 at trial 256. Both solved 4,608/4,608 final transfers versus 2,688 ungrouped. Partial alignment survived. |
| [00041](00041-shifted-cuts/README.md) | Can groups still transfer without any original interior cuts? | Complete · Reused two C40 streams and shifted every interior cut for 1,280 trials per cue. Shifted solved 1/12 cue cases at all checkpoints, giving 384/4,608 transfers. Aligned and Recut each solved 4,608, Flat 2,688. |
| [00042](00042-learned-cuts/README.md) | Can recurring pieces reveal where to split the raw moves? | Complete · Reused two C41 streams. Learned all five cuts on 2,141/2,147 first-seen ambiguous paths versus 187 for Uniform. At 256 trials per cue the learners recovered 12/12 versus 7/12 effects. Both solved 4,608/4,608 transfers. |
| [00043](00043-unknown-count/README.md) | Can the parser infer both count and boundaries from the raw moves? | Complete · Two C42 streams, 1,280 trials per cue. Infer got 1,756/2,205 fresh counts and 1,369 exact splits versus 753 and 77 for Blind. Infer solved 12/12 effects at 256, 11 at 640 and 12 at the end. Transfers were 4,608 versus 1,536. |
| [00044](00044-variable-count/README.md) | Can the parser distinguish five, six and seven groups at identical lengths? | Complete · Two seeds, 1,278 trials each. Infer recovered 2,458/2,556 counts. Infer and Known both solved all 4,608 standard transfers versus 1,536 for Blind. On frozen substitutions they scored 2,294, 2,304 and 349 respectively out of 2,304. |
| [00045](00045-matched-moves/README.md) | Can the frozen parser use order when both move totals agree? | Complete · C44 frozen, two seeds. Infer got 1,721/1,724 splits right on 1,197 distinct unseen strings. Balanced substitution accuracy reached 99.77% versus 23.98% with random grouping and the same operations. |
| [00046](00046-split-effects/README.md) | When do alternate groupings change the result? | Complete · C44 frozen, two seeds. Best solved all 32,859 fresh edits per seed. Mean solved 32,859 and 31,937, including 26 shifted intervals with equivalent effects on seed 1. Improvement on both seeds remains unconfirmed. |
| [00047](00047-ambiguous-context/README.md) | Can a preceding cue resolve identical moves with two legal readings? | Complete · Two seeds. A ten-weight selector learned from 429 edit outcomes and chose between two readings of 839 longer inputs. On conflicting edits it scored 67.99% versus 50% with hidden or independent cues. It switched on all 389 strings where the cue was uninformative. |
| [00048](00048-cue-reliability/README.md) | Can the learner estimate cue reliability on unfamiliar word counts? | Complete · Two C47 streams with 429 practice strings and 839 longer test strings each. Holding out seven families in turn gave Brier scores of 0.22016 and 0.22960 versus 0.22208 for fixed 75%. Adoption remains inconclusive. |
| [00049](00049-practice-selection/README.md) | Can selecting disagreements save feedback? | Complete · Two C47 logs, each shuffled 32 ways. At 64 bits, selection reduced Brier from 0.21320 to 0.20996 and from 0.22015 to 0.21461. Only one log supported halving the feedback budget. Excluding every neutral case made neutral predictions worse than random practice. |
| [00050](00050-family-balance/README.md) | Can balancing families explain the gain from selecting disagreements? | Complete · Two C47 logs with 32 paired shuffles each. At 64 bits, Brier for Random, Novelty and Disagreement was 0.21320, 0.21240 and 0.20996 on seed 0 and 0.22015, 0.21739 and 0.21461 on seed 1. Novelty covered all seven practice families in seven queries. |
| [00051](00051-borrowed-curiosity/README.md) | Does a predictor benefit from choosing its own questions? | Complete · Two logged streams paired with independent outcomes, 32 shuffles each. At 64 questions pair Brier was 0.21212 and 0.22012 with own questions versus 0.21559 and 0.22213 after swapping. The schedules shared 83–84% of questions. |
| [00052](00052-fresh-pairs/README.md) | How often does choosing one’s own questions help on fresh experience? | Complete · With 32 independent pairs and 32 shuffles each, mean Brier favored own questions at 32 and 64. At 64 it fell from 0.213915 to 0.211950. Excluding test families reduced the gain to 0.000619 and 19 of 64 learners benefited from borrowing. |
| [00053](00053-shared-questions/README.md) | How much practice can two predictors choose together? | Complete · C52’s 32 pairs, 64 answers per learner. Mean Brier was 0.211950 independently, 0.212712 sharing all choices and 0.212557 sharing the first 56. Both ways of sharing met the tolerance only in the transfer test. |
| [00054](00054-cell-curiosity/README.md) | Can disagreement guide practice in a network of learning cells? | Complete · Eight learning cells, 64 steps, two seeds. At 64, random joint Brier was 0.55298 and 0.38773 versus 0.71168 and 0.50944 with shared selection. Spacing eight private choices had mixed effects. |
| [00055](00055-random-exploration/README.md) | Is early or recurring random exploration more useful? | Complete · Both schedules rescued a pattern missed in C54. Periodic beat Warmup on Brier and beat Random on accuracy on both seeds. Random still led on Brier. Warmup lost 607 correct cases on a different pattern. |
| [00056](00056-prototype-swaps/README.md) | What changed when a correct prediction was lost? | Complete · Crossed two sets of C55 votes and locations on two seeds and four policies. Votes alone broke 515 of 607 focal decisions and locations alone broke 51. The intact final model led on Brier in all eight comparisons. |
| [00057](00057-practice-frequency/README.md) | Can correcting for uneven practice save a learned pattern? | Complete · A local correction restored 339 of 607 lost answers and kept 1,574 of 1,652 new pair successes in seed 42 Warmup. Seed 43 Warmup lost five correct pairs. Only Shared passed all network criteria. |
| [00058](00058-live-practice/README.md) | Do better votes help the cells choose practice? | Complete · Crossed four practice rules and two readouts on seeds 44 and 45. Periodic got 495 and 104 more pairs right than Random at 64 with original votes. Random led by 30 and 44 at 4,096 and had lower Brier throughout those comparisons. |
| [00059](00059-practice-timing/README.md) | Does an early lead survive a switch to random practice? | Complete · Early led Random by 660 and four correct pairs at 256, trailed by three and four at 4,096. Most early wins became shared successes. Early beat Late on final accuracy. Brier split. |
| [00060](00060-early-admission/README.md) | Can four slots discover the useful operations sooner? | Complete · With the same 39 replacements Early admitted targets sooner. At 640 it held all 16 and selected 14. Only one of four streams gained at 256. Both schedules solved all 6,144 final transfers. |
| [00061](00061-noisy-links/README.md) | Does background correction protect weak inputs when rhythm decoys compete for four places? | Complete · Rank senders within activity groups. After noise ended and copies diverged, 348 live and 204 final fair errors versus 3,552 and 5,435 for pooled association per 16,384 answers. Raw won live when the target was hidden. |
| [00062](00062-vote-age/README.md) | Should a candidate need 64 observations before it can win? | Complete · Requiring 64 trials improved credited transfer on all four earlier histories and hurt both fresh histories. Seven of eight first wins came later despite fewer reversals. Keep ordinary voting. |
| [00063](00063-noisy-practice/README.md) | Do protected links help without clean practice before copies separate? | Complete · Extend observation noise through 384. Adjusted won against Raw on all six seeds. Three correct pairs lost the lead after corrupted reports and received no further checks for 83 to 136 scenes. |
| [00064](00064-waiting-pairs/README.md) | Can the longest-waiting challenger restore a lost leader? | Complete · In long noise Wait revisited all 38 displaced true pairs within five scenes. It helped on average but hurt three seeds. One immediate check alone repaired none of the three C63 losses. |
| [00065](00065-parity-links/README.md) | Can a shared rhythm reveal the inputs to XOR when pooled association cancels? | Complete · On rhythmic XOR, current and lagged groups kept 16/16 pairs with 0 final errors versus 1,618 for Raw per 4,096 answers. On fair training Lag kept none. Current kept ten, below the per-seed target. |
| [00066](00066-single-partner/README.md) | Can a single partner vote reveal XOR among independent fair senders? | Complete · Adjusted beat Raw on four seeds but missed six useful pairs per seed on every draw. Open made 528 final errors versus 2,788 for Adjusted per 8,192, storing 276 pairs instead of six. |
| [00067](00067-demoted-pairs/README.md) | Should the challenger schedule change when every pair is demoted? | Complete · The local switch stayed on for 89% of long-noise recovery and 8% of short. It reduced exits against Wait but had 90 more live errors after long noise. Keep Count. |
| [00068](00068-reopen-links/README.md) | Can reopening four sender positions recover XOR pairs missed during discovery? | Complete · Reopening by cumulative conditional covariance solved 45/48 at two calls. Every one of the 32 new admissions learned in 5–24 updates. All three final failures had once been solved. |
| [00069](00069-supported-pairs/README.md) | Can local votes prevent the loss of a solved XOR pair? | Complete · Support kept 63/64 on fixed XOR. Always tied on final errors. Only 17/64 recovered a silent change and every failure lacked the required pair throughout. |
| [00070](00070-rule-reset/README.md) | Which local history delays recovery after an XOR rule changes? | Complete · Additional practice and revisions raised 17 to 55 of 64. Clearing sender counts reduced final errors from 1,137 to 654. Erasing votes reduced obsolete predictions but left all sender lists unchanged. |
| [00071](00071-pair-recall/README.md) | Can one saved pair recognize a returning rule? | Complete · Restoring a frozen parent cut early return errors to 590 from 1,251. Input IDs alone after matched acceptance reached the same final 76 of 80 exact leaders. Four false recalls on 54 opportunities. |
| [00072](00072-six-from-start/README.md) | Can six pair histories suffice from the first scene? | Complete · Starting at six histories per receiver kept the same final 128/128 fixed and 118/128 changed rules with resets. It cost 299 extra mistakes before the first ranking. Still observe all 24 senders. |
| [00073](00073-borrowed-votes/README.md) | Does a returning pair need its own votes? | Complete · On conflicting returns the first 32 scenes gave 351 errors with saved votes, 813 borrowed and 475 empty. Testing before restoring saved 409 live errors on novelty versus blind reentry, just three on fresh layouts. |
| [00074](00074-frozen-messages/README.md) | Can learned answers become inputs to another layer? | Complete · Learned and ideal messages made zero errors on 8,192 predictions. Resampling made 4,024 and raw inputs 4,143. All 4,048 message swaps on disagreements followed the donor. Both stages supervised. |
| [00075](00075-one-vote/README.md) | Is one saved vote per pattern enough? | Complete · One vote matched full recall and saved 304 errors over empty. Borrowing one wrong vote per entry cost 5,554 more live errors than empty. Nine corrected tables lost an input and failed to recover. |
| [00076](00076-held-messages/README.md) | Can the upper layer use unseen message vectors? | Complete · Holding out half the joint message vectors gave 100% transfer when one pair explained practice. Two explanations tied on every practice example. All cells learned both, and transfer fell to 50%. |
| [00077](00077-remembered-guesses/README.md) | Should a remembered guess count as evidence? | Complete · Guess kept all 337 early corrections on intact returns. On 26 accepted partial returns Guess made 99 errors, One 467 and relearning 167. Only one such case was fresh. |
| [00078](00078-first-disagreement/README.md) | Can one distinguishing observation select an already learned pair? | Complete · One disagreement repaired all 16 wrong routes. Count caught up on event four. A false report displaced 16 correct routes. Requiring confirmation protected them at a cost of 16 extra mistakes on clean reports. |
| [00079](00079-concurrent-messages/README.md) | Can both layers learn from the first scene? | Complete · Concurrent solved 19/32 paths at equal updates and 32/32 by equal exposure. Every miss in the first frozen test had a required input outside the shortlist. Both layers receive supervision. |
| [00080](00080-local-readiness/README.md) | Can a lower cell decide when to stop learning? | Complete · Local readiness reached six stable paths earlier than fixed staging on all eight layouts. Late errors fell from 410 to nine at equal updates. Reusing another layout’s stop times gave 23 incorrect stops. |
| [00081](00081-reader-feedback/README.md) | Can two readers teach a changed lower cell? | Complete · All 80 substitutions recovered with feedback from two learned readers. A one-scene delay and leaving cells frozen recovered none. Three wrong messages can look like one error in the correct sender. |
| [00082](00082-ambiguous-feedback/README.md) | Can two senders relearn at the same time? | Complete · Relay recovered 192/192 changed rules, with 59,220 live mistakes versus 50,764 for direct supervision. Adjacent changes needed selective corrections. Opposite changes needed selective restarts. |
| [00083](00083-learning-from-anchors/README.md) | Can one labeled cell teach its neighbors? | Complete · Both placements learned 32/32 lower rules with 24 using upper reports alone. Both anchors in one cycle gave 16/32. Direct supervision of all eight was faster and cheaper overall. |
| [00084](00084-relative-messages/README.md) | Can temporal changes replace every lower label? | Complete · On a single-bit walk Change learned 32/32 relative rules with no direct lower feedback. Ordinary got 23, shuffled zero. A final sign exchange eliminated 8,192 upper errors. |
| [00085](00085-transition-votes/README.md) | Can a lower cell learn from unreliable changes without accumulating mistakes? | Complete · At two flips frozen errors fell from 8,208 to 2,266 with direct transition fits. At four flips they fell from 8,476 to 6,134. Only one layout passed frozen transfer under multiple flips. |
| [00086](00086-shared-pairs/README.md) | Can readers build a shared layer from scratch? | Complete · All 48 readers learned from scratch. Demand used eight shared senders in every layout. A different grouping tied on one. Direct used fewer calls and twice as many table entries. |
| [00087](00087-agreeing-readers/README.md) | Should a cell skip a lesson when only one reader changes? | Complete · With four inputs changing, agreement reduced frozen errors from 9,754 to 502. At two flips all 48 rules recovered. Late readiness flagged none in either case. |
| [00088](00088-transfer-pairs/README.md) | Which equally accurate grouping transfers? | Complete · The two exact C86 solutions each missed 24.12% of new rows after eight reports. Selecting by fewer conflicts missed 17.76%. All 831,040 strict choices hurt when neither fit. |
| [00089](00089-margin-stop/README.md) | Can a cell safely stop when its lessons contain mistakes? | Complete · All 188 early freezes were correct and saved 19–23% of total pair evaluations. Four cells never stopped and kept the wrong leader. Both fresh four-flip layouts missed transfer. |
| [00090](00090-hidden-logic/README.md) | Can readers organize nonlinear senders from scratch? | Complete · Demand grouped all 88 correct input sets and solved 87/96 tasks from scratch, versus 24 with shuffled replies and 88 for Direct. The full test passed on 8/12 layouts. |
| [00091](00091-crossed-pairs/README.md) | Can old readers compute the missing pair messages? | Complete · On the missing grouping, error fell from 36.59% to 10.42% versus an equal-cost control. All 70 compositions worked. Fixed priority often concealed them. |
| [00092](00092-ranked-stop/README.md) | Can a supported input pair replace the current leader? | Complete · All six replacements were correct and one saved 506 final errors. The others helped only during training. No test improvement on four new layouts. |
| [00093](00093-ready-pairs/README.md) | Should readers wait for four informative positions? | Complete · Matching discovery to the stream cut frozen errors from 1,827 to 113. All sender rules were correct. Missing output examples prevented five readers from passing. |
| [00094](00094-asking-once/README.md) | Which ninth report is worth asking for? | Complete · One question cut error to 0.64% on representable tasks against 3.53% at random. It hurt when no route fit. Voting changed little overall. |
| [00095](00095-second-check/README.md) | Who should get the second check? | Complete · Target repaired all seven remaining errors and froze 224/224 rules. With equal practice it led 223 to 183 and 163. Five layouts made more live errors. |
| [00096](00096-unfamiliar-messages/README.md) | Can the signals tell us which connections to add? | Complete · Novel signals recovered the supplied wiring on 560/560 independent streams, with 11.40% transfer error versus 13.64% at random. One-bit walks missed the primary test at 404/560. |
| [00097](00097-distracting-wires/README.md) | Can a reader find useful connections among distracting wires? | Complete · Disjoint derivations matched supplied wiring at 11.40% error against 15.46% with matched old-answer validation and 17.16% at random. Walks missed the 90% target. |
| [00098](00098-reopen-practice/README.md) | Can a frozen learner reopen only where a hidden rule changed? | Complete · All 140 changed cells recovered. All 756 unaffected cells stayed frozen. The gain required opposite changes. Three simultaneous errors could still implicate an innocent cell. |
| [00099](00099-borrowed-pair/README.md) | Can a contradiction tell a reader when to borrow a message? | Complete · Borrow changed no forecast on 944 representable tasks. On 208 missing tasks it beat random borrowing but trailed early access. The supplied wiring used a parity prior. |
| [00100](00100-rule-return/README.md) | Can a cell recognize its old rule after another silent change? | Complete · Median release fell from 386.5 to 8.5 scenes on returns. Only one of four tests on new replacements passed. Asking on demand preserved the earlier alarms. |
| [00101](00101-unique-rule/README.md) | When should a sender start serving its readers? | Complete · Releasing on evidence beat all seven rotations of the same waits. It beat locally starting Direct on frozen tests only at scene 640. One deadline forced a tie. |
| [00102](00102-rival-messages/README.md) | Can the old answer identify whose messages are useful? | Complete · The joint check recovered 960/960 at equal search cost. Across all readers refusing ambiguity prevented 256 wrong additions but increased error from 11.25% to 11.40%. |
| [00103](00103-wait-for-evidence/README.md) | Should a tied sender keep learning? | Complete · At 768 and 896 scenes both fresh groups favored Wait on frozen tests. Local made fewer live errors on all 192. Extra time cost 45 live errors with no final benefit on fresh cases. |
| [00104](00104-fixed-start/README.md) | Did the starting inputs or the start time change relearning? | Complete · The effect of when practice began reversed on a fresh walk. Changing decisions for both senders also altered their feedback. No recommendation on practice timing. |
| [00105](00105-visible-changes/README.md) | When does silence teach a lower rule? | Complete · Using partner visibility beat trusting every silence and matched random checks. Direct solved 383 readers versus 358. True pairs supplied. Ruling out XOR removed the clear advantage. |
| [00106](00106-distinct-witnesses/README.md) | Do four different histories make a second derivation credible? | Complete · On walks early commitment matched recovery at 64 with 38–40% fewer calls. Gains over a matched even deadline fell just short of one point. |
| [00107](00107-context-bits/README.md) | Can a sender learn from the last visit to each context? | Complete · Across 48 fresh walks Last corrected 14 wrong choices without losing any. Three lower rules remained ambiguous even with all first-teacher records. |
| [00108](00108-provisional-wires/README.md) | Should a reader keep its first explanation for one more block? | Complete · The first witness failed on 70 correct wirings that still had other support. Requiring it raised held error 0.39–0.47 point when redraws changed to walks. |
| [00109](00109-recombine-detectors/README.md) | Can a new reader find two useful frozen detectors? | Complete · At 32, all 1,092 misses with good detectors involved ties. Seven wrong detectors made 168 tasks impossible. Supplying the relevant four raw bits gave 8,665 exact with search. |
| [00110](00110-request-examples/README.md) | Can a few chosen examples resolve hidden wiring ties? | Complete · Held errors fell from 18,853 to 6,052. Guard kept all 8,971 exact solutions but missed 220 more answers. Relearning with chosen examples sometimes won. |
| [00111](00111-request-input/README.md) | When should a reader ask for raw inputs? | Complete · Cost-matched blind requests averaged 3,337.79 errors. Four impossible tasks escaped detection. The 84 requests needed a history buffer even on tasks that never asked. |
| [00112](00112-recent-history/README.md) | How much raw history must survive a delayed request? | Complete · Adaptive questions needed 21 initial or 22 recent records to recover 90% of the full benefit in all three groups. Fixed questions needed 30 either way. |
| [00113](00113-patch-logic/README.md) | Can tiny attention cells pass a visual distinction to another plane? | Complete · At 768 updates, both starts with contrast, random or linear senders got all 7,680 held side decisions and 3,840 diagonal decisions right. Contrast got all sides by 64. Replacing the second marker gave 50%. |
| [00114](00114-cue-endpoints/README.md) | Can a visual request teach a tiny cell which patches to compare? | Complete · At 512 updates one start got all 23,040 comparisons right. The second scored 75% on sides and diagonals and ignored diagonal exchanges. Restoring the side restriction recovered all side answers. Both senders agreed. |
| [00115](00115-all-endpoints/README.md) | Will competing with every route repair a hidden visual address error? | Complete · At 512, both starts solved all requests on original and fresh scenes with both senders. On 11402, All lifted side and diagonal accuracy from 75% to 100%. Practice mistakes rose from 4,256 to 9,344. |
| [00116](00116-recursive-reuse/README.md) | Can a third reader use two frozen visual comparisons? | Complete · A new reader solved all 73,728 withheld answers at 48 updates in each start. Shuffling gave 50%. Relearning caught up at 240. Updating the fitted selector lost one start. |
| [00117](00117-release-selector/README.md) | Can the visual selector resume learning after 48 updates? | Complete · All four delayed runs finished perfect but lost routing on 7–12 intermediate updates. Immediate ended at 50% on one known and one fresh start. Freezing kept all addresses. |
| [00118](00118-selector-rate/README.md) | Will a tenfold smaller selector step preserve the addresses? | Complete · At 0.0005 all four selectors moved every active step and kept every address. At 0.005 they reproduced 36 total steps with losses. Both rates finished perfect. |
| [00119](00119-selector-swap/README.md) | Can a protected selector learn two changed symbol meanings? | Complete · Neither rate learned the swap on any start. Restart learned it on all four by 480 but disrupted unchanged addresses. Rekey recovered it after 256 answers while preserving both untouched addresses. |
| [00120](00120-selector-online/README.md) | Can single answers expose a hidden change in visual symbols? | Complete · Wait identified all 276 changes with no unaffected losses. It made 173 predictions excluded by every surviving map. Eager made fewer mistakes but disrupted unchanged symbols in 92/168 eligible histories. |
| [00121](00121-selector-noise/README.md) | Can the visual selector learn through occasional wrong answers? | Complete · With 5% feedback noise, Soft recovered stably by 24 on 1,104/1,104 changes and protected 671/672 eligible histories. Retry reached every correct map by 24 but stayed correct on just 214 histories from that point. |

## Repository structure

```
column/
├── README.md                  # this file
├── CLAUDE.md                  # conventions and project instructions
├── REQUIREMENTS.md            # 16 functional requirements
├── PLANNING.md                # design analysis, algorithm comparison
├── EXPERIMENT_PROTOCOL.md     # workflow for running experiments
├── dev/                       # active development
│   ├── column.py              # SoftWTACell implementation
│   ├── main.py                # CLI entry point
│   ├── metrics.py             # Separation Quality Metrics (SQM)
│   ├── benchmark*.py          # benchmark scripts
│   ├── output_name.py         # auto-generate output directory paths
│   ├── Makefile               # setup, test, clean
│   └── requirements.txt       # numpy, torch
├── tasks/                     # implementation plans
└── NNNNN-experiment-name/     # archived experiment snapshots
```
