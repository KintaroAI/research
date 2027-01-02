# F675 · Can overlapping windows preserve an event across cuts?

**Verified** · 2 January 2027 · **Source** `exp/00675` (code `c330eae5`) · [Plan](../tasks/00663-event-windows.md) · [Campaign](../../EVENT_SUMMARIES.md)

With the F674 writer frozen, how much do repeated views at the text and summary levels change recovery of the three exact word occurrences?

Leave the archived F674 refit and its calibration untouched. Reuse its 10,240 fourth-block cases at all eight offsets as development data. Score fixed width-eight windows without padding or wrapping. The evaluation rotates the passage as before. The writer never receives the shift, event location or target.

## Overlapping text and summaries

Enumerate text windows at strides 8, 4, 2 and 1. Compare stride 4 to a same-cost schedule using all windows ending at a period, then both edges and enough stride-four starts in ascending order to reach 15 distinct windows. Also isolate period-ending windows alone and a 15-window schedule where only period-ending candidates can win. Record this corpus shortcut explicitly. Every scheduled window outputs the original 12-byte message. Keep source offsets for scoring only. Compare disjoint parents (width 4, step 4) to parents reading four adjacent messages every two messages recursively, stopping with one root. Include a partial last group as needed. Select by summed strengths, ties left. Verify flat maxima and source identity at both settings. Count windows, internal messages and repeated child reads. Report logical encoder work separately from measured cached runtime.

## Gate and decision

Check immutable inputs, tokenization and all template groups. Replay the fixed F674 winners on 256 examples per offset, including false matches from filler. Push known answers, reversed identities, ties and right-edge winners through the real merge. Require full coverage with stride one. Stop on any broken check. Test one frozen model only with a 45-minute cap.

For each shift count exact source occurrences, apparent answers from elsewhere, geometric coverage and whether any candidate actually chose the three true positions. Report matched gains and losses relative to the fixed cuts and worst template. A useful repair must preserve at least the 10,232 aligned successes and reach the earlier 75% long-passage floor at every offset. Report separately whether any of those original successes move. Require every one of the 81,920 root decisions per schedule to match under parent overlap, or investigate the merge before drawing conclusions. Failure to find a schedule clearing the floor means the boundary problem remains open. No tuning or fresh confirmation claim here. A second comparison will check whether a parent that needs two events benefits from overlap.

## Result

**Overlap recovers most of the split events.** A step of two covered all three role positions in every passage and chose them correctly in 80,700/81,920 cases. It did lose 69 previously correct aligned events. A 15-window schedule including sentence ends preserved the aligned cases and reached 81,686/81,920 overall. These eight-piece sentences have perfect punctuation cues. That control cannot establish transfer to natural text.

[Move a window and follow the selected words through the hierarchy](/home/user/data/research/llm-fundamentals/2027-01-02-events/overlap.html)

### Exact occurrences across eight offsets

Each row has 81,920 cases. Coverage means a candidate physically contains all three positions. Available means at least one eligible candidate actually selected all three, even if another record won. A duplicate means two or more eligible windows selected those same three positions. Accidental answers had all three token IDs correct while borrowing at least one occurrence elsewhere. Gains and losses compare positions against step eight.

| Schedule | Coverage | Available | Root correct | Rate | Gained | Lost | Accidental | Duplicate cases |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Step 8 | 30,720 | 30,317 | 30,317 | 37.01% | 0 | 0 | 1,105 | 0 |
| Step 4 | 61,440 | 60,634 | 60,578 | 73.95% | 30,289 | 28 | 448 | 0 |
| Step 2 | 81,920 | 81,508 | 80,700 | 98.51% | 50,585 | 202 | 12 | 39,760 |
| Step 1 | 81,920 | 81,872 | 81,312 | 99.26% | 51,139 | 144 | 24 | 81,144 |
| Period only | 81,920 | 81,856 | 81,856 | 99.92% | 51,541 | 2 | 0 | 0 |
| Period plus extras | 81,920 | 81,860 | 81,686 | 99.71% | 51,371 | 2 | 6 | 40,166 |
| Period gate on 15 | 81,920 | 81,856 | 81,856 | 99.92% | 51,541 | 2 | 0 | 0 |

### What changes with the cut?

Each shift has 10,240 cases, including 1,280 per template. The last column gives the minimum number right across all 64 combinations of template and shift. These are repeated variants of the same transfers.

| Schedule | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | Worst /1,280 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Step 8 | 10,232 | 8,793 | 0 | 0 | 0 | 0 | 1,280 | 10,012 | 0 |
| Step 4 | 10,232 | 8,789 | 1,256 | 10,012 | 10,232 | 8,789 | 1,256 | 10,012 | 0 |
| Step 2 | 10,163 | 10,012 | 10,163 | 10,012 | 10,163 | 10,012 | 10,163 | 10,012 | 1,052 |
| Step 1 | 10,164 | 10,164 | 10,164 | 10,164 | 10,164 | 10,164 | 10,164 | 10,164 | 1,225 |
| Period only | 10,232 | 10,232 | 10,232 | 10,232 | 10,232 | 10,232 | 10,232 | 10,232 | 1,272 |
| Period plus extras | 10,232 | 10,232 | 10,163 | 10,216 | 10,232 | 10,232 | 10,163 | 10,216 | 1,238 |
| Period gate on 15 | 10,232 | 10,232 | 10,232 | 10,232 | 10,232 | 10,232 | 10,232 | 10,232 | 1,272 |

Only the three punctuation conditions passed the predeclared repair threshold. All preserved every aligned success. Step four leaves one quarter of the cases structurally impossible. Step two clears the 75% floor in every shift and wording, yet incurs the 69 aligned losses. Step one incurs 68. In 560 cases a step-one window produced the correct record and another beat it. Extra competition matters even when the event fits.

### Overlapping summaries

Every group reads up to four whole messages and forwards the highest scoring one. With step two, two messages normally go to two adjacent parents. A partial final group prevents dropping the end. We used overlapping groups at every higher level. Across all **573,440** schedule and case combinations, both disjoint and overlapping reductions gave the same bytes and winning start as each other. An independent flat scan reproduced all starts. A maximum with stable leftmost ties cannot change when the same ordered candidates are seen repeatedly. A parent that jointly processes two messages could behave differently.

| Text step | Leaf windows | Subword inputs per encoder | Parent counts by level, step 2 | All child reads, steps 4 / 2 | Stored bytes including leaves, steps 4 / 2 |
|---|---:|---:|---|---:|---:|
| 8 | 8 | 64 | 3 → 1 | 10 / 15 | 132 / 144 |
| 4 | 15 | 120 | 7 → 3 → 1 | 19 / 41 | 240 / 312 |
| 2 | 29 | 232 | 14 → 6 → 2 → 1 | 39 / 89 | 480 / 624 |
| 1 | 57 | 456 | 28 → 13 → 6 → 2 → 1 | 76 / 196 | 924 / 1284 |

Costs count 12 bytes per retained message, excluding pointers, scores outside the record, temporary buffers, model weights and E5 framing. The root alone is 12 bytes throughout. The 15-window controls cost the same as step four. Period only uses eight windows at offset zero and seven otherwise, leaving incomplete edge fragments out. The gate used one temporary eligibility bit to suppress extra windows before choosing each winner. It gives the same answer as period only. Our cache encoded 97,651 distinct blocks across schedules and rotations in 21.97 seconds including model setup on one RTX 3090. The scoring pass took 26.31 seconds including that setup. These are shared offline timings. The table describes logical per-passage work.

## Preservation and verification

Use [record.py](../dev/event_memory/record.py) to load the locked F674 heads, check both hashes and calibration, encode unique blocks and compare whole records. It accepts the controlled single-piece vocabulary. Student or encoder weights never changed. No closed evaluation was used. A first preflight failed because the replay check left the block index flat. We restored its row and block axes before admission and saved the failed check. The corrected replay matched 2,048/2,048 archived source triples. All fixed starts also reproduced the old positions across the full panel. The entire GPU pass was repeated, with all saved arrays identical. [Independent CPU audit](../dev/event_memory/window_audit.py) confirmed all seven schedules, occurrence counts and flat winners. Topic tests passed before and after.

Use `make all OUT=/fresh/windows` in this directory with archived F257, F258, F612 and F674 inputs. The target named `fit` runs frozen scoring only. The original used `make check`, admission under `events675`, `make fit audit` and `make gallery` with local mirrors. The [archive](/home/user/data/research/llm-fundamentals/exp_00675/001_windows/) contains the raw leaves, winning starts, provenance checks and timing. The offline explorer covers all four regular strides.

**Next** test whether two events can meet in a local parent, compare equal-cost placements and an unrestricted read, and check whether repeatedly forwarding the same child crowds out the other event.
