# F00115 · Can the saved learner resume practice?

**Complete · 28 December 2026** · Source `exp/00115` (`a443aee0`) · [Plan](../tasks/00103-wake-parent.md) · [Training](../dev/wake_parent.py) · [Reproduce](Makefile)

**The two learners divided practice almost perfectly.** Across
four related streams, moving took all 65,432 changed passages
after activation. Saved took **64,367 of 64,368** ordinary returns.
The changed spelling lost at most 0.00027 bits per character on
return. Sending every update to moving lost 0.51029–0.55537.

**All four missed the full target.** Winner learned ordinary
stories more slowly on return. It beat skipping those updates
by 0.03003–0.03872 but trailed always updating moving by
0.03006–0.03741. The allowed gap was 0.03. Final ordinary
tests also missed by this criterion. Splitting saved a skill
at a measurable cost on the other.

[Follow each update](/home/user/data/research/llm-fundamentals/exp_00115/001_wake/comparison.html) · [Losses and decisions](/home/user/data/research/llm-fundamentals/exp_00115/001_wake/summary.json) · [Model states](/home/user/data/research/llm-fundamentals/exp_00115/001_wake/)

## What determines an update?

Start with [F113 Recent](../00113-protect-return/README.md).
SG learned Shakespeare then GPT-4 stories. GS learned in reverse
order. Both have four frozen originals already familiar with
exchanging i and o. One moving learner practiced on 32,768
normalized GPT-3.5 stories, H. Continue with 32,768 more. On
Early change the spelling to Hio after 276 passages. Late
changes after 308. Restore ordinary spelling 16,384 passages
later. The two offsets share almost all text and one seed, 2701.

Use the original with lowest loss among those invited by Table
25 on 32 observed targets. When a previously rare original wins
at least 24 of the latest 32 prefixes, keep a recent snapshot.
F113's alarm requires fewer than 64 wins in the preceding
256. The alarm takes effect **after** the current update.
Plain stayed silent over 32,768 passages in both orders. Reuse
those controls and the identical early history of each change.

| Stream | Alarm | Snapshot | Changed updates in snapshot | Moving took after alarm during exchange | Saved took on return |
|---|---:|---:|---:|---:|---:|
| SG/Early | 302 | 256 | 0 | 16,358 | 16,108 / 16,108 |
| SG/Late | 335 | 320 | 12 | 16,357 | 16,075 / 16,076 |
| GS/Early | 303 | 256 | 0 | 16,357 | 16,108 / 16,108 |
| GS/Late | 332 | 320 | 12 | 16,360 | 16,076 / 16,076 |

Every forecast uses true preceding characters. The two learners
compete on total loss over 128 targets **only after** making all
predictions for this passage. The better copy gets one AdamW
step with its own inherited moments and clock, at effective rate
0.0001. Moving wins ties. No replay, label or switch time informs
the decision. In the viewer choose SG, Late and Winner. The only
moving update after the return came on its 2,746th passage.

- **Winner** lets either copy learn.
- **Skip** leaves both unchanged whenever saved wins.
- **Always** uses the same two slots but always trains moving.
- **None** removes the backup. **Store** offers the opening copy
  permanently. Both train moving as in Always.

## Retention and acquisition

Start each 96-target suffix with equal probability on the best
invited original and each available learner. After predicting a
character multiply each weight by its likelihood of the observed
character and normalize. Each continuation costs at most log₂(3)
extra bits over its best available participant. On a 96-target
suffix this bounds old loss relative to the invited original
by 0.01651 bits per character rounded to five decimals. Retaining
the originals accounts for that protection.

Test the two spellings of the same 512 passages immediately before
the change, just before the return and at the end. Lower is better.
Worst old is the largest increase over the invited original across
the middle and final tests of six older skills.

| Stream | Update | H open | H middle | H end | Hio open | Hio middle | Hio end | Worst old | Test |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SG/Early | None | 1.68606 | 2.10974 | 1.59132 | 2.21804 | 1.64931 | 2.20244 | 0.01042 | end-S |
| SG/Early | Always | 1.68606 | 1.69162 | 1.59228 | 2.21804 | 1.65541 | 2.20854 | 0.01651 | Sio |
| SG/Early | Skip | 1.68606 | 1.69162 | 1.69162 | 2.21804 | 1.65541 | 1.65541 | 0.01277 | S |
| SG/Early | Winner | 1.68606 | 1.69162 | 1.63147 | 2.21804 | 1.65541 | 1.65541 | 0.01299 | end-S |
| SG/Late | None | 1.68775 | 2.10914 | 1.59235 | 2.21804 | 1.64697 | 2.20265 | 0.01042 | end-S |
| SG/Late | Always | 1.68775 | 1.69698 | 1.59363 | 2.21804 | 1.65306 | 2.20843 | 0.01651 | Sio |
| SG/Late | Skip | 1.68775 | 1.69698 | 1.69698 | 2.21804 | 1.65306 | 1.65306 | 0.01282 | S |
| SG/Late | Winner | 1.68775 | 1.69698 | 1.63153 | 2.21804 | 1.65306 | 1.65333 | 0.01300 | end-S |
| GS/Early | None | 1.64860 | 2.10804 | 1.57643 | 2.14404 | 1.62162 | 2.13191 | 0.01042 | end-S |
| GS/Early | Always | 1.64860 | 1.65437 | 1.57443 | 2.14404 | 1.62772 | 2.13800 | 0.01651 | Sio |
| GS/Early | Skip | 1.64860 | 1.65437 | 1.65437 | 2.14404 | 1.62772 | 1.62772 | 0.01596 | end-S |
| GS/Early | Winner | 1.64860 | 1.65437 | 1.60643 | 2.14404 | 1.62772 | 1.62772 | 0.01596 | end-S |
| GS/Late | None | 1.64879 | 2.10795 | 1.57699 | 2.14389 | 1.61849 | 2.13123 | 0.01042 | end-S |
| GS/Late | Always | 1.64879 | 1.65741 | 1.57513 | 2.14389 | 1.62459 | 2.13730 | 0.01651 | Sio |
| GS/Late | Skip | 1.64879 | 1.65741 | 1.65741 | 2.14389 | 1.62459 | 1.62459 | 0.01594 | end-S |
| GS/Late | Winner | 1.64879 | 1.65741 | 1.60640 | 2.14389 | 1.62459 | 1.62459 | 0.01594 | end-S |

All four gained more than 0.51 on Hio by the middle. Winner
kept ordinary H within 0.00924 of opening at that point and
improved it thereafter. For Hio, Skip and Winner both protected
the changed skill. In SG/Late one more moving update raised
Winner's final Hio loss by 0.00027.

### How much did each learner retain?

Here are the individual copies and the alternative two-bit
reader from F113, labeled Guard. It selects a learner only
if it beats the invited original by more than two prefix bits.
The adaptive mixture above uses the same forecasts. Each
learner alone lost heavily on other skills. The original
remains necessary for the old-skill guarantee.

| Stream | Update | Reader | H middle | H end | Hio middle | Hio end | Worst old end |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SG/Early | Always | moving | 2.77493 | 1.58110 | 1.63906 | 2.71329 | 1.48417 |
| SG/Early | Winner | moving | 2.77493 | 2.77493 | 1.63906 | 1.63906 | 1.53780 |
| SG/Early | Winner | saved | 1.67530 | 1.61497 | 3.10566 | 3.20205 | 1.73080 |
| SG/Early | Winner | guard | 1.73862 | 1.66319 | 1.67405 | 1.67753 | 0.01928 |
| SG/Late | Always | moving | 2.77430 | 1.58214 | 1.63665 | 2.71797 | 1.48569 |
| SG/Late | Winner | moving | 2.77430 | 2.77330 | 1.63665 | 1.63692 | 1.53003 |
| SG/Late | Winner | saved | 1.68061 | 1.61504 | 3.00435 | 3.18166 | 1.72123 |
| SG/Late | Winner | guard | 1.74737 | 1.65957 | 1.67530 | 1.68307 | 0.01862 |
| GS/Early | Always | moving | 2.79083 | 1.56621 | 1.61152 | 2.70475 | 1.44468 |
| GS/Early | Winner | moving | 2.79083 | 2.79083 | 1.61152 | 1.61152 | 1.57902 |
| GS/Early | Winner | saved | 1.63819 | 1.59008 | 3.08625 | 3.15070 | 1.79763 |
| GS/Early | Winner | guard | 1.69719 | 1.63887 | 1.66216 | 1.67267 | 0.02176 |
| GS/Late | Always | moving | 2.78442 | 1.56676 | 1.60824 | 2.69904 | 1.44235 |
| GS/Late | Winner | moving | 2.78442 | 2.78442 | 1.60824 | 1.60824 | 1.58921 |
| GS/Late | Winner | saved | 1.64132 | 1.59005 | 2.96068 | 3.13323 | 1.78782 |
| GS/Late | Winner | guard | 1.69894 | 1.64054 | 1.65711 | 1.66337 | 0.02176 |

## Learning on return

Show suffix losses on the live stream before updates. The first
64 returning passages are included in the whole return. Updates
include ordinary passages before detection. Saved wins count
full-passage comparisons when the backup is available.

| Stream | Update | Exchange | First 64 back | Return | All | Saved wins on exchange | Saved wins back | Moving updates | Saved updates | Targets |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SG/Early | None | 1.71511 | 2.12390 | 1.63628 | 1.67611 | 0 | 0 | 32768 | 0 | 10,054,080 |
| SG/Early | Store | 1.72120 | 1.72915 | 1.62412 | 1.67308 | 3 | 3719 | 32768 | 0 | 14,248,384 |
| SG/Early | Always | 1.72119 | 1.72714 | 1.62378 | 1.67301 | 0 | 3760 | 32768 | 0 | 14,209,728 |
| SG/Early | Skip | 1.72119 | 1.72714 | 1.69509 | 1.70806 | 0 | 16108 | 16660 | 0 | 14,209,728 |
| SG/Early | Winner | 1.72119 | 1.72632 | 1.66119 | 1.69139 | 0 | 16108 | 16660 | 16108 | 14,209,728 |
| SG/Late | None | 1.71541 | 2.11385 | 1.63674 | 1.67648 | 0 | 0 | 32768 | 0 | 10,054,016 |
| SG/Late | Store | 1.72150 | 1.71605 | 1.62444 | 1.67338 | 3 | 3726 | 32768 | 0 | 14,248,320 |
| SG/Late | Always | 1.72149 | 1.72348 | 1.62509 | 1.67380 | 0 | 3462 | 32768 | 0 | 14,205,440 |
| SG/Late | Skip | 1.72149 | 1.72348 | 1.69975 | 1.71043 | 0 | 16076 | 16692 | 0 | 14,205,440 |
| SG/Late | Winner | 1.72149 | 1.72439 | 1.66102 | 1.69143 | 0 | 16075 | 16693 | 16075 | 14,205,440 |
| GS/Early | None | 1.67867 | 2.11386 | 1.61227 | 1.64577 | 0 | 0 | 32768 | 0 | 10,049,344 |
| GS/Early | Store | 1.68476 | 1.69350 | 1.59870 | 1.64205 | 4 | 4133 | 32768 | 0 | 14,243,648 |
| GS/Early | Always | 1.68475 | 1.68928 | 1.59860 | 1.64209 | 0 | 4171 | 32768 | 0 | 14,204,864 |
| GS/Early | Skip | 1.68475 | 1.68928 | 1.65973 | 1.67214 | 0 | 16108 | 16660 | 0 | 14,204,864 |
| GS/Early | Winner | 1.68475 | 1.68757 | 1.62970 | 1.65738 | 0 | 16108 | 16660 | 16108 | 14,204,864 |
| GS/Late | None | 1.67875 | 2.06158 | 1.61220 | 1.64576 | 0 | 0 | 32768 | 0 | 10,049,536 |
| GS/Late | Store | 1.68484 | 1.66900 | 1.59865 | 1.64206 | 2 | 4135 | 32768 | 0 | 14,243,840 |
| GS/Late | Always | 1.68483 | 1.66859 | 1.59950 | 1.64257 | 0 | 4007 | 32768 | 0 | 14,201,344 |
| GS/Late | Skip | 1.68483 | 1.66859 | 1.66351 | 1.67398 | 0 | 16076 | 16692 | 0 | 14,201,344 |
| GS/Late | Winner | 1.68483 | 1.66687 | 1.62955 | 1.65732 | 0 | 16076 | 16692 | 16076 | 14,201,344 |

Winner matched Always on the entire changed phase. It stayed
within 0.00835 of Store during the first 64 returning passages
and beat Skip across the return by more than the prespecified
0.01 in every case. Its remaining failures are visible below.
Positive numbers mean worse than Always.

| Stream | Return excess | Final H excess |
|---|---:|---:|
| SG/Early | 0.037408 | 0.039194 |
| SG/Late | 0.035931 | 0.037905 |
| GS/Early | 0.031107 | 0.032002 |
| GS/Late | 0.030059 | 0.031271 |

Without a backup, None lost heavily in the first 64 ordinary
passages. Always had the same backup as Winner, recovered quickly
and ultimately did better on H. Its moving copy had practiced
on all of the changed stories. Saved had seen only zero or
twelve. These comparisons leave open how much of the return
advantage comes from sharing language knowledge across spelling
changes. Test two readings of a single learner through a learned
letter permutation.

## Cost and reproduction

The Targets column counts deployed forecasts with reusable
prefixes. Charge 32 per invited original, another 96 for the
selected original and 128 per available learner. This excludes
offline tests, logging and redundant computation in the audit.
Both Always and Winner take 32,768 updates. Skip takes
16,660–16,692. With two learners active, the six sets of
562,176 float weights cost 13,492,224 bytes. Winner needs
8,994,816 more for the two pairs of moments, twice Always's
deployed requirement. Taking temporary copies still requires a
slot when no alarm fires. Counts exclude activations and tables.

Plan `0d3d091c` preceded implementation. Run `make -j2 run`,
then `make score page verify`. For a clean repeat point BASE and
UP at the reproduced F109 and F113 artifacts and OUT at a new
directory. Use `make compare REPEAT=...` from the initial run.
SG used a 3090, GS a 4090, PyTorch 2.10.0 with CUDA 12.8.

[Independent CPU verification](../dev/verify_wake.py) rebuilt
assignments, mixture losses, clocks, controls, costs and tests,
sampling predictions from every saved state. [Chromium](/home/user/data/research/llm-fundamentals/exp_00115/browser.log)
checked 90 windows and 1,200 measurements at each of six widths.
All 18 focused tests and the CUDA suite passed before and after.
A [repeat from the reproduced inputs](/home/user/data/research/llm-fundamentals/exp_00115/compare.log)
matched every saved model, optimizer, clock and loss array, plus
the summary and viewer. [Source hashes](/home/user/data/research/llm-fundamentals/exp_00115/source.sha256) · [Archive hashes](/home/user/data/research/llm-fundamentals/exp_00115/results.sha256).
