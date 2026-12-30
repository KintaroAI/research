# F418 · Hidden prediction helps another Transformer predict the next words

**Transfer passed. Both predictive writers lost to simple pooling.** · `exp/00418`
[Plan](../tasks/00406-subword-bridge.md)
· [Gates](../tasks/00406-subword-bridge.json)
· [Adapter](../dev/listener_adapter.py)
· [Study](../dev/subword_listener.py)
· [Scoring](../dev/listener_score.py)
· [Tests](../dev/test_subword_listener.py)
· [CPU audit](../dev/audit418.py)
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00418/001_bridge/verified.json)

**Teaching the writer to predict a hidden neighbor saved the recipient
0.1673 bits per subword** compared with training the writer to copy
alone. When the message contained none of the eight target IDs, the
saving was still 0.1512 bits. A simpler message won overall. Give
the recipient the mean of its own first 15 input embeddings and
the final one separately. With that pair it saved 0.4055 bits per
subword over the best tested tree.

## Pass two positions between Transformers

[F388](../00388-subword-transferread/README.md) asked a new reader
to order four touching pieces. Here the recipient gets one piece
and predicts the actual words that follow. The sender is a frozen
tree. It merges two groups of eight TinyStories subwords into two
vectors with 256 FP16 coordinates each. Neither the original words
nor the sender's heads go to the recipient. A new 526,336-parameter
adapter converts the message into two input positions for the
separately trained, frozen [F258](../00258-subword-dense/README.md)
language model.

* [Copy](../00327-subword-sibling/README.md) practiced reconstruction.
  **Sibling** additionally predicted the hidden neighbor's vector on
  clean text. **Shift** gave that same objective an unrelated target.
  [Split](../00354-subword-relative/README.md) also practiced direction
  and contrast. Each writer made 8,192 updates starting at F314 Eight.
* **Pool** averages the recipient's word embeddings for the first 15
  IDs and keeps the last embedding separate. **Last** supplies the last
  two embeddings. **Blank** supplies the same pair for every input.
  Each has a trained adapter with the same initialization and schedule.
* **Full** and **Tail** read respectively all 16 literal IDs and
  the last two directly, without adapters. The trees reduce reader
  positions to two but need 1,024 message bytes versus 28 bytes for
  all 16 packed IDs, before accounting for weights and writing.

Use one seed and the same 4,096 updates per adapter, four passes
of 262,144 [F379](../00379-subword-arrange/README.md) windows.
Train to predict the next eight subwords. Score all eight on 8,192
[F348](../00348-subword-gap/README.md) stories, revealing each
answer only after predicting it. Also score positions 17–24 with
the intervening actual subwords visible. Lower bits are better.

| Source | First ID | Next 8 | After 16 visible | Next 8 with no shared ID |
|---|---:|---:|---:|---:|
| Copy | 6.2903 | 4.4944 | 3.0702 | 4.7114 |
| Shift | 6.2838 | 4.4921 | 3.0696 | 4.7092 |
| Sibling | 5.8796 | 4.3272 | 3.0559 | 4.5602 |
| Split | 5.6194 | 4.1946 | 3.0427 | 4.4374 |
| Pool | 4.7100 | **3.7891** | 2.9837 | 4.0840 |
| Last with adapter | 4.9427 | 4.0900 | 3.0487 | 4.2977 |
| Blank | 9.1798 | 5.1039 | 3.0876 | 5.3246 |
| Tail without adapter | 5.2083 | 4.2215 | 3.0494 | 4.4220 |
| Full, 16 positions | 3.1544 | 3.0628 | 2.7667 | 3.4904 |

Sibling preserved 38.05% of Full's advantage over Blank. Split
preserved 44.55%. Split edged out two raw literal IDs. Training the
same adapter on just those two IDs reversed that result. Both trees
failed the practical test against these alternatives and Pool.
The comparison gives Pool access to the recipient's own embeddings.
The trees must cross between two different learned representations.

## What traveled beyond the final two IDs?

For 4,441 stories, at least one other story ended its source
fragment with the same two IDs. Exchange complete messages within
each of those 1,083 groups and keep the listener's target fixed.
This tests evidence beyond those two IDs. The raw-tail and trained
last-two controls were unchanged, as expected. Copy lost 0.1573 bits
per ID, Sibling 0.2829, Split 0.4351, Pool 0.8903 and Full 1.9463.

| Bits saved by the writer against each control | Sibling [95% interval] | Split [95% interval] |
|---|---:|---:|
| Copy | +0.1673 [0.1608, 0.1739] | +0.2999 [0.2912, 0.3087] |
| Shift | +0.1649 [0.1582, 0.1715] | +0.2975 [0.2888, 0.3064] |
| Blank | +0.7767 [0.7644, 0.7892] | +0.9093 [0.8963, 0.9222] |
| Same ending, exchanged message | +0.2829 [0.2637, 0.3020] | +0.4351 [0.4108, 0.4590] |
| Copy, no shared ID | +0.1512 [0.1322, 0.1704] | +0.2740 [0.2496, 0.2982] |
| Same ending, target ID in neither source | +0.3174 [0.2927, 0.3411] | +0.4783 [0.4470, 0.5083] |
| Copy, after 16 visible | +0.0143 [0.0123, 0.0164] | +0.0275 [0.0246, 0.0303] |
| Last | −0.2371 [−0.2503, −0.2239] | −0.1046 [−0.1176, −0.0916] |
| Tail | −0.1057 [−0.1191, −0.0921] | +0.0269 [0.0131, 0.0403] |
| Pool | −0.5381 [−0.5508, −0.5252] | −0.4055 [−0.4176, −0.3935] |

The strict no-shared-ID test covers 1,053 whole stories. The
matched restriction covers 24,799 individual targets absent from
both sources. Intervals use 5,000 paired draws by story or whole
ending group. The first six comparisons passed their registered
margins for both writers. Their gains over Copy were much smaller
after 16 intervening IDs were visible. These short predictions
could exploit grammar and local associations. They do not
demonstrate an independent vocabulary of concepts.

## Did the language model see these examples?

None of the 8,192 complete 24-ID source and target combinations
matched a training window used by the new adapter. An additional
check of the full F257 training stream found 11 complete matches,
199 sources and 2,765 eight-ID continuations. Keep only the 5,344
stories where neither the source nor the continuation occurred.
On those, Copy scored 5.0976, Sibling 4.9422, Split 4.8140, and
Pool 4.3989 bits. This is a sensitivity check outside the primary
decision. Shorter expressions can still recur.

## Reproduce

Use source `12f0be63` and the archived F257, F258, F327, F348,
F354 and F379 outputs. Choose a fresh `OUT`, run
`make test preflight`, check admission, then `make run verify`
on GPU 1, the RTX 4090. The writer's decoder recovered 8,190/8,192
messages for Copy, Shift and Sibling, and 8,189 for Split, above
99% for every tree. Full saved 4.6975 bits per ID over a half-panel
message exchange on 512 separate pilot stories. Qualification also
checked first-prediction isolation and one disposable update per
adapter. Six CPU tests passed. Reopening the seven checkpoints
reproduced the output arrays. A separate CPU calculation checked
training schedules, sample logits, all costs, groups, intervals
and decisions. The closed exam stayed sealed.

The seven fits spent 83.9 seconds in their update loops, excluding
encoding, setup, readout and verification. Both development suites
passed. To repeat the overlap check from `llm-fundamentals/dev`
with the default data paths, use the [overlap script](../dev/listener_overlap.py)
and [reference counts](/home/user/data/research/llm-fundamentals/exp_00418/sensitivity.log).

```sh
data="$HOME/data/research/llm-fundamentals"
venv/bin/python listener_overlap.py \
  "$data" "$data/exp_00418/001_bridge"
```
