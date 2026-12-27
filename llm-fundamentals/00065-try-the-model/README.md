# F00065 · Try the model one prompt at a time

**Complete · 2026-12-27** · Source `exp/00065` · [Plan](../tasks/00052-try-the-model.md) · [Exporter](../dev/try_model.py) · [Makefile](Makefile)

[Open the offline model](/home/user/data/research/llm-fundamentals/exp_00065/comparison.html) · [Scores](/home/user/data/research/llm-fundamentals/exp_00065/summary.json) · [Row means](/home/user/data/research/llm-fundamentals/exp_00065/rows.json) · [Portability checks](/home/user/data/research/llm-fundamentals/exp_00065/audit.json)

**The mixture beat both alternatives on average. The count tree alone
won both story tests.** Starting fresh on each row cost the mixture
0.00081 bits per character against carrying the neural split between rows.
The larger difference came from which text the models were predicting.

## Try it

Open `~/data/research/llm-fundamentals/exp_00065/comparison.html` in a
browser. The file contains the actual frozen models. It works offline.

* **Mixed** opens with the little bear asking for help. The tree prefers
  **a**. The neural pair prefers **t** strongly enough that **t** wins
  the mixture, 19.29% to 18.07%. Select either character to see the votes.
* Click **Next lead change**. At character 12, the d in “said”, Live
  had given that d a 98.43% chance and Saved only 17.52%. Saved's share of the
  neural vote falls from 68.61% to 28.17%. The lead changes again at
  characters 42 and 70. Both networks always run.
* Move the marker to an earlier character. The page shows the forecast
  that used only that prefix. **Keep this prefix** lets you continue from
  there. **Top +1** adds the favorite. **Sample +12** draws up to twelve
  characters from successive forecasts. Each new letter influences the
  next step. **Undo** removes that addition. **Copy** copies the visible
  prompt, including any trailing space.
* Try **Story** and inspect the tree. The five-character ending
  `·the·` is absent, but the longer `der·the·` still contributes 64
  observations. A dot in the ending display represents a space.

The editor accepts lowercase letters and ordinary spaces only. The whole
prompt including any additions fits in 128 characters. Shorten it to
continue at the limit. The story and mixed prompts are illustrations.
The Shakespeare example uses a normalized line from Romeo and Juliet.
None of the three examples is scored as a probe.

## One change to inference

Reuse [F00059](../00059-packed-branches/README.md)'s 3,883,640-byte
packed count tree. It stores 163,109 contexts from the two training
texts including the root. Starting uniform over 27 characters, visit
the root and all available suffixes through length eight. At each match,
combine its counts with the preceding probability distribution weighted
as eight observations per distinct successor. Keep searching at longer
lengths after a miss. For one to seven input characters, the page
extends this rule using only the suffixes available.

Use both final [F00053](../00053-long-absence/README.md) SG Winner
Transformers. SG learned Tiny Shakespeare first, then GPT-4 TinyStories,
with later returns to both. Saved began from a moving average of an
earlier model. The final update counters were 9,181 for Live and 291 for
Saved. Both have 562,176 parameters. Both networks and the tree remain
frozen. Only earlier characters inform prediction, with no source labels.

**Pair** normalizes each network's logits over space and lowercase a to z.
The first character provides context. Each prompt starts with an equal
neural split. Given Saved weight s and the two probabilities for a newly
observed character x, update only after observing x.

    posterior = s × Saved(x) / ((1 − s) × Live(x) + s × Saved(x))
    next s = (1 + 254 × posterior) / 256

This allows a 1/256 switch chance after each answer. **Mix** uses 75% of
the tree distribution and 25% of Pair. The original filter in
[F00054](../00054-tree-after-learning/README.md) and F00059 started fresh
once per probe. Here it restarts on every row. No input crosses rows
under either condition. The page caches keys and values only for an
unchanged prefix. Editing a character invalidates all later positions.

## Results

Each row contains 129 real characters. Score the same targets 8 through
128 as F00054. The first seven answers still inform the neural weights.
Each original probe has 61,952 scored targets, each later probe 30,976.
Lower bits per character are better. The mean gives each probe equal
weight. Savings are tree loss minus mixture loss.

| Probe | Tree | Live | Saved | Pair | Mix | Savings |
|---|---:|---:|---:|---:|---:|---:|
| Original Shakespeare | 2.36294 | 2.89721 | 2.48249 | 2.47610 | **2.24261** | +0.12033 |
| Original stories | **1.42620** | 1.79950 | 2.58826 | 1.80439 | 1.44661 | −0.02041 |
| Later Shakespeare | 2.28609 | 2.83941 | 2.43295 | 2.42847 | **2.19167** | +0.09442 |
| Later stories | **1.35095** | 1.72541 | 2.59690 | 1.73091 | 1.37178 | −0.02083 |
| **Mean** | 1.85655 | 2.31538 | 2.52515 | 2.10997 | **1.81317** | +0.04338 |

The mean passed by 0.04338 against Tree and 0.29680 against Pair.
The every-probe test failed on both story comparisons against Tree.
On Shakespeare the tree already beat the neural pair on its own,
yet adding neural probability improved both scores. The same allocation
hurt on stories. We kept the original mixture weight throughout.

### Cost of starting fresh

Positive costs mean the reset made prediction worse. Saved share is its
mean fraction of the neural vote on matched positions, before applying
the 25% neural weight.

| Probe | Continuous pair | Pair cost | Continuous mix | Mix cost | Saved share after reset |
|---|---:|---:|---:|---:|---:|
| Original Shakespeare | 2.47390 | +0.00220 | 2.24155 | +0.00106 | 83.76% |
| Original stories | 1.80142 | +0.00297 | 1.44592 | +0.00068 | 8.35% |
| Later Shakespeare | 2.42622 | +0.00225 | 2.19067 | +0.00100 | 84.50% |
| Later stories | 1.72827 | +0.00264 | 1.37127 | +0.00051 | 6.93% |
| **Mean** | **2.10746** | **+0.00251** | **1.81235** | **+0.00081** | **45.88%** |

These are four familiar open probes under one training order. They test
next-character loss. Generated text may wander or invent spellings.
We have no quality score for free generation, unfamiliar sources or the
shorter-than-eight extension. Changes in neural weight measure predictive
evidence and leave the model parameters untouched.

## What runs locally

The [engine](../dev/try_model.js) reads the packed suffix tree directly
and implements the three causal blocks, including the middle block's
200-unit normalization and the tied input and output embedding. It
executes the original float32 parameters with JavaScript number arithmetic.
The [page](../dev/try_model.html.in) embeds 4,497,408 bytes of neural
weights plus the count image as base64. The complete HTML is 11,228,673
bytes. The source tree contains code and templates. Generated model bytes
stay in the data folder.

To inspect a prompt from the repository root, run the matching
[Node reader](../dev/try_model_cli.js). The trailing space matters.

```sh
node llm-fundamentals/dev/try_model_cli.js \
  "$HOME/data/research/llm-fundamentals/exp_00065/comparison.html" "once upon a "
```

The command prints all 27 choices, weights and matched endings. It checks
the embedded engine against the local source and reads the HTML as data.
The browser needs only the HTML.

## Verification and reproduction

The exporter and [audit](../dev/check_try_model.py) checked both update
counters, model hashes, packed bytes and the exact 1,536 open rows. F00054 retained
only the two endpoint texts per probe in its example archive. We rebuilt
the full rows with its original corpus reader and checked every probe
digest. The tree, continuous pair and continuous mixture reproduced all
12 archived controls within 0.000000027 bits per character. An independent
filter calculation checked all 196,608 prediction steps and 185,856
scored targets.

JavaScript ran the first and last rows of every probe. Across 1,024
prefixes, all 138,240 probabilities agreed with float64 PyTorch and a
scalar count reader within 8.2 × 10⁻¹⁵. The largest prior or posterior
difference was below 1.2 × 10⁻¹⁴. All 5,120 top choices and 8,992 suffix
lookups agreed, including the 56 short prefixes. This passed the 10⁻⁸
probability and weight limits and 10⁻¹⁰ normalization limit.

From this directory run the following with the earlier F00053, F00054
and F00059 archives under `ROOT`, the same local corpus files as F00054,
Python with NumPy and CPU PyTorch, and Node. The optional browser check
uses Playwright with Chromium.

```sh
out=$(mktemp -d)
make test run page verify OUT="$out"
make browser OUT="$out"
```

All seven [Python tests](../dev/test_try_model.py) and the
[JavaScript checks](../dev/test_try_model.js) passed. The [offline browser
test](../dev/test_try_model_browser.js) exercised 1,240, 880, 760, 390
and 320 pixel layouts. It checked 10,125 displayed probabilities, 600
ending rows, 15 lead changes, edits, prefix reuse, sampling, undo, copy
and rejection of invalid and overlong text. Repeated CPU runs reproduced
the scores and the exported page. The archive passed checksums and a
fresh verification.
