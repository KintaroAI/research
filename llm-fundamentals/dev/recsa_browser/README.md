# A story interrupted

Build the offline companion to [the recursive attention study](../../../RECSA_STUDY.md).
Use the same environment, unpacked F146 cache and numbered data
directories as the experiments. From the repository root, run

```sh
llm-fundamentals/dev/venv/bin/python -B llm-fundamentals/dev/recsa_browser/build.py \
    --cache /tmp/tinystories-f146
```

Open `~/data/research/2026-12-30-recsa/index.html` directly. The ZIP
includes this file, both CSV exports and a SHA-256 manifest.
When F442 and F457 are present, the build checks their standalone views
and packages them with the guide. F458 adds two incremental modes to the
speed chart. Each point shows the mean of two medians at one length,
including vocabulary scoring. Prompt measurements exclude it. Override
`--cache`, `--data` or `--output` when needed. The data argument
points to the folder containing the `exp_*` entries. The default set
of reports comes from the study's evidence list. For a running study,
`--ids` accepts explicit experiment numbers whose tags have been pushed.
The core measurements require F423, F429, F431, F435, F438, F441, F444
and F445. The F257 tokenizer, F228 and F242 probes and their TinyStories
source are also required for the prompt excerpts.

Each report and its plan must match the experiment tag. We require
matching run and verification digests. The browser reconstructs the
strict decisions from each pair's actual log probabilities and checks
the totals against the corresponding reported scores. Opening a report
or a local archive path uses no network. Code links refer to GitHub.

To exercise filters, lengths, choice controls, reports and narrow
screens, use Node with Playwright and Chromium installed. Optionally
pass an existing screenshot folder as a second argument.

```sh
node llm-fundamentals/dev/recsa_browser/check.cjs ~/data/research/2026-12-30-recsa
```

The generation comparison uses F468's sampled continuations.
Each item checks the exact prompt hash, count of shared IDs,
sample lengths and all aggregate counts before decoding the two
strings. A change after a few words can redirect a whole story.
Only the text and measurements are embedded in the guide. The
complete logits remain in the numbered data archive.

When F481 is included, the archive explorer verifies the same counts
in F479 and F481 before plotting the four bank sizes. Click a row
to inspect retained, lost and added hits as well as address storage.
The confidence controls use the six F483 policies on the F476
questions. The missing and present columns share identical questions.
The browser displays a replay of frozen results. Changing a control
does not start a model or search over new passages.

F492 matches the last 512 targets per window to the same reader
inputs reset at 4K. The display checks every plotted mean against
the archived loss arrays. F498 compares five frozen replacements
on 64 other windows. Select one strategy to track its rank as the
criterion changes from matching the original probability distribution
to predicting the actual next subword.

F508 adds the width comparison. It derives the post hoc distance
split from the actual leaves of Recent16 and recounts the intersection
with the original dense wins. Both score budgets exclude indexing and
projection. F509 compares true and unrelated older summaries, holding
age and multiplicity fixed. F510 shows the effect of moving the
supplied group to a nearer position. The link under that chart opens
the corresponding reader for the currently selected story.

In the 16K story selector, a dagger denotes a position supplied by
the experiment. F511 tries fixed distances with those hints. F512
and F515 use the same tree and scan proposals at two different
apparent distances. Each entry checks alignment to the original
story and both target names before displaying the margins.

F513 adds a borrowed opening schedule to the width chart. F514 and
F516 separate correct addresses, correct answers after each edit and
full-vocabulary wins on 384 other stories. The build verifies the
answers against the supplied group whenever a locator hits the cue.
Under Retrieval, open a first-panel example to compare a successful
reader, a failure after access and a failure to find an otherwise
usable clue. Each click steps through actual paired predictions.

The F516 name switcher uses saved token IDs, predictions and
locations on the other 384 stories. It shows each reader's highest
ranked token. Row 7 was chosen to illustrate the difference between
finding a group and using it. The selector also offers every miss
and every failure after a correct lookup.

When all F415 through F518 are included, the expandable overview
embeds the synthesis from RECSA_STUDY.md. Its numbered report links
work offline. The published strong result with a supplied address
is explicitly separate from the learned locator's performance.
