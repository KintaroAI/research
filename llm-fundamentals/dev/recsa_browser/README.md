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
