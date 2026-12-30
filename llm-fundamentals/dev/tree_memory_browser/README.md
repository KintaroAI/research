# Reading the tree memory experiments

Open the offline guide in a browser with JavaScript enabled. This viewer uses saved
predictions. No network, fitting or fresh inference is required. To reproduce
the numbers from source models, use the individual study instructions.

## Word neighborhoods

From this directory with the existing environment, use F286's Synopsis
dictionary and the published F328 and F331 measurements. The builder
reconstructs the messages, checks all 3,072 rankings against the measured
precision including ties, and tests the word averages. The visible nouns and
groups are for interpreting the results. They never enter an individual
address. Averaging across stories uses the known noun.

```sh
D="$HOME/data/research"
P="$D/2026-12-30-tree"
mkdir -p "$P"
../venv/bin/python -B test_neighbors.py
../venv/bin/python -B neighbors.py "$D" "$P/neighbors.html"
NODE_PATH="$HOME/node_modules" node qa-neighbors.js "$P/neighbors.html"
```

The last step uses Playwright with its Chromium browser. The page is
self-contained. The study index is needed only for the navigation link.

## Recovering the original text

For F324, F335, F343, F346, F357 and F367 select a passage, training condition, depth
and available recording precision. For F324 alone add `--base-only` to the build. Each highlighted position compares
the decoded subword ID with its original. Use this directory and the
environment above.

```sh
TREE_DATA="$D" ../venv/bin/python -B test_deep_guide.py
../venv/bin/python -B deep_guide.py --data "$D" -o "$P/deep.html"
NODE_PATH="$HOME/node_modules" node qa-deep.js "$P/deep.html"
```

## Varying the search budget

Use F257, F328 and F339. The builder checks the raw paths against
the study counts and recalculates recall for every condition. Run the
overview generator after building all pages.

```sh
../venv/bin/python -B search.py "$D" "$P/search.html"
NODE_PATH="$HOME/node_modules" node qa-search.js "$P/search.html"
../venv/bin/python -B overview.py "$P"
```

## Direction requests

Use the verified F257, F332, F344, F345 and F354 arrays. Recalculate both requests
for each middle piece and count correct and reversed selections.

```sh
../venv/bin/python -B direction.py "$D" "$P/direction.html"
NODE_PATH="$HOME/node_modules" node qa-direction.js "$P/direction.html"
../venv/bin/python -B overview.py "$P"
```

## Word trees

The F350, F351 and F353 page checks every group and both directions
of cross-bank retrieval from the saved word representations. Explore
the tree with the word selector or click on a leaf.

```sh
../venv/bin/python -B clusters.py "$D" "$P/clusters.html"
NODE_PATH="$HOME/node_modules" node qa-clusters.js "$P/clusters.html"
../venv/bin/python -B overview.py "$P"
```

## Story recall

Recounts 8,192 observed starts per panel and all F352 openings. Select
a false alarm or a refused record, then compare banks and per-subword
probabilities.

```sh
../venv/bin/python -B recall.py "$D" "$P/recall.html"
NODE_PATH="$HOME/node_modules" node qa-recall.js "$P/recall.html"
../venv/bin/python -B overview.py "$P"
```

## Put the pieces back in order

Recount all 24 candidate orders on three panels for both F359 and F369. The browser lets you
reorder the first 192 examples for each panel, then reveal the answer
or compare model forecasts. The scores use all eligible passages.

```sh
../venv/bin/python -B ordering.py "$D" "$P/ordering.html"
NODE_PATH="$HOME/node_modules" node qa-ordering.js "$P/ordering.html"
../venv/bin/python -B overview.py "$P"
```

## Search and ambiguous words

Recompute all six first-place scores on F364 and inspect all 4,096
questions in its first bank. The spelling examples come directly from
[F363](../../00363-subword-homographs/README.md)'s own checked page.

```sh
../venv/bin/python -B drift.py "$D" "$P/drift.html"
NODE_PATH="$HOME/node_modules" node qa-drift.js "$P/drift.html"
cp "$D/llm-fundamentals/exp_00363/001_homographs/examples.html" "$P/homographs.html"
../venv/bin/python -B overview.py "$P"
```

## Actor assignments

Copy F368’s separately checked viewer into the same directory.

```sh
cp "$D/llm-fundamentals/exp_00368/001_attachments/examples.html" "$P/attachments.html"
../venv/bin/python -B overview.py "$P"
```

## Tagged study index and CPU verification

Use the project's Python environment with markdown-it-py. Pass a list
of finished experiment numbers. For the full F324 through F414
study, run the following in Bash.
Choose a new directory for the verification logs. The test does not
fit a model. The F372 audit checks its blocked setup. Supply the
original TinyStories JSON directory under
`llm-fundamentals/dev/data/tinystories/TinyStories_all_data` as well
as the F146 byte cache. Some audits verify the JSON files directly.
Set `CACHE` to the absolute cache path. To recreate the cache from
here, run `../venv/bin/python -B ../story_corpus.py "$CACHE"` as in
[F257](../../00257-subword-corpus/README.md#reproduce).

```sh
numbers=({324..414})
LAST=414
../venv/bin/python -B reports.py "$D" "$P" "${numbers[@]}"
NODE_PATH="$HOME/node_modules" node qa-reports.js "$P/reports.html"
../venv/bin/python -B recheck.py "$D" "$CACHE" "$LOGS" "${numbers[@]}"
CHECK_LOGS="$LOGS"
```

The HTML file contains every included plan and report. Cross-links
work offline within this set. Code and older references open on GitHub
when online. The table lists the primary lab decision and the SHA-256
of the score file or blocked setup for each experiment.

## Picking a passage versus using it

Use F376 and F380 to separate search width and the reader's choice to use
a passage. The builder checks the saved decisions and costs for 3,840
questions with and without their source. Examples use the first five
cases per outcome in trial order. Only the width-64 study used all six rules.

```sh
../venv/bin/python -B admission.py "$D" "$P/admission.html"
NODE_PATH="$HOME/node_modules" node qa-admission.js "$P/admission.html"
```

## Who gave what?

Use the F257 vocabulary and the saved F377 and F378 scores. Check the
2,304 decoded English sentences, each pair of actor swaps, the two pilot
comparisons and all 4,352 choices. Choose “Charged / paid” to keep
the preposition fixed. Links such as
`roles.html#panel=Charge&case=9&method=Directed` reopen the selected example.

```sh
../venv/bin/python -B roles.py "$D" "$P/roles.html"
NODE_PATH="$HOME/node_modules" node qa-roles.js "$P/roles.html"
../venv/bin/python -B overview.py "$P"
```

## Changing the distance between pieces

F366 and F379 use the same shuffles. F384 uses a separate group
for ordering, with two tasks for each of 3,840 stories. The slider
replays each question's saved path scores. The pilot threshold
is the only one used to judge the experiment.

```sh
../venv/bin/python -B distances.py "$D" "$P/distances.html"
NODE_PATH="$HOME/node_modules" node qa-distances.js "$P/distances.html"
```

## Reading, repairing and comparing objectives

Use F257, F348, F381, F387, F393, F397 and F398. Add
`--routing-only` for F381, `--skip-loss` for F381 and F387
or `--skip-followups` to include F393 without F397 and F398.
Replay every one- and two-path decision in F381 and F398.
Recount F387 repairs, check F393 hidden angles and compare
F397 readouts at original and unit length. The interactive
examples cover the first 512 of 8,192 report fragments and
eight quotes per fragment. Tables cover the entire panel.

```sh
../venv/bin/python -B traverse.py "$D" "$P/traverse.html"
NODE_PATH="$HOME/node_modules" node qa-traverse.js "$P/traverse.html"
../venv/bin/python -B overview.py "$P"
```

## Reweighting a memory after each observed target

Use F386, F391 and F392. This checks all 15 policy and passage
combinations, then shows paired examples under both banks.
The rolling updates condition on the actual earlier answers.

```sh
../venv/bin/python -B mixture.py "$D" "$P/mixture.html"
NODE_PATH="$HOME/node_modules" node qa-mixture.js "$P/mixture.html"
../venv/bin/python -B overview.py "$P"
```

## Hidden prediction and two scales

Build the F388 and F373 views from the verified scores plus F257, F359, F371,
F379 and F384. The guide recounts orders, links, readback and paired intervals.
`scales.html#transfer` opens the reader comparison. `scales.html#scale` opens
the two levels. For a matched example, select the secondary sample on F388
and 16 subwords on F373. Select the same story number and spacing in both.

```sh
../venv/bin/python -B scales.py "$D" "$P/scales.html"
NODE_PATH="$HOME/node_modules" node qa-scales.js "$P/scales.html"
../venv/bin/python -B overview.py "$P"
```

## Verify tagged code and make the offline package

Run after the tests and audits above. Pass the root of the CPU recheck
logs, which can contain several disjoint batches. The numbers in the TSV
determine the required checks. Use the last included ID as LAST for a
continuous finished series. Omit the final flag for a partial guide.

```sh
../venv/bin/python -B package_guide.py "$D" "$CHECK_LOGS" "$P" "$P.zip" --through "$LAST"
(cd "$P" && sha256sum -c SHA256SUMS)
```

This compares the code hashes in each setup with the Git objects at the
corresponding tag. It checks the registered plan and specification, current
Makefile and report, the recorded result digest and the recheck status.
The resulting checks.zip includes those source hashes and the test and
audit logs. The outer package includes all the pages, the TSV and a
sources.zip with the tagged study files. Open index.html after unpacking.
The data, models and Python environment remain separate. After extraction,
`python3 check_release.py` checks every registered result reference,
source pin, plan and file checksum without a repository checkout or
third-party packages. This checks internal consistency. Compare the
listed commits with the remote tags to establish the source revision.

For each study, the source packer starts with the original module hashes
and the Python commands in its tagged Makefile. It adds local Python
imports recursively, includes the registered plan and report and refuses
to combine conflicting versions of a shared file. To check the extracted
source, unzip sources.zip into an empty directory and run the following
from there with the original Python environment active.

```sh
sha256sum -c SHA256SUMS
for dir in llm-fundamentals/[0-9]*-subword-*; do
    make --no-print-directory -C "$dir" test PYTHON="$(command -v python)" || exit 1
done
```

These are local unit tests. For an independent CPU audit, use
the same environment and supply the archived data, F146 cache
and raw JSON directory described above. For example, from the
extracted source directory with the environment active, run

```sh
DATA="$HOME/data/research/llm-fundamentals"
make -C llm-fundamentals/00414-subword-indexbits audit \
    PYTHON="$(command -v python)" CACHE="$CACHE" DATA="$DATA" \
    OUT="$DATA/exp_00414/001_indexbits"
```

## Reading messages after a writer update

Use F257, F396, F403 and F411. The browser recounts the lost and repaired
records from every saved read. Switch between archive and fresh
examples for all 2,048 passages. Rebuild the overview after
generating the new page.

```sh
../venv/bin/python -B versions.py "$D" "$P/versions.html"
NODE_PATH="$HOME/node_modules" node qa-versions.js "$P/versions.html"
../venv/bin/python -B overview.py "$P"
```

## Finding a quote across 8,192 stories

Use F257, F348, F398, F405, F410 and F412. Change the bank size
and see how often an exact quote gets into a shortlist.
Compare 14 readers on the same 4,096 example queries, then
inspect the totals for all 65,536 questions. The generator
checks every scored address, answer and shortlist count
against the saved reports.

```sh
../venv/bin/python -B bank.py "$D" "$P/bank.html"
NODE_PATH="$HOME/node_modules" node qa-bank.js "$P/bank.html"
../venv/bin/python -B overview.py "$P"
```

## Comparing index sizes with exact text

Use F257, F386, F408 and F414. Recount storage from the saved arrays
and compare prediction gains with the saved likelihoods. The example
browser contains all 3,840 paired stories and their two finalists at
each precision. The query filter changes the examples alone.

```sh
../venv/bin/python -B storage.py "$D" "$P/storage.html"
NODE_PATH="$HOME/node_modules" node qa-storage.js "$P/storage.html"
../venv/bin/python -B overview.py "$P"
```

## Read the study as a whole

After building all the pages and the complete F324–F414 register,
render the findings directly from the repository study. The builder
resolves each experiment link through the checked TSV. The browser
test checks the citations, small-screen layout and links to the
offline register. Rebuild the landing page last.

```sh
../venv/bin/python -B findings.py "$P"
NODE_PATH="$HOME/node_modules" node qa-findings.js "$P/findings.html"
../venv/bin/python -B overview.py "$P"
```

Then use the [package instructions](#verify-tagged-code-and-make-the-offline-package).
F333, F342, F345, F381 and F411 also include the separate CPU
recount files in their tagged Makefiles.
