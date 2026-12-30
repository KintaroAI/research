# Offline browser for the subword study

## Read the study

Extract **all of `2026-12-30-subword.zip`** into a new directory.
Open `2026-12-30-subword/index.html` in a browser with JavaScript
enabled. The controls use saved measurements and predictions.
Start with **Read the findings** for the main results.
You can disconnect from the network. No server, Python installation
or model is needed to read the pages.

Try **Inspect the copies** to compare individual tokens with complete
passages. On **Cross the writers and readers**, compare readback under both
directions of a version change. On **Inspect the name choices**, try
opening every passage, then just the two the search picked.
Search for **F310** under **Experiment reports** to see how
often the selected story was also read back correctly. Search covers
report numbers and titles. A verified result can describe a failed
test. Read the verdict at the top of the report.

Keep `2026-12-30-subword/` beside `llm-fundamentals/`. The report
links to verified results, setups and source hashes cross between
those directories. The original Markdown reports retain absolute
paths to the lab machine. Use the HTML links for portable evidence.

From the extracted directory on Linux, check the files with
`sha256sum --check SHA256SUMS`. The guide's `experiments.tsv` lists
67 studies, F257–F323. Each row gives the number, Git tag, revision,
report path, evidence directory and SHA-256 of `verified.json`.

## Rebuild the complete browser

Run the following commands from the repository root in a UTF-8
environment. The lab uses Python 3.12, NumPy 2.4.2 and
`markdown-it-py` 4.0.0. Activate an environment containing those
packages first. The build uses local Git and CPU only.

You need the checkout with tags `exp/00257` through `exp/00323`
and the original study data. The reading ZIP omits Git history,
checkpoints and large example arrays. The builder reads selected
examples from the original archives, including F257's `pieces.json`
and `report.bin`, F294's `reopen-v1.html` and F310's `examples.json`.

Set `data` to the **parent** of the archived `llm-fundamentals`
directory. Each `exp_NNNNN/` needs its `checks-FN/source.sha256`,
`checks-FN/remote.log` and one `001_*/` result directory with
`setup.json`, `scores.json` and `verified.json`. F267 uses `replay/`.
For example, F310 uses `exp_00310/checks-F310/` and
`exp_00310/001_breadth/`.

```sh
data="$HOME/data/research"
dev=llm-fundamentals/dev
guide="$data/2026-12-30-subword"

(
    set -eu
    python3 -B -m unittest discover -s "$dev" -p 'test_subword_release.py'
    python3 -B -m unittest discover -s "$dev/subword_browser" -p 'test_subword*.py'
    python3 -B "$dev/subword_release.py" --data "$data" --last 323
)
```

Some tests use optional local inputs and may skip. The release command
requires the complete range. It checks each tag against its saved
publication log, verifies the hashes of the tagged sources, compares
the saved and verified scores and builds the pages. It checks the sources
used by each setup, confirms the files named by local HTML links are
included and reads back the ZIP.
These checks do not rerun the experiments.

The builder writes `$guide/index.html`, its companion pages and
`$guide.zip`. A rebuild replaces those outputs. Distribute the ZIP
to preserve the directory layout. If a required tag or digest fails,
check the recorded revision and restore the matching evidence before
retrying. Use the original directory names. A missing example archive
can leave a panel unavailable even when the score files are present.

## Recheck the archived scores

For the CPU audits, keep the original evidence files available,
including the F146 cache and F228, F235 and F242 inputs. Some audits
also need the original TinyStories JSON shards under
`llm-fundamentals/dev/data/tinystories/TinyStories_all_data/`.
They are deliberately excluded from the ZIP. Point the extracted
code at your local copy. The following assumes the original folder
names. Use the Python environment from the experiment reports.
Set `cache` to the F146 cache directory. From the checkout or
the top of the extracted copy, run the following command with a
new directory for logs. Use `--jobs 1` to reduce memory use.

```sh
python3 -B llm-fundamentals/dev/subword_browser/recheck.py \
    --data "$data" --cache "$cache" --jobs 3 --logs ./subword-audit
```

The command calls `make test` and `make audit` with CUDA disabled.
F267 uses the verified replay after its command-line repair.
F309 deliberately stops the audit when it finds exact training
matches. The checker requires the documented rejection with the
same 25 matches and the original recorded locations for every
source. F313 supplies the replacement panel. The GPU runs are
separate. Follow each plan and use fresh output directories for
those.

## Check the extracted copy

With Node.js, the `playwright` package and its Chromium browser
already installed, continue from the repository root in the same shell.
The first browser check accepts a directory. The others take an HTML file.

```sh
(
    set -eu
    copy=$(mktemp -d)
    unzip -q "$guide.zip" -d "$copy"
    (cd "$copy" && sha256sum --check SHA256SUMS)
    pages="$copy/2026-12-30-subword"
    printf '%s\n' "$pages/index.html"
    test "$(tail -n +2 "$pages/experiments.tsv" | cut -f1)" = "$(seq 257 323)"
    qa="$dev/subword_browser"
    node "$qa/qa-index.js" "$pages"
    node "$qa/qa-depth.js" "$pages/depth.html"
    node "$qa/qa-natural.js" "$pages/depth.html"
    node "$qa/qa-rate.js" "$pages/rates.html"
    node "$qa/qa-branch.js" "$pages/branches.html"
    for page in edit meaning rewrite wide copy archive names; do
        node "$qa/qa-$page.js" "$pages/$page.html"
    done
)
```

Expect 67 reports at each width in the index check. For a quick
layout check, prefix a Node command with `WIDTHS=320,1280`.
Add `SHOTS=1` to save screenshots under `.run/` in the current
directory. Open `reopen.html` and a report's **Verified result**
link by hand as well. The older `qa-browser.js` targets the shorter
standalone guide.
