# Column

Latest check (2026-12-29) · c/00121 · Complete. With 5% feedback noise, a posterior over 24 maps recovered one unannounced permutation within 3–19 answers. One temporary choice disturbed two unchanged symbols.
Self-organizing competitive categorization cell — a cortical minicolumn model.

## Repository Structure

- **`dev/`** — Active development (work here)
- **`NNNNN-experiment-name/`** — Archived experiment snapshots with README documenting results
- Experiments follow `EXPERIMENT_PROTOCOL.md`

## Setup & Run

```bash
cd dev/
make setup              # venv + deps
source venv/bin/activate
make test               # shared tests in dev/test_column.py
```

The shared target runs 30 unittest cases. For C32 through C112 run
`make test verify` in the experiment directory as well. The numbered tests
and archive checks ran independently when the old shared recipe skipped
its assertions. The repaired fixtures create each run directory and test
streaming separation with a sustained source as in [C12](00012-streaming-mode/README.md).
The earlier rapidly changing stream with a long memory remains a
[counterexample](00104-fixed-start/README.md).

[C113](00113-patch-logic/README.md) uses a separate supervised PyTorch model.
Run `make test verify view` in its experiment directory to check the archive
on CPU and replay all marker flips. Fresh runs use the RTX 3090 and require
setup and lab admission. The static shape task supplies the grouping.
[C114](00114-cue-endpoints/README.md) pins four final C113 networks. Its
cue reader learns from comparison labels. Check addresses and the full
choice set separately. Restricting the choices can hide wrong scores.
[C115](00115-all-endpoints/README.md) tests all routes. It pins C113 and
C114. Use the All snapshots under `exp_00115/001_all_endpoints/All` for
full routing. Its reported gain concerns two starts with four corners.
[C116](00116-recursive-reuse/README.md) pins C113 and C115 All steps
0 and 512. It runs entirely on CPU. Run `make test verify view` for
the saved comparison, including two independent boards, every request
combination and a role swap. Check the number of representable cases
as well as overall accuracy. Wrong routes can leave the upper reader
with only a small fraction of valid inputs.
[C117](00117-release-selector/README.md) reproduces C116 Contrast
before repeating on fresh upper weights and images. Check routing
after every update when the selector learns. Scoring only at 48,
120 and 240 missed all four interruptions after release. The fixed
mapping leaves adaptation untested.
[C118](00118-selector-rate/README.md) repeats those delayed runs
using 0.0005 for the selector after 48 frozen steps and 0.005 for
the upper reader throughout. Use the Small checkpoints under
`exp_00118/001_selector_rate/<seed>/Small` for the tested fixed
mapping.
[C119](00119-selector-swap/README.md) exchanges two symbols on the
same starts. Both rates failed to acquire both new addresses in
480 updates. Run `make test verify view` in the experiment directory
to check acquisition separately from protection on every step.
`Rekey` uses the fitted C118 warmup, a known switch time, 24
permutations and all 256 answers for each question. Its results
cover only this restricted task.
[C120](00120-selector-online/README.md) removes the announcement
and reveals one end answer per observation. Wait protects unchanged
meanings by installing a new map only after unique identification.
The old key can still predict an impossible answer while the map
is ambiguous. Check every feasible switch date using only earlier
feedback, including the possibility of a switch now until the
first contradiction. The test assumes one shared permutation
and noiseless feedback. Run `make test verify view` for the archive.
[C121](00121-selector-noise/README.md) reuses those fitted readers
with fresh images. Only the reported answer can be corrupted.
Always score against the hidden true answer, and compare first
acquisition to stable recovery and temporary damage. Restarting
exact elimination found every correct map by 24 answers but
frequently left it. Soft used a known 5% symmetric error rate
and one possible change. Keep the 16 noise draws paired across
all decisions and count the four underlying streams separately.
Run `make test verify view` to audit the archive and replay the
single mistaken Soft installation.

## Conventions

- No co-authored-by lines in commit messages
- Experiment READMEs are technical reports (hypothesis, method, results, analysis)
- Output directories go to `~/data/research/column/`, not in the repo
- Do not store large log files in the repo — sample key lines or use head/tail excerpts
- Before implementing a plan, save it as a numbered markdown file in `tasks/` following the format of existing task files

### Output directory naming

Format: `~/data/research/column/exp_NNNNN/{run}_{short_desc}`

Use `output_name.py` to auto-generate the next path:
```bash
python main.py -o $(python output_name.py 1 baseline_16x8)
```

## Important Files

- `REQUIREMENTS.md` — Detailed functional requirements (16 requirements across I/O, learning, competition, stability, noise tolerance)
- `PLANNING.md` — Design analysis, literature mapping, proposed prototype architecture
- `dev/output_name.py` — Auto-generate experiment output directory paths
