# Column

Latest check (2026-12-27) · c/00053 · Complete. With 64 answers per learner, independent selection gave the lowest full-pool error. Sharing 56 choices saved 10.2% of distinct requests but raised mean Brier by 0.000608, with the interval crossing the 0.0005 tolerance.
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
make test               # legacy import smoke test only, see below
```

The legacy `dev/Makefile` flattens its Python assertions into a comment.
For C32 through C53 run `make test verify` in the experiment directory. The
dedicated tests and archive checks run independently of the legacy recipe.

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
