# Column — dev

Active development directory for the cortical minicolumn module.

## Neighboring cells and dynamic programming

This [small example](neighbor_cells.py) uses Python 3.10+ and the standard library. Run these
commands inside `column/dev`. The page runs offline once generated.

```bash
python3 -m unittest -v test_neighbor_cells
mkdir -p ~/data/research/column
python3 neighbor_page.py > ~/data/research/column/neighbor-cells-v1.html
```

In the page, choose **XOR** and **No clue**. Both complementary rows of textures produce the same
observations. Reveal any one tile. Now every neighbor can determine its own code. Try **Missing
link** and move the clue across the gap. With **AND**, even an intact chain may leave several answers.

### What the cells learn

[The simulator](neighbor_page.py) supplies five patches and the four results directly below adjacent
pairs. The nearest prototype wins and moves to the running mean of its assigned patches. A distant
patch recruits a prototype. Both the dictionary and the association between a pair of codes and its
successor come from observations. The learner has no Boolean operator as input.

This is a minimal competitive dictionary shared by the whole strip. It uses a distance threshold
and a deterministic table. The input layout, possible neighbors and inference algorithm are built
in. The example assumes every local pair has been seen and every pair always has one consequence.
It cannot infer an unseen truth-table entry or separate two conflicting rules without context.

### What the messages compute

At position `i`, keep the count of compatible prefixes ending in each possible code. Sum the previous
counts only over neighboring pairs whose result matches the observation. An erased observation lets
all pairs through. A known tile rules out all other codes at its position. Repeat from the opposite
end for suffixes. At a fixed central code every compatible prefix can join every compatible suffix,
so their product gives the number of complete rows through that code. This needs two counts per message
for two textures, regardless of row length. The integers themselves can grow.

For width `n` and `k` codes the two passes take `O(n k²)` pair checks and store `O(n k)` counts.
The [tests](test_neighbor_cells.py) check all 16 binary rules in both orders of texture discovery,
2,048 six-tile rollouts, 7,776 exact comparisons with enumeration on three-tile rows, adaptation to
noisy patches and a count of 2¹⁰⁰ completions. This is a software check on a specified family of
worlds. The [order experiment](../00017-order-branches/README.md) tests switching between two rules.

## Setup

```bash
make setup          # creates venv, installs deps
source venv/bin/activate
```

## Usage

```bash
# Run tests
make test

# Train a column cell
python main.py --n-inputs 16 --n-outputs 8 --frames 10000 -o output_run

# With auto-generated output path:
python main.py --n-inputs 16 --n-outputs 8 --frames 10000 \
  -o $(python output_name.py 1 baseline_16x8)
```

## Code layout

```
dev/
├── main.py              # CLI entry point — train on synthetic data
├── column.py            # SoftWTACell implementation
├── metrics.py           # Separation Quality Metrics (SQM)
├── benchmark.py         # SQM benchmark — 4-scenario quality evaluation
├── output_name.py       # Auto-generate output directory paths
├── Makefile
└── requirements.txt
```

## Output directory naming

Format: `~/data/research/column/exp_NNNNN/{run}_{short_desc}`

Use `output_name.py` to auto-generate the next path:
```bash
python main.py -o $(python output_name.py 1 baseline_16x8)
```
