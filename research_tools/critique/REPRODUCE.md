# Reproduce the comparison

Use the repository root. Scoring the saved responses uses Python 3.10+ and its standard library.

```sh
python3 -m research_tools.critique.score | diff -u research_tools/critique/VOTES.md -
python3 -m unittest research_tools.test_critique
```

To check the arithmetic on the original open observations, use NumPy and the data archive. The
recount ran on CPU with NumPy 2.4.2. Each file in [inputs.json](inputs.json) is read by its
relative path and verified against its archived SHA-256. The default root is `~/data/research`.
Use `--data PATH` for a local mirror. Keep Python assertions enabled. No model weights, training
or inference are required. A different NumPy build could change the last decimals of some means.

```sh
scratch=$(mktemp -d)
python3 -m research_tools.critique.evidence > "$scratch/recount.json"
diff -u research_tools/critique/MEASUREMENTS.json "$scratch/recount.json"
```

## Trace an answer

The first digit after `judge` identifies a reviewer within a batch and the second digit identifies
the batch. P1–P4 are batch 1, P5–P8 batch 2. Each author and reviewer received only one text
file. Filenames indicate roles here for auditing. The three labels inside each review packet
were shuffled by case and rotated across the three reviewers. Ranks in the review files always
follow A, B, C. The two subsequent evidence readings use X and Y in opposite orders.

Rebuild the packets with the git history specified by [cases.json](cases.json). The later
interpretation packets use the original numbered reports at `445bf10a`.
The following commands write only text packets in a temporary directory.

```sh
scratch=$(mktemp -d)
for stage in first edit review
do
    python3 -m research_tools.critique.packets "$stage" "$scratch"
done
python3 -m research_tools.critique.interpret "$scratch"
python3 - <<'PY'
from research_tools.critique import packets, interpret
for case in packets.load("cases"):
    print(case, [packets.mapping(case, i) for i in (1, 2, 3)])
    print(case, [interpret.labels(case, i) for i in (1, 2)])
PY
```

The [predeclared protocol](PLAN.md) and instructions were committed in `79b017f5`. The
final author responses and vote counting code were saved in `505f03a8`. The blind reviews
and input manifest were frozen in `123c8dc4` before calculating the new checks. To repeat
the exercise on fresh cases, replace all eight plans and their historical outcomes. Use
isolated sessions for each role. Wait for final answers before producing downstream packets.
The stored cases and responses can test scoring regressions. They are visible to future authors.

## Evidence boundaries

The recount checks the specified contrasts from archived measurements. Historical reports
remain authoritative for model fitting, checkpoint parity, input separation, stop conditions
and original decisions. The scripts preserve the original eligibility rules. They are tailored
to the recorded cases. For example V484 has no variation in choices within any source, so a
reproduction on different data with mixed choices would need explicit within-group weights.
The extra interpretation readings are a sensitivity check added after the initial results.
