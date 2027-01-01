# LoCoMo-Plus · Cognitive cue retrieval

From the repository root, download the [authors’ two JSON files](https://github.com/xjtuleeyf/Locomo-Plus/tree/059f4e3d38f7f1f96765e8e2cb7de3097551bffb/data)
once outside Git. Keep the original order and both files together.

```bash
(
    set -e
    root="$HOME/data/research/memory-eval/sources/locomoplus"
    rev=059f4e3d38f7f1f96765e8e2cb7de3097551bffb
    mkdir -p "$root"
    cd "$root"
    for file in locomo_plus.json locomo10.json
    do
        curl -fsSL "https://raw.githubusercontent.com/xjtuleeyf/Locomo-Plus/$rev/data/$file" -o "$file"
    done
    sha256sum --check <<'SUM'
af2fc6e5e0e88735e28d8dd1ef474b718861a73beb21779809e3b9e1a4fe3d23  locomo_plus.json
79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4  locomo10.json
SUM
)
```

Run two cases offline. Omit `--limit 2` for all 401.

```bash
./memory-eval run locomoplus --data "$HOME/data/research/memory-eval/sources/locomoplus/locomo_plus.json" --limit 2
```

Each case starts fresh. The [unified builder](https://github.com/xjtuleeyf/Locomo-Plus/blob/059f4e3d38f7f1f96765e8e2cb7de3097551bffb/data/unified_input.py)
cycles through ten background conversations. The [insertion rule](https://github.com/xjtuleeyf/Locomo-Plus/blob/059f4e3d38f7f1f96765e8e2cb7de3097551bffb/data/build_conv.py)
puts the trigger seven days after the last session with dialogue. Count back
7, 30 or 365 days per week, month or year to insert the cue after any tied
session. Ignore dates without dialogue. The system sees one named turn per
record and the named trigger as its question. Only the evaluator uses dates,
relation labels and support positions. We normalize 31 literal `\n` separators
and 13 spaces before `B:` so neither leaves a stray role marker.

The 401 histories contain 236,501 turns. For a quick check, the first two
cases have support at turns 381–382 of 421 and 370–371 of 371.
Complete retrieval requires **both** cue turns. A reply can be redundant.
Of 368 interrupted cases, 28 start with the cue. Another 33 have no
intervening turns and are grouped separately as adjacent. These include 18
one-week gaps and 15 vague intervals that the released parser maps to zero.
The repeated backgrounds and edge positions permit shortcuts.

Response quality is **ungraded**. The [paper](https://aclanthology.org/2026.acl-long.1150/)
uses a judge to assess whether a reply respects the earlier constraint.
Use that protocol separately for answer claims. Retrieving both turns alone
cannot establish constraint use.
