# F667 · One predicted color check rejects most missing transfers

[Plan](../tasks/00655-e5-colorcheck.md) · [Data](/home/user/data/research/llm-fundamentals/exp_00667/001_colorcheck/) · [Campaign](../../MEMORY_SIX_HOURS.md)

**Passed on the matched deletions.** Keeping the known-role reader
fixed and checking one more token raised correct rejection from
45.45% to 99.28%. Grounded accuracy went from 97.34% to 97.44%.
The main gain was recognizing a missing source. On the same 8,192
requests the extra check gained 4,326 paired successes and lost none.

One important advantage was already present upstream. All 4,096
predicted color tokens agreed with the originals. The two familiar
colors always appeared in the same place. The test shows how to use
an available cue. It leaves open how to find such a cue in free text,
handle noisy values or resolve more than one plausible match.

## What changed

Use [F666's matched archives](../00666-e5-absent/README.md) and the
same four E5 candidates in order. For “Who gave the red box to Adam?”,
check whether the reader says Adam received each candidate. Also check
whether the fourth predicted word is red. Choose the first candidate
meeting both conditions and abstain if none qualify. Only after that
decision do we use the reader’s answer about the giver. The fourth
word comes from the learned [F656](../00656-e5-mixed/README.md)
transcription of a stored E5 embedding.

In [this example](/home/user/data/research/llm-fundamentals/exp_00666/001_absent/index.html#1),
removing Max's red-box transfer leaves Ben's white-box transfer to
Adam. Checking only the recipient lets Ben through. The additional
color check excludes it. The viewer shows F666 and its grammar rule.
The new policy uses the original role answer and just one more word.

## Present and missing versions of every cue

All columns except sets have denominator 8,192. Grounded requires
the correct event and answer when present. Rejected counts abstentions
after deleting the event. Paired requires both on the same cue. A set
requires all 16 paired outcomes across directions, orders, roles and
two wording families. There are 512 sets.

| Policy | Right event | Right answer | Grounded | Rejected | Paired | Sets |
|---|---:|---:|---:|---:|---:|---:|
| Color | 8,065 | 7,982 | 7,982 | 8,133 | 7,953 | 399 |
| StrictRole | 8,057 | 7,974 | 7,974 | 3,723 | 3,627 | 2 |
| Rule4 | 8,109 | 8,026 | 8,026 | 8,158 | 8,009 | 417 |
| Shift | 0 | 0 | 0 | 3,748 | 0 | 0 |
| Reverse | 44 | 0 | 0 | 97 | 0 | 0 |

Shift interchanges red and white. Reverse uses the opposite role
prompt. Neither damaged check solved a pair. Rule4, a hand-written
parser for the predicted sentence, retained all Color successes and
solved 56 more pairs. Color still falsely accepted 59 missing events.

## Verification

Each primary margin exceeded 7,373. The gain of 4,410 rejections
exceeded the required 2,458. A separate audit reconstructed candidate
order, all 8,189 fifth-place promotions, both F666 controls, all five
policies' frozen decisions, paired gains and losses. It checked that
no target was reintroduced. This was a CPU replay with fixed archived
predictions. The 8,192 cues share records and people. Counts describe
these archives only. No fresh reader latency or large index was tested.

With the archived inputs, use a fresh destination. The last check
reproduces the upstream color count.

```sh
make setup check OUT=/tmp/color-new
make rank score audit OUT=/tmp/color-new
../dev/venv/bin/python - <<'PY'
import numpy as np
from pathlib import Path
p = Path.home() / "data/research/llm-fundamentals/exp_00656/001_mixed/words.npz"
with np.load(p, allow_pickle=False) as z:
    print((z["Aligned"][:, 3] == z["Text"][:, 3]).sum())
PY
```
