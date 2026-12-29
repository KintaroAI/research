# F191 · Can an independent recipient read a stored message?

**Passed · 29 December 2026** · [Plan](../tasks/00179-latent-recipient.md) · [F190](../00190-latent-message/README.md) · [Hypothesis](../../LEARNED_SUMMARIES.md) · [Results](/home/user/data/research/llm-fundamentals/exp_00191/001_recipient/verified.json)

**Yes, with supervision.** A fresh Transformer given only a single
Ordered message recovered 1,958 of 2,179 unseen eight-byte groups
exactly. The sender trained only on hidden-state reconstruction and
never received recipient gradients. Each of three recipients learned
to recover the original bytes from a different frozen sender.

## How much survived

Percent correct. Each pair shows individual bytes / all eight
correct simultaneously. Shift and reverse columns use unseen groups.

| Sender | Seen | Unseen | Wrong message | Reversed vs original | Reversed vs reverse |
|---|---:|---:|---:|---:|---:|
| Mean | 49.73 / 11.34 | 34.69 / 0.41 | 6.67 / 0 | 34.69 / 0.41 | 15.85 / 0 |
| Set | 75.02 / 30.51 | 55.61 / 4.41 | 6.69 / 0 | 55.61 / 4.41 | 10.72 / 0 |
| Ordered | 99.70 / 97.82 | 98.51 / 89.86 | 6.74 / 0 | 6.87 / 0 | 82.62 / 32.95 |

Exact counts on unseen groups were 9, 96 and 1,958. Ordered
recovered 17,172 of 17,432 bytes. Its eight position accuracies
were 97.98, 98.99, 98.72, 98.99, 98.67, 98.49, 98.35 and 97.89%.
Across the entire report it recovered 99.55% of bytes and 96.76%
of groups. Shifting the messages shifted the predictions exactly.
Reversal flipped already contextualized states within each group.
Following that reversal gave 718 exact groups. This intervention
differs from rereading a reversed text with a causal model.

First ten unseen groups in stream order, shown as Python byte strings.

```text
row  original       Mean           Set            Ordered
10   b'n me on '    b'n o  n  '    b'n oo on '    b'n me on '
12   b'e? You c'    b'e YouYou'    b'e. Youoi'    b'e? You c'
15   b'my next '    b'n  mmx t'    b'x m eex '    b'my next '
16   b'trick. I'    b'tirrk. I'    b'ricct. I'    b'trick. I'
25   b'llows th'    b'lolww th'    b'llow  th'    b'llows th'
32   b'ed nose.'    b'n oooes.'    b'en ooee.'    b'ed nose.'
39   b'o what I'    b'o  hh  a'    b'o  ha  a'    b'o what I'
40   b' say. Ar'    b'asyy.   '    b' sayy. r'    b' say. Ar'
42   b'ady?"\nTh'   b'hdy"\nTTh'   b'ady""\nTh'   b'ady?"\nTh'
45   b', I am r'    b', I     '    b', IIm   '    b', I am m'
```

## Interpretation

There were 14,205 seen groups and 2,179 unseen occurrences of
2,149 distinct strings in open F146 report rows 336–351. Unseen
means absent at every offset of the combined 2 MiB used to fit
the two stages. Pretrained F157 may have seen them elsewhere.
The first report byte also served as F190's last evaluation
target. No training used that evaluation. Groups in a story
are correlated. One start, one source, one recipient family.

A reader can learn the mapping with abundant labels. The channel
costs 1,024 bytes per message in FP32 and holds eight contextual
vectors worth of input. This leaves ample room for surface details.
Meaning, compact symbols, spontaneous communication, long-term
retention and transfer to vision remain open. Test packed messages.

## Reproduction

[Source](../dev/latent_recipient.py) · [Architecture](../dev/latent_codec.py) · [Tests](../dev/test_latent_recipient.py) · [Makefile](Makefile).
Code commit `7bc8201f`. Use the F146 cache, F157 and F190 archives
on the 4090. Run `make test preflight`, review admission, then
`make run verify`. Keep the F190 decoder out of the recipient path.
Each recipient has 1,187,584 parameters with identical initialization,
a new Transformer decoder and byte classifier. Fit all eight bytes
simultaneously with 3,000 AdamW updates on matching batches of 128
from training rows 128–255. No teacher forcing. See the plan for rates.
Ordered validation accuracy at 0/500/1500/3000 was 0.31/96.80/98.66/99.57%.
Four CPU tests and the topic suite passed. Admission reproduced all
F190 fixtures. Reordering independent inputs gave zero excess change.
Replaying saved readers matched every prediction. A separate tally
using eight alignment sets verified membership, bytes and scores.
No closed exam.
