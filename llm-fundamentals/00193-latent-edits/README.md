# F193 · Direct recovery failed on one word pairing

**Blocked at admission · 29 December 2026** · [Plan](../tasks/00181-latent-edits.md) · [Evidence](/home/user/data/research/llm-fundamentals/exp_00193/001_edits/setup.json)

The frozen [F191 recipient](../00191-latent-recipient/README.md)
had to recover four unchanged phrases before testing arithmetic.
The aggregate passed 75%. The required minimum per phrase failed.

| Direct message | Exact / 1024 | Percent |
|---|---:|---:|
| big cat. | 252 | 24.61 |
| red cat. | 988 | 96.48 |
| big dog. | 1002 | 97.85 |
| red dog. | 994 | 97.07 |

These are full-precision messages of the last eight bytes after
120 arbitrary context bytes from validation rows 2–17. Each
phrase used all 1,024 contexts. The recipient read 79.00% exactly
overall. Frozen message order isolation and the matched permutation
norm check had zero error. The same adjective and noun each work
with another partner. The failure could arise anywhere along the
source, compressor and new recipient. No edited report phrases
were scored. This result says nothing about adding edits together.

[Driver](../dev/latent_edits.py) · [Tests](../dev/test_latent_edits.py) · [Makefile](Makefile).
Use the F146 cache and F157, F190 and F191 archives on the 4090.
Run `make test preflight` and stop. Code `ac43308d`. Three CPU tests
passed. Repeating preflight reproduced the same evidence. Keep
this negative check when testing a separately qualified replacement.
No training or closed exam.
