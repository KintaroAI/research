# F658 · Four-bit graph keys save disk space at a retrieval cost

[Plan](../tasks/00646-e5-quant.md) · [Data](/home/user/data/research/llm-fundamentals/exp_00658/001_quant/) · [Campaign](../../MEMORY_SIX_HOURS.md)

**Passed in the original order.** The index shrank from 423,575,600
to **71,821,912 bytes**. It retained **545/580** of the old exact hits
(93.97%, article interval 91.47–96.06%) against 558 for the raw graph.
Construction and all 934 lookups required 89,126,917 scores against
122,421,248 for one exhaustive endpoint scan of the same queries.
All three thresholds passed. RAM use stayed high because lookup runs
on expanded keys. Test other orders before relying on the retention floor.

## Exchange the precision of one operation

R uses full E5 passage vectors. Q uses 384 bytes of signed four-bit
values and a four-byte scale for each of the 131,072 passages. Decode
and normalize before scoring with unchanged queries. The first letter
chooses the keys that built the links. The second chooses the keys
scored throughout traversal, including the final ranking.
Use the bounded [F639](../00639-e5-cap/README.md) construction and
[F652](../00652-e5-deferred/README.md) deferred arrival links.
Only RR and QQ use the same representation for both phases.

A hit requires all designated addresses among four returns. The first
column counts the same old requests that raw Flat got right. Total old
includes additional successes. First takes one request per target.
The last three columns group requests by the number of required sources.

| Path | Retained /580 | Old /638 | First /192 | Newer /168 | Two /64 | Three /32 | Four /32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Flat | 580 | 580 | 171 | 146 | 13 | 1 | 0 |
| QFlat | 573 | 577 | 169 | 145 | 13 | 1 | 0 |
| RR | 558 | 559 | 164 | 138 | 12 | 1 | 0 |
| RQ | 553 | 556 | 164 | 140 | 12 | 1 | 0 |
| QR | 547 | 548 | 166 | 135 | 12 | 1 | 0 |
| QQ | 545 | 550 | 167 | 133 | 11 | 1 | 0 |

QQ and RR shared 538 of those 580. QQ gained seven and lost 20
against RR. Flat quantization alone kept 573 and added four.
Every Q payload was unique. Minimum, median and mean reconstruction
cosines were 0.9737, 0.9863 and 0.9862. QQ retrieved at least one
address on 53, 25 and 23 of the multi-source groups respectively.
Zero four-source Flat hits preclude a retention rate in that group.

Paired differences in retained hits use 20,000 resamples of the same
43 articles (seed 658), restricting each draw to its raw exact hits.
The intervals describe the fixed order and questions.

| Difference | Percentage points | 95% interval |
|---|---:|---:|
| QQ − RR | −2.24 | −3.81 to −0.72 |
| RQ − RR | −0.86 | −2.17 to +0.20 |
| QR − RR | −1.90 | −3.65 to −0.26 |
| QQ − QR | −0.34 | −1.61 to +0.92 |
| QQ − RQ | −1.38 | −2.90 to +0.16 |
| Interaction | +0.52 | −0.84 to +1.96 |

## Where did a correct passage disappear?

The first two loss columns partition misses among the raw 580. The
diagnostic reranks only the base candidates actually scored, switching
precision one last time. It gets no extra candidates. Overlap counts
old top-four addresses in common with Flat, out of 2,552.

| Path | Absent | Ranked below four | Retained after reranking | Overlap | Same set /638 |
|---|---:|---:|---:|---:|---:|
| RR | 22 | 0 | 555 | 2,374 | 536 |
| RQ | 24 | 3 | 556 | 2,093 | 287 |
| QR | 33 | 0 | 543 | 2,361 | 528 |
| QQ | 32 | 3 | 548 | 2,071 | 286 |

Raw reranking of QQ gained three previously exact cases. It also
reduced total old hits from 550 to 549. The larger opportunity is to
find missing candidates. No graph had a fourth-place boundary tie.
On raw links the two precisions entered the base at the same address
562/934 times, with 499 identical upper traces. On Q links the counts
were 520 and 472. No entire trace stayed identical. Median first
difference was at zero-based call 101.5 and 92.5 respectively. Base
set intersection over union totaled 710,176/1,013,874 and 703,558/1,022,791.
The common query budget was 1,010 calls. No arrival rescue fired.

## Accounting and verification

| Path | Build scores | Refresh scores | Lookup scores | Total | Median native lookup |
|---|---:|---:|---:|---:|---:|
| RR | 87,094,009 | 0 | 943,340 | 88,037,349 | 0.485 ms |
| RQ | 87,094,009 | 2,479,846 | 943,340 | 90,517,195 | 0.514 ms |
| QR | 88,183,577 | 2,485,291 | 943,340 | 91,612,208 | 0.581 ms |
| QQ | 88,183,577 | 0 | 943,340 | 89,126,917 | 0.494 ms |

Raw construction was reused. One new Q build took 44.37 native seconds.
The two crossed trials each updated an independent temporary snapshot
(423,575,600 and 423,619,160 bytes). Both preserved ordered neighbors.
The four trials together charged 3,773,360 query scores and 4,965,137
cache refreshes. A further 2,359,976 scores went to opposite reranking.
Each exhaustive scan used 122,421,248 scores, taking 13.50 and 13.31 s.
The cold setup, concurrent timings and different implementations do
not establish a speedup. QQ inspected 1,575,392 edges and made 7,506,564
queue checks. Full counters are in summary.json.

The deployed Q file uses 50,855,936 key bytes plus 20,965,976 bytes
for links, distances and metadata, **16.96%** of the original snapshot.
The code and independent codec check took 2.31 s. Packing took 1.94 s,
re-expansion 2.81 s and loading 3.03 s. The standalone file reproduced
the full Q snapshot byte for byte. Each loaded graph allocated 504,501,392
bytes including 136,192 scratch bytes. Restoration used a 423,619,160-byte
temporary file. The live experiment reported 1,900,572,672 bytes peak
RSS. Separate working arrays include a 402,653,184-byte decoded table,
2,869,248 bytes of cues, 20,781,571 bytes of source records and
26,012,429 bytes of archived traces (169,831,120 unpacked).
Originals and validation copies are excluded from the storage comparison.

The gate reproduced all raw endpoint ranks and traces. The first
1,024 rows yielded 186/192 RR and 188 QQ with two and zero displaced
hits. Synthetic fixtures checked a changed winner and isolated the
writer. Independent replay checked both insertion ledgers, every graph
score, linkage and cache integrity, the compact round trip, and every
QFlat rank against another 122,421,248 scores. This is one open order
of fixed vectors. Online packed updates and answers remain untested.

Use the F619, F624, F631, F634, F639 and F652 outputs in the
[Makefile](Makefile) and run here in a fresh destination.

```sh
make setup check OUT=/tmp/quant-new
make run replay pack score audit OUT=/tmp/quant-new
```

The saved outputs include audit.json, summary.json, qualification.json,
Quant/compact.bin, the four traces and outputs.sha256.
