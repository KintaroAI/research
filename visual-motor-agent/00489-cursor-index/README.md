# V489 · Keep the change and let a later question choose it

**Passed on these recordings** · Complete · source `exp/vm-00489` · Code `de18827b`
· [Plan](../tasks/00504-cursor-index.md) · [Index](../dev/cursor_index_codec.py)
· [Runner](../dev/cursor_index.py) · [Independent parser](../dev/cursor_index_verify.py)
· [Verified archive](/home/user/data/research/visual-motor-agent/exp_00489/out/verified.json)

**Every pixel survived.** With two-frame flashes, a reversible
index used **3,845.5 bytes per clip** on average, down from
12,498.5 in the full patch archive. Asking for a random 4 × 4
patch read 26.8 bytes on average. A simpler stream was 70.7
bytes smaller per clip and required 183.5 bytes per point lookup.
Against Full, the point advantage came from rare expensive reads.

[Choose a maze, two times and a patch](/home/user/data/research/visual-motor-agent/exp_00489/comparison.html)
· [Watch the replay](/home/user/data/research/visual-motor-agent/exp_00489/videos/forecast.mp4)

![Storage and logical lookup bytes by recording type](images/bytes.png)

## Why keep both changes?

The median selector in [V488](../00488-cursor-flash/README.md) lost every maze in
the six-slot test when the flashes lasted as long as commands.
Here we relax the fixed slot count and compare **actual bytes**.
The question arrives after storage. It could concern a command,
a flash, or a completely different region. The encoder only
receives the 64 observed grayscale 64 × 64 frames.

Use the same 288 mazes, two event orders, two packings and
three conditions. Clean has no flashes, Single has eight isolated
one-frame flashes, Paired has four two-frame flashes. Each
condition has 1,152 histories. Movement, blocked moves, goal
overlap and the lamp patterns are unchanged.

* **Full** uses V488's unpadded first frame, 16 addresses,
  63 patch masks and all differing 4 × 4 literals.
* **Zlib** compresses each whole clip at level six. Inflate once
  per independent request.
* **Stream** interns equal 4 × 4 patches throughout the clip.
  Each spatial address has its initial dictionary ID and a list
  of times the ID changed. Skip earlier lists to find an address.
* **Index** uses the same dictionary. A 512-byte directory
  gives each address either a static ID or a pointer to its
  changes. Binary search for the last change by the requested
  frame, then retrieve the literal. A single-patch lookup uses
  at most 35 logical bytes including the record offsets.

## Fidelity and storage

Each format recovered all 301,989,888 pixels per condition.
All physical game fields survived both orders and packings.
Each record had eight uniform random point questions plus a
command strip, a bar patch, a full flash bar and a board cell
at independently drawn times. All 13,824 queries per condition
matched the recorded pixels, including a reverse-order check.

A separate Index sweep asked for commands and flashes at
opposite times across the 56 scored frames, also in reverse order.
On Paired each packing had 32,256 command times across both orders,
4,608 lit and 27,648 dark bar frames. All 2,304 flashes per packing
were intact, with no false positives. These are repeated readings
of the same recorded schedules.

Total includes a 4,612-byte offset table per file. Minimum and
maximum are payload only. Mean includes the table. Each raw clip
uses 262,144 bytes.

| Condition | Format | File bytes | Mean | Min | Max |
|---|---|---:|---:|---:|---:|
| Clean | Full | 12,628,804 | 10,962.5 | 10,832 | 11,056 |
| Clean | Zlib | 5,128,849 | 4,452.1 | 3,799 | 5,212 |
| Clean | Stream | 3,984,568 | 3,458.8 | 3,269 | 3,602 |
| Clean | Index | 4,038,328 | 3,505.5 | 3,317 | 3,644 |
| Single | Full | 14,398,276 | 12,498.5 | 12,368 | 12,592 |
| Single | Zlib | 5,167,517 | 4,485.7 | 3,830 | 5,262 |
| Single | Stream | 4,680,376 | 4,062.8 | 3,873 | 4,206 |
| Single | Index | 4,761,784 | 4,133.5 | 3,945 | 4,272 |
| Paired | Full | 14,398,276 | 12,498.5 | 12,368 | 12,592 |
| Paired | Zlib | 5,159,940 | 4,479.1 | 3,827 | 5,239 |
| Paired | Stream | 4,348,600 | 3,774.8 | 3,585 | 3,918 |
| Paired | Index | 4,430,008 | 3,845.5 | 3,657 | 3,984 |

On every Paired clip, charging the directory share to Index but
omitting that share from Full still saved at least 8,548 bytes.
Index used 589,824 spatial directory bytes, 1,023,732 bytes
for headers and changes, 2,811,840 dictionary bytes and 4,612
record offset bytes. Stream used the same dictionary and 81,408
fewer bytes in total. The archive gives each component for all
conditions.

## What did a late read cost?

Logical encoded bytes per independent Paired question. Count
both offsets and all fields touched. Within one query, identical
dictionary literals are read once. Full can skip empty masks and
count changed bits from the nearer end of the file record.
These are in-memory application reads. CPU cache lines, disk
traffic and output writes are outside the count.

| Read | Format | Mean | Median | 95th | Max |
|---|---|---:|---:|---:|---:|
| All | Full | 144.9 | 26 | 939 | 1391 |
| All | Zlib | 4483.1 | 4470 | 4907 | 5247 |
| All | Stream | 181.1 | 185 | 308 | 371 |
| All | Index | 59.6 | 26 | 260 | 312 |
| Point | Full | 39.3 | 26 | 26 | 1023 |
| Point | Zlib | 4483.1 | 4470 | 4907 | 5247 |
| Point | Stream | 183.5 | 185 | 305 | 319 |
| Point | Index | 26.8 | 26 | 32 | 34 |
| Command | Full | 950.5 | 943 | 1359 | 1391 |
| Command | Zlib | 4483.1 | 4470 | 4906.45 | 5247 |
| Command | Stream | 276.1 | 274 | 306 | 326 |
| Command | Index | 265.5 | 266 | 287.45 | 312 |
| Address | Full | 107.5 | 26 | 730.45 | 1019 |
| Address | Zlib | 4483.1 | 4470 | 4906.45 | 5247 |
| Address | Stream | 44.4 | 45 | 55 | 56 |
| Address | Index | 32.2 | 32 | 33 | 33 |
| Bar | Full | 289.2 | 203 | 907 | 1195 |
| Bar | Zlib | 4483.1 | 4470 | 4906.45 | 5247 |
| Bar | Stream | 110.8 | 110 | 122 | 122 |
| Bar | Index | 122.4 | 120 | 132 | 132 |
| Cell | Full | 77.4 | 76 | 76 | 869 |
| Cell | Zlib | 4483.1 | 4470 | 4906.45 | 5247 |
| Cell | Stream | 274.1 | 266 | 362 | 371 |
| Cell | Index | 80.8 | 80 | 92 | 95 |

Index averaged fewer bytes than all three controls across the
twelve requests and separately across the eight random points.
**Full usually tied or won on a random point.** Compared with Full,
Index used fewer bytes on 225 of 9,216 points, tied on 7,829 and
used more on 1,162. Full's worst point cost 1,023 bytes versus 34
for Index. Across all requests those counts were 2,700, 7,829
and 3,295. Even a specialized Full reader that skips its redundant
one-byte identity lookup would still average 11.49 bytes more
per point, but would then win on 8,991 of the points.
[Recount](../dev/inspect_cursor_index.py) · [Numbers](/home/user/data/research/visual-motor-agent/exp_00489/recount.json).
A raw, uncompressed clip takes just 16 bytes per point.

Paired requests, comparing Index to each control. Entries count
fewer / equal / more bytes. The archive contains the same counts
for Clean and Single. The best format depends on the question.
Stream needed fewer bytes on every full-bar request and Full
needed fewer on 1,149 of 1,152 board cells.

| Request | Full | Stream | Zlib |
|---|---:|---:|---:|
| All | 2,700 / 7,829 / 3,295 | 12,520 / 66 / 1,238 | 13,824 / 0 / 0 |
| Point | 225 / 7,829 / 1,162 | 9,164 / 52 / 0 | 9,216 / 0 / 0 |
| Command | 1,152 / 0 / 0 | 1,066 / 0 / 86 | 1,152 / 0 / 0 |
| Address | 168 / 0 / 984 | 1,138 / 14 / 0 | 1,152 / 0 / 0 |
| Bar | 1,152 / 0 / 0 | 0 / 0 / 1,152 | 1,152 / 0 / 0 |
| Cell | 3 / 0 / 1,149 | 1,152 / 0 / 0 | 1,152 / 0 / 0 |

## Processing time and limitations

Seconds for one pass on one CPU thread per condition. Queries
covers the 13,824 independent forward reads. Peak evaluation
process RSS was 1,309.4 MiB including reference and audit arrays.
No repeated timing trials. Full decoding of the indexed format
was slower than Full and Zlib. The reader can benefit when only
a few regions are requested.

| Condition | Format | Build | Write | Reload | Decode | Queries |
|---|---|---:|---:|---:|---:|---:|
| Clean | Full | 1.0187 | 0.0042 | 0.0058 | 0.8935 | 0.2947 |
| Clean | Zlib | 1.9206 | 0.0018 | 0.0008 | 0.4482 | 3.5200 |
| Clean | Stream | 1.3327 | 0.0013 | 0.0010 | 1.5798 | 0.3845 |
| Clean | Index | 1.3649 | 0.0014 | 0.0008 | 1.5785 | 0.0971 |
| Single | Full | 1.0230 | 0.0044 | 0.0018 | 0.8899 | 0.1981 |
| Single | Zlib | 1.9233 | 0.0018 | 0.0010 | 0.4521 | 3.4857 |
| Single | Stream | 1.4439 | 0.0017 | 0.0009 | 1.7980 | 0.4326 |
| Single | Index | 1.4460 | 0.0017 | 0.0009 | 1.8149 | 0.1172 |
| Paired | Full | 1.0280 | 0.0043 | 0.0019 | 0.8932 | 0.1997 |
| Paired | Zlib | 2.0309 | 0.0018 | 0.0008 | 0.4497 | 3.4982 |
| Paired | Stream | 1.4076 | 0.0016 | 0.0008 | 1.6991 | 0.4207 |
| Paired | Index | 1.4089 | 0.0014 | 0.0008 | 1.7089 | 0.1147 |

The boards repeat many exact patches. Camera motion, noisy pixels
and unique textures can make this index unattractive. This is an
offline memory baseline on recorded synthetic scenes. No test of
learned representations, forecasting or navigation. A next test
could check the break-even point as exact repetitions become rarer.

## Verification and reproduction

All 96 tests passed. The independent parser rechecked every packet,
request, physical field, count and decision. The viewer worked
at seven widths from 320 to 1,440 pixels. All 592 video frames
decoded. Use the V486 archive, the project environment and one
CPU thread. Check the [gates](../tasks/00504-cursor-index.json)
before the second stage. Stop after 30 minutes.

```sh
work=$(mktemp -d)
make OUT="$work" test preflight
make OUT="$work" run
../dev/venv/bin/python -B ../dev/inspect_cursor_index.py "$work"
```
