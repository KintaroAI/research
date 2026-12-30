# F282 · Is a root plus exact corrections cheaper than the original text?

**Complete · Fixed-width threshold passed** · [Plan](../tasks/00270-subword-repair.md)
· [Driver](../dev/subword_repair.py) · [Formats](../dev/repair_wire.py)
· [Tests](../dev/test_subword_repair.py) · [Audit](../dev/audit282.py)
· Source `91e067ad` · `exp/00282`
· [Files](/home/user/data/research/llm-fundamentals/exp_00282/001_repair/verified.json)

**The smallest learned file restored every ID in 221,042 bytes.**
That saved 8,334 bytes against a bare 14-bit payload. A simple
base-10,000 file still used 1,890 fewer bytes, with no learned
reader. Training-frequency Huffman was smaller by 63,958 bytes.

## Counted on disk

Use all 2,048 open report passages of 64 IDs each. Include the
16-byte header, flags, offsets, payload, tables and padding. Direct
packs each ID into 14 bits. Radix treats the passage as a single
base-10,000 number. Huffman uses [F257](../00257-subword-corpus/README.md)
training counts plus one. Its 10,000 code lengths cost one byte each.

| Exact representation | File bytes | Bytes per block |
|---|---:|---:|
| uint16 source, payload only | 262,144 | 128.00 |
| Direct | 229,392 | 112.01 |
| Radix | 219,152 | 107.01 |
| Huffman | 157,084 | 76.70 |
| Huffman with previously shared table | 147,084 | 71.82 |

Repair always includes the original root, eight bytes identifying
incorrect positions and the correct 14-bit IDs for those positions.
Switch writes the direct 112-byte record whenever a repair record
would be at least as large. Both pay 8,196 bytes for offsets.
Switch also pays 256 bytes for the choice flags.

| Reader | Root bytes | Repair B/block | Switch B/block | Repaired under Switch |
|---|---:|---:|---:|---:|
| F263 Mean FP16 | 1,024 | 1,038.12 | 116.13 | 0 |
| F266 Mean 8 | 512 | 526.15 | 116.13 | 0 |
| F266 Mean 4 | 256 | 275.60 | 116.13 | 0 |
| F266 Mean 2 | 128 | 211.67 | 116.13 | 0 |
| F266 Mean 1 | 64 | 177.14 | 116.13 | 0 |
| F270 Sign | 64 | 110.14 | 107.93 | 1,427 |
| F270 Ramp | 64 | 110.26 | 108.04 | 1,398 |
| F270 Two | 128 | 149.59 | 116.13 | 0 |
| F280 Hybrid | 96 | 124.68 | 115.72 | 348 |
| F280 Trit | 103 | 131.14 | 116.13 | 11 |

Only [Sign and Ramp](../00270-subword-binary/README.md) passed.
Even with every row repaired they spent 225,558 and 225,812 bytes.
The best switched file used 91,328 bytes of roots, 11,416 of masks,
40,278 of padded corrections and 69,552 of direct IDs, plus 8,468
for metadata. Charging the decoder once brings it to 27,308,143 bytes.
The full histogram is in the results.

## What the guarantee covers

The CPU test replays each frozen decoder by exact packet lookup
in its verified outputs. No lookup table is in the files. The
reader must reproduce its original choices for the uncorrected
positions. A changed decoder or a numerical difference could
silently corrupt them. The test does not establish portable lossless
compression. This matters because [F279](../00279-subword-depth/README.md)
found hardware-dependent decisions. The closed exam stayed sealed.

## Reproduce

Use the [Makefile](Makefile), NumPy 2.4.2, the F257, F263, F266,
F270 and F280 archives. No new training.

```sh
export OUT=$(mktemp -d)
make test preflight
```

Check [requirements](../tasks/00270-subword-repair.json) first.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Four tests, both shared suites, exact file regeneration and
independent parsing and reconstruction of all 131,072 IDs passed.
