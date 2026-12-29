# Task 00504 · Can a small visual index answer questions chosen later?

[V488](../00488-cursor-flash/README.md) could suppress isolated
flashes. When the flash lasted as long as a movement, the same filter
kept the wrong groups. Suppose tomorrow's question might concern
either event. Store the changes at each image address, then look
up a particular place and time without restoring a frame.

## Same observations

Use the unchanged V486 archive and [V488 schedules](00503-cursor-flash.md).
Keep all 288 mazes, two orders, two packings, both strata and overlaps.
Each of Clean, Single and Paired has 1,152 histories of 64 grayscale
64 × 64 frames. Recreate the same isolated and two-frame white bars.
No new game, training, GPU, learned vision or closed exam. This is
offline storage of observed frames. Encoders see only the 64 images,
with no hint of the game, question, event timing or bar location.

## Exact formats

Each format has a fixed convention for these dimensions and one file
per condition. Store 1,153 little-endian 32-bit byte offsets including
the terminal boundary. Count those 4,612 bytes, allocating four to each
record and the final four to the first. No separate dictionary, masks,
restart tables or hidden address lists. Include build, write, reload,
full decode and in-memory query times. Give raw size as a scale check.
Measure encoded storage. Report working memory separately from the
wire format and the audit files.

* **Full** stores exactly V488's unpadded bytes. Keep the 16 group
  addresses, first frame, 63 masks and the literal 4 × 4 patches
  differing from that first frame. A sparse read tests the requested
  mask span. If any requested patch changed, count mask bits from
  whichever end is nearer, using the known packet length.
* **Zlib** compresses the original 262,144 bytes as one level-six
  zlib stream per history. Fully inflate on each independent read.
  This is a compact control with no restart index.
* **Index** splits all images into 256 raster-ordered patches of
  4 × 4 bytes. Intern identical patches across time and space in
  first-use order, scanning one address at a time. Store this
  per-history dictionary backwards at the end, with 16 bytes per
  entry. All 256 spatial addresses have a two-byte directory entry.
  A static address stores the dictionary number directly. A high
  bit marks an offset in three-byte units from the end of the
  directory to that address's change list. Its first triple holds
  the number of changes and initial dictionary number. Each next
  triple stores one ascending frame number and a dictionary number.
  Integers wider than a byte are little-endian.
* **Stream** removes the spatial directory. For each patch in order
  write a two-byte initial dictionary number with the high bit set
  for a changing patch. If set, append one count byte and the same
  change triples. Skip unrequested lists by reading only the flag
  byte and possible count. The dictionary is identical to Index.

Check full fidelity for every record. Report per-format mean,
minimum, maximum, component bytes and total file sizes. Specifically
compare Index including its offset share with the smaller **payload
alone** for Full on every Paired record. Empty or repetitive patches
can help these formats. Unique patches may cost more than raw pixels.

## Late questions

Seal all archives first. A query supplies a frame and one or more
patch addresses. Run each independently from the stored bytes with
no warm index, cached answers or retained decoded image. Inside one
query reuse each dictionary literal only once. Use binary search for
the latest change at or before the given time. Count logical encoded
bytes read, including the two record offsets, every examined field
and the literal bytes. This measures application accesses to an
in-memory file. Cache lines, physical I/O and output writes are
outside this count. Charge all compressed bytes to Zlib.

Use the same twelve requests per record across formats and conditions.
For zero-based record i in maze, order, packing order, use NumPy
default_rng(5040000+i). Draw eight integers in [0,16384). Divide
by 256 for frame and take the remainder for patch address. Next draw
four independent clocks in [0,56) for the following requests within
the common 56-frame interval. Use start 4 for aligned and 7 for
shifted. Retain coincidences.

1. Read all five command lamps from a 48 × 8 band, 24 patches.
2. Read one bar patch at a separately drawn address in [2,14).
3. Read the entire bar, 12 patches.
4. Read a board tile at a separately drawn cell in [0,36), four patches.

Read all twelve again in reverse order. Check exact returned pixels.
Verify actions, flash lights and dark responses, and board sprites.
Report the mean, median, 95th percentile and maximum bytes by query
type including the eight unconditional point reads. Count wins,
ties and losses against Full, Stream and Zlib. Give one forward
timing per format and keep the reverse check out of it.

Also query Index for **every** command and complete flash across
the 56 frames, pairing command time j with bar time 55−j. Repeat
in reverse order. Score lit, dark, intact bursts, both packings,
both orders and all movement and blockage cases. Keep this separate
from the fixed query benchmark. Check all physical fields on the
fully restored images with the V488 readout.

## Admission and decision

Repeat the V488 Full admission checks for every condition, including
the independent simulator and pixel readouts, swapped orders, idle
copies, corruptions and the known bad and good vision verdicts.
Use V488's six display mazes across both orders and packings for
pilot round trips, actuation, byte traces and corruption tests.
Verify the later records through an independent parser and recount.
Stop on failed admission, changed source, malformed data, mismatched
verification or 30 CPU minutes.

Success requires exact complete and sparse reads in **all** conditions,
a smaller Index record including the offset share than Full's original
used bytes on **each** Paired record, and lower mean bytes touched on
Paired than Full, Stream and Zlib on both the twelve requests and the
eight random points alone. Any valid miss is negative. Failure to
qualify or finish is inconclusive. Report any storage or timing loss
against the compact controls even if these thresholds pass. No
prediction, general video compression or hardware speed claim.
