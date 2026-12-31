# F597 · Can a bounded address find the right episode?

## Decision

F594 solved local reworded comparisons under supervised roles.
F596 asks if event pairing can supply the key. This is the first
test here of online writes followed by queries without a supplied
record address. Before paying for language-model calls, verify
that timestamps returned by actual data structures are correct.
Can the query and the original record disagree on clause order,
wording and leading spaces without losing the reference?

## Stream

Use the first F596 paired start (596, fixed before its held-out
scores) and Qwen's frozen 2,048-wide embedding table. No new
training. Use two parallel *evaluations*, each one ordered
stream, with F590 vocabulary or the disjoint F596 words. Each
draw chooses a pair of objects and colors. Write both assignments
in random order as consecutive events with identical bags of
words and opposite meanings. Store every version at a new time.
A query supplies equivalent A wording and asks for the latest
occurrence on or before a cutoff. Return exactly one timestamp
or abstain. Never use the source position as a hint.

For each pair of writes, issue a present-time or historical query
about one of the previously observed meanings. Independently ask
about a meaning from an excluded set. The historical cutoff is
drawn before choosing a past clue, so its value is not the answer.
Report the frequency of intervening revisions after the cutoff.
Alternate equivalent forms in balanced blocks. Test original
wording with order preserved and reversed, new verbs with reversal,
and direct syntax. Vary the original order by semantic key but
keep it stable across versions to separate query order from time.
Use seeds 597 and 1597, checkpoints 128, 512, 2,048, 8,192, 32,768
and 131,072 writes per stream. The finite grammar has only 6,720
possible bindings per vocabulary. Reserve one eighth of the base
pairs for absent queries. This tests repeated updates at scale,
not 131,072 distinct meanings.

## Methods

All keys have fixed width. Compare a bag of the four changing
words, a simple literal rule keeping each unordered pair together,
and the two sorted pairs of discrete F596 word selections.
The literal rule uses words absent from the sibling sentence.
Each has four fixed-size subword IDs. No text, address ID, color
parser or label is available in the tree.

Primary continuous key. Sum the elementwise products of each
clause's two soft vectors as in F596. Take 96 signs of dot
products with fixed seeded Gaussian vectors. Inspect two variants,
one using the original prompt vectors and the other using leading
spaces on **all** words. The latter is primary because a change
of which word appears first should not change an address. This
rule affects only the cache key, never the reader values. Report
bit agreement, collisions, failure to find an existing record,
wrong record and false acceptance on absent keys. Include a
32-bit prefix of the consistent key as a storage diagnostic.
When a word here has multiple subwords, use a fixed leading-space
convention with a single token for discrete methods.

## Work and independence

Use an append-only AVL tree over (key, timestamp) for all
arms. No per-read rebuilding or scans. For n entries retain O(n)
nodes. Count visited nodes separately for insert and latest-before,
rotations, height, mean and worst costs. Validate height and path
bounds after the run. Report timing separately from address encoding.
A fixed 96 by 2,048 projection is not free. Provide a separate
fresh streaming encode with no memoization on a held sequence.
A deterministic lowering of a string to its key can be cached
for this replay. It must not use future frequencies, neighboring
records or expected answers. Verify cached key identity in different
batches. Exclude the precomputed trace and reference answers from
the online complexity claim. Keep them in data for replay.

Independently calculate the expected version by semantic identity
and per-key sorted histories. The index only accepts a key and
cutoff. Check every returned timestamp against histories built
independently from the encoded addresses too. Store one trace
per method, check counts using an independent CPU routine, and
replay from scratch in the same setup. Timeouts include writing
and replay. The closed exam stays sealed.

## Qualification and decisions

Run offline rotation, duplicate and monotone tests and an independent
pilot with 512 updates per vocabulary. Require the literal baseline
to find all references and refuse all absent queries. A word bag must
get at most 65% of present answers. Require fresh rendering and
reference checks on at least 64 pairs per vocabulary, no invalid
returns or broken invariants, and at least one intervening revision
on a dedicated repeated-key fixture.

In the original vocabulary, require the consistent 96-bit key to
find 98% of positive queries in each form and each time regime at
the last checkpoint, at most 1% false positives on absent inputs,
and at most twice ceil(log2(n+1)) nodes per search or insertion at
every checkpoint. Report the new vocabulary separately with the
same bars. Failure of an alternative does not promote this key
over a cheaper exact rule. Count every miss and wrong reference
as a failure. Preserve which failure mode dominates before moving
to actual answers. Interpret any gains only on these two traces,
with no claim about arbitrary semantic search or full-attention
runtime.
