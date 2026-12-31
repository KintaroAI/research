# F598 · Answer after an interruption without a supplied address

## Decision

Can a frozen reader recover its joint ability when it must first
find the relevant history? Test the first paired F596 model, seed
596. Compare retaining continuous evidence to storing selected word
IDs, using the same discrete key and the same reader. The counting
rule in F596 makes the literal clause baseline especially important.
Keep the prior tasks separate from this test. It uses a new event
order and a different question interface.

## An interleaved stream

Use the 128 held-out F590 scenes. Run one stream with the familiar
vocabulary and one with the F596 replacement set. In each stream
a cue A is paired with a payload B. Each is a separate two-clause
record. A assigns objects to boxes. B assigns those boxes to
owners. A later return cue expresses A with reversed clauses
and “lies in” instead of “is in”. The question asks who has
one object. Correct records are determined by latest occurrence,
without a timestamp hint. Each write must encode A and B without
the other's text, future questions or answers. The language model
only reads the current A and at most one B, then the question.

To make both associations matter, each scene returns twice.
A version bit v is randomly chosen for the earlier visit and
inverted for the later one. Among 128 writes in each visit,
put both assignments of A in random order and random positions
at least 32 records before the return. Associate A(a) with
B(a xor v). Those A records have exactly the same word bag.
Query both assignments and both objects at the end of the
visit. On the later visit the same A must retrieve a different
B. This yields the F590 eight rows per scene in temporal order,
scored in F590 order. A fixed answer, owner prior, or a reader
ignoring A with perfect B retrieval cannot complete a scene.
Counterbalance query and listing order through the original
scenes. Measure the actual opposite order in the returned cue.

Random intervening writes use the same vocabulary and exclude
just the focal object pair inside that visit. Interleave the
two visits among other scenes. No gold positions, preloaded
answers, future selection or scene IDs in the index, encoder
or readout. Use a shared ordered store per tested address, with
all writes from the beginning and no resets. Simultaneous probe
questions are independent interventions and never writes. Seeds
598 and 1598. Full open stream 32,768 writes per vocabulary.
Use disjoint 32-scene, 8,192-write pilots before admission.

## Interventions and quality

Compare the original English facts with perfect retrieval,
the actual soft writer with perfect retrieval, then lookup by
literal clause, selected word pairs (primary), consistent 96-bit
product sign, bag of changing words and last memory regardless
of cue. Compare selected pairs storing four highest-weight
word IDs per B against storing the four weighted vectors. Keep
the incoming A identical. Also hold delivered A and B fixed
in turn in the perfectly addressed interface. Report retrieval
identity, downstream paired hits, unrestricted hits, complete
scenes and the stricter retrieval-and-answer score. If no record
is found, supply no B evidence, score that attempt separately
and fail its retrieval-and-answer count. Score the two answers
without ever supplying the candidate list. Include cases with
a stale answer or an unrelated result in every denominator.

Verify by a separate CPU latest-before calculation on the
English log. Check the actual B storage, the independence of the
writes and actual receipt with no hidden metadata. Replay every
address and prediction. Report operation counts, position counts,
persistent value bytes, evaluation wall time and peak allocation.
Allow batched encoding of independent records with fixed shapes.
No nightly rebuilding, learning or context cache between questions.

## Gates

Pilot in both vocabularies. Require exact literal lookup, at most
50% bag retrieval, 70% rows and 11/32 complete scenes on both
English and the supplied soft interface. Require zero perfect
scenes with a held assignment. Confirm no future hits and no
answer text in return cues. Fixture must reject permuted answer
pairs, ties, one-source shortcuts and a stale lookup. If the
replacement vocabulary misses a reader gate, document and keep
its results diagnostic only. No adjustment using test results.

Primary success on familiar words requires at least 98% correct
references, 70% correct both in retrieval and answer, 44 strict
complete scenes, and a positive paired lower 95% gain in complete
answer scenes against the bag and last memory. Require retention
of at least 90% of strict scenes relative to the supplied
soft control. Give the same figures on unseen words. If the supplied
control misses the answer bars, separate reader failure from
address failure. Use the F590 paired scene bootstrap. A discrete
value is a storage candidate if its answer scenes are within five
percentage points of the continuous version. Report paired
uncertainty, never assume equivalence on point estimates alone.
No general language or unbounded semantic
search claim. Keep the closed exam sealed.
