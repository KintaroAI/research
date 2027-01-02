# Recovering overlapping summaries from one parent

**Scoped investigation · 2 January 2027** · [S4 design](RECURSIVE_SUMMARIES.md#s4-expansion) · [Separate event work](EVENT_SUMMARIES.md)

Can a parent return a usable middle summary even when the two outer ones suffice to spell the passage? Use the open controls only. Leave the closed exam sealed. The authorized window ends at 19:35 UTC on 2 January.

Each letter below represents **two** F257 subword IDs. Each message contains two 256-dimensional FP16 vectors. A parent is 1,024 bytes versus 3,072 bytes for three such children and 32 bytes for the 16 original uint16 IDs. Reducing the number of messages here costs more bytes than storing raw text.

    ABCD    CDEF    EFGH
      S1      S2      S3
          ↓ write
             S4
          ↓ expand
      Ŝ1      Ŝ2      Ŝ3
    ABCD    CDEF    EFGH
          ↓ combine
          ABCDEFGH

1. Learn to reconstruct each ordered child with the original leaf encoder and its text decoder frozen. Only the serialized parent and fixed layout may cross the boundary. Check a separate reader of the middle summary on its own.
2. Encourage agreement at shared positions. Check agreement on wrong answers too. Average probabilities once per shared position at the end.
3. Omit a child before forming the parent. A missing middle has full coverage. At an outer edge four subword IDs are unobserved. Keep guesses on those positions separate.

Use the original leaf, swapped roles, joining the inner halves, native binary folding of the endpoints and decoding then writing the middle again as controls. Separate representation quality from text recovery and retrieval. Success in this example does not set requirements for other kinds of summaries.

## [F678](llm-fundamentals/00678-s4-probe/README.md) · Measure role preservation on qualified original messages

The frozen S2 reader recovered 6,144/6,144 familiar transfers. A binary root using only the endpoints matched it after decoding and rewriting the middle. Joining the inner slots recovered 55.58% of transfers and zero complete windows. The original probe failed on shifted grammar.

The supervised reader handled new pairs of known names. It got 98.44% with new verbs and only 0.20% on shifted constructions. Reversal and mention order separately test whether it uses roles.

## [F679](llm-fundamentals/00679-s4-objectives/README.md) · Use missing-child practice for direct S4 expansion

With S2 hidden, ordered reconstruction plus masking recovered 4,095/4,096 complete triples and 97.71% of familiar transfers. Rewriting through text recovered every triple and transfer. Agreement alone reduced missing-middle triple recovery from 93.53% to 83.57%. All 141 role errors after masking involved Billy despite perfect transfer text.

Both masked runs passed the aggregate criterion. Adding agreement tripled training time without rescuing the name failures. [Inspect three-window examples](/home/user/data/research/llm-fundamentals/exp_00679/001_objectives/explorer.html).

## [F680](llm-fundamentals/00680-s4-readers/README.md) · Separate directional errors from the magnitude of summary drift

Across four readers, all 631 errors after masked S2 recovery with RP involved Billy as first mention. Restoring the true first vector or rewriting from decoded words fixed every error. Changing the probe seed did not fix the bias. These readers share a design and training set. All four parents were fixed.

Using just the restored first vector with the original second gave 605 errors. Randomizing the displacement direction at the same angle gave zero across four draws. The primary test remains conditional on known templates.
