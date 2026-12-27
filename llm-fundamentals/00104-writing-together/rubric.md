# Judging short dramatic continuations

Each row contains a number, the actual prompt (128 characters) and one
continuation (128 characters), separated by vertical bars. Backslash-n is a
line break. Judge the continuation in its context. Read each row independently.
Return one code per row in order, with four digits followed by whitespace.
Each digit is 1 for yes or 0 for no. For example, 1100 indicates a grammatical
clause and an understandable thought, without clear relevance or continuity.

1. Grammar. Does the continuation contain at least one intelligible grammatical
   clause? Allow archaic English, ellipsis and completion of a clause begun in
   the prompt.
2. Meaning. Does it express at least one coherent thought you could paraphrase,
   beyond a speaker label, stock exclamation or disconnected words? Allow
   imperfect grammar.
3. Relevance. Does it plausibly continue or respond to something specific in
   the prompt? General similarity to the style of a play is insufficient.
4. Continuity. Does it sustain a coherent situation or idea across at least
   two clauses, lines or turns in the continuation? One good fragment is
   insufficient.

Ignore unavoidable truncation at the end. Do not require agreement with any
remembered text. Do not assume a quota of good or bad items. Rate each item
yourself without external lookups, a classifier or other experiment files.
