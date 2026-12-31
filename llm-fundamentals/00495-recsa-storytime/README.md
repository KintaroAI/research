# F495 · Moving the name helped but even a short story broke the control

**Stopped before the distant comparison.**
[Plan](../tasks/00483-recsa-storytime.md) · [Checks](../tasks/00483-recsa-storytime.json)
· [Saved controls](/home/user/data/research/llm-fundamentals/exp_00495/001_storytime/blocked.json)

When the name appeared seven subwords before the teacher
thanked the child, the five readers solved **46 to 58 of 64
pairs**. When a shorter complete story intervened, **every
reader scored zero**, including full attention. Short cues were
156–182 positions before the question, well inside local reach.
The test therefore stopped before measuring any distant answers.
This result leaves the need for global attention unresolved.

One possible cause is the blank line before and after each
story. [F146's training stream](../dev/story_corpus.py) uses
that same separator between **different documents**. A child
reading a book is a plausible framing device, but the reader
may treat the three parts as separate texts. Competing names
inside each book and the wording of the final line are other
possible explanations. Replacing only the blank lines with
single line breaks would test the first explanation.

Dense shifted its log odds in the matching direction in 49 of
the 64 Short pairs. The median signed shift was 0.017 bits,
measured as half the change in log odds for the two names.
No edit changed the preference to solve a full pair.

## Qualification

Strict wins out of 64 pairs in each condition.

| Reader | Near | Short | Blind |
| --- | ---: | ---: | ---: |
| Dense | 49 | 0 | 0 |
| TTTT | 58 | 0 | 0 |
| LLTT | 57 | 0 | 0 |
| TTLL | 47 | 0 | 0 |
| LLLL | 46 | 0 | 0 |

## One child, one book, one question

The original [F480](../00480-recsa-layerwise/README.md) panel
has 512 paired questions. In every case the cue falls within
four local layers' possible reach. The interruptions in
[F431](../00431-recsa-distance/README.md) exceed this limit,
but insert unrelated stories between two parts of a passage.

Here a teacher calls on one child to read aloud. We give the
model a complete, unmodified TinyStories story as the contents of
the book. The class applauds and the teacher thanks the child.
The [fixed classroom frame](../tasks/00483-recsa-storytime.md)
uses one name and a pronoun. For example the teacher's
lines in a pair start like this.

| Condition | First | After the story |
|---|---|---|
| Long or Short | The teacher smiled at Lily and said, “You can start now.” | The teacher smiled at her and said, “Thank you, … |
| Near | The teacher smiled at her and said, “You can start now.” | The teacher smiled at Lily and said, “Thank you, … |
| Blind | The teacher smiled at her and said, “You can start now.” | The teacher smiled at her and said, “Thank you, … |

Run both Lily and Lucy through the same context. The answer is
held out. At the comma the model prices the next word across
its full vocabulary. The scorer checks which name is more
probable. A pair wins only if both versions favor their matching
name. Ties fail. Blind contains no name and has identical inputs.
Neither the candidate list nor the correct source location
enters the model.

| Condition | Story IDs allowed | Cue position | Query position |
|---|---:|---:|---:|
| Long | 450–810 | 118 | 642–920 |
| Near | Same 64 bodies | 7 before query | 642–920 |
| Blind | Same 64 bodies | Absent | 642–920 |
| Short | 80–108 | 118 | 274–300 |

Positions start at zero. Each local layer can use its own
128-ID block and the preceding block. Long cues therefore fall
beyond any such chain across four layers. Short cues all fall
inside it. Near and Long hold the body and question position
fixed but also change where the pronoun appears.

### Which text qualified?

There are 10,830 intact F146 report stories. Only 92 reach
512 subwords, just 28 reach 640 and the widest first-to-second
occurrence of an F258 name ID is 373 positions. The classroom
frame supplies a controlled reason to reuse a name at distance.

Recover data49 through the truncated last report story and
check every byte. Discard that last story. Remove F258 target
documents, every complete 8,192-byte report row chosen to
supply a prefix to an old pair, and the first 300,000 bytes.
F480's ordinary 65,537 report IDs occupied 270,933 bytes.
There were 5,408 remaining stories compatible with at least
one pair. Neither candidate occurs as a word or as a candidate
ID in the selected body. The eight fixed name pairs each get
eight distinct bodies at each length. Both lengths together
use 128 different stories. These remain open development
texts. Other research in the repository used this report split.

### Readers and checks

Use [F435](../00435-recsa-length/README.md) DenseLong and
LearnedLong and the three [F480](../00480-recsa-layerwise/README.md)
readers after 16,384 practice updates on 4,096 subwords each.
Each has four layers. L means exact local attention and T means
the chronological tree with frozen [F415](../00415-recsa-pool/README.md)
key pools. LLTT uses two local layers first. TTLL puts them
last. Dense uses full attention and had a different earlier
800-update adaptation. No learning here.

Before the comparison reproduce the first eight archived
pairs in each of the three name distance groups for every
reader. Check candidate and full answer tokenizations, short
and long geometry, cue removal and strict score direction.
Changing the answer and every later position must preserve the
forecast on eight samples per control and reader. Literal
copying of the sole visible candidate must solve every pair
with a name, and none without it.

Require at least 16 of 64 Near wins from every reader and at
least one reader with global access to solve 32 Near and 16
Short. All Blind scores must match exactly within pairs. The
all-local reader must produce exactly equal Long scores.
Failure stops the global comparison. Short uses separate
stories, so Long against Short does not isolate distance alone.

## What was verified

Four focused CPU tests passed. All 120 archived score pairs
matched across the five readers. Altering the answer and
later positions did not affect any checked score. Every pair
with a visible name had exactly one candidate ID to copy.
Blind contained none and every masked score matched exactly.
The independent CPU audit recovered all 128 assignments from
the original documents, reconstructed each of the 512 prompt
rows from the registered Markdown template and recomputed
the controls and stopping decision.

The Long rows and their structural separation are stored.
Because the Short control failed, execution stopped before
pricing even the all-local Long inputs. There are no Long
scores, opening counts, significance estimates, speed or
training results.

To reproduce with source `d41b06d0`, use the [Makefile](Makefile)
on an RTX 3090 with the F146 cache and referenced archives.
The expected preflight exception records the failed control.

```sh
export CACHE=/path/to/F146/cache
export OUT="$(mktemp -d)"
make test
make preflight
# After the expected qualification stop
make audit
```

Code · [Panel](../dev/storytime_panel.py) · [Runner](../dev/recsa_storytime.py)
· [Scores](../dev/storytime_result.py) · [Tests](../dev/test_recsa_storytime.py)
· [CPU audit](../dev/audit495.py)

A fresh process with a separate OUT reproduced all 48 arrays
and the JSON file byte for byte. Both full development suites
passed. The [archive script](/home/user/data/research/llm-fundamentals/exp_00495/archive.py)
takes the first and repeated output directories after audit,
retains the failed anchor, records zero measured Long controls,
and produces matching scores and verification for this stop.
