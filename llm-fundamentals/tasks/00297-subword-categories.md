# F309 · Build a broader test of related words

The four animal pairs in [F290](../00290-subword-neighbors/README.md)
can hide strong differences across pairs. Build **eight-way**
galleries for 32 different words without running any model.
Use all the following categories. The groups describe uses of
these words, without claiming every occurrence shows that use.

| Group | Words |
|---|---|
| Vehicles | car, truck, train, boat |
| Clothing | hat, coat, dress, shirt |
| Instruments | piano, guitar, violin, drum |
| Furniture | chair, table, bed, couch |
| Prepared food | bread, cake, sandwich, pizza |
| Weather | rain, snow, wind, storm |
| Family | brother, sister, mommy, grandma |
| Tableware | spoon, bowl, fork, knife |

Choose frequent words with distinct single IDs after one space.
We checked their support on the F257 open report before selecting
the list. None served as a category marker in F285 or F290. They
can be present in training and earlier probes as ordinary words.
Train can be a verb. Clothing and weather words are also ambiguous.
This tests lexical grouping, with potentially informative surrounding
text. It cannot prove perceptual knowledge. Save a readable review
before scoring. No semantic filtering after seeing scores.

## Data and balance

Use [F268](../00268-subword-holdout/README.md)'s three open
shards 30 to 32. Exclude canonical duplicates of its reserved
documents, shards 00–24 and 49, the F268 animal documents and
[F278](../00278-subword-expanded/README.md) synopsis documents.
Require 48 galleries of 16 distinct canonical stories, disjoint
across galleries. Use all twelve ordered pairs of different words
per category at both position assignments twice. Randomize the
order of the pairs independently per group with seed 3091.
Present all eight classes on each side.

Take 16 consecutive [F257](../00257-subword-corpus/README.md)
IDs from a single stripped story. The exact marker word must
begin with one space, use lower case and stand alone. Place it
at zero-based position 4 on one side and 11 on the other. Require
ASCII text, complete edge words, and no other one of the 32
words or simple plural forms in the window. Require that the
marker is preceded by a determiner, possessive or descriptive
word on the fixed list in the sampler. This favors noun uses.
Keep at least one other content word. Exclude common forms,
suffixes and irregulars with F268's screening stem rule when
checking for shared content words between sides. No shared stems
across the two sides of each gallery, excluding the markers.
Require all 768 windows distinct after replacing the marker
with the fixed single ID “thing”.

Use deterministic hash priority within marker and position,
assigning the least supported requirements first. Check every
selected 16-ID run against the entire F257 training stream and
all [F281](../00281-subword-matched/README.md) fields, including
the passage and continuation joined. Report any hits as failures.
Shorter phrases may recur. Check exact byte and token boundaries,
document identity and balance independently. Require all cells,
all disjointness checks and zero training hits. A failed design
blocks downstream inference. Require deterministic regeneration,
CPU recount and command times under 35 minutes. No closed exam.
