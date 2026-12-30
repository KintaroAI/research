# F368 · Who did what when both topics are present?

[F363](../00363-subword-homographs/README.md) matched noun meanings
94 times in 128 choices. Even replacing the noun everywhere gave
89 wins. Ask one narrower question. **Does the unchanged Paired
search key find the same actor-to-meaning assignment when both
meanings appear in every passage and the two alternatives have
identical token counts?** No training or closed exam.

## Test construction

Use F363's eight noun contrasts. Write two independent sets of
examples per word. Each set has an A and a B vocabulary below.
In each row use both descriptions. Prepend a space and a name to
each fragment, keep the space before the verb and close with a
period. The two resulting sentences have eight F257 IDs each.
Use both Tim and Sam, then repeat with Ben and Tom.

For example, Tim wears a bow in his hair and Sam shoots an arrow.
Which alternative keeps the roles even if the order changes?

* Sam aims his bow at a deer. Tim ties a bow around a gift.
* Tim aims his bow at a deer. Sam ties a bow around a gift.

The first option keeps the roles. The actual sentences below use
the past tense. Each actor appears once per passage. Use both
assignments and both sentence orders for each row and name pair.
Start each query from one side. Offer the two assignments on the
other side at a single fixed topic order. Then ask again with the
other topic order. Repeat from both sides. The two options differ
only at the two names. Within a comparison, the same actor goes
first in the correct option for exactly half the trials. Only the
scorer knows the authored assignment. Shuffle the inputs for model
inference. Check invariance and use independent nearest-neighbor
choices with half credit for ties within 1e-9.

The 256 unique passages give 512 decisions, with repeated
paraphrases, actors and orders. All comparisons retain the same
noun. Require no shared content stems between A and B within
each set after removing the names and marker, using F268's
filter. Check the exact bags, legal swaps, source exposure and
absence of the 16-ID passages in F257, F314 Eight and F327/F332
altered training inputs. Verify readable single-subword rendering
and review all 64 descriptions for grammar and the assigned sense
before scoring. Single-author synthetic text is a limitation.
Save an offline example page to inspect the complete comparisons.

| Word | Set | Side | First use | Second use |
|---|---|---|---|---|
| bow | 1 | A | wore a bow in his hair | shot an arrow with his bow |
| bow | 1 | B | tied a bow around the gift | aimed his bow at a deer |
| bow | 2 | A | put a bow on the present | used a bow to hunt birds |
| bow | 2 | B | chose a pink bow for decoration | learned to shoot with his bow |
| wave | 1 | A | rode a wave toward the beach | gave his mom a friendly wave |
| wave | 1 | B | saw a wave sink the boat | said goodbye with a quick wave |
| wave | 2 | A | jumped over a wave while swimming | greeted his teacher with a wave |
| wave | 2 | B | caught a wave on his board | smiled and gave a little wave |
| match | 1 | A | won the match against our team | struck a match in the dark |
| match | 1 | B | watched a match at the stadium | lit the match to make fire |
| match | 2 | A | lost the match by one goal | used a match for the candle |
| match | 2 | B | played a match with his friends | burned his finger on a match |
| trunk | 1 | A | climbed the trunk of the tree | touched the trunk of an elephant |
| trunk | 1 | B | saw branches grow from the trunk | watched a trunk spray cold water |
| trunk | 2 | A | found a nest inside the trunk | saw the elephant raise its trunk |
| trunk | 2 | B | pulled bark off the thick trunk | saw a trunk lift some peanuts |
| club | 1 | A | joined a club with his friends | swung his club at the ball |
| club | 1 | B | welcomed new members into the club | hit the stone with his club |
| club | 2 | A | started a club for young artists | played golf with his new club |
| club | 2 | B | invited classmates to join the club | broke a stick with his club |
| line | 1 | A | waited in line for the bus | drew a line with his pencil |
| line | 1 | B | joined the line behind his friends | painted a line on the wall |
| line | 2 | A | stood in line at the store | made a line with red chalk |
| line | 2 | B | let the children skip the line | used a crayon for the line |
| crane | 1 | A | saw the crane spread its wings | used a crane to lift bricks |
| crane | 1 | B | watched a crane catch three fish | drove the crane onto the bridge |
| crane | 2 | A | heard the crane in its nest | loaded the truck with a crane |
| crane | 2 | B | fed a crane by the lake | moved heavy boxes with a crane |
| spring | 1 | A | planted his flowers in the spring | fixed the spring inside his toy |
| spring | 1 | B | liked the warm days of spring | saw a spring bounce back again |
| spring | 2 | A | watched trees grow in the spring | found a spring under the mattress |
| spring | 2 | B | enjoyed the first day of spring | stretched a spring with both hands |

## Decision

Use the same frozen models, 16-ID packet and numerical settings as
F363. Center vectors across the 16 passages per word and name pair,
without labels, normalize and use cosine similarity. The **primary**
answer uses the ordinary 128-coordinate Paired key. Keep F363's
62.5% overall, 55% in both A-to-B and B-to-A directions, six of
eight words above chance, and at least five points over Copy and
Unpaired keys, token counts and the first name alone. Additionally
require **60% each for aligned and reversed topic orders** to
exclude a position rule. Require one-sided p at most .05 over the
256 ways of swapping one side's labels per word, keeping all its
sets and orders together. This is a test of random correspondence,
without treating all 512 decisions as independent. A point miss
is negative. Passing points alone is inconclusive.

## Diagnose a miss without changing the primary test

* Also read the 512-coordinate stored message. Replace both names
  with Max as a destroyed control and test the full vector minus
  that masked reading. Test Copy and Unpaired on the same inputs.
* Check that the decoder of each model recovers the exact actor
  assignments. Use the author labels only to check the recovered
  sentences. Require all original passages intact. As in
  [F364](../00364-subword-reencode/README.md), re-encode the
  recovered IDs unchanged and require exact Paired key agreement.
  This separates a failure of the search metric from loss of
  readable evidence.
* Use the decoded Paired IDs to sort the two sentences by subject
  name before re-encoding. Separately, for each actor take the
  eight IDs of that sentence. Compare its token bag and mean of
  Paired input embeddings. Also encode the sentence repeated
  twice with the frozen Paired tree and take its key. Join the two
  local vectors in name order before centering and cosine search.
  These methods use extra structure, including known sentence
  boundaries and explicit actor selection. They can diagnose where
  a binding is available. They cannot rescue a negative primary test.

Reproduce F363 on the same model weights and qualify the actual
inputs, including name substitutions. Check a perfect assignment,
its reversal, constant bags, and a first-name shortcut that wins
every aligned trial and loses every reversed one. Test decision
thresholds and the permutation calculation. Stop with an inconclusive
result on nonfinite values, failed qualification or a replay mismatch.
Reproduce outputs and recount from the saved arrays on CPU.
Use the 3090 at a 10% memory cap for brief inference. Allow eight CPU
threads or workers and 12 GB host memory. Limit commands to 3,600
seconds and the study to 100 minutes.
