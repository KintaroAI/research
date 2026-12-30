# F394 · Where did the longer-distance forecast break?

[F366](../00366-subword-distance/README.md) found a tradeoff between
ordering nearby and interrupted fragments with the writer's own
forecast head. [F388](../00388-subword-transferread/README.md) found
a different reader could benefit strongly from that writer. Do the
F366 messages themselves lose local information? Does the extra
practice across gaps transfer?

## Freeze the writers, replace all readers

Near, Blend and Far began at F354 Split. These three F366 writers
continued for the same 8,192 updates with the same altered 64-ID
reconstruction examples but different clean forecasts. Near predicted
touching fragments only. Far predicted across gaps of 16. Blend used
both equally within each batch. The visible words therefore differed
even though they came from the same windows.

Train the same Joint reader from F388 on each. Use identical seeds,
4,096 steps, 262,144 examples and labels, optimizer and learning rates.
Each 16-ID piece is encoded alone. Only two FP16 vectors per fragment
pass to its new reader. Give it the four shuffled fragments and no
timing or position. It chooses one of 24 orders after summing over
the two possible distances. Compare also with the archived Split Joint
which practiced the same readout but with the earlier frozen writer.
No tuning. No hidden forecast head is needed for inference.

Primary sample is F386's 3,840 published report windows. Use the first
224 IDs of each as in F384, and F359's placements and permutations.
These stories are new for this four-piece ordering test. Include
the F388 main and earlier panels for diagnostics. At each trial test
both touching and gap 16 and require exact source order. Resample
whole stories 5,000 times with F359's seed. Do not pool panels.

* **Blend versus Near** is primary. Require at least a three-point
  gain across gaps while staying within five points on touching text.
  Require paired lower 95% bounds above zero and −5 points respectively.
* Compare Far with Near by the same test independently.
* Report the deployment test from F388 for every writer. Require
  50% touching, 15% interrupted and 80% distance recognition.
* As a fixed costlier diagnostic, combine Near and Far with equal
  probability weight over the 48 outcomes. Compare that with Blend
  under the same reader targets. It costs two writes and two reads.
  Include choosing one specialist given the true spacing, and a
  ceiling that credits a question when either specialist got it right.

Point misses are negative, bound misses alone inconclusive. All claims
are relative to this initialization and probe. Check the three F366
training histories and initial fingerprint. Replay F388 Split Joint
on the old and main panels exactly. Require at least 99% intact
messages for every writer in both primary placements. Verify initial
parameters, gradients on both heads, frozen writers, combined
probabilities, score shuffling and failure rules. Stop on setup failure
or unequal replay. Rebuild evaluation messages from checkpoints and
recount choices and effects independently on CPU. Allow 60 minutes
per stage on GPU 0 subject to remaining campaign time. No closed data.
