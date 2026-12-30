# F278 · More stories for matched synopsis retrieval

[F275](../00275-subword-synopsis/README.md) provided 56 hard report episodes,
below the 64 required before any learned search. Test one change to its
[fixed protocol](../tasks/00263-subword-synopsis.md). Include data33–35 in
addition to data30–32. These are open TinyStories shards in the F235
manifest, separate from the training, validation and report data of F146.
Keep all F275 rules including exclusions, lexical diagnostics, source
checks, group order, previews, pilot placement, 512 random episodes and
64 to 128 hard report episodes. No changes to the sampling seed or
minimum evidence for a matched rival. Rerun selection over all six
shards, so the sets can overlap F275. Count repeated documents across
studies. Do not pool results or treat the new sample as independent.

Review the new fixed preview without model scores before using this
panel. Changing the amount of source data can solve the sample count
problem. It cannot guarantee that the story fragments uniquely identify
their synopses. Keep the closed exam sealed. No fitting, no learned
scores. Stop on any failed control, source mismatch, failed independent
replay or command over 30 minutes.
