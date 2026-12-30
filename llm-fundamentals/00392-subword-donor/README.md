# F392 · The words in retrieved memory matter

**Passed both content controls and the literal comparison on this panel.**
[Plan](../tasks/00380-subword-donor.md) · [Setup](../tasks/00380-subword-donor.json)
· [Interventions](../dev/donor_probe.py) · [Study](../dev/subword_donor.py)
· [Tests](../dev/test_subword_donor.py) · [Audit](../dev/audit392.py)

**With the source present, mixing the learned winner with recent
text saved 0.01876 bits per new subword. Swapping winners between
queries instead cost 0.00561 bits.** With the source missing, the
original winners still helped on average. This rules out the simplest
explanation that adding any 64 subwords helps just by giving the
model a second prediction.

## Keep the decision, change the content

Reuse [F386](../00386-subword-confirm/README.md)'s 3,840 TinyStories
questions paired across two 24,576-record banks. Only one bank
contains the earlier passage. A 96-subword gap separates that passage
from the 96 recent subwords. The reader predicts the next 32,
receiving the previous true answers. The earlier [F391](../00391-subword-hedge/README.md)
result for Tree was already known. The new comparisons use exactly
the same targets and the same frozen F258 reader.

Tree and Rare check two finalists, using learned search and literal
matching respectively. Each has its own decision to accept.
**Soft** starts the winning passage at 75% probability weight
when accepted or 6.25% otherwise. Give the rest to recent text
alone. Update both weights according to the likelihood assigned
to each revealed subword. All Soft comparisons use both views on
every question. Hard and Half only use accepted winners, at full
or half weight respectively, without updating.

* **Swap** exchanges winners among queries from the same bank with
  the same acceptance decision. Preserve their exact distribution
  but exclude the original winner and each query's true source.
  This last exclusion requires privileged information for the control.
* **Fill** reads a random shared distractor, the same in both banks.
* **Rotate** exchanges the chosen passage's two 32-subword halves.
  This preserves most local text, changes its order and creates a join.

Each intervention keeps Tree's original acceptance decision.
We only replaced what the reader saw at prediction. Recomputing
the decision with the replacement would test a different policy.

## Gains against recent text alone

All entries are bits saved per subword. Negative numbers mean
higher cost. Each column averages 3,840 trials.

| Passage | Hard present | Hard missing | Half present | Half missing | Soft present | Soft missing |
|---|---:|---:|---:|---:|---:|---:|
| Tree | .011832 | −.001343 | .011501 | .000607 | **.018757** | .002437 |
| Swap | −.021457 | −.006020 | −.003646 | −.000965 | −.005615 | −.000517 |
| Fill | −.018493 | −.004893 | −.003208 | −.000839 | −.004670 | −.000746 |
| Rotate | .011370 | −.001207 | .011068 | .000634 | .017776 | .002752 |
| Rare | .009703 | −.001184 | .009800 | .000353 | .014906 | .001747 |

| Tree Soft minus alternative Soft | Present advantage, 95% interval | Missing advantage, 95% interval |
|---|---:|---:|
| Swap | .024372 [.022174, .026541] | .002954 [.002179, .003763] |
| Fill | .023427 [.021292, .025650] | .003183 [.002468, .003927] |
| Rotate | .000981 [.000275, .001702] | −.000315 [−.000676, .000037] |
| Rare | .003851 [.001512, .006193] | .000690 [−.000069, .001465] |

Both controls cleared the .005 present and .0005 missing gain
requirements. The literal comparison passed because the present
advantage was positive and the missing lower bound exceeded
−.001. That second result allows a small loss against Rare.
Intervals resample the paired questions 5,000 times, conditional on
these banks, decisions and substitutions.

## Where the benefit comes from

Of Tree Soft's present savings, accepted trials contributed .012931
and declined trials .005826, both divided by the full 3,840 trials.
With the source missing those contributions were .000182 and
.002256. A related passage from another story can help when it
gets little weight initially. This also explains why an average
improvement does not demonstrate faithful recall.

Rotating halves preserved most of the benefit. It would be premature
to infer tracking of event order. Shared names, vocabulary and style
remain possible explanations. The comparison with Rare changes
both candidate selection and the rule that sets the initial weight.
We have one open panel, one interruption length and a known result
that motivated the controls. Repeat the fixed policy under
unannounced distances.

## Repeat

Use `baded3c0` and GPU 1 with archived DATA and fresh OUT.
Run `make test preflight`, check setup and admit, then
`make run verify`. We reproduced all suffix, Two and Rare2 costs
exactly from the original weights and matched the F391 per-token
mixtures. Future perturbations left earlier costs unchanged.
An independent CPU audit computed the update rule using whole
sequence probabilities and checked substitutions, intervals and
decisions. Both dev suites passed. Results and logs are under
`~/data/research/llm-fundamentals/exp_00392/001_donor/`.
