# F525 · A second predictor kept 82 of 88 interrupted answers

**Both planned tests passed.** [Plan](../tasks/00513-recsa-call.md)
· [Checks](../tasks/00513-recsa-call.json) · [Caller](../dev/recsa_caller.py)
· [Evaluation](../dev/recsa_call.py) · [Scoring](../dev/recsa_call_metrics.py)
· [Tests](../dev/test_recsa_call.py) · [CPU audit](../dev/audit525.py)
· Source `559fdd6a` · Tag `exp/00525`
· [Results](/home/user/data/research/llm-fundamentals/exp_00525/001_call/verified.json)

The learned trigger requested 14.13% of ordinary reads and kept
82/88 interrupted wins, including all **31** pairs where retrieval
ranked both correct edits first in the entire vocabulary. A broader
threshold on the main reader's name probability kept 68. But merely
exchanging the learned decisions between stories still kept 82
preferences and 27 first choices. The useful signal appears to be
recognition of a possible name. Whether the memory itself will help
is a separate question.

## Detect an upcoming mention

Inputs are the 32 subwords immediately before prediction. Train a
binary classifier from a frozen copy of [F441](../00441-recsa-locate/README.md)'s
word embeddings, a fresh projection to 128 dimensions, learned
positions, two two-head Transformer layers and a linear output.
Classify 131,072 earlier training examples of a returning name
against seven random training prefixes per positive. These examples
do not say whether reading an old passage would actually help.
Some random examples can also contain useful returns.

Use one epoch of 4,096 AdamW steps with 256 examples each, seed
5251. See the plan for learning rates and disjoint offsets. On
4,096 held-out positive versus random comparisons, the positives
scored higher 94.97%, 96.29% and 96.97% of the time after 512,
2,048 and 4,096 steps. Always take the final model.

Calibrate two scores on separate training text with 16,384 decisions.
Call when strictly above the 87th percentile, aiming at 13% with a
two-point margin. For Learned the logit threshold was −2.21875.
For Mass the probability assigned to the 404 name-like IDs by the
unchanged reader was .015731. Switch uses [F521](../00521-recsa-trigger/README.md)'s
.10 threshold. Displaced rotates Learned by half a panel, keeping
paired edits together. This is an offline diagnostic.

Every call takes the earlier read in full. Use the unmodified
Age4 forecast otherwise. Each prediction uses the same real prefix.
There are no answer alternatives, time indicators, source labels
or future targets in the gate. Replay F521's two forecasts, both
computed offline. The model pays for the 32-token caller even
when declining. No end-to-end speed claim.

## What it preserves

Same means an original correct pair remains correct. Use Always as
the reference on interrupted stories and Age4 on intact stories.
Both first requires the correct name to beat every other word
on both edits. Both placements reuse the same 384 open stories.

| Trigger | Interrupted same /88 | Both first same /31 | Intact total | Intact same /295 | Both first same /154 |
|---|---:|---:|---:|---:|---:|
| Switch | 52 | 23 | 278 | 277 | 142 |
| Mass | 68 | 27 | 276 | 275 | 142 |
| Learned | 82 | 31 | 277 | 274 | 142 |
| Displaced | 82 | 27 | 278 | 275 | 142 |

Learned gained **14 [6, 22]** interrupted pairs over Mass. The lower
bound cleared zero, the point gain cleared five and it gained one
intact pair. On interrupted edits it made 724 calls out of 768 versus
640 for Mass. On intact edits those counts were 724 and 727. The
two placements share the same 32-subword endings. The caller has
no basis to distinguish them.

## Ordinary forecasts

| Trigger | Calls /15,360 | Remote scores | First correct | Extra bits/ID | Extra bits/name |
|---|---:|---:|---:|---:|---:|
| Switch | 1,000 | 120,172 | 9,984 | .000557 | .00558 |
| Mass | 1,945 | 233,667 | 9,985 | .000738 | .00590 |
| Learned | 2,170 | 260,700 | 9,986 | .000611 | .00729 |
| Displaced | 2,170 | 260,867 | 9,984 | .000102 | .00048 |

Learned spent 1.46 percentage points more calls than Mass, within
the two-point allowance. It added .000611 [−.000043, .001246] bits
overall and .00729 [−.00117, .01654] on 588 name-like targets.
Both upper limits cleared the .002 and .05 gates. On the 90 names
without a matching remote spelling it still cost .01175 [.00380,
.02092] bits each. Check misleading sources and fresh text before
adoption. Intervals use 5,000 paired draws over whole windows or
stories.

Run the [Makefile](Makefile) on a 4090 against the verified
archives. Use a fresh OUT for test and preflight, then admit, run
and verify. Both development suites passed. Fresh checkpoint replay
reproduced decisions, calibration and validation, and the independent
CPU audit checked both decisions from archived logits. One seed,
without a second training run.
