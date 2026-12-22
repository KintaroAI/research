# A full router can keep predicting while it waits

**Continual learning from pixels · 22 December 2026 · vm-00320 through vm-00362**

[Browse all 43 movies and charts locally](/home/user/data/research/visual-motor-agent/exp_00362/router-v1.html) · [Six-world training](../00351-journey/README.md) · [Protecting keys](../00357-presplit/README.md) · [Matched motion test](README.md) · [Experiment index](../README.md#progress)

**Keep prediction separate from permission to learn.** On the original full-bank failure, this change preserved D at 88.05% instead of 6.70%. But the protected model hit just 1.86% of paddles. To learn the new world, it needed somewhere to put the new knowledge. The most useful change was to let a specialist keep its weights even while another specialist borrows the memory for learning.

## The strongest run

[vm-00351](../00351-journey/README.md) began with five familiar worlds. It received 4,096 ticks of unpredictable letter boards (586 permutations, held for seven ticks each except the last), 500 ticks of a new letter rule F, then 60 visits of unequal duration across all six worlds. The router had no advance schedule, boundary signal or world names. The shared Transformer matrices, reference model and vision stayed fixed. The mutable part trained once on each eligible completed window. No old experience was sampled for training.

A, D, E and F are synthetic letter-transition rules displayed as pixels. This is a test of sequence prediction, with no language comprehension required. D and F disagree on just three of sixteen letter transitions. Overall accuracy can hide failure on those three. In [vm-00339](../00339-nearby/README.md) the old D specialist forced to answer F scored 73.30% overall and just 1.15% where they differ. We therefore ask whether **both** D and F are correct on the same conflicting cell given histories ending in the same image. There are 2,688 such tests.

| Open measure | Before the disturbance | After 500 F ticks | After all 52,596 ticks |
| --- | ---: | ---: | ---: |
| Paired D+F, live | 5.99% | 80.54% | 86.09% |
| Paired D+F, committed | 5.99% | 80.51% | 86.24% |
| Paired A+D, live | 86.19% | 86.19% | 86.22% |
| D overall | 89.42% | 89.42% | 89.24% |
| E overall | 89.29% | 89.29% | 89.42% |
| Discs food | 55.91% | 55.91% | 55.91% |
| Breakout paddle | 73.44% | 75.59% | 81.64% |
| Breakout ball | 0/1,005 | 0/1,005 | 1/1,005 |

Both working and committed weights met all six planned floors at all nine readings from 24,000 ticks onward. The floors covered A+D, D+F, D, E, food and paddle. Breakout scores measure position forecasts eight ticks ahead with a two-pixel tolerance. Copying the last image scored 273 paddle hits and six ball hits. The ball was a separate failure, even against copying. The committed paddle score had dipped to 69.34% at 6,000. These are sampled checks. F also received another 8,000 ticks during the return visits, so this does not establish how long it survives complete absence.

## What is a slot?

There is one shared predictor. A specialist changes **15,808 values** in that predictor. It also needs a visual key for retrieval and, while learning, AdamW history. These pieces can be managed separately. One slot need not equal one world or a whole Transformer.

1. **Read.** Use the visual history to select a predictor for each question. A prediction is still available when no specialist is allowed to train.
2. **Decide whether to write.** Once the next eight images are observed, compare the fixed reference's error on that completed 24-to-8 prediction against its threshold. Match the visual signature to compatible keys. A poor match can end a writer streak. Neither the observed targets nor the error are used to answer the earlier question.
3. **Keep changes provisional.** A normal writer needs 32 consecutive proposals. Save a snapshot after 32 updates. If the same writer completes another 32, commit the earlier snapshot and keep the latest one pending. An interruption discards unconfirmed changes. This confirmation rule uses neither reward nor exponential averaging.
4. **Recruit selectively.** A consistent run of high-error refusals can justify a new specialist. The D-like rule F inherited D's weights and optimizer. Breakout used a different path, returning A and Discs to the fixed reference and reclaiming their private slot.
5. **Rotate learning state.** [vm-00340](../00340-repack/README.md) traded two idle optimizer histories for a fourth private vector and a fifth key. [vm-00341](../00341-resident/README.md) allowed four writers to share two saved histories. Replacement occurs only upon confirmation. A cold writer used a quarter rate in [vm-00345](../00345-temper/README.md) and [vm-00349](../00349-uneven/README.md). On the uneven schedule the worst late live paddle score rose from 67.29% to 77.15%.

In vm-00351 the counted arrays occupied **634,624 bytes** before recruitment. The temporary consistency sum added 16,384 bytes. After recruitment the arrays, including two sums to guard key changes, occupied **620,544 bytes**. This is a limit on private values, optimizer moments and routing arrays. It excludes vision, the shared predictor, working and pending copies, metadata and experiment recordings. There is no demonstrated way to add specialists indefinitely.

## What earned its place?

| Direction | Controlled comparison | Decision |
| --- | --- | --- |
| Dynamic recruitment | [Refusal](../00320-veto/README.md) preserved D but failed to learn Breakout. [A spare slot](../00321-vacant/README.md) reached 73.34% paddle. [Repacking](../00340-repack/README.md) lifted paired D+F from 5.92% to 85.86% at 6k. | Keep refusal and a way to obtain capacity. Score both acquisition and retention. |
| Synaptic importance | [Freezing the highest-ranked half](../00322-synapse/README.md) left D at 4.23% after E, versus 4.45% for a random half. | That fixed importance estimate did not protect an incompatible rule. |
| Fast and slow weights | [Nineteen updates](../00327-return/README.md) across a switch dropped D to 32.32%. [Delayed confirmation](../00328-buffer/README.md) gave 89.01% at the same reading. | Keep the provisional copy and rollback. [Earlier confirmation](../00354-shortstay/README.md) saved eight steps in each of the four 96-tick visits to trainable specialists but its mean live paddle gain was only 0.03 points. |
| Layer competition | In [vm-00330](../00330-contest/README.md) the better fixed three-block partition still lost 4.65 food points against letting both keys update all six blocks. | Prefer [separate retrieval keys over shared weights](../00329-twokeys/README.md) in this case. Dynamic layer selection remains open. |
| Generative consolidation | [Synthetic rehearsal](../00331-distill/README.md) recovered 2.78 mean food points with random latent contexts and 3.46 with teacher rollouts. The rollout added only 0.68. | A partial rescue when access was blocked. The main runs did not need the extra teacher or generated rehearsal. |

## Two different failure modes

**A wrong observation can change the key even after the weights roll back.** All 28,672 retained updates in vm-00351 were appropriate, yet 12 mixed histories entered Breakout's key and one F history entered D's before recruitment. [vm-00357](../00357-presplit/README.md) reused the temporary sum to guard familiar keys until recruitment. This removed all 13 entries without changing a training assignment or open lookup. On a second recording it excluded 563 mixed contributions and kept 4,224 valid additions per adjustable key. Fourteen additional F lookups changed. This was a routing comparison on existing recordings. It did not retrain the combined model.

**Visual consistency alone can mistake noise for a skill.** [A letter guard](../00350-shuffles/README.md) filtered 4,096 scrambled ticks, but [the same rule refused every attempt to admit Breakout](../00352-motiongate/README.md). A [distance exception](../00353-isolate/README.md) let motion through. It also admitted [randomly reordered frames](../00355-scramble/README.md) even sooner than genuine motion. Checking [mean continuity](../00356-smooth/README.md) filtered shuffled frames, but shuffled clips still got a slot at tick 75. Using [the largest jump](../00358-peak/README.md) delayed that error to tick 2,859. [Requiring two consecutive qualifying blocks](../00359-twice/README.md) prevented the observed false release.

In [eight paired sections](../00361-arrivals/README.md), the faster version admitted ordered motion at tick 107 every time and withheld the slot through 4,096 shuffled ticks each time. Fourteen isolated shuffled blocks qualified. None qualified twice in succession. On the harder [continuous recovery](README.md), relaxing the same condition shortened the delay from 1,067 to **683** chronological ticks. That still missed 500. The early paddle advantage was 6.54 points after 1,904 ordered ticks. It narrowed to 0.49 points after 6,000.

A fresh export of `exp/vm-00351` reproduced the input arrays, routing decisions, training traces and all saved weights byte for byte on the same machine.

## What to test next

Start with the same bounded predictor. Compare a known-world return with a genuinely new arrival across a longer uninterrupted recording, keeping the threshold fixed. Combine the key protection of vm-00357 with the motion policy only after checking that neither silently changes the other. Measure false releases, time to first confirmed update and prediction quality separately. A long run of consistent wrong choices can still corrupt memory. Track the ball as a separate outcome even when paddle scores pass.

These are research screens on open questions and often reused recordings. No closed exam was opened. The short-term evidence is strongest for protecting weights and selectively reusing capacity. Transfer to other visual environments, a continually trained encoder and decoder, extended absence and genuine long-term saturation remain untested here.
