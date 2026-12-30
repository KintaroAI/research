# Communication between Transformers

**Working hypotheses 5 and 6 · 2026-12-27** · [Inner speech](IMAGERY.md#inner-speaking-and-inner-hearing) · [Local learning](LOCAL_LEARNING.md) · [Toolbox](TOOLBOX.md#shared-tokens-and-missing-senses)

**Can one learner produce something that changes what another learner knows?** These are two proposed
experiments. Neither has been run.

1. Give three Transformers a small amount of instruction in text, speaking and hearing. Let each teach
   the others while all three keep learning. Can each eventually handle a spoken question alone?
2. Give two Transformers a few symbols and different pieces of information. Can they learn what to
   ask and how to answer without anyone assigning meanings to the symbols?

Use the same tiny world for both. Food and poison are each independently on the left or the right.
They can be on the same side. A scene lasts one exchange, and the question asks about just one object.
This tests a small grounded vocabulary. Open conversation would require much more than these examples.

## A memory shared as a message

See also [translating an emergent vocabulary into English](LEARNED_SUMMARIES.md#translating-an-emergent-vocabulary-into-english)
for a later test with a few word translations followed by independent streams.

[Can a memory become a language?](LEARNED_SUMMARIES.md) extends the
idea to events that unfold over time. Compress the outputs of a
visual or text predictor into a few learned tokens. Test whether a
decoder can restore the original sequence and whether another
predictor can use the message on unfamiliar combinations.

## Three Transformers and a spoken answer

Start with three independently initialized copies of the same small Transformer. Each has interfaces
for text and sound so it can eventually take any role. Initially each has a different source of lessons.

| Initial teacher for the group | What it receives | What it learns to produce |
|---|---|---|
| Text | A short scene description and a written question | The answer as text |
| Speaker | A letter, word or phrase in text | A sequence of acoustic frames we can turn into audible speech |
| Listener | Audio without the transcript | The corresponding characters |

Begin with recordings of the alphabet and six words, **where, is, food, poison, left, right**. Include
spoken examples of the words themselves. Knowing the names of the letters in “right” leaves its
pronunciation open. A few grounded examples must also show what a question asks for. The world can
supply those by drawing the two positions and generating the correct answer.

```text
Outside voice       “Where is food?”
                            ↓ sound
Listener            where is food?
                            ↓ text
Text                food left, poison right  →  left
                                                  ↓ text
Speaker                                      “left”
                                                  ↓ sound
Listener                                     what came back?
```

Only the text model receives the scene in this first exchange. The speaker receives just the proposed
answer. The listener hears the waveform with its state reset between question and answer. It cannot
read the speaker's text, logits, file name or intended answer. Save the audio for independent listening.
The [existing sound plan][sound] proposes a scrolling spectrogram. Producing intelligible speech from
predicted acoustic frames is a separate capability we still need to establish.

### Learning in parallel

On each training round, all three process different examples concurrently. Each uses its own optimizer.
They can exchange outputs from the previous round. No gradient crosses from one model into another.

- **Practice with feedback.** The speaker tries a word. The listener transcribes it. Compare what came
  back with the intended word. If they disagree, use a reference recording and its transcript to test
  each model separately. The disagreement alone cannot tell us which one made the mistake.
- **Teach the other roles.** Once a specialist succeeds on independent practice checks, give its peers
  the same inputs and let them learn from its detached predictions. For example, the text model teaches
  both peers answer probabilities on written questions with scenes. The speaker supplies acoustic targets
  for text. The listener supplies character predictions for speech. This transfer is distillation.
- **Keep checking against the outside world.** Retain a small set of real examples during practice.
  Measure progress on separate recordings and questions that never supply training targets. Track
  unique demonstrations and total repetitions separately. A small vocabulary can still take many updates.

The specialist loop could succeed while each model remains dependent on the other two. At checkpoints,
freeze learning and test each model **alone** on transcription, speech production, written questions and
spoken questions with spoken answers. Give the solo model the same scene facts the text model received.
It can call itself in each role. Also test the team. Compare with copies given the same outside
examples, inputs and update budget with peer targets disabled. This distinguishes transfer from practice.

Score answer correctness against the scene. For intelligibility, have someone outside the trained trio
transcribe the saved audio without seeing the intended word. Test new speakers, new combinations of
familiar words and changes in the order of the facts. If the listener understands its partner perfectly
and outsiders cannot, the pair may have developed a private acoustic code. That would be an interesting
communication result and a failure on ordinary speech.

There is precedent for a [speech chain linking recognition and synthesis][chain]. How little instruction
the three models need to acquire one another's skills is the open question here.

## Two Transformers and two symbols

**I would start here.** This isolates the need to communicate before pronunciation can obscure the result.
The models share a vocabulary of two IDs, 0 and 1. They learn their own embeddings. Nobody assigns either
ID a meaning. Each model sends exactly one ID at a fixed time.

| Step | Model A | Model B |
|---|---|---|
| Private input | Knows which object to ask about | Knows both positions, with no indication of the requested object |
| Question | Sends one ID | Receives that ID |
| Reply | Receives one ID | Sends one ID |
| Answer | Chooses Left or Right | Receives no further input until scoring |

For example, A might learn to use 1 for food. B might use 1 for left. The same ID can have different
meanings in the two directions. This is one possible solution. The models might invent another.

Train both on the correctness of A's final choice. One possible local update is to sample the messages
and action, then make the choices leading to better-than-usual outcomes more likely. Each model uses
only its own sampled choices and the shared result. Deliver that result after the exchange. Keep the
two models' weights, random draws and hidden states separate. Pass no probabilities, timing differences
or intermediate scores. Reset between trials and evaluate with learning off.

### Why 75% matters

Use all four equally likely scenes and both equally likely questions. With no reply, A can guess at 50%.
With a one-bit reply that ignores the question, B can always report the food position. A then knows
the answer to half the questions and guesses the other half, giving 75%.

This is also an upper bound. For each possible reply A has two guesses, one for food and one for poison.
Two replies can represent two complete scenes exactly. The other two scenes each force at least one
mistake. That leaves at most six correct answers out of eight. With a useful question B can simply
report the requested position, making all eight possible.

This bound depends on independent positions, balanced questions and a strictly binary reply. If food
and poison were always on opposite sides, reporting just the food position would solve the entire task.
An unrestricted waveform or a vector of probabilities could carry both positions in a single reply.

### How many codes would work?

For deterministic choices, A has 4 ways to encode two requests. B has 256 ways to answer the eight
combinations of scene and incoming ID. A has 16 ways to choose a side from the request and reply.
Checking all 16,384 combinations of these rules gives the following bounds. These are arithmetic
checks on the task design. A training run would tell us which rules the models can discover.

| Allowed messages | Best possible score |
|---|---:|
| Constant reply | 4 of 8 |
| Reply independent of the question | 6 of 8 |
| Both messages informative | 8 of 8 |

There are **eight perfect conventions**. There are two choices for which question means food. For
each question independently, there are two choices for which reply means left. Two successful pairs
could therefore disagree about the meaning of a reply only when talking about poison.

### How to tell when they start communicating

Save frozen checkpoints as training progresses. Plot accuracy and the effect of these interventions
at each checkpoint. Show the eight exchanges as a table so we can watch the code develop.

| Intervention | What it tests |
|---|---|
| Give B the question token from the other request in the same scene. Keep A's original request. | Does B change its reply when the requested positions differ? |
| Give A a reply from a trial with the same question and the opposite correct answer. | Does A follow the substituted information? |
| Shuffle replies across independent balanced trials. | Does accuracy fall toward 50%? Persistent success warrants checking for another information path. |
| Replace each token with a constant in separate controls. Keep all computation running. | How much is gained by each direction of communication? |
| Swap in a partner from an independently trained pair. Then try a fixed relabeling in each direction. | Do the pairs share a convention, use opposite labels or need different translations for different questions? |

These checks build on [experiments with learned discrete messages][symbols] and a [warning about
communication metrics][pitfalls]. A message can predict the sender's behavior even when the receiver
ignores it. Solving eight cases demonstrates a useful protocol on a tiny task. Generalization needs a
larger follow-up with new objects, combinations and partners.

## What we already have

- [vm-00068][V68] trained two character Transformers on the same stream. One taught the other through
  its next-letter probabilities. With the teacher frozen, the student's fills recovered 6.9% of missing
  words exactly. Both had access to the same history.
- [vm-00070][V70] used scripted three-word descriptions encoded as gray patches. Words guided movement
  when vision disappeared. The experiment had no audio channel.
- [vm-00265][V265] found that erasing a routing signal hurt order recall, yet swapping messages changed
  none of 36,864 top choices. This is why we test replacement as well as silence.
- [Fundamentals 00021][F21] showed how sensitive recall could be to wording. In one setting, shortly
  after eight exposures, exact recall was 33.8% on the familiar prompt and 1.5% on an unseen paraphrase.

If both proposals work, let the three specialists exchange one optional learned token alongside speech.
Give one model a private cue the others need. Then mute, replace and delay the token while leaving the
sound unchanged. Does it convey missing context, help repair a misunderstood word or simply bypass speech?

A [shared plane of activations](TRANSFORMER_PLANE.md#a-plane-of-intermediate-results) gives a receiver
access to intermediate results. Comparing that access with a few learned tokens would tell us how much
of the sender's internal state the task actually requires.

The [two hidden squares](MASKED_PREDICTION.md#restoring-a-missing-region-from-another-models-tokens)
test turns the same communication question into a cursor move. The sender sees the obstacles and must
send a symbol before it knows which direction the receiver will try.

[sound]: visual-motor-agent/tasks/00077-sound-world.md
[chain]: https://arxiv.org/abs/1707.04879
[symbols]: https://arxiv.org/abs/1705.11192
[pitfalls]: https://arxiv.org/abs/1903.05168
[V68]: visual-motor-agent/00068-mimic-text/README.md
[V70]: visual-motor-agent/00070-two-senses/README.md
[V265]: visual-motor-agent/00265-priming/README.md
[F21]: llm-fundamentals/00021-fact-retention/README.md
