# Task 00184 — Interleaving two watched worlds

[vm-00170](../00170-two-worlds/README.md) tests whether a single video
model learns to forecast both discs and a scripted Breakout court and
whether training on the second world erases the first.

## Matching exposure

Use the vm-00161 Eight model without any new parameters or domain label.
It sees 24 frames and predicts eight frames jointly. Use the same two
training seeds, batch of eight, replay, learning rate and optimizer
settings as Eight. Use W1_discs with renew 500 and W1_breakout with the
scripted paddle. Both give 64 × 64 grey images. The model never acts.

- **Mixed** alternates ticks, beginning on the court. Each world advances
  only on its own ticks. Each update samples the latest 32 frames and seven
  replay windows from that same world. Preserve separate replay and input
  streams so no training window can cross the boundary.
- **Sequence** sees 120k court ticks, then 120k disc ticks. Carry the model
  and optimizer states through the switch with no court replay during the
  second half. The first 120k ticks also give a separate court-only model.
- **Separate** uses the court-only checkpoints of Sequence and the disc-only
  first 120k ticks of vm-00159 Four. This saves two redundant training
  runs. The disc model is a historical reference. Match initialization,
  replay draw hashes and the observed images between the two new methods.

Run each method to 240k total ticks, 120k per world. Save every 10k.
At 140k, 160k, 180k, 200k, 220k and 240k, Mixed has seen 70k through
120k per world. Read Separate at those domain exposures. Also read
Sequence at the six global checkpoints. Sequence has seen all 120k court
ticks and only 20k–120k disc ticks at those saves. Use Sequence's 120k
checkpoint as its fixed pre-switch court reference and compare to its
240k endpoint. All methods have matched domain exposures at the end.

## Reading set before training

Use the 256 regular starts on each of the four open exams 1001 and
3001–3003 in both domains. Remove renew for the disc exams. Keep the
final exam closed. Observe 64 frames and use the latest 24 to generate
100 more. Read the project position score within two pixels at +8, +16,
+32, +64 and +100, counting missing detections as misses and excluding
unavailable balls per the project reader. Include the second object kind,
pixel RMSE and missing detections. Keep the disc centre reading as a check.

For each world separately compare Mixed with Separate at +8 and +16.
Average six saves per seed and exam and require at least three percentage
points for both seeds on the same three or more exams for a lead. Reverse
for a deficit, otherwise unresolved. Repeat leaving each paired save out
in turn. Also compare Mixed with Sequence at the same global tick. Look
for forgetting by comparing the final six Sequence court scores with
the same net before the switch. Keep the endpoint comparison visible.
This is one ordering and two seeds, with no claim about the reverse order.

Keep source, raw measurements, checkpoints and matched video under
exp_00170. Verify the replay order, model inputs and score independently.
Obtain a second reading of code and report before sharing any result.
