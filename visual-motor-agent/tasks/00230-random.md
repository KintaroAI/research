# Task 00230 · Freeze the input router

Plan before implementation, 2026-12-20. The owner approved the frozen random router proposed in vm-00214 and a longer test of the previous experiment. First isolate the gate at 60k. The longer continuation is task 00231. No tuning or final exam.

## Control

Use seeds 1 and 2 on the same GPUs as vm-00214. The Random arm starts with exactly the same 20 full Transformers and linear gate as Twenty for each seed. Freeze the gate at its initial random weights. Its top two IDs and softmax mixing weights remain deterministic functions of the current 24 frames. Only those two Transformers run and learn from the most recent 32-frame window. No sampled history, resampling of IDs, external switch signal or load adjustment. Keep the frozen codec and private AdamW states, learning rate 0.00003, pixel and latent objectives and all 56,280 windows. Verify that all seven saved gates match initialization and the first routing decision agrees with Twenty. Compare with the original Twenty and Solo archives from vm-00214 and their frozen Dense starting point from vm-00207.

## Readings

Use the same open recordings, six assignments, 128 starts and pixel detector. Average recordings and assignments in a group equally. Read individual +8, +16, +32 and joint +16 accuracy for first, current and unseen assignments. Primary test is unseen +16 over six saves at 35k–60k. Ask for a two-percentage-point advantage of the learned gate over the frozen gate in both seeds. Report the reverse test and matched changes if a save is omitted. Also compare Random with Solo and Dense using the same threshold. Failure to reach a threshold is not equivalence.

Measure first-assignment gain over Dense at 20k and late change from that save. Require at least two points acquired and at most two lost in both seeds for retention. At 60k move sequences of pairs across starts as in vm-00214 with the same four cycles and the original mixing weights. Ask whether the natural choices help by at least two points in both seeds. Compare effective number, selection shares and top weights in training and evaluation. Compare the two routers on the same rolling 24-frame contexts in both 500-frame videos from vm-00214, using seed 1 with no reset. Count unordered pair changes inside visits and over the 24 observations after each switch. Show the same nine prediction examples.
