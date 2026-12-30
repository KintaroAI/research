# F277 · Does contrast between adjacent messages improve natural word-family search?

[F273](../00273-subword-future/README.md) learned to identify the next span among four choices but did not improve [F269](../00269-subword-natural/README.md) animal search. Keep those exact examples, the frozen F259 Vector channel, projection, initialization and update count. Change the objective to learning one shared similarity space. This also changes how successors are represented and backpropagates through both inputs. It costs two projections per training pair.

## Two fits and two frozen references

Use the F273 starts, order, frozen messages and held splits. Keep seed 2731, 4,194,304 pairs in 16,384 batches of 256, FP32 512→512→512 GELU maps, input scale 16, per-slot normalization and FP16 round trip. Use AdamW at 0.001 with PyTorch defaults otherwise and norm clip one. Interleave two independently trained maps with identical fresh starts. Only terminal weights count.

* **Contrast** maps both spans through the same network. Flatten each pair of slots, normalize to unit length and form the 256×256 matrix of cosine similarities divided by a fixed temperature of 0.10. Average row and column cross-entropy against the diagonal. Both sides receive gradients. All 255 other positions compete, including chance repetitions or plausible alternative continuations.
* **Shift** rotates the successors forward one row within each batch as in F273, then applies exactly the same loss. Count unchanged messages and check every chunk against the original hashes.
* **Raw** and **MSE** reuse F273's unchanged Vector and Future results and keys. Reproduce their scores from the original bytes. No additional fitting.

## Decisions

Check 0, 512, 2,048, 8,192 and 16,384 on the same 1,024 validation pairs. On F273's 8,192 held pairs group consecutive draws by four. For Contrast and Shift score each current span against four separately mapped successors by uncentered FP64 cosine. Each successor is correct once. Split ties within 1e−9. Keep Raw and MSE's original F273 scores against frozen successor messages by negative MSE. Report paired differences, the no-shared-ID subset and ties. Require a lower 95% bound above 25% and a positive paired lower bound over Shift. Resample whole four-way groups 5,000 times with seed 2731. Time skill alone can reflect local syntax.

Report distinct keys, top share, centered variance and participation ratio. Require Contrast's held source key variance (sum over 512 coordinates) ≥0.001 and top packet share ≤5%. The variance floor is near the logarithmic midpoint between F273 Future (0.135) and Shift (0.00000656), which had equally many distinct keys. The top share repeats F272's concentration limit. Count a collapsed result as negative.

Primary transfer uses F269's 64 intact episodes with both directions. Reuse F273 centered cosine, each map's 2,048 independent calibration messages, original detail reads, tie rules and paired episode resampling. The search map receives only the current message at lookup. Require ≥40% accuracy, lower 95% bound >25%, both directions >25%, positive lower bound on joint retrieved-and-decoded gain over chance, and positive paired lower bounds over Raw, Shift and MSE. Success requires transfer, time skill and the collapse checks. With failed time skill treat the representation hypothesis as unresolved. Report the overlapping stricter 40 episodes, fixed-context, neutral-marker, pooled and lexical controls, F267 animal, action, joint and theme choices, and F260 transfer roles as diagnostics. These probes are reused and cannot establish general semantics.

## Verification

Use the F273 RTX 3090 settings and [F267](../00267-subword-animals/README.md) replay archive. Before fitting verify prior bindings, sampling, held IDs, original messages, decoder readouts and reference scores. Test analytic contrast loss, both gradient directions, four-way perfect, constant and wrong matches, rotated correspondence, serialization, source independence, fresh moments and zero and positive rates on disposable maps. Halt on nonfinite values, a failed control or a command above 30 minutes. Require identical frozen states and replay of training message hashes, held keys and scores in a fresh process, with independent CPU recount of the primary decisions. Keep the closed exam sealed.
