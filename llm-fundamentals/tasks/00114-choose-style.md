# F00126 · Can a smaller branch choose its own practice?

**Plan · 28 December 2026** · [Report](../00126-choose-style/README.md)

In the original [F124](00112-private-style.md) trajectories,
private feedforward layers stayed within 0.0264 of two full
learners on one order. They missed in the other by 0.007
on live Shakespeare. The repeat is pending. They were given
the assignment decisions of Full, with which they disagreed
on 48 and 42 passages. Could a smaller pair choose for itself?
Would it help to make the attention at one depth private too?

## Remove the supplied decisions

Start the same two identical readers as [F122](00110-natural-practice.md)
with their moments, optimizer clocks, 0.0001 effective step
size and unit norm clipping. Use the identical 12,288 passages,
test schedule, seed 2701 and SG and GS histories. A passage
allows only one update. Forecast from both readers, start
the last 96 targets with equal shares, adjusting after each
character. Give the whole example to whichever reader had
lower summed loss on all 128 targets. First index wins ties.
Neither sees the previous decisions, source labels, future
examples or evaluation scores. No replay or closed exam.

Keep the shared frozen storage from F124, with no optimizer
state for shared weights. Each copy has separate trainable
parameters and moments in one of these groups.

| Name | Private weights per reader |
|---|---|
| Feedforward | F124 feedforward weights and biases in all three blocks |
| Norms | Feedforward and every one-dimensional vector including final normalization |
| Interface | Feedforward plus positions, tied embedding and final normalization |
| Early | Feedforward and first block attention projections |
| Late | Feedforward and last block attention projections |
| Two | First and middle complete blocks, at almost the Feedforward budget |

Use Feedforward to compare changes in routing with F124.
Use it as the common comparison for the four additions.
Early and Late have identical counts and differ only in depth.
Two tests a different use of a similar budget. Use Single and
Full from F122 at identical cost per passage to the respective
one and two learner baselines. Compare raw assignment changes
relative to Full after training, including the possibility
that a role simply switches sides. Report specialization by
source within the mix and through return, and first and last
256 Shakespeare losses.

## Same decision as F124

Keep the 0.03 margin in bits per character on each prior order
separately. At 8,192 require a gain of 0.03 on Shakespeare
over opening and at 12,288 at most 0.03 lost on it since
8,192. Keep stories within +0.03 of opening at both points.
Also require both tests at both points, live mix, each live
source in the mix and live return within +0.03 of Full. Beat
Single on final Shakespeare by at least 0.03 and keep final
stories within +0.03. Choose the smallest qualifying group
by deployed weights. If none qualifies report the smallest
worst gap to Full. For ties use table order. Report actual
weight, moment and forecast costs. Do not count savings on
the two required predictions.

Abort on changed inputs, unequal starts, incorrect selections,
movement of a frozen weight, duplicate storage for the fixed
group, changed clocks, nonfinite forecasts or irreproducible
results. Verify independently. Repeat from reproduced inputs.
These are six paired comparisons chosen after F124, with one
shared schedule and familiar corpora. A positive result needs
another order of examples and tests under automatic activation.
