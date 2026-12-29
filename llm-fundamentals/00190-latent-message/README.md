# F190 · One learned message retained most of eight ordered text states

**Passed the reconstruction pilot · 29 December 2026** · Source `exp/00190` · Code `162c6c78`, `227ba617` · [Plan](../tasks/00178-latent-message.md) · [Verified scores](/home/user/data/research/llm-fundamentals/exp_00190/001_message/verified.json)

**One width-256 vector replaced eight consecutive width-256 vectors.**
With learned positions the decoder's squared error was 4.06% of
the error from predicting a constant training mean. The same
architecture without those positions reached 33.63%. The original
frozen upper layers agreed with 86.72% of their native top choices
after decoding. Native loss was still lower by 0.287 bits/byte.

## Test of the [learned memory proposal](../../LEARNED_SUMMARIES.md)

Freeze F157 Dense 1461. At the output of its second Transformer
layer, form disjoint groups of eight contextual states. Normalize
by training mean and one centered RMS. The message contains 256
FP32 components. Restore all eight states in parallel with a new
Transformer decoder receiving only the message and positions. It
projects the message into eight queries, adds learned positions,
mixes them with self-attention, and reads out a residual around
the same message. No link to the original states bypasses it.

Direct just repeats the mean. Mean learns a decoder from that
mean. Set and Ordered each add one encoder block and a learned
correction to the mean. Only Ordered adds trainable input positions.
Their decoders start identically. Set can still exploit order
already encoded inside individual contextual states. Noncausal
mixing is confined to each completed interval.

## Report

| Code | Relative MSE | Next-byte bits | Byte error % | Agreement with native % | Raw MSE | Reversed | Blank | Reassigned |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | 0 | .768 | 17.33 | 100 | 0 | — | — | — |
| Direct | .5563 | 7.146 | 91.49 | 8.73 | .5546 | .5546 | .9970 | .7677 |
| Mean | .4370 | 5.764 | 75.93 | 25.49 | .4357 | .4357 | 1.0060 | .9232 |
| Set | .3363 | 4.895 | 69.07 | 33.08 | .3353 | .3353 | 1.0243 | 1.0144 |
| Ordered | .0406 | 1.056 | 22.38 | 86.72 | .0404 | 1.0551 | 1.5270 | 1.2902 |

State errors use all eight positions on 16 open F146 report
passages, rows 320–335. Raw MSE uses training-normalized coordinates.
Relative MSE divides by the report error of the constant mean.
Reverse the input states within each group, blank the code or shift
messages cyclically by one group and compare against the initial
ordered states. The three interventions only score reconstruction.
The next-byte test uses the frozen upper layers **only at the
16,384 completed interval boundaries**. Interior predictions could
see future bytes and are excluded. Ordered reduced error by 90.7%
against Mean and 87.9% against Set. Reversal multiplied its error
by 26.1. Its errors by output slot ranged from .0347 to .0498.

## Size and scope

Eight FP32 vectors cost 8192 bytes. The message costs 1024 bytes
and the original text just eight bytes. The source states include
context from earlier text. The message shrinks this intermediate
representation by 8×. Compressing the raw text and reducing the
entire model's KV storage are different goals. The Ordered pair
has 1,716,736 parameters including 1,121,280 for the decoder. Set
has 1,714,688. Mean has only the decoder. All share 257 normalization
scalars per source. Extra computation and loss matter. This single
start and task cannot demonstrate an emergent language. Test a new
recipient trained independently of the sender next.

## Reproduction

[Models](../dev/latent_codec.py) · [Training](../dev/latent_message.py) · [Tests](../dev/test_latent_message.py) · [Makefile](Makefile).
Use the F146 cache and F157 archive. Run `make test preflight`,
review admission, then `make run verify`. Each fit used the same
group sampling from 128 training passages, 4000 AdamW steps with
128 groups per step, 100 warmup steps to 0.0008, cosine decay to
0.00008, deterministic BF16 mixed precision on the 4090 and only
state MSE. Validation MSE at steps 0/500/1000/2000/4000 for Ordered
was 1.025/.248/.142/.076/.043. No closed exam.

Split native logits matched within 0.000009. Later edits and
permuting independent decoder batches gave zero unintended effects.
Ordered inputs changed the output. Set was invariant to reversal
within 0.000002. A noncontiguous repeated mean required a reshape
before any fit began. We reran admission. Four tests, the topic
suite, exact array regeneration from saved weights and independent
slot, score and hash checks passed.
