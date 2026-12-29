# F209 · Can a few moments recover what time averages miss?

**29 December 2026** · [Study](../../TREE_RESEARCH.md) · [F178](../00178-attention-replay/README.md)
· [F203](00191-attention-idle.md) · [F205](00193-exception-budget.md)
· [F207](00195-attention-content.md)

An average value cannot change when a new question favors one key
inside its group. Can storing a projected key–value covariance make
that adjustment while staying within a larger time baseline's budget?

## A bounded response

Replay the same F178 open data as F203. Two frozen F157 starts,
validation row 0 and report row 32, all layers and heads. Read the
current query including self at 64 consecutive packet ends of 128
records each. Keep the latest two packets exact. Fold older packets
into binary roots in arrival order. Copy the Time16 partition with
16 equally sized chronological groups per root. Discard the old
raw data. No model, fitting, GPU or closed exam.

Learn a direction U from the first complete packet's 128 queries
in each head. Start from their mean and apply one power step of
the uncentered second moment, then normalize. Fix U thereafter.
This uses additional past queries once. Never read future queries
or labels. For the two-direction variant start the second direction
from the first packet's last query, remove the component along the
first direction before and after its power step, and normalize.
Use deterministic coordinate fallbacks on degenerate inputs.

Each group stores means of K, V, z, zzᵀ and zVᵀ, where z = UᵀK.
Equal-size merges require only averaging. At a read let
a = Uᵀq/8, s = aᵀz, x = Var(s) and b = 1 + x/2. The Moment vote is

    log mass = log(count) + qᵀmean(K)/8 + log(b)
    value    = mean(V) + Cov(s,V)/b

This uses the first-order numerator correction and the second-order
expansion of the centered mass. Clamp tiny negative variance to
zero. The correction norm divided by within-group RMS value spread
is at most √x / (1 + x/2) ≤ 1/√2. This limits amplification. A broad
or skewed group can still have a poor approximation. The estimator
is exact for equal keys. It can miss effects outside the projection.

## Comparisons and cost

Test Moment1 and Moment2 separately. Compare with Time16, Time32,
Time64 and Time128 on exactly the same packets. These baselines use
that many chronological means per root. A one-entry mean is copied.
Use Time64 as the conservative total arithmetic comparator for
Moment1 and Time128 for Moment2. Also compare the smaller Time32 and
Time64 respectively on read work alone. All methods keep the same
local window. The budget includes writing each arriving record once,
updates, calibration, projections and reads. Count arithmetic and
traffic separately. Report peak numerical state including raw
packets, overlapping carry inputs and output, projection parameters
and fixed work arrays. Exclude fixtures, answer logs, interpreter,
allocator and transient library buffers. Time construction and query
service separately with one CPU thread and rotate order across heads.

One-direction diagnostics use unbounded first order without mass
correction, bounded value alone, mass alone, reversed covariance,
a random unit direction, and the preceding packet's query for
the correction alone. The latter keeps the current exact local
attention and mean-key scores. Record the energy of the current
query inside U, the mismatch with the previous query and the
distribution of projected score variance. Inputs to the reader
remain causal. Exact dense evaluation stays outside the budget.

At fixed width, maintenance uses O(n) arithmetic over n arrivals.
There are O(log n) live roots and O(log n) work per ordinary read.
The arithmetic model counts a scalar add, multiply, divide, root,
log or exponential as one unit. Record comparisons and random draws
separately. This proxy cannot establish a runtime speedup.

## Checks and decision

Require hashes and complete coverage, original F203 Time16 answers
within 1e-10, native dense answers within 1e-5, causal suffix edits,
and known controls. Use an alternating signed key–value pair with a
known covariance, a stronger pair that destabilizes first order,
equal keys, orthogonal queries and degenerate calibration. Verify
all synthetic arms independently. Stop on failed setup, nonfinite
outputs or 15 minutes per command. Independently recompute all
answers from raw ranges using centered covariances. Verify the
arithmetic, storage, decisions and timing coverage. Tolerance 1e-10
for FP64 answers.

Primary per report start is pooled relative RMS output error at
packet ends 32–64, 528 reads. Take the square root of summed squared
error divided by summed squared dense answer norm. Report validation
separately, per-layer errors, the 95th and 99th percentiles and the
worst individual relative error. Also show the worst 132 reads by
Time16 relative error at the same indices across arms.

For each rank require on both report starts at least 3% lower
relative RMS error than Time16 and at least 1% lower than its larger
total-work comparator. Require total modeled work no higher than
that comparator and a 95th percentile at most 5% above both
baselines. Compare read and write costs separately. Report gains or
losses against the ablations even on a failed decision. One passing
start is inconclusive. A success requires a fresh test elsewhere.
The two passages have been reused and the models' later states stay
frozen. No claim about language quality.
