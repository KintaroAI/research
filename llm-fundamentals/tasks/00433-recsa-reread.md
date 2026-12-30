# F445 · How to present a retrieved passage to the reader

[F441](../00441-recsa-locate/README.md) found the correct 4K group
in 60 cases. Only 24 of those yielded correct paired predictions.
Offer the same reader the original words in its ordinary local context.

## Keep the locator fixed

Use the same four sets of 128 questions and the frozen F420 Learned
reader. No gradient steps. Crop to the 1,024 most recent visible tokens
ending at the question. Reserve 49 positions immediately before the last
32 visible tokens for a candidate. Replace those positions with the
49 tokens centered on the selected mention. The surface window matches
the locator's input. The reader gets the original words. Keep the total
fixed. Do not splice invisible tokens or right padding. Check both edits.

* **Recent** uses the unmodified recent context.
* **Copy** uses F441's learned address.
* **Wrong** copies the shifted address used in F441.
* **Single** keeps the recent context and overwrites just the center
  with the retrieved word. Measures the shortcut of handing it a name.
* **Supplied** on Gap only copies the true location as a diagnostic.

Use F441 Forced as the primary reference for each placement. This
changes both the input length and how text reaches the readout. Recent
and Wrong expose the cost of truncation and collateral disruption.
Single only changes one ID, so it also preserves more of the recent
story. Decisions can fail because the copied evidence is wrong or
because it replaces useful nearby text.

## Interpretation

Require Copy at 4K Gap to exceed Forced by at least eight paired wins,
beat Wrong by ten or more, and have a positive paired 95% lower bound
on both. Require at least 90% of Forced's intact wins and no fewer Gap
wins at 16K than Forced. A secondary claim for useful surrounding text
requires five additional Gap wins against Single and positive lower
bound at 4K. Negative on any point miss, inconclusive on interval alone.
Report strict two-edit wins, wins conditional on exact retrieved token,
and 5,000 paired story bootstrap draws, seed 4412. These are reused
development stories. No claim of training improvement, decoding speed,
novel names or free choice of an intervention time.

Require F441 evidence and original prompts, intervention-free parity
with F431, exact edit isolation, hidden-answer invariance and accounting
on all panels. Ensure preflight tests use a fresh reader and compare
against F431's 1,024 condition before scoring new prompts. Stop for
nonfinite values, failed controls, any replay difference or timeout.
Independently audit the splice and scores on CPU.
