# F438 · Is access to the correct group enough?

[F431](../00431-recsa-distance/README.md) had zero exact openings
at the answer position with an interrupted story. That alone does
not distinguish a search failure from a reader that ignores the
right words even when they are available. Intervene on access only.

Use F431's exact F420 Learned reader and 128 original, Lead and Gap
pairs at 4,096 and 16,384. Include the unmodified 1,024 baseline.
Keep weights, inputs, and positions fixed. Use F423 for all
positions except the single query that chooses the next name.
At that query in every layer and head compare three readings.

* **Score** recomputes the eight winners in ordinary PyTorch.
* **Exact** reserves one of the eight positions, in addition
  to the current node, for the ancestor containing the edited
  token. Open it down to the original tokens. The name itself
  receives the ordinary softmax weight. This uses the address
  of the earlier name, never the desired answer or its identity.
* **Sham** does the same but forces the position with bit five
  inverted. This is a distinct eight-token group 32 places
  away within the same 64-token parent.

Keep the chronological order and number of opened groups fixed.
Both interventions have privileged information. Their difference
tests which exact words were exposed within an already supplied
region. Score controls for unforced access. Measure paired wins,
signed preference shifts, exact group openings and attention mass
given to the actual name. A single answer site cannot test the
value of reopening earlier positions during the whole story.

Require Exact to solve at least 32 pairs at 4,096 in Gap, with
at least ten more paired wins net and positive lower 95% bounds
against both Sham and Score. Require at least 80% of Score's
4,096 Lead count. A point miss is negative and a bound miss alone
inconclusive. Use 5,000 paired story draws, seed 4381. Treat the
longer distance as descriptive. Also report whether the original
short success changes under the two interventions.

## Gates

Bind F431 and every source, recover both original and interrupted
inputs, check both forced addresses are earlier and disjoint in
the same parent, check work and coverage at every step, and verify
the independently gathered Score path agrees with F431 within
two changed paired decisions per condition. Check answer isolation
and zero effect of forcing an already open branch. Check the
joint rule and contrast signs. Stop for failed checks, nonfinite
scores or deadline. Require exact replay in a fresh process and
independent CPU scoring from raw probabilities and addresses.
