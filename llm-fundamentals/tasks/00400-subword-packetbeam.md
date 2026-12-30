# F412 · Can a sparse lookup recover the benefit from child scores?

[F410](../00410-subword-rerank/README.md) used one answer path
after scanning 16,384 keys. Its Sum · 16 rule found 50.10%
of original passages and 10.72% of whole answers in place.
Replace just the initial scan with a balanced tree based on
[F339](../00339-subword-indexscale/README.md). Does its advantage
over arrival order survive when a reader actually uses the result?

## Static index

Keep the same 16,384 closed 96-byte Hybrid packets from
[F398](../00398-subword-twinroots/README.md), the same FP32
keys, query vectors, 8,192 stories and 65,536 open questions as
[F405](../00405-subword-bankread/README.md). No new training,
no closed exam. One supplied quote, no original location
available to the search. The same bank is used for every query.

Use the five-step F339 balanced partition, recursively sorting
on a direction between two centers and splitting exactly in
half. The only inputs are stored packet keys and their arrival
order. Stop at groups of four packets, giving 12 levels of
binary decisions. Summarize each non-root node by its normalized
sum of descendant keys, rounded to FP16. Use the identical
tree and budget on unpermuted arrival order. Record payload,
key cache, parent and placement bytes separately.

## Read

Start at the root, dot the first quote key with both children
of every surviving node, and keep the highest 16 scores. Use
FP64 accumulation. Break ties by visit order. At the bottom
scan the four individual keys in each retained group. Keep
the best 16 by original packet score, with earlier packet
IDs winning ties. Run F410 Sum · 16 on this list. Project
the two child keys for each of these packets directly from
its 96-byte message. Open the winning packet, make the same
two local choices and decode one eight-ID answer.

Repeat on both layouts at widths 4 and 64. Also use the child
score alone on each width-16 shortlist. Keep the intact reader
for every condition. Count internal score comparisons, actual
packet keys touched and 32 child scores per query. Report the
constant final two binary choices separately. No hidden full
scan for a sparse choice. Use F410 only for the reference and
verification.

## Decision

Primary success requires the grouped width-16 Sum reader to
use at most 512 search comparisons including child scores,
return at least half as many joint hits as dense Sum · 16,
and beat width-16 arrival order at both correct passage and
joint hits at the lower paired 95% bounds. A joint hit requires
the original passage and all eight correct IDs. Use 5,000
paired resamples of whole query stories with seed 4121. The
bank stays fixed. Report actual overlap with dense top 16,
target-half inclusion, selection, location, joint, answer ID
accuracy, unique quotes and how many dense joint hits survive
individually. Other budgets and Child are diagnostic.

## Checks

Authenticate F410's endpoints and original answers. On 512
pilot stories require full-width tree search to reproduce
all dense lists of 16 for both layouts, a permutation of
all leaves, correct costs and restricted candidate counts.
Check sparse versus a second CPU implementation on pilot
queries and sparse selected answers versus the full decode.
Verify F405's original pilot recall and damaged pointers.
Stop on failed checks, nonfinite values or a GPU pass over
1,200 seconds. Independently reconstruct the layouts,
shortlists, selected child scores, routes, costs, answers
and decision on CPU. Repeat the complete report in a fresh
process. This is a static lookup experiment on a reused panel.
