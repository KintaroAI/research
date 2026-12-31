# F602 · Preserve who gave what to whom

[Plan](../tasks/00590-memory-transfer-roles.md) · [Checks](../tasks/00590-memory-transfer-roles.json) · [Swap two people in the recorded examples](/home/user/data/research/2026-12-31-frozen/study.html#roles)

**Saving the previous and current owners solved 120/128 panels per vocabulary. Asking Qwen later with all facts solved 104 and 87. Sentence means solved zero.** The saved roles passed the stated individual and whole-panel criteria. A two-template rule solved everything. The result supports asking a frozen model to extract a useful relation when we specify the roles in advance.

## What happens at write time?

Consider “John received the green box from Bob.” Swapping John and Bob changes both owners while keeping exactly the same words. Changing “received … from” to “gave … to” changes whose position carries each role. Each panel combines both orders with both verbs. A complete panel requires the previous and current owner on all four sentences. No name list appears in the prompts.

The frozen Qwen2.5-3B-Instruct writer sees a transfer and answers two separate questions about the box, one before and one after. Save either the two unrestricted top tokens or the two expected input embedding vectors under the full next-token distributions. For the second variant read names by nearest cosine among the 32 names in our experiment. Transforming an existing model's answer distribution into a continuous summary still uses its vocabulary and output layer.

Only afterwards is the object's identity given. The saved-record readout takes the corresponding before or after field directly. Each field answers a question about the contents by assuming that the box held that object throughout. The program supplies that association, the event address and the choice of field. Qwen does no additional inference in this arm. The direct English control sees the original transfer, a statement identifying the contents and a question about the object. It makes two calls per event, the same total as preparing both saved fields. Each call uses a single context.

## Which changes survived?


| Familiar | Total /1,024 | Before /512 | After /512 | Gave /512 | Received /512 | Complete /128 |
|---|---:|---:|---:|---:|---:|---:|
| Both roles, top token | 1016 | 512 | 504 | 512 | 504 | 120 |
| Both roles, expected vector | 1016 | 512 | 504 | 512 | 504 | 120 |
| English with later question | 998 | 501 | 497 | 501 | 497 | 104 |
| Sentence mean | 512 | 256 | 256 | 256 | 256 | 0 |
| Canonical mean | 512 | 256 | 256 | 256 | 256 | 0 |
| F596 second slot | 512 | 256 | 256 | 256 | 256 | 0 |
| Subject, then object | 512 | 256 | 256 | 512 | 0 | 0 |
| Latest owner twice | 510 | 6 | 504 | 256 | 254 | 0 |
| Exact grammar | 1024 | 512 | 512 | 512 | 512 | 128 |

| Replacements | Total /1,024 | Before /512 | After /512 | Gave /512 | Received /512 | Complete /128 |
|---|---:|---:|---:|---:|---:|---:|
| Both roles, top token | 1016 | 512 | 504 | 512 | 504 | 120 |
| Both roles, expected vector | 1020 | 512 | 508 | 512 | 508 | 124 |
| English with later question | 970 | 470 | 500 | 474 | 496 | 87 |
| Sentence mean | 512 | 256 | 256 | 256 | 256 | 0 |
| Canonical mean | 512 | 256 | 256 | 256 | 256 | 0 |
| F596 second slot | 512 | 256 | 256 | 256 | 256 | 0 |
| Subject, then object | 512 | 256 | 256 | 512 | 0 | 0 |
| Latest owner twice | 508 | 4 | 504 | 256 | 252 | 0 |
| Exact grammar | 1024 | 512 | 512 | 512 | 512 | 128 |

The unrestricted record gained 12.50 percentage points in complete familiar panels over English (paired bootstrap 95% interval 5.47 to 19.53). With replacement words the gain was 25.78 points (16.41 to 35.16). Relative to continuous storage the unrestricted record tied on familiar words, and trailed by 3.13 points on replacements (−6.25 to −0.78). The latter has a restricted name decoder. Intervals resample 128 panels 5,000 times at seed 6020.

**Errors clustered by name.** Every familiar mistake concerned John receiving a box from Bob. Both vocabularies had 24 name pairs. The four sentences per panel yielded only 384 and 400 distinct observations before the object was revealed. Counting each observation once, top-token role accuracy was 763/768 and 795/800. A [post hoc sensitivity analysis](../dev/memory_role_clusters.py) resampled whole name pairs, preserving all their panels. Intervals for the gains over English widened to 2.77 to 23.62 and 13.16 to 38.64 points. Dropping any one pair left a positive gain. No claim about unseen grammar or independent replication follows.

## Why the earlier writer fails

A sentence mean has no word order. F596 scores each word in isolation and pools by weighted sum. Swapping names in one clause preserves this operation in exact arithmetic. A representation identical across swapped subjects cannot exceed half the role decisions here, even with a decoder that knows which of the two roles we ask for. Our simple mean and slot controls use the same name for both roles, so their scores alone cannot establish this limit. The structural argument and observed swap differences are important.

Canonical ordering before pooling gave exact equality. With ordinary inputs, maximum absolute mean change across swaps was zero for familiar words and 2.77 × 10⁻¹⁰ for replacements. F596 slot differences reached 2.24 × 10⁻⁸. Rounded to BF16 the mean stayed identical on every swap, while the second slot differed for 11 and 16 of 256 swaps. The readouts did not recover the missing direction.

## Cost, checks and limits

* Two int32 IDs require 8 bytes for the payload, versus 8 KiB for two 2,048-dimensional BF16 vectors. These are representation costs excluding keys, role schema, the model and audit logs. The experiment logs decoded names. It measures immediate reuse with a supplied address. It does not benchmark persistent storage. Prompts used 32 positions per write question and 39 per direct read. Across both vocabularies the main run took 10.30 s after load on an RTX 4090, peak allocation 7.63 GB.
* Both 16-panel pilots preserved all input identities and exact references. Position and canonical bag controls failed every complete panel. Tokens mapped to identical input embeddings, and the fixtures rejected ties, omissions and reversed outputs. The unrestricted record solved 16/16 panels in both pilots. No prompt selection followed. Main predictions replayed exactly. The independent CPU recount verified both pilots and all reported decisions and paired intervals. Chromium checked 16,384 displayed outputs.
* Fixed role questions favor the writer. It sees a simpler question than the direct English control. The task cannot separate prompt decomposition from the benefit of an actual memory, or show that the roles would emerge without supervision. Both syntax templates are explicitly known. No model updates, context expansion or closed evaluation.

[Model and generator](../dev/memory_roles.py) · [Audit](../dev/memory_roles_audit.py) · [Files](/home/user/data/research/llm-fundamentals/exp_00602/001_transfer-roles/) · F590 environment with F596 paired596. Seeds 602 and 1602. Revision `2e1e3dc8`, integrated tag `exp/00602`.

```sh
export OUT=$(mktemp -d)
make test pilot run verify audit clusters
# Given the canonical logs from F590 through F602
make page
```
