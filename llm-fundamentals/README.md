# LLM Fundamentals

> Understanding the basics of Large Language Models through hands-on implementation.

## Objective

Build foundational understanding of transformer-based language models by implementing, training, and experimenting with them from scratch.

## Hypothesis

Hands-on implementation provides deeper understanding than reading papers alone. Starting with simple models and progressively adding complexity reveals which components are essential.

## Success Criteria

- [ ] Successfully train a GPT-style model locally
- [ ] Understand every component: embeddings, attention, FFN, layer norm
- [ ] Be able to modify and experiment with the architecture
- [ ] Document learnings that connect to our natural intelligence research

## Architecture: GPT-2 (Decoder-Only Transformer)

The original experiments use a GPT-2-style decoder-only transformer. The original architecture is defined in `dev/create_model.py` and executed in `dev/src/train_gpt2_fp32.cu`.

### Data Flow

```
Input token IDs: [t₀, t₁, ..., t_{T-1}]    shape: (B, T)
        │
        ▼
┌─────────────────────────────────────────┐
│  Token Embedding (wte)     (V, C)       │  look up each token → dense vector
│  + Position Embedding (wpe) (T, C)      │  add learned position encoding
│  = encoded                 (B, T, C)    │
└─────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────┐
│  Transformer Block ×L                   │  repeated L times
│  ┌───────────────────────────────────┐  │
│  │  LayerNorm (ln1)                  │  │  normalize activations
│  │  ▼                                │  │
│  │  Multi-Head Self-Attention        │  │
│  │  ├─ Linear → Q, K, V   (C→3C)    │  │  project to queries, keys, values
│  │  ├─ Split into NH heads (C/NH=HS) │  │  each head has dimension HS
│  │  ├─ Attention: softmax(Q·Kᵀ/√HS) │  │  compute attention weights (causal)
│  │  ├─ Weighted sum: att @ V         │  │  aggregate values
│  │  └─ Linear projection  (C→C)     │  │  project back
│  │  + residual connection ──────────►│  │  add input back (gradient highway)
│  │  ▼                                │  │
│  │  LayerNorm (ln2)                  │  │  normalize again
│  │  ▼                                │  │
│  │  Feed-Forward Network (MLP)       │  │
│  │  ├─ Linear   (C → 4C)            │  │  expand
│  │  ├─ GELU activation               │  │  non-linearity
│  │  └─ Linear   (4C → C)            │  │  compress back
│  │  + residual connection ──────────►│  │  add input back
│  └───────────────────────────────────┘  │
└─────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────┐
│  Final LayerNorm (lnf)     (B, T, C)    │
│  ▼                                      │
│  Output Projection (wte)   (B, T, V)    │  reuses token embedding (weight tying)
│  ▼                                      │
│  Softmax → next-token probabilities     │
└─────────────────────────────────────────┘
```

### Configurable Hyperparameters

| Symbol | Parameter | What it controls | Effect of increasing |
|--------|-----------|-----------------|---------------------|
| `C` | `n_embd` (channels) | Width of all hidden representations | More expressive per-token features. Params scale as O(C²) per layer. |
| `L` | `n_layer` | Depth — number of transformer blocks | More sequential computation steps. Each layer can refine representations further. Params scale linearly with L. |
| `NH` | `n_head` | Number of attention heads | More independent attention patterns. Each head sees C/NH dimensions. Total attention compute stays the same. |
| `T` | `block_size` (max_seq_len) | Maximum sequence length | Longer context window. Attention cost scales as O(T²). Position embeddings grow as T×C. |
| `V` | `vocab_size` | Number of distinct tokens | Larger vocabulary. Embedding table grows as V×C. |

**Derived quantities:**
- **Head dimension** `HS = C / NH` — how many features each attention head can attend to
- **FFN hidden dim** = `4 × C` — the MLP expansion factor (hardcoded to 4×)
- **Total parameters** ≈ `V×C + T×C + L×(12C² + 13C)` (dominated by the 12C² from attention + MLP weights per layer)

### What Affects What

**Capacity / Expressiveness:**
- `C` (width) is the primary capacity dial. Doubling C roughly 4× the parameters.
- `L` (depth) adds compositional ability — more layers = more sequential reasoning steps.
- `NH` (heads) controls diversity of attention patterns at fixed compute. More heads = more independent "feature detectors" but each is narrower (smaller HS).

**Compute / Memory:**
- Attention: O(B × NH × T² × HS) = O(B × T² × C) — quadratic in sequence length
- MLP: O(B × T × 8C²) per layer — quadratic in width
- Total: roughly O(B × L × T × C × (T + 8C))

**Training Dynamics:**
- Deeper models (large L) are harder to train — residual connections and layer norm are essential for gradient flow
- Wider models (large C) are easier to train but more memory-hungry
- More heads at fixed C means smaller HS, which can hurt if HS becomes too small for meaningful attention patterns

### Weight Tying

The output projection matrix that maps hidden states → logits over vocabulary **reuses the token embedding matrix** (`wte`). This means the model uses the same representation for "what does this token look like as input" and "how likely is this token as output." This reduces parameters by V×C and provides a useful inductive bias.

```python
self.lm_head.weight = self.transformer.wte.weight  # weight tying
```

In the CUDA code, this means the forward pass uses `params.wte` for both `encoder_forward` (input) and the final `matmul_forward` (output logits).

### Configurations Used

| Config | Layers | Heads | Embed | Seq Len | Vocab | Params | Use |
|--------|--------|-------|-------|---------|-------|--------|-----|
| Default (dev/) | 4 | 4 | 128 | 256 | 50,257 | ~7M | TinyStories baseline |
| Experiment 10 | 2 | 4 | 128 | 8 | 101 | ~400K | Modular arithmetic (grokking) |

### 16 Parameter Tensors (in checkpoint order)

| # | Name | Shape | Purpose |
|---|------|-------|---------|
| 1 | `wte` | (V_padded, C) | Token embeddings (also used as output projection) |
| 2 | `wpe` | (T, C) | Position embeddings |
| 3 | `ln1w` | (L, C) | Pre-attention LayerNorm weight (per layer) |
| 4 | `ln1b` | (L, C) | Pre-attention LayerNorm bias |
| 5 | `qkvw` | (L, 3C, C) | Attention QKV projection weight |
| 6 | `qkvb` | (L, 3C) | Attention QKV projection bias |
| 7 | `attprojw` | (L, C, C) | Attention output projection weight |
| 8 | `attprojb` | (L, C) | Attention output projection bias |
| 9 | `ln2w` | (L, C) | Pre-MLP LayerNorm weight |
| 10 | `ln2b` | (L, C) | Pre-MLP LayerNorm bias |
| 11 | `fcw` | (L, 4C, C) | MLP first linear weight (expand) |
| 12 | `fcb` | (L, 4C) | MLP first linear bias |
| 13 | `fcprojw` | (L, C, 4C) | MLP second linear weight (compress) |
| 14 | `fcprojb` | (L, C) | MLP second linear bias |
| 15 | `lnfw` | (C) | Final LayerNorm weight |
| 16 | `lnfb` | (C) | Final LayerNorm bias |

---

## Background

### Prior Work
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — Vaswani et al., 2017 (original transformer)
- [GPT-2](https://openai.com/research/better-language-models) — Radford et al., 2019
- [nanoGPT](https://github.com/karpathy/nanoGPT) — Karpathy's minimal GPT implementation

### Key Concepts
- **Tokenization**: Converting text to integers
- **Embeddings**: Dense vector representations of tokens
- **Self-Attention**: Computing relationships between tokens (O(n²) complexity)
- **Causal Masking**: Preventing tokens from seeing the future
- **Layer Normalization**: Stabilizing training
- **Residual Connections**: Enabling gradient flow

## Setup

### Requirements
- Hardware: GPU recommended (RTX 4090 available)
- Python 3.12+
- PyTorch 2.x with CUDA

### Installation
```bash
pip install torch numpy
```

## Progress

[Summary trees on TinyStories](../SUBWORD_STUDY.md) · [Interactive checks](/home/user/data/research/2026-12-30-subword/index.html) · [Offline guide and reproduction](dev/subword_browser/README.md)

**State (2027-01-02)** · 673 experiments listed. [F00672](00672-event-pointer/README.md) · [Event summaries](../EVENT_SUMMARIES.md) · [Run the suite](../MEMORY_EVAL.md). A 12-byte E5 pointer solved 90,886/98,304 long transfers. All errors were on “took”.

| Experiment | Status | Key Finding |
|------------|--------|-------------|
| [00001-karpathy-gpt-local](./00001-karpathy-gpt-local/) | Complete | Char-level GPT (210K params) learns Shakespeare structure in ~3 min on RTX 4090 |
| [00002-llama2c-shakespeare](./00002-llama2c-shakespeare/) | Complete | 870K param Llama2 with custom BPE reaches 1.79 train loss; 1401 tok/s C inference |
| [00003-llmc-full-c](./00003-llmc-full-c/) | Complete | Pure C training pipeline; GPT-2 124M finetune val loss 5.33 to 4.29 in 40 steps |
| [00004-cuda-probe](./00004-cuda-probe/) | Complete | RTX 4090 verified: 128 SMs, 23.5 GB VRAM, ~255B elem/s throughput |
| [00005-from-scratch-cuda](./00005-from-scratch-cuda/) | Complete | 7.3M param model trained from scratch in C/CUDA (581K tok/s) |
| [00005-small-model-gpu](./00005-small-model-gpu/) | No status in its README | The same 7.3M param model with a patched llm.c trainer (`-e` flag): loss 10.93 to 8.84 in one epoch (~300 steps), output still random |
| [00006-tinystories-e2e](./00006-tinystories-e2e/) | Complete | Self-contained CUDA trainer on TinyStories; loss ~10.5 to 4.5 after 10K steps |
| [00007-banded-sparsity](./00007-banded-sparsity/) | Complete | Diagonal band on FC1 maintains quality at ~44% density (bandwidth 256-512) |
| [00008-banded-tinystories](./00008-banded-tinystories/) | Complete | Banded FC1 sweet spot at 25-45% density; below 15% fails |
| [00009-banded-fc-comparison](./00009-banded-fc-comparison/) | Complete | FC2 sparsity improves val loss (-2.4% at BW=256); FC1 hurts even at BW=1024 |
| [00010-delayed-generalization](./00010-delayed-generalization/) | Complete | Grokking reproduced on mod 97 with answer-only loss masking (-p 4) |
| [00011-sort-layer](./00011-sort-layer/) | Complete | Learnable correlation-based blending gives +1.1% quality on TinyStories; +40% overhead |
| [00012-grokking-conditions](./00012-grokking-conditions/) | Complete | No delayed generalization; -p 4 dominates; wd=0 memorizes, wd=1 generalizes instantly |
| [00013-wandb-integration](./00013-wandb-integration/) | Complete | Python wrapper logs all training metrics to W&B in real-time; zero C code changes |
| [00014-sequential-modular-eval](./00014-sequential-modular-eval/) | Complete | Sequential eval baseline: dense model shows total catastrophic forgetting (loss ~10 vs random 4.58) |
| [00015-formal-language-tasks](./00015-formal-language-tasks/) | Complete | Formal language tasks for the sequential eval: copy-8, reverse-8 and majority-9 learn (val loss 0.03–0.07, 0.03–0.06, ~0.0001); parity-8 stays at the coin-flip 0.693 in 50k steps |
| [00016-held-out-domain-perplexity](./00016-held-out-domain-perplexity/) | Complete | Held-out domain perplexity with the existing eval-only mode: a TinyStories model at 5k steps scores perplexity 7.7 in domain, 2,237 on TinyShakespeare, 10,030 on WikiText-2 |
| [00017-embedding-blend-layer](./00017-embedding-blend-layer/) | Complete | Position-based embedding blend layer (a causal 1D convolution after the embedding): neutral to slightly negative at 51M params (+0.005 val loss at 50k steps); learns a bigram-like kernel; <1% overhead |
| [00018-hebbian-embedding-pull](./00018-hebbian-embedding-pull/) | Complete | Hebbian pull on the embedding matrix (`-H 4 -u 1e-5`) hurts val loss by +0.066 at 50k steps, throughout: a non-learnable pull works against gradient descent |
| [00019-three-way-comparison](./00019-three-way-comparison/) | Complete | Baseline, blend-G8 and Hebbian-H4 back to back: blend −0.018 val loss (1.304 vs 1.322), Hebbian +0.037; the ranking against 00017 is sensitive to run conditions. Follow-ups: a Hebbian window of 8 is a sharp sweet spot at 512-dim only (gone at 768-dim; at 1024-dim it diverges by 50k steps); at 355M the blend's lead was a missing LR warmup (with warmup the baseline reaches 1.240 at 20k) |
| [00020-fact-memorization](./00020-fact-memorization/) | Complete | Invented facts in a TinyStories stream, five sizes (0.4M to 85M non-embedding params), two seeds: showings needed fall from a median of 21 to 2 (GPT-2 small); every size forgets within a few thousand steps; relearning takes about half the showings of a fresh fact; recall only in the trained wording, never in reverse |
| [00021-fact-retention](./00021-fact-retention/) | Complete | What keeps a fact (sizes L and G, two seeds): spacing does not help under Adam (8 showings massed in one step are kept longest, 10 steps apart worst); a lower or decaying learning rate slows forgetting, and only the decaying rate in G holds more facts at the end (3,006 against 1,874); four training wordings give no recall in a new one |
| [00022-tiny-experts](./00022-tiny-experts/) | Complete | Single units learned Shakespeare best at first. Groups of 100 finished 0.0995 bits per byte better on it after TinyStories. |
| [00023-wide-bank](./00023-wide-bank/) | Complete | 20,000 individual units reached 1.470 bits per byte on stories, but lost 1.944 on Shakespeare. |
| [00024-module-cross](./00024-module-cross/) | Complete | None of 24 swaps recovered 80% of the lost Shakespeare skill within the story budget. |
| [00025-two-paths](./00025-two-paths/) | Complete | At 512-byte visits, two probabilities came within 0.007 bits per byte of source selection on both texts. |
| [00026-second-seed](./00026-second-seed/) | Complete | The retention gain from growing the bank failed to repeat. Singles learned stories better but forgot more in all four comparisons. |
| [00027-private-path](./00027-private-path/) | Complete | Keeping a fixed parent and a rank-32 change met quality limits at 28.5% extra weights. Smaller paths missed on stories. |
| [00028-private-embedding](./00028-private-embedding/) | Complete | A separate embedding helped by 0.065 bits per byte. More rank did slightly better. Both missed on stories. |
| [00029-byte-selector](./00029-byte-selector/) | Complete | With letter identity hidden, layout alone identified the right snapshot over 92% of the time at 512 bytes. Short visits were hard. |
| [00030-time-or-size](./00030-time-or-size/) | Stopped | At 8,192 updates the smaller branch trailed by 0.366 bits per byte. Extra time widened the gap. |
| [00031-small-specialist](./00031-small-specialist/) | Stopped | The 99,392-weight specialist missed the 3.0 story check at 512 updates by 0.0475 bits per byte. |
| [00032-small-rate](./00032-small-rate/) | Stopped | Tripling the rate cleared the first check. At 2,048 updates the small Transformer still trailed rank 11 by 0.186 bits per byte. |
| [00033-matched-writing](./00033-matched-writing/) | Complete | Joint training beat separate specialists in both long-visit tests after removing formatting cues. |
| [00034-blocks](./00034-blocks/) | Complete | In long training blocks the older skill deteriorated by 0.68–0.71 BPB for Shakespeare and stories. A saved snapshot helped in both directions. |
| [00035-memory-alarm](./00035-memory-alarm/) | Complete | Both alarms caught the two Shakespeare switches in one to three updates. The periodic copy missed the quality limit by 0.0054 bits per byte. |
| [00036-average-on-alarm](./00036-average-on-alarm/) | Complete | A 32-update moving average beat an exact switch snapshot on both Shakespeare changes. Repeat visits remain untested. |
| [00037-second-visit](./00037-second-visit/) | Complete | Replacing a memory helped the second return but discarded the first returning skill. Both training orders failed the combined check. |
| [00038-learn-where-right](./00038-learn-where-right/) | Complete | The winner learned on exactly its own batches. Updating the saved average on its own source still hurt held-out prediction. |
| [00039-slow-return](./00039-slow-return/) | Complete | Reducing the saved model rate tenfold preserved both skills over two long returns. The pair beat always updating the live model by 0.037 bits per byte in both orders. |
| [00040-short-returns](./00040-short-returns/) | Complete | The better predictor took over 98% of its own updates. Error routing beat random updates but both lost to freezing. |
| [00041-small-steps](./00041-small-steps/) | Complete | Both models at 0.0001 passed on 32 visits in both orders, saving 0.128 and 0.133 bits per byte over the frozen pair. |
| [00042-small-networks](./00042-small-networks/) | Complete | 20,000 private predictors beat 200 on final Shakespeare and stories. Simple suffix counts protected Shakespeare better. |
| [00043-one-or-two](./00043-one-or-two/) | Complete | Two learners beat a continued sequential model. Against alternating pretraining they met the margin in one direction and missed in the other. |
| [00044-route-and-order](./00044-route-and-order/) | Complete | 20,000 beat 200 private predictors in both orders and both partitions. Pooled counts still won on the final two-text mean. |
| [00045-recruit-on-surprise](./00045-recruit-on-surprise/) | Complete | The alarm triggered a split in 3 or 7 excerpts. Each pair specialized. One order missed the 0.03 gain on returns by 0.00125. |
| [00046-endings-in-context](./00046-endings-in-context/) | Complete | A stored bank recovered most of the loss on conflicting endings. Counts came close overall on long visits and won on short ones. |
| [00047-unbroken-passages](./00047-unbroken-passages/) | Complete | An old neural bank gained about 0.024 bits per character over count-based routing on long ordered visits. Shuffling nearly erased that lead. |
| [00048-suffix-tree](./00048-suffix-tree/) | Complete | The eight-character tree missed its first criterion. Extra context hurt Shakespeare before the switch, and counting repeated examples hurt both. |
| [00049-cautious-branches](./00049-cautious-branches/) | Complete | Giving shorter predictions more influence let one count tree beat both neural memory systems on all twelve versions of the same two texts. |
| [00050-new-passages](./00050-new-passages/) | Complete | The count tree won overall on both additional text sets. A joint Transformer did better on the first eight characters after switches. |
| [00051-retrain-experts](./00051-retrain-experts/) | Complete | A second initialization repeated the win over random, frozen and sequential controls. A single alternating learner again did better on Shakespeare in one order. |
| [00052-share-predictions](./00052-share-predictions/) | Complete | The 75% tree and 25% Transformer forecast led on all 16 streams. Cutting between words removed much of the Transformer advantage after switches. |
| [00053-long-absence](./00053-long-absence/) | Complete | After 6,656 updates away, the pair kept the first skill in both orders. Learning on the better branch helped most on the new skill when the first returned. |
| [00054-tree-after-learning](./00054-tree-after-learning/) | Complete | Giving both systems the same count tree narrowed the advantage of two Transformers by about 82%. The pair still helped on all eight comparisons. |
| [00055-cold-start](./00055-cold-start/) | Complete | Both change alarms failed. Even with the true switch supplied, one branch dominated both texts and the single model predicted returns better. |
| [00056-prune-counts](./00056-prune-counts/) | Complete | Keeping contexts seen at least 29 times fit the budget. Dropping the rest cost 0.141 bits per character and missed the target. |
| [00057-branch-value](./00057-branch-value/) | Complete | Ranking branches by predictive value recovered 75% of the loss from frequency pruning and still missed the quality limit. |
| [00058-fast-opening](./00058-fast-opening/) | Complete | With stories first the average took over Shakespeare. The original learner kept stories. With Shakespeare first the alarm still missed. |
| [00059-packed-branches](./00059-packed-branches/) | Complete | Under the same absolute limit the compact tree cost only 0.00870 extra bits per character. Both neural mixtures passed too. |
| [00060-transition-alarm](./00060-transition-alarm/) | Complete | Temporary copies detected both original changes but missed 12 of 32 shifted changes. One excerpt could change the outcome. |
| [00061-all-phases](./00061-all-phases/) | Complete | Starting a copy every update fixed the 12 prior timing misses. One of four new shuffled changes still escaped detection. |
| [00062-private-transformers](./00062-private-transformers/) | Complete | 20,000 private Transformers beat 200. Shared endings still got worse, and 20,000 small MLPs beat them on both final texts. |
| [00063-longer-comparison](./00063-longer-comparison/) | Complete | A 32-excerpt comparison detected all 46 shuffled changes. Both texts caused false alarms in document order. |
| [00064-local-split](./00064-local-split/) | Complete | In both orders, a split after 16 new excerpts preserved both texts. During returns the pair saved 0.086 and 0.102 bits per byte over a single learner. |
| [00065-try-the-model](./00065-try-the-model/) | Complete | Type a prompt and compare next letters from two trained Transformers and a tree. Run the models offline and explore where they disagree. |
| [00066-delayed-check](./00066-delayed-check/) | Complete | Waiting rejected 4,388 of 4,432 early candidates. Both ordered tests failed. A repeated name triggered Shakespeare. |
| [00067-second-opening](./00067-second-opening/) | Complete | The pair retained both skills even with a 27-excerpt delay. On returns it saved 0.077 and 0.096 bits per character over one learner. |
| [00068-third-text](./00068-third-text/) | Complete | The story specialist took 6,144 and 6,104 of 6,144 updates on new stories. Both old skills held. Random allocation stopped early for damage. |
| [00069-broad-change](./00069-broad-change/) | Complete | Both measures gave false alarms on ordered text. These lasted at most 15 excerpts, while true changes lasted at least 77. |
| [00070-identical-endings](./00070-identical-endings/) | Complete | On 256-character visits, past errors helped the large bank choose between two spellings. On short visits an equal mix won. |
| [00071-persistent-change](./00071-persistent-change/) | Complete | Requiring 32 consecutive high readings detected all 14 changes within 53–92 excerpts and left 14 controls quiet. One near miss needs attention. |
| [00072-ordered-split](./00072-ordered-split/) | Complete | Both models specialized, but one old story test lost 0.03395 against a limit of 0.03. Training on returns hid that earlier loss. |
| [00073-switching-clocks](./00073-switching-clocks/) | Complete | A faster clock repaired the 32-character failure. The adaptive blend missed its target in all four mixed streams. |
| [00074-swapped-vowels](./00074-swapped-vowels/) | Complete | With a and e exchanged, learning still went to the story specialist. Both pairs lost ground on the original stories by the first check. |
| [00075-transfer-alarm](./00075-transfer-alarm/) | Complete | Every vowel swap was detected. Eight unwanted alarms occurred later, including one when two related sources benefited from sharing. |
| [00076-split-trees](./00076-split-trees/) | Complete | Under the same 3.88 MB limit, a detected split beat pooled counts by 0.048–0.053 bits per character. Equal voting still won short visits. |
| [00077-hidden-context](./00077-hidden-context/) | Complete | Tracking possible switch times saved 0.219–0.223 bits per character on short visits. Most of the gain came immediately after a switch. |
| [00078-slower-average](./00078-slower-average/) | Complete | With a 128-update half-life both pairs beat the earlier Live on every old test before returning. Winner saved 0.084–0.091 over Single on returns. |
| [00079-word-boundaries](./00079-word-boundaries/) | Complete | Keeping words intact reversed the benefit of tracking context length. On short visits it cost 0.029–0.030 extra bits per character. |
| [00080-pair-alarm](./00080-pair-alarm/) | Complete | Both alarms detected swapped vowels by excerpt three. Both also fired once on a familiar Shakespeare return. |
| [00081-third-branch](./00081-third-branch/) | Complete | Four consecutive warnings detected both spelling conflicts by excerpt six. Only the copy of the story learner preserved both old skills. |
| [00082-copy-window](./00082-copy-window/) | Complete | Choosing the parent by four excerpts raised first-block copy updates from 8 to 498 of 512. Both orders retained old skills on these development cases. |
| [00083-within-text](./00083-within-text/) | Complete | Jumps within one text reproduced half the short-visit benefit of tracking context length. Keeping words intact left about 0.001 bits per character. |
| [00084-second-average](./00084-second-average/) | Complete | Both orders kept the earlier skill. During 32 return visits competition saved 0.088–0.093 bits per character over Single and 0.054–0.057 over Fixed. |
| [00085-second-window](./00085-second-window/) | Complete | Each copy got 6,136 of 6,144 updates. Through 512, both evolving learners exactly matched the two-model control. The parent served as a backup. |
| [00086-average-drift](./00086-average-drift/) | Complete | Against its own initial score the slower average lost at most 0.01517 at detection, versus 0.12231 for the faster average. Waiting to 128 broke the limit. |
| [00087-smaller-shifts](./00087-smaller-shifts/) | Complete | Only two of ten damaging runs triggered the warning. Swapping i and o damaged both pairs without a single alarm. |
| [00088-context-reset](./00088-context-reset/) | Complete | Independent context resets and expert switches saved 0.041 bits per character against coupled decisions at short word boundaries. Most gains over full history were present without switches. |
| [00089-parent-returns](./00089-parent-returns/) | Complete | Skipping returning parent wins saved 499–510 steps at a cost of 0.01077–0.01393 bits per character. Redirecting damaged the absent Shakespeare skill twice. |
| [00090-personal-alarm](./00090-personal-alarm/) | Complete | Per-learner thresholds missed both i and o conflicts. The same 2 of 10 damaging changes were caught, with no false alarm in the stress cases. |
| [00091-quarter-parent](./00091-quarter-parent/) | Complete | All three returning story parents passed. Taking every fourth win saved 377–383 of 1,024 steps at an overall cost of 0.00683–0.00844 bits per character. |
| [00092-fresh-returns](./00092-fresh-returns/) | Complete | New text broke the cost limit in two of three starts. Updating the parent every fourth win saved 370–383 of 1,024 steps and still beat skipping. |
| [00093-accumulated-error](./00093-accumulated-error/) | Complete | Accumulating errors caught one i and o exchange at eight. Familiar text had already triggered the other order. No fixed cutoff separated the ordered control and that early hit. |
| [00094-dream-check](./00094-dream-check/) | Complete | Self-generated passages caught all eight large losses in two draws, with one and three false alarms. At the smaller limit they flagged every path. |
| [00095-dream-order](./00095-dream-order/) | Complete | Generated passages caught all eight large losses in both draws. Shuffling the same letters and spaces missed all eight. Smaller losses remain hard to classify. |
| [00096-early-branch](./00096-early-branch/) | Complete | Seed 2701, both orders and 512 excerpts. Forking at excerpt 16 held old costs below 0.007 on all four spelling changes. At 80 all four missed 0.03. The temporary policy also kept excess capacity on ordinary stories. |
| [00097-branch-size](./00097-branch-size/) | Complete | Seed 2701, both orders, 512 excerpts each. The 729-weight map trailed the full copy on i/o by 0.02539 and 0.07298 bits per character. Only full passed both orders on all three streams. |
| [00098-rolling-backup](./00098-rolling-backup/) | Complete | Seed 2701, 12 paired streams and 512 new excerpts each. Incoming passed 9/12 deployment cases versus 7/12 with a generated exam. A dormant backup protected every stream and retained excess capacity on six. |
| [00099-lock-map](./00099-lock-map/) | Complete | Seed 2701, 512 excerpts. The 27-index lock with 3,072 private values met both acquisition limits on all four spelling swaps. Only Full passed on plain text. Both options exceeded the 0.03 short-return cost on every swap. |
| [00100-backup-access](./00100-backup-access/) | Complete | Replayed F98 and F99 from seed 2701. Periodic checks and the fixed clock passed 8/12 each. Gradual adjustment passed 4/8 spelling comparisons versus 8/8 for a diagnostic reset that knew the switch. |
| [00101-frozen-tree](./00101-frozen-tree/) | Complete | F64 seed 2701, two orders, 4,096 updates each for Tree, Twins, Flat and Pair. All eight shifted children beat their siblings on unseen continuations. Flat saved 0.03559 and 0.04843 bits per character over Pair and beat Tree in both orders. No deeper split. |
| [00102-flexible-routing](./00102-flexible-routing/) | Complete | Frozen F101 seed 2701, two orders, 2,048 fresh tests and 512 old probes each. Table 25 opened both pairs on 529 and 535 new tests, beat matched random checks by 0.01105 and 0.01060 bits per character and saved 17–20% of batch time. |
| [00103-writing-tree](./00103-writing-tree/) | Complete | Seed 2701, five sizes at 16M characters. Grew one 69k writer to two and four at 32M. Reconsidering every character gave 3,134 changes and 3/100 samples with a coherent thought. Averaging both children reached 2.84469 bits per character against 2.88497 for the four-way tree choosing one. |
| [00104-writing-together](./00104-writing-together/) | Complete | F103 seed 2701, six pairs through 32M training characters. Calibration closed most of the averaging gain. A frozen parent helped by 0.00986 bits per character against no link. One of 100 samples had an understandable thought. |
| [00105-backup-patience](./00105-backup-patience/) | Complete | F98 forecasts, seed 2701, four offsets and twelve histories. Waiting for two failed checks cut backup interruptions from 226 to 32. Only 2/12 cases met both quality and cost limits. Backup use rose from 41.53% to 53.99%. |
| [00106-earlier-checks](./00106-earlier-checks/) | Complete | F98 forecasts, seed 2701, twelve histories and four offsets. At 50% access on stream and visits, recent errors cut the wait from 24.80 to 20.81 targets. Spelling return loss was 2.18359 versus 2.18228 with fixed checks, 2.18615 with lagged errors and 2.16236 with periodic votes. Each schedule passed 8/12. |
| [00107-learning-routes](./00107-learning-routes/) | Complete | F101 seed 2701, two orders, 4,096 updates per arm. Table 25 used 37% fewer prefix forecasts than Free. It beat delayed openings by 0.00970 and 0.01129 bits per character online. With free access after training, new loss changed by −0.00219 and +0.00065. |
| [00108-every-vote](./00108-every-vote/) | Complete | Replayed seed 2701 on all 12 F106 histories and four offsets. Voting on every paid block improved G and raised H stream loss in all 36 matched comparisons. All six rules passed 8/12. At the same half budget, choosing blocks separately for each spelling return in hindsight cut the gap to 0.02277. |
| [00109-long-absence](./00109-long-absence/) | Complete | A 65,536-story absence improved H and ordinary G. Free and Table each failed four of six old probes in both orders. Worst damage rose to 0.529–0.798 bits per character. Holding winners fixed left substantial losses. |
| [00110-one-challenger](./00110-one-challenger/) | Complete | F109 seed 2701, both orders, CPU replay through 65,536 updates. Adding the busiest child to the original four gained 0.47078 and 0.48172 bits per character on new stories. On SG respelled stories all 16 displacements hurt, raising loss by 0.03453 against a 0.03 limit. |
| [00111-one-learner](./00111-one-learner/) | Complete | Most learned new stories better than four-way competition by 0.05082 and 0.06862 bits per character. Harmful switches cost up to 0.03896 and 0.03975 on old tests. Least caught up in only one order. |
| [00112-guarded-access](./00112-guarded-access/) | Complete | A two-bit preference reduced F111 Most’s worst old loss increases to 0.03865 and 0.04312 on fresh passages, above the 0.03 limit. Updating two mixture weights after each character passed in both orders for all three challengers at 53% more forecasts. |
| [00113-protect-return](./00113-protect-return/) | Complete | Changes in frozen winners caught each exchange within 24–27 passages. A saved copy protected ordinary stories but the changed spelling lost 0.53198–0.59906 on return. Two of four streams missed the older retention limit. |
| [00114-early-commitment](./00114-early-commitment/) | Complete | An eight-bit lead cut estimated cached work by 27% and beat two schedules at similar cost. Loss still rose by 0.09441 and 0.08781 over Adaptive on new G i/o. Most costly copy choices contradicted the prefix. |
| [00115-wake-parent](./00115-wake-parent/) | Complete | Winner protected both spellings but missed the ordinary return limit in four cases. Skipping saved wins lost more on return. |
| [00116-prefix-agreement](./00116-prefix-agreement/) | Complete | Waiting for the prefix and an eight-bit continuation lead to agree passed all gates. On new passages this saved 24.30% and 24.63% of cached work with worst excess of 0.00395 and 0.00458 over Adaptive. Single-passage CPU times fell 42.60–43.86% in two runs. |
| [00117-shared-spelling](./00117-shared-spelling/) | Complete | A 27-index letter map let one learner beat two on both final spellings across all four streams. The raw learner still forgot. Early release missed the limit twice. |
| [00118-frozen-alarms](./00118-frozen-alarms/) | Complete | Combining both alarms caught 96/96 changes within 32 passages with no early or Plain alarms. Winner missed every r/s swap and Loss missed every i/o swap. Neither crossed on the r/s return. |
| [00119-own-progress](./00119-own-progress/) | Complete | Own progress detected all eight changes. Winner kept reversal in four runs but exceeded the ordinary return margin on every r/s exchange. |
| [00120-map-residual](./00120-map-residual/) | Complete | Checking remaining loss accepted all 48 exact swaps and rejected all 16 partial repairs, which were still worth 1.06 bits per character. A fixed threshold tied. |
| [00121-teach-residual](./00121-teach-residual/) | Complete | Winner separated 2,048 reversals and held their loss. High-error assignments caught them but lost 0.119–0.155 bits per character on return. Lag and Single lost more. |
| [00122-natural-practice](./00122-natural-practice/) | Complete | Winner assigned 2,046/2,048 Shakespeare passages to one specialist per order, with opposite identities. Loss rose at most 0.00019 on return vs 0.276–0.299 with one learner. Hard also passed. |
| [00123-notice-style](./00123-notice-style/) | Complete | Loss detected both early changes 44 passages in and missed both after a 32-passage shift. Progress missed all four. |
| [00124-private-style](./00124-private-style/) | Complete | Feedforward alone matched Full in SG but missed by 0.007 on live Shakespeare in GS. All seven retained what they had learned. |
| [00125-rolling-loss](./00125-rolling-loss/) | Complete | Checking after each passage recovered both misses. All six splits passed after 17–23 passages, using 12.43–12.52% fewer forecasts than a permanent pair. |
| [00126-choose-style](./00126-choose-style/) | Complete | Three private groups passed. Feedforward plus embeddings and final norm was smallest, with 17.6% fewer inference weights and 29.4% less training storage. |
| [00127-gradual-style](./00127-gradual-style/) | Complete | Rolling missed both gradual changes with the same texts. Shakespeare loss rose 0.398 and 0.400 on return, at most 0.0034 with a permanent pair. |
| [00128-first-shakespeare](./00128-first-shakespeare/) | Complete | After story-only pretraining from two seeds, Rolling caught first Shakespeare exposure at 18. Return losses changed by +0.01252 and −0.00280 versus +0.31448 and +0.31505 alone. |
| [00129-compact-split](./00129-compact-split/) | Complete | Both partial backups passed all six abrupt changes. Interface saved 17.6% while waiting and 29.4% after splitting. Its worst penalty was 0.02899 bits per character on live Shakespeare. |
| [00130-rare-passages](./00130-rare-passages/) | Complete | Two unusually difficult passages in 128 caught all eight changes, including both gradual arrivals at 32. Six story streams stayed quiet. Timing only. |
| [00131-twice](./00131-twice/) | Complete | Ten live splits passed. Both gradual backups were four updates old when activated. Each learned over 2,000 Shakespeare passages. Two starts had no earlier Shakespeare training. |
| [00132-first-gradual](./00132-first-gradual/) | Complete | Twice detected a gradual first Shakespeare encounter after two examples in both seeds. It beat Single by 0.493 and 0.514 bits per character after return and saved 12.5% of Permanent’s live forecasts. |
| [00133-quiet-stories](./00133-quiet-stories/) | Complete | Twice stayed quiet on twelve plain streams. It caught all twelve changes by their seventh Shakespeare passage but only eight by the 128-passage deadline. Rolling missed all twelve deadlines and signaled on one control. |
| [00134-partial-twice](./00134-partial-twice/) | Complete | Both partial backups passed on both seeds. Interface beat full Twice on all 16 comparisons and saved 29.4% of training storage after splitting. Its lead narrowed on return. |
| [00135-live-arrivals](./00135-live-arrivals/) | Complete | All twelve passed the learning comparisons. Four split late. After 4,124 stories Shakespeare loss rose by 0.00854 on average versus 0.39958 alone. The specialist won only 5–15 returning updates. |
| [00136-wake-style](./00136-wake-style/) | Complete | On two frozen F132 pairs, choosing after 32 saved 37.50% with worst loss +0.01797. Agreement cut the worst gap to +0.00204 and saved about 30%. Leaving the idle reader off cost 0.699 and 0.723 on Shakespeare. |
| [00137-rouse](./00137-rouse/) | Complete | One prefix saved 22.16% of balanced forecasts on 12/12 frozen pairs. The worst Shakespeare gap was +0.02337. Skipping hurt on 167 of 168 skipped Shakespeare passages. |
| [00138-invite-release](./00138-invite-release/) | Complete | Rouse + Agree saved 38.60% of forecasts across twelve frozen F135 pairs. Prefix alone also passed all twelve and saved 37.50%. Rouse + Prefix saved 43.04% but missed on Shakespeare twice. |
| [00139-sparse-return](./00139-sparse-return/) | Complete | On 96 paired continuations from twelve F135 pairs, the quiet reader won 95 first Shakespeare suffixes. Prefix and Invite saved about 54% and 52% of mixed CPU forecast time. Both missed the first-return margin on seed 2702. Two skipped calls explain Invite’s failure. |
| [00140-second-chance](./00140-second-chance/) | Complete | On 96 fresh paired episodes from twelve F135 pairs and two seeds, checking again at 64 helped four of five first misses and all 16 later misses. Only Second met every target, saving 49.82% of mixed CPU forecast time. On the whole stream Invite had lower loss because Second made 2,976 extra calls on stories. |
| [00141-reopen](./00141-reopen/) | Complete | On 96 paired episodes from two seeds, continuous Error and Confidence missed the +0.03 first-return limit on 2703 at +0.03066 and +0.03520. F140’s Second passed. When text changed inside a passage, Error activated the incoming reader on 96/96 joins to Shakespeare and 73/96 back to stories. |
| [00142-reentry](./00142-reentry/) | Complete | Keeping 90% on the incumbent only on reentry passed both seeds on F141 traces. First loss fell 0.00857 bits per character versus Error. On joins back to stories, loss rose 0.02134 but still beat Second. Fresh streams and timing remain open. |
| [00143-crossed](./00143-crossed/) | Complete | Two starts, seven models, 1,200 updates of 8 × 2,048 each. Cross beat Dense, Fixed and Random on held bytes. Separate repeated-cue fits scored 97.27–100%, falling to 12.5% under erasure. Updates ranged from 44% slower at the training shape to 2.90× faster at 32,768. |
| [00144-graph](./00144-graph/) | Complete | Three shuffled timing rounds per shape. At 8 × 2,048 CUDA graph capture cut Cross time 26.7% but it still took 8.99 ms against Dense at 7.79. At 1 × 8,192 Cross ran 1.66× as fast. |
| [00145-rare-cue](./00145-rare-cue/) | Blocked | Two Dense pilots failed the two-digit control. Random placement gave 582/1,344 correct and centered 576/1,344 in conflicts. Stopped before testing pooling. |
| [00146-story-depth](./00146-story-depth/) | Negative | 100k updates at 0.0015. Both models deteriorated. Cross trailed Dense by 0.192 and 0.618 bits/byte. F149 tests a lower rate. |
| [00147-typed-cue](./00147-typed-cue/) | Inconclusive | Cross passed at 128 copies. At 16 copies it got 929/1,536 and 1,536/1,536 while Exact was perfect. The first main Dense control missed single digits. |
| [00148-rate-check](./00148-rate-check/) | Complete | One start, 20k steps per fit on the 3090. Dense at 0.0015 collapsed in both graph and eager modes. At 0.0003 it reached 0.84221 and 0.84087 bits/byte. |
| [00149-story-rate](./00149-story-rate/) | Negative | Peak 0.0003. Dense reached 0.754 validation bits/byte at 50k and collapsed by 70k. Cross collapsed by 20k. Stopped after the first pair. |
| [00150-thin-cue](./00150-thin-cue/) | Complete | Shrinking repeated cues to one raised Cross from 951 and 1,328 to 1,536 of 1,536 on both starts. Erasure restored 12.5%. The answer appeared 29.4× as often. |
| [00151-qk-scale](./00151-qk-scale/) | Complete | Unit RMS on each query and key kept both readers learning for 20k at 0.0015. Dense 0.84477, Cross 0.96283. Both plain fits collapsed. Updates cost 33–35% more. |
| [00152-story-name](./00152-story-name/) | Blocked | F154 Dense failed before the pilot. Independent scripts reproduced the 512 story cases and 32 pilot cases. No name scores. |
| [00153-story-long](./00153-story-long/) | Deferred | F157 takes priority due to instability of the plain readers. |
| [00154-story-small-rate](./00154-story-small-rate/) | Negative | At 0.00012 Cross stayed healthy and reached 0.94129 bits per byte. Dense collapsed by 30k. Cross was 15.5% slower. No stable comparison. |
| [00155-cue-order](./00155-cue-order/) | Negative | Descending practice passed on 4/4 before singletons, alternating on 1/4 and reversed on 0/4. No ten-point lead over both alternatives on every start. All 12 perfect after 480 common updates. |
| [00156-story-normalized](./00156-story-normalized/) | Negative for Cross | All eight 100k fits stayed stable. Dense 0.705 and 0.699, Cross 0.778 and 0.787. Tree led at 0.691 and 0.692 using full channels with pooled history. |
| [00157-story-normalized-long](./00157-story-normalized-long/) | Negative | Cross trained 1.42× as fast at 8,192 and led at six minutes, but finished 0.08444 and 0.04931 bits per byte behind Dense. Only one pair cleared the final quality limit. |
| [00158-normalized-name](./00158-normalized-name/) | Negative | At 640+ intervening bytes, Tree and Cross followed both names in 0/128 on each start. Dense scored 52 and 63, Exact 41 and 44. Neither full reader reached the 64-case threshold. |
| [00159-normalized-cost](./00159-normalized-cost/) | Complete | In four matched 4090 rounds Tree ran 1.501–1.504× as fast as Dense at 8,192. Halving parameters by grouping channels slowed both readers. |
| [00160-summary-content](./00160-summary-content/) | Inconclusive | Substituting another passage recovered 76% and 91% of the 8k Cross erasure cost. Both matching penalties fell below 0.005 bits per byte. |
| [00161-tree-long](./00161-tree-long/) | Complete | At 8k, full channels with pooled history beat Dense by 0.05717 and 0.05059 bits/byte. Erasure cost under 0.0007 on both starts. A masked review rated 0/16 samples from each 8k model consistent. |
| [00162-name-landmarks](./00162-name-landmarks/) | Complete | In frozen Dense with 16 exact keys per older range, Capitals got 106 and 112 of 128 name pairs at 256–511 bytes. Random got 1 and 9. Ordinary loss worsened by 0.41 and 1.22 bits per byte. |
| [00163-prefix-keys](./00163-prefix-keys/) | Negative | Four initial keys barely changed the validation deficit on frozen Dense. Primary paired names still beat random priority by 65.6 and 62.5 points. All far gains over Capitals involved names in the first four bytes. |
| [00164-sparse-layers](./00164-sparse-layers/) | Negative | All 16 patterns kept at least 94% of the medium name count. Only restricting layer two or three alone kept the increase in validation loss within 0.05 bits per byte on both starts. |
| [00165-channel-cost](./00165-channel-cost/) | Complete | Full causal 4 × 512 training at width 2,048 on a 4090 ran 2.39× faster for Butterfly, 3.89× for Cycle and 4.09× for Fixed. The smaller Dense at width 256 beat all three same-width variants. |
| [00166-channel-stories](./00166-channel-stories/) | Negative | Cycle beat identical-start Fixed on all four comparisons. All grouped readers missed the 0.05 bits/byte Dense budget on both starts at 1,024 and 2,048. |
| [00167-channel-budget](./00167-channel-budget/) | Negative | Compact Dense won all seven comparisons including Cycle 2,048 vs Dense 512 at similar size and Dense 1,024 at similar time. |
| [00168-channel-names](./00168-channel-names/) | Inconclusive | Cycle 2,048 got 93 and 101 of 116 name pairs. Dense got 95 and 103. A lower bound of −10.34 points missed the −10 margin. |
| [00169-channel-groups](./00169-channel-groups/) | Inconclusive | Wider local groups recovered 71% then 19% of the Dense gap at 1,024. At 2,048 they recovered 62–64%. Compact Dense 768 still led. |
| [00170-channel-transfer](./00170-channel-transfer/) | Inconclusive | Cycle tracked 205 and 196 of 225 invented pairs. Compact Dense 512 got 216 and 221. The ten-point transfer criterion was inconclusive. |
| [00171-channel-latency](./00171-channel-latency/) | Positive at fixed width | Cycle 2,048 processed byte 512 in 0.239 ms versus 0.660 for same-width Dense. Dense 512 took 0.201 ms and a quarter of the cache. |
| [00172-channel-neighbors](./00172-channel-neighbors/) | Negative | Dense 768 beat Cycle256 on all 16 cached rounds and training time with slightly lower loss. Cycle256 had 9.8% fewer weights. |
| [00173-channel-clock](./00173-channel-clock/) | Success | On two paired 4090 starts at width 2,048, Cycle ran 77,790 / 77,796 updates, Butterfly 47,791 / 47,896 and Dense 20k at about 743 seconds. Mean next-byte error was 16.70%, 17.12% and 17.31%. Both grouped models beat Dense twice. Compact Dense at equal time is open. |
| [00174-search-routes](./00174-search-routes/) | Negative | Four chosen blocks found 75–77% of the strongest distant blocks. Mean gained 4.6 points of remote mass over Recent. Even exhaustive selection could gain only 6.1–6.2. |
| [00175-search-reader](./00175-search-reader/) | Negative | Through four layers, query search with summaries beat fixed recency by 0.0058 and 0.0209 bits/byte. It still lost 0.061 to Full and took longer. |
| [00176-search-layers](./00176-search-layers/) | Negative | Restoring layer two recovered 52–53% of lost bits. Layer one recovered 8–13%. Grouping the whole remote prefix by byte made quality worse. |
| [00177-search-groups](./00177-search-groups/) | Negative | Eight time groups in layer two helped every row. Learned clusters had no consistent lead. Both lost over 0.05 bits/byte against Full. |
| [00178-attention-replay](./00178-attention-replay/) | Passed | Standalone NumPy replay reproduced 8,192 native attention outputs within 0.000003. Using the previous query more than doubled error despite similar block hits. |
| [00179-attention-sharing](./00179-attention-sharing/) | Passed | One search per 32 bytes kept over half the benefit of fresh routes in offline replay. Sharing for 128 failed. Each byte still computed its own scores. |
| [00180-search-tiled](./00180-search-tiled/) | Inconclusive | Sharing 32-byte searches in all four layers retained the loss budget with eight summaries. Ranking beat recency on only one start. |
| [00181-search-speed](./00181-search-speed/) | Inconclusive | Tree32 saved 4.24% prompt time at 32K on a 4090. It missed the 8K loss target and needed more memory. |
| [00182-attention-budget](./00182-attention-budget/) | Negative | Progressive reads recover full attention exactly. Error fell under 10% by 64/248 leaves, but selecting finer addresses missed the planned advantage at 16. |
| [00183-attention-allocate](./00183-attention-allocate/) | Negative | Redistributing 64 leaves across four heads cut output error by 0.70% and 2.34%. One fixed split beat the adaptive fit. |
| [00184-search-bind](./00184-search-bind/) | Negative | Full chose a present digit 368/384 and 384/384 times, but neither start answered both questions about any pair of records. |
| [00185-search-shift](./00185-search-shift/) | Inconclusive | One-byte embedding context solved all swapped questions on both starts and probes. Two-byte delay also solved one start. |
| [00186-search-lookup](./00186-search-lookup/) | Negative | Fresh question search beat recency but missed recall. Exhaustive final reads recovered 96/96 and 71/96 groups on two sparse histories. |
| [00187-search-suffix](./00187-search-suffix/) | Passed | Restoring 32 final positions in all layers first qualified both readers. Exact recovery needed 1024 of the tested sizes. Confidence retries missed confident errors. |
| [00188-search-exception](./00188-search-exception/) | Passed | Preserving the most unusual key in each group solved 81/84 and 96/96 complete groups across two probes per start. Matched average and random controls solved at most 17. |
| [00189-search-transfer](./00189-search-transfer/) | Passed | Key beat both equal-slot controls on 32/32 passages at both starts. It remained 0.030–0.034 bits/byte worse and about three times slower than Full. |
| [00190-latent-message](./00190-latent-message/) | Passed | Ordered reconstruction of eight frozen states through one vector left 4.06% relative squared error. Native top choices survived 86.72% at completed boundaries. |
| [00191-latent-recipient](./00191-latent-recipient/) | Passed | New supervised recipient restored 89.86% of unseen eight-byte groups from frozen Ordered messages. Mean reached 0.41% and Set 4.41%. |
| [00192-latent-bits](./00192-latent-bits/) | Passed | Four-bit messages kept 86.51% of unseen groups intact and 4.86% relative state error. Two-bit recovery dropped to 42.22%. |
| [00193-latent-edits](./00193-latent-edits/) | Blocked | Unedited big cat. survived only 252/1024 contexts. Three other phrases exceeded 96%. No edit scored. |
| [00194-latent-pair](./00194-latent-pair/) | Blocked | The direct reader kept 947/1024 new cat. but 163/1024 new dog. Both word-edit studies stopped before report edits. |
| [00195-tree-recall](./00195-tree-recall/) | Negative | 8K Tree kept 13 and 3 of 128 changed names at 256–511 bytes. Dense kept 95 and 98. Erased Tree gave 14 and 3. |
| [00196-branch-cost](./00196-branch-cost/) | Blocked | Key reached 3.81% relative update mismatch, over the 2% gate. Dense also failed at 8K. No timing. |
| [00197-summary-readout](./00197-summary-readout/) | Negative | The new probe read 935/1,024 big cat. endings but only 344 new dog. Both scored 1,024 on the source. |
| [00198-summary-recursive](./00198-summary-recursive/) | Relative success | Ordered recovered 67.37% of bytes versus 24.46% for Set, with no intact 64-byte groups. Children kept 99.50%. |
| [00199-branch-replay](./00199-branch-replay/) | Success | Deterministic Key trained at 1.68× and 1.69× Dense throughput at 8K, 3.09× at 32K. The ordinary eager control varied. |
| [00200-summary-history](./00200-summary-history/) | Negative | Raw older states controlled 94/128 name pairs, Children 64, Ordered zero. Adding four known states gave 92 versus random zero. |
| [00201-branch-pilot](./00201-branch-pilot/) | Pilot passed | At 6k Key reached 1.249 validation bits at 1.68× Dense speed. TreeRandom got 1.313, Dense 1.821. |
| [00202-branch-long](./00202-branch-long/) | Negative on recall | Key trained at 1.68× and 1.71× Dense throughput with lower loss. It recovered 13 and 14 medium pairs versus random 4 and 4, Dense 97 and 95. |
| [00203-attention-idle](./00203-attention-idle/) | Negative | Idle refinement moved 33.75% of modeled foreground work at 1.72× peak bytes. Plain means won on late queries. |
| [00204-summary-query](./00204-summary-query/) | Negative | Rise recovered 16/128 with four states. Opening the first 64 states gave 87 versus Rise 40 because 120 names were on page one. |
| [00205-exception-budget](./00205-exception-budget/) | Negative on text | QueryPool recovered all 64 distractor pairs versus fixed zero. Text gains were below 0.5% and Time16 won. |
| [00206-attention-credit](./00206-attention-credit/) | Negative | Disagreement met the causal allowance but raised RMS by 3.24% and 3.29%. Even the limited oracle missed steady Time8 overall. |
| [00207-attention-content](./00207-attention-content/) | Negative | Key grouping lowered the tail. Its late aggregate error rose 1.51% and 0.44% versus chronological means. |
| [00208-attention-menu](./00208-attention-menu/) | Passed | Tuned cut head output error 3.52% and 3.38% versus Time8 at equal charged cost. Its lead over width alone was below 1%. |
| [00209-attention-moments](./00209-attention-moments/) | Negative | Two directions cut late error 3.05% and 3.10% against Time16. Even Time32 gave lower pooled error. |
| [00210-span-probe](./00210-span-probe/) | Passed on medium recall | Widening only the last layer recovered 92 and 90 pairs versus Dense 95 and 98. Ordinary loss more than tripled, with zero long pairs. |
| [00211-menu-transfer](./00211-menu-transfer/) | Negative for Early | Giving short intervals more detail in the first two layers lost to Time8. Transferred head-specific widths gained 0.0040 and 0.0067 bits per byte. |
| [00212-prompt-retry](./00212-prompt-retry/) | Passed on request | Exact reads raised Search from 91 and 93 to 95 and 99 medium pairs. Local went from zero to 97 and 99. The request time was given. |
| [00213-branch-bridge](./00213-branch-bridge/) | Pilot passed | Bridge reached 1.1681 bits per byte at 1.69× Dense. Narrow scored 1.2811 and Local4 1.1744 at 6,000 updates. |
| [00214-bridge-long](./00214-bridge-long/) | Passed inside the window | Bridge trained at 1.70× Dense speed on the first start with 112 medium pairs versus Narrow 4. The second Bridge got 107 versus Narrow 2. Neither Bridge recovered a far pair. |
| [00215-remote-votes](./00215-remote-votes/) | Missed second start | Eight count-weighted averages restored 92.92% and 89.42% of the text loss gap. Medium names survived, but just one far pair per start did. |
| [00216-prompt-auto](./00216-prompt-auto/) | Failed ordinary text gate | After an observed capital, three exact reads raised Local from zero to 88 and 93 medium pairs. Ordinary loss rose 0.024 and 0.030 bits per byte. |
| [00217-prompt-shift](./00217-prompt-shift/) | Failed after the shift | With the same gaps after 6,144 extra bytes, Local Ask fell from 97 and 99 medium pairs to 11 and 23. Search alone kept 119 and 118. |
| [00218-summary-detail](./00218-summary-detail/) | Useful index, weak retrieval | Decoding the eight children to pick four states raised strict recall from 16 to 26. A raw scan also got 26. Knowing the address gave 92. |
| [00219-native-retry](./00219-native-retry/) | Passed on request | Native Key recovered 13 and 14 medium pairs. Four requested full reads reached 90 and 89 in all layers or 110 and 107 just in the last layer. |
| [00220-fold-votes](./00220-fold-votes/) | Placement passed, quality missed | Fold32 improved by 0.01031 and 0.00878 bits per byte versus uniform means at identical slots. It read prompts at 2.24× Dense speed and missed the quality target. |
| [00221-name-place](./00221-name-place/) | Position alone failed | Dense kept 41 and 42 far pairs early, 6 and 8 with the later position codes alone, and 107 and 105 after real prefixes. Late Key kept 7 and 2. |
| [00222-summary-budget](./00222-summary-budget/) | Passed both address controls | Four disjoint spans recovered 67 of 128 crossed pairs versus 23 for the first 16 states, 26 for borrowed addresses and 29 for a single span. Eight spans got 77. |
| [00223-fold-front](./00223-fold-front/) | Passed placement and combined targets | Front64 improved over Fold64 by 0.01919 and 0.01959 bits per byte at 1.72× Dense prompt speed. Fold128 kept 30 and 38 far pairs against 33 and 41. |
| [00224-last-retry](./00224-last-retry/) | Negative | After a 6,144-byte prefix the requested final layer fell from 110 and 107 medium pairs to 13 and 17. A 640-key request kept 68 and 85. |
| [00225-bridge-retry](./00225-bridge-retry/) | Negative at both gaps | Late Bridge got 125 and 121 medium pairs, zero far. Four full reads gave 27 and 25 medium, 36 and 25 far against Dense 107 and 105 far. |
| [00226-bridge-blend](./00226-bridge-blend/) | Negative on recovery | A 10% full-read share preserved 121 and 119 medium answers, recovering only 2 and 1 far pairs. Even the swapped control lowered correct far cost. |
| [00227-fold-placement](./00227-fold-placement/) | Negative for distant names | Fold128 kept 122 and 118 medium pairs and 83 and 78 far pairs at 1.26× Dense prompt speed. Front64 saved 22 and 31 more far pairs than Fold64 at equal slots. |
| [00228-fold-scatter](./00228-fold-scatter/) | Negative for far recall | Fresh far pairs fell from 109 and 114 for Dense to 59 and 68 for Fold128. Both stayed above 120 medium pairs. |
| [00229-forest-replay](./00229-forest-replay/) | Negative for mass priority | Opening three high-mass nodes cut error by 12.08% and 14.50% versus roots alone but lost to opening recent nodes by 1.68% and 0.74%. |
| [00230-forest-frontier](./00230-forest-frontier/) | Passed on shifted prompts | Recent kept 113 and 103 far pairs against Dense 106 and 103 at 1.57× prompt speed. Its last layer preserved 115 of 128 first mentions individually. |
| [00231-fold-tune](./00231-fold-tune/) | Negative for far details | Fold128 beat continued Dense by 0.00372 and 0.00357 bits per byte. Scattered far pairs were 52 and 68 versus 101 and 116 for Dense. |
| [00232-forest-stream](./00232-forest-stream/) | Passed for fixed cached decoding | Recent used 8.75 MiB versus 64 MiB at 8K and ran at 3.67× cached Dense speed on one RTX 3090. This active-only implementation drops merged children. |
| [00233-fold-depth](./00233-fold-depth/) | Passed layer diagnosis | Restoring Dense in layer four alone lifted 59 and 68 to 105 and 108 far pairs. Restoring the earlier three alone gave 62 and 76. Early layers mattered more for ordinary loss. |
| [00234-forest-window](./00234-forest-window/) | Negative on distant names | Recent kept 85 and 87 far pairs versus Dense 109 and 114. For the 46 names compressed during scoring it kept just 12 and 14. Window cost 0.702 and 0.556 extra bits per byte. |
| [00235-deep-names](./00235-deep-names/) | Blocked at setup | Dense won 47 and 56 of 96 names beyond direct reads. One start missed the 48-win floor, so no tree comparison ran. |
| [00236-forest-paths](./00236-forest-paths/) | Passed bounded search on scattered stories | Key32 lifted 85 and 87 pairs to 109 and 110. Four paths per head alone got 108 on both starts against 109 and 114 Dense. |
| [00237-forest-archive](./00237-forest-archive/) | Passed archive and write checks | At 8K the host archive added 0.14% median streaming time. Fetching a leaf took 26 µs and gathering the full last layer plus one read took 2.23 ms. |
| [00238-recent-tune](./00238-recent-tune/) | Negative for distant names after training | After 5,000 updates Recent reached 0.75349 and 0.74420 bits per byte. Scattered far pairs fell to 81 and 85 against targets of 88 and 93. |
| [00239-path-fidelity](./00239-path-fidelity/) | Passed distribution fidelity | Key4 cut divergence to the full last layer from 0.08927 and 0.07709 bits to 0.01987 and 0.01108. The long-gap name test stays blocked. |
| [00240-path-prefill](./00240-path-prefill/) | Passed all-position FP32 search | Key4 kept 108 of 128 far pairs twice at 1.75× Dense prompt speed on the 3090. Peak memory was 1,210 and 1,222 MiB against 262 and 274. |
| [00241-path-adapt](./00241-path-adapt/) | Passed after training on both placements | After training, Key4 lifted 81 and 85 scattered pairs to 102 and 109. Displaced search gave 81 and 85. Shifted far pairs improved by two on each start. |
| [00242-path-transfer](./00242-path-transfer/) | Passed on fresh pooled cases | Key4 got 203 and 199 of 256 pairs against Base 79 and 79, shifted starts 79 and 80, Dense 178 and 206. Gaps were 800–1,279 bytes. |
| [00243-path-gate](./00243-path-gate/) | Negative on ordinary fidelity | At 10% of eligible head queries on text and 21% on names, Peak won 106 and 104 pairs. It retained 42% and 34% of the ordinary fidelity gain. |
| [00244-path-precision](./00244-path-precision/) | Passed precision, quality relative to Recent and speed | BF16 Key4 ran at 0.98× Flash Dense at 2K, 1.05× at 4K, 1.26× at 8K, 1.69× at 16K and about 2.65× at 32K. Quality was checked only at 8K. |
| [00245-path-combined](./00245-path-combined/) | Passed combined prediction and detail goals | Trained Key4 got 186 and 221 of 256 pairs vs continued Dense 168 and 211. Loss was 0.00426 and 0.00377 bits/byte lower at 1.44× Dense FP32 speed. |
| [00246-path-coarse](./00246-path-coarse/) | Negative at fourfold initial pooling | Key4 retained 171 and 173 of 256 pairs at twice the group width. At four times it missed with 151 and 148. Key32 recovered 178 and 185. |
| [00247-path-stream](./00247-path-stream/) | Negative on throughput, passed fidelity | At 8K, Key4 used 40.75 MiB of persistent K/V vs Dense 64. It ran at 1.15× the matched Dense rate, short of 1.25×. Every top byte agreed with parallel Key4. |
| [00248-path-deploy](./00248-path-deploy/) | Passed joint trained BF16 checks | Key4 won 184 and 222 of 256 vs Dense 168 and 212. It cost 0.00437 and 0.00372 fewer bits/byte at 1.26× Flash Dense throughput. Graph pools were 256 vs 174 MiB. |
| [00249-path-length](./00249-path-length/) | Inconclusive beyond 8K | On 128 matched stories trained Dense fell from 84 and 104 wins at 8K to zero and one at both 16K and 32K. Longer tree comparisons were withheld. |
| [00250-path-order](./00250-path-order/) | Passed early breadth at equal split budgets | At 8× group width and 128 splits, Broad won 199 and 204 pairs vs Late 182 and 189. At 16× Broad retained 190 and 197. |
| [00251-path-hit](./00251-path-hit/) | Passed interval interventions | Opening only intervals touching the name preserved 123 of 124 and 119 of 121 rescues. Omitting them lost 117 rescues on each start. |
| [00252-path-position](./00252-path-position/) | Blocked before the longer comparison | Giving the original 8K bytes codes for positions 8K–16K raised loss from about 0.78 to 4.27 and 4.29 bits/byte. All three longer code repairs failed. |
| [00253-path-descend](./00253-path-descend/) | Passed smaller queue | Family kept 199 and 204 wins at 8× and 190 and 197 at 16×, using under 15% of Broad’s ranking slots. Keeping only the latest children missed the accuracy limit. |
| [00254-path-learn](./00254-path-learn/) | Negative for recovery and retention | Dense reached 3 and 6 of 128 pairs at 16K after 1,000 updates. Later-half cost fell to 2.41 and 2.23 bits/byte. Original 8K loss rose for all readers. |
| [00255-path-values](./00255-path-values/) | Negative for keys alone | Archived keys with parent values won 131 and 131 pairs versus 203 and 199 for Key4 and 79 and 79 for Base. Exchanging final sibling values gave 50 and 30. |
| [00256-path-detail](./00256-path-detail/) | Passed quantized sibling details | Detail8 kept all 203 and 199 Key4 wins with zero pair changes at 13.28% of archived value bytes. This excludes the unchanged keys, live slots and workspace. |
| [00257-subword-corpus](./00257-subword-corpus/) | Passed all splits | 10,000 text IDs restored all 1,647,312,899 open bytes. The uint16 payload occupied 48.42% of the original file size. |
| [00258-subword-dense](./00258-subword-dense/) | Passed replanned measurement | The reader won 118/128 nearby, 93/128 farther and 160/256 transfer pairs. The FP64 measurement passed after an FP32 reduction failed. |
| [00259-subword-slots](./00259-subword-slots/) | Negative on hard symbols | Vector recovered 97.96% of eight-ID spans, Mean 98.10%. Vector slot one carried the back half. Hard sent the same pair for every input. |
| [00260-subword-events](./00260-subword-events/) | Negative on event retrieval | Every clause unpacked exactly in both continuous arms, yet cosine picked the reversed transfer on all 4,216 changed-order trials per arm. |
| [00261-subword-prior](./00261-subword-prior/) | Negative on role transfer | Vector recovered 97.52% of eight-ID spans and repeated every reversed-order mistake. Hard used 8,909 pairs against one from scratch. |
| [00262-subword-bits](./00262-subword-bits/) | Passed at three bytes | Spread used 4,080/4,096 symbols and recovered 52.81% of subwords, 6.25% of whole spans. Matched interventions passed for all three remedies. |
| [00263-subword-recursion](./00263-subword-recursion/) | Both passed | Mean recovered 1,023/2,048 complete 64-ID spans, Vector recovered 301. Both roots cost 1,024 bytes versus 128 in the input. |
| [00264-subword-rate](./00264-subword-rate/) | Passed at 12 bytes | With the same parameter count, four groups per slot recovered 11,074/16,384 full spans. Opposite-order transfer search reached only 11.57%. |
| [00265-subword-consequence](./00265-subword-consequence/) | Passed on designed transfers | Predicting a scripted return fixed 4,216/4,216 reversed-order choices with frozen detail. The name-order control fixed zero. |
| [00266-subword-precision](./00266-subword-precision/) | Negative | Mean kept 93.56% of tokens at 256 bytes, 36.35% at 128 and 10.05% at 64. All packets remained distinct at every rate. |
| [00267-subword-animals](./00267-subword-animals/) | Negative | Vector recovered every tested animal and action label. Searching across voice and position scored 25.26% against 25% chance. Dense contextual features reached 37.47%. |
| [00268-subword-holdout](./00268-subword-holdout/) | Balanced word panel | 64 disjoint episodes passed the automated word screen. A blinded reading flagged 21 for possible indirect mentions and reserved a balanced 40 for sensitivity. |
| [00269-subword-natural](./00269-subword-natural/) | Negative | Vector recovered all 512 animal words yet matched related ones 25.59% of the time, 23.75% on the preselected stricter subset. |
| [00270-subword-binary](./00270-subword-binary/) | Partial | Learning through a 64-byte root recovered 69.86% of tokens and no full passages. Two-bit roots restored 91.78% at 128 bytes. |
| [00271-subword-roles](./00271-subword-roles/) | Five of six passed, overall negative | Original grammar transferred to new names. The altered construction “gave B the object” failed all 2,112 full searches in each actor set in a post hoc check. |
| [00272-subword-categorical](./00272-subword-categorical/) | Negative at 10k | The shared discrete tree stopped at 10k. Leaf recovery fell to 29.45% and 2,048 distinct roots recovered 12.45% of tokens. |
| [00273-subword-future](./00273-subword-future/) | Forecast passed, search negative | Future found 4,663 of 8,192 true successors among four choices. Natural animal search tied Raw at 25.59%. Shift nearly collapsed despite 8,113 unique keys. |
| [00274-subword-protected](./00274-subword-protected/) | Negative | The protected leaf stayed at 93.90%, but the 12-byte root restored 8.00% of 64 tokens versus 18.04% from one retained leaf and common guesses. |
| [00275-subword-synopsis](./00275-subword-synopsis/) | Insufficient sample | Only 56 of 64 required hard synopsis groups survived. Character trigrams got 60.27% on tied-stem pairs. |
| [00276-subword-open](./00276-subword-open/) | Search failed | Mean root 50.10%, opening to the query depth 53.42%, real children 53.91%. Character trigrams got 61.04%. |
| [00277-subword-contrast](./00277-subword-contrast/) | Transfer failed | Contrast reached 75.98% four-way successor choice versus 56.92% for MSE. Natural animal transfer still failed at 24.61%. |
| [00278-subword-expanded](./00278-subword-expanded/) | Qualified | The six-shard sample passed. Character trigrams alone won 61.04% against equally overlapping rivals in 128 hard episodes. |
| [00279-subword-depth](./00279-subword-depth/) | Depth limit | The trained tree reached 98.31%, 92.46% and 71.24% at 64, 128 and 256. Only 40.71% of IDs outside the frequent 100 survived at 256. |
| [00280-subword-trits](./00280-subword-trits/) | Below target | Hard 96 and 103-byte roots restored 85.45% and 85.94% of 64 IDs. Only 6 and 11 whole passages survived out of 2,048. |
| [00281-subword-matched](./00281-subword-matched/) | Qualified | The matched set passed. On 4,096 reserved stories lexical search reached 52.06% with the next span and 78.60% with the synopsis. |
| [00282-subword-repair](./00282-subword-repair/) | Fixed-width pass | Sign plus exact corrections beat bare 14-bit IDs. Simpler radix and Huffman files beat it even without charging its learned reader. |
| [00283-subword-bridge](./00283-subword-bridge/) | Search below target | Fitting a projection to synopses raised hard pair search from 50.10% to 59.67%. Next got 53.03%. Trigrams still scored 61.04%. |
| [00284-subword-adapt](./00284-subword-adapt/) | Search only | The adapted Synopsis key passed at 67.29%, but its reader recovered 0.58% of new and 14.41% of old text. Next scored 56.64% on hard pairs. |
| [00285-subword-handoff](./00285-subword-handoff/) | Role test failed | F284 Synopsis paired related nouns at 80.44% and reversed roles at chance. F284 Next also matched nouns at 81.21%. |
| [00286-subword-keyrate](./00286-subword-keyrate/) | 48-byte key passed | Fitted 48-byte addresses retained hard retrieval within five points. The random 48-byte sign control scored 66.94% versus 65.23% fitted. |
| [00287-subword-context](./00287-subword-context/) | Below target | Adding eight exact IDs to Hybrid helped but cost 2.241 bits per future ID against 2.083 for a slightly cheaper real suffix. |
| [00288-subword-edits](./00288-subword-edits/) | Inconclusive | Both F259 readers edited 2,560 of 2,560 nouns without collateral damage. No analogy worked. Both recursive readers lost Kate throughout. |
| [00289-subword-preserve](./00289-subword-preserve/) | Both passed | The two-format reader got 98.63% old and 97.23% new token accuracy, with 65.53% hard search. Practicing only new writes gave 33.82% on old ones. |
| [00290-subword-neighbors](./00290-subword-neighbors/) | Family test passed | Four-way cross-word animal retrieval reached 60.42% with Next and 47.92% with Synopsis. Only the 48-byte Synopsis fit met all discrete requirements. |
| [00291-subword-dictionary](./00291-subword-dictionary/) | Small gain, target missed | At 96 bytes Learned reached 86.06%, Fixed 85.57% and Hybrid 85.51%. Only 14/2,048 Learned passages survived intact. |
| [00292-subword-integrity](./00292-subword-integrity/) | Regression confirmed | F263 Mean lost 810 of 5,281 eligible IDs at the leaf. First natural occurrences confirmed 763 of 776 represented losses. |
| [00293-subword-prefix](./00293-subword-prefix/) | Direct prefixes failed | Each direct prefix lost to 48 recent IDs. Mean as a prefix followed 0/512 name edits in both directions and its reopened text followed 333. |
| [00294-subword-reopen](./00294-subword-reopen/) | Routing pass | Opening the least certain quarter scored 79.60%, beating random at 78.01%. Two halves from the outset reached 92.46% at equal read cost. |
| [00295-subword-rowrepair](./00295-subword-rowrepair/) | Rollback failed | Restoring the old word table broke 4,348 of the 4,356 correct Mean markers. Restoring only input lengths helped 22 and damaged 68. |
| [00296-subword-prevention](./00296-subword-prevention/) | Partial protection | Uniform cut vocabulary losses from 813 to 274. Freeze left 144 but cut exact passages to 21.34%. Neither read old leaf packets well. |
| [00297-subword-roleprobe](./00297-subword-roleprobe/) | Adapted role probe failed | The supervised role probe reached 49.81% on the Synopsis search key, 68.97% on the F263 root and 97.00% on isolated F263 events. |
| [00298-subword-edges](./00298-subword-edges/) | Hard edges hurt | Four hard writes and three hard expansions restored 60.20% of subwords, with 2,048 distinct roots and zero exact children. |
| [00299-subword-adjacent](./00299-subword-adjacent/) | Family test passed | Training on raw consecutive text reached 49.70% four-way animal retrieval. Protected got 46.73% and preserved old and new reads. |
| [00300-subword-unfold](./00300-subword-unfold/) | Overall failed, held locations improved | Predicting four child messages raised held-location roles from 50.23% to 68.49%, with no overall gain. Four stored children reached 86.04%. |
| [00301-subword-retrieve](./00301-subword-retrieve/) | Two-block search failed | Two learned reads and 160 recent real IDs each followed 127/512 paired edits. Recent predicted stories better. Known locations gave 352 wins. |
| [00302-subword-roletransfer](./00302-subword-roletransfer/) | Copy gain only | Uniform fixed 688 and damaged 78 argument triples. Expanded role accuracy stayed around 68%. Freezing the word table hurt both. |
| [00303-subword-samepacket](./00303-subword-samepacket/) | Same packet passed | Both selected the correct family and returned exact text on 150/336 requests from one saved root. Next located 203 and returned zero intact. |
| [00304-subword-compact](./00304-subword-compact/) | Joint screen passed | A 96-byte record reached 61.33% on hard pairs. Counting wrong addresses as zero, it returned 53.74% of target passage IDs vs 43.48% uniform. |
| [00305-subword-roundtrip](./00305-subword-roundtrip/) | Mean stable | Mean stayed at 98.00% correct after 16 rewrites, with 1,025 wrong fixed points. Hybrid fell to 73.65% and Edges to 22.28%. |
| [00306-subword-symbols](./00306-subword-symbols/) | Literal matches failed | Literal ID overlap gave 26.12%. Keeping just the contributions from unequal fields retained 50.30% on related animal words. |
| [00307-subword-descent](./00307-subword-descent/) | Expansion passed | One merged root still located 50.31% but returned 31.72% exactly. Choosing one half early scored 44.16% and 27.48%. |
| [00308-subword-second](./00308-subword-second/) | Selective gate missed | At 54.56% second openings the half gap gave 30.47% joint versus 30.67% full. The location advantage over random remained uncertain. |
| [00309-subword-categories](./00309-subword-categories/) | Panel rejected | Twenty-five of 768 excerpts from different stories matched 16-ID training windows. The eight-way panel failed before scoring. |
| [00310-subword-breadth](./00310-subword-breadth/) | Eight-way test passed | Adjacent reached 26.30% against 12.50% chance across eight word groups. Both selected and reproduced 26.43% exactly. |
| [00311-subword-recheck](./00311-subword-recheck/) | Recount passed | G4 recovered 51.26% of absent phrases vs 67.59% overall. Replacing one Mean slot spliced the two intact decodes in 99.82% of positions. |
| [00312-subword-widerate](./00312-subword-widerate/) | Short key passed | The 48-byte dictionary got 37.63% against 34.90% full and 14.99% counting shared symbols. No exact sentences returned. |
| [00313-subword-filtered](./00313-subword-filtered/) | Panel qualified | Excluding exact matches and resampling found another two matches, then one, then zero. All 768 excerpts qualified for eight-way search. |
| [00314-subword-dose](./00314-subword-dose/) | Vocabulary preserved | Exact passages rose from 1,023/2,048 to 1,649 and 1,843 with four and eight random substitutions. Old leaf messages failed. |
| [00315-subword-countwords](./00315-subword-countwords/) | Count baseline passed | Co-occurrence counts got 27.86% vs 26.30% for Adjacent. Supplying the relevant word position lifted the count score to 65.89%. |
| [00316-subword-doseroles](./00316-subword-doseroles/) | Role test improved | Four reached 78.07% in supervised handoff matching and 60.59% jointly. Eight copied more but missed the role interval. |
| [00317-subword-borrow](./00317-subword-borrow/) | Old edits failed | Own edits worked in 99.57% for Uniform and 97.97% for Freeze. Borrowed edits gave 3.20% and 48.83%. Analogies still failed. |
| [00318-subword-align](./00318-subword-align/) | Linear transfer missed | A 512-dimensional linear map transferred no exact edits into Uniform. Rigid transfer to Freeze reached 76.02% edits and only 0.12% full messages. |
| [00319-subword-tight](./00319-subword-tight/) | 96-byte target missed | Eight improved 96-byte root recovery from 86.06% to 86.55%. Only 12 of 2,048 passages were exact. |
| [00320-subword-tworeaders](./00320-subword-tworeaders/) | Old markers restored | Old markers rose from 36 to 7,727 of 7,808 with original writes on current data. Clean passage recovery fell 2.73 points. |
| [00321-subword-repeat](./00321-subword-repeat/) | Copying gain repeated | A second pair improved exact 64-ID recovery from 55.37% to 91.02%, fixing 758 passages and breaking 28. |
| [00322-subword-backread](./00322-subword-backread/) | Old phrases restored | Dual decoded 8,733 of 8,747 absent old phrases, fixing 258 and breaking two. The original reader decoded none of Dual’s. |
| [00323-subword-deploy](./00323-subword-deploy/) | Full read passed, search missed | Opening all Eight messages recovered 372/512 names. Searching for two got 146 and hurt story loss. Providing the location gave 414. |
| [00324-subword-deepcopy](./00324-subword-deepcopy/) | Negative | Continuing random replacements kept 89.99% exact 64-ID messages and hurt 256-token accuracy by 4.52 points versus clean training. |
| [00325-subword-suffix](./00325-subword-suffix/) | Negative | Protecting 96 recent positions left 108/384 paired wins versus 116 for Recent and 329 with the cue supplied. Ordinary cost rose 0.006 bits. |
| [00326-subword-lexicon](./00326-subword-lexicon/) | Positive | 18-byte symbol sets found 29.30% of groups and 25.91% with exact return. Rotated training found 10.88%. No clear advantage over counts. |
| [00327-subword-sibling](./00327-subword-sibling/) | Negative | Masked sibling recognition reached 39.49% with 94.14% fresh whole roots. Group matching stayed at chance. Even copy alone lost old messages. |
| [00328-subword-fresh](./00328-subword-fresh/) | Positive | With 32 fresh nouns, counts found 27.21% in eight choices and 28.28% related in the nearest ten among 372, excluding same words. |
| [00329-subword-recall](./00329-subword-recall/) | Positive | Forecast mass located 87.89% of earlier mentions on eligible repetitions, saving 0.221 bits vs capitalization. Unrelated histories cost 0.023 extra bits. |
| [00330-subword-referent](./00330-subword-referent/) | Negative | Only three of eight symbols transferred broadly. Removing 304 reduced instrument retrieval from 26.21% to 17.74%. |
| [00331-subword-neighborhood](./00331-subword-neighborhood/) | Positive | Fixed learned addresses transfer. The 18-byte symbol set reached 35.94% top-ten precision among 372 excerpts and 48-byte dictionary geometry gave 45.77%. |
| [00332-subword-align](./00332-subword-align/) | Negative | Direct comparison found 22.53% and 25.39% on two galleries. Adding teacher prediction hurt both while recognizing 52.23% of hidden neighbors. |
| [00333-subword-wordindex](./00333-subword-wordindex/) | Inconclusive | With no repeat filter the guard saved only 0.000063 bits per target. Just 210/65,536 predictions met the repetition criterion. |
| [00334-subword-signatures](./00334-subword-signatures/) | Positive | Four IDs classified 38.16% on 32 different nouns, up from 26.15% with one. Full binary prototypes reached 50.26%. Labeled readout on reused stories. |
| [00335-subword-multistep](./00335-subword-multistep/) | Negative | Supervising generated descendants raised cosine to 0.937 while 256-ID readback fell 0.44 points to 68.52%. The wrong sibling also became more similar. |
| [00336-subword-beam](./00336-subword-beam/) | Positive | Grouping boosted top-ten recall to 64.19% at 102/384 comparisons. FP16 parents made the address store over 15 times larger. |
| [00337-subword-mentor](./00337-subword-mentor/) | Negative | Predicting an association teacher reached 16.41% and 23.70%. Visible imitation did better at 20.70% and 30.34%, but missed the first panel and copy tolerance. |
| [00338-subword-tinyindex](./00338-subword-tinyindex/) | Positive | At 384 records, 48-byte parent keys retained 98.76% of F336 recall. Direct signs kept 96.02% with 64 bytes. |
| [00339-subword-indexscale](./00339-subword-indexscale/) | Positive | Grouped search retained 72.34% of ten nearest neighbors with 430 scores for 98,304 records. Original order retained 10.68%. |
| [00340-subword-fork](./00340-subword-fork/) | Inconclusive | Fork raised eight-way forecast recognition to 56.15%. Detach kept search closer to Paired and recognized 52.94%, but both missed 25% on the first word panel. |
| [00341-subword-forest](./00341-subword-forest/) | Negative | During background merges recall reached 58.32% with 430 comparisons. Widening to 794 scores recovered 71.18%. Small runs suffered. |
| [00342-subword-resume](./00342-subword-resume/) | Positive | Character triples located 92.02% among four stories and saved 0.08247 bits over the suffix alone. Learned signs reached 92.93%. Likelihood reached 100% on contiguous resumes. |
| [00343-subword-breadth](./00343-subword-breadth/) | Positive | Two eight-bit messages beat one full-precision root at the same bytes, 91.68% vs 68.97%. Grouping 512 IDs gave 91.54% for twice the budget. |
| [00344-subword-direction](./00344-subword-direction/) | Negative | With two true neighbors, asking for the opposite direction changed only 4.45% of Mixed choices. Balanced accuracy was 50.70%, below Sibling’s 54.99%. |
| [00345-subword-twoside](./00345-subword-twoside/) | Negative | Training on both real neighbors improved independent requests to 56.14%. Only 13.76% of predictions correctly distinguished both directions. |
| [00346-subword-fourbits](./00346-subword-fourbits/) | Positive | At 1,024 bytes per 256 IDs, four-bit training on unpredictable substitutions restored 99.70% and 276 whole passages. Reading old writes fell to 3.50%. |
| [00347-subword-entry](./00347-subword-entry/) | Inconclusive | Late records got 21.88% of their nearest hits, versus 66.78% in the oldest position. Protecting them raised recall to 28.56% with an uncertain overall cost. |
| [00348-subword-gap](./00348-subword-gap/) | Positive | Across a 32-token gap, character triples found 90.11% among four and saved 0.06678 bits per ID. First-token likelihood fell to 29.31%. |
| [00349-subword-votes](./00349-subword-votes/) | Negative | Adding neighbors’ next-token votes hurt across all four lookups. The pilot chose the unchanged reader for every one. |
| [00350-subword-grouping](./00350-subword-grouping/) | Positive | Grouping 64 word profiles without category labels put the right category nearest for 27 words against 8 expected. Weather and instrument branches were strong. |
| [00351-subword-origin](./00351-subword-origin/) | Positive | Neutral contexts alone gave 52.03% purity and 67.19% other-bank accuracy. Literal bags did better at 61.07% and 75%. |
| [00352-subword-storybank](./00352-subword-storybank/) | Positive | Among 6,144 passages, guarded tree retrieval saved 0.01038 bits per ID when the true record was present and cost 0.00019 when absent. Forced insertion hurt. |
| [00353-subword-placement](./00353-subword-placement/) | Positive | Matched noun retrieval across sets reached 59.38% using the key versus 31.25% for the message. All 50,688 Paired passages decoded exactly. |
| [00354-subword-relative](./00354-subword-relative/) | Positive | Separate past and future projections raised independent direction accuracy from 56.14% to 86.93%. Joint assignment reached 92.14%, versus 52.97% using the wrong visible passage. |
| [00355-subword-hidden](./00355-subword-hidden/) | Negative | The reader’s hidden state yielded better voters. A 0.5% memory share saved 0.000893 bits per ID, well below the threshold. |
| [00356-subword-carriage](./00356-subword-carriage/) | Positive | The mean key of four reopened pieces retained .4935 noun purity, 62.50% related words and 95.20% intact edited pieces. Projecting the root got only 45.31% related words. |
| [00357-subword-bitdepth](./00357-subword-bitdepth/) | Negative | A pair of 128-ID messages recovered 76.04% in 384 bytes versus 25.59% without precision training. No 128-ID span was intact. Lossless Huffman averaged 291.04 bytes per passage. |
| [00358-subword-actions](./00358-subword-actions/) | Positive | The category screen transferred to verbs and adjectives. Subtracting a neutral second read improved one-occurrence accuracy from 23.1% and 20.7% to 37.3% and 47.3%. |
| [00359-subword-ordering](./00359-subword-ordering/) | Positive | Split got 56.73% of four shuffled fragments in order when touching. With gaps that fell to 6.15%, near the 4.17% chance rate. Student-only scoring was similar. |
| [00360-subword-longrecall](./00360-subword-longrecall/) | Positive | With 96 missing subwords and 24,576 candidates, combining the tree with rare text matches found 24.09% in four. Rare text alone found 25.20% and cost less. |
| [00361-subword-shortcut](./00361-subword-shortcut/) | Positive | A shortcut recovered the reopened search quality and passed the group screen. Computing the average from original children at write time still lifted individual retrieval from 17.48% to 58.08%. |
| [00362-subword-separate](./00362-subword-separate/) | Negative | Separate projections preserved 87–88% direction and gained four to five points on both word sets. Private missed one word floor. Isolated lost over five points of direction on the second run. |
| [00363-subword-homographs](./00363-subword-homographs/) | Mixed | Paired matched 94/128 uses of ambiguous nouns versus 78 with subword counts. It still got 89 with those nouns replaced. Grammar fell to 67 against a simple 107. |
| [00364-subword-reencode](./00364-subword-reencode/) | Positive | With 99.805% of subwords recovered, re-encoding lifted parent retrieval from 16.81% to 57.82%, near 58.08% at write time. Predicting the original key from a closed parent gave 43.33%. |
| [00365-subword-prekeys](./00365-subword-prekeys/) | Negative | The tree of original child keys added seven correct distant passages and displaced 89 of Rare’s 387. Prediction savings fell from .00591 to .00513 bits per ID, with an uncertain difference. |
| [00366-subword-distance](./00366-subword-distance/) | Negative | Teaching prediction across a gap gained 1.29 points for Blend and 2.86 for Far. Local order lost 19.95 and 50.39 points. Fresh exact copying stayed above 89%. |
| [00367-subword-shortbits](./00367-subword-shortbits/) | Matched comparison passed | Four shorter roots beat two longer roots by 5.70 points at 384 bytes and 6.21 at 512. The best matched accuracy was 90.75%. Lossless Huffman needed 291.04 bytes on average. |
| [00368-subword-attachments](./00368-subword-attachments/) | Negative | When both meanings appeared in both texts, Paired got 245/256 aligned and 7/256 reversed. The text was intact. Supplying a separate key per named actor gave 81.25%. |
| [00369-subword-chronology](./00369-subword-chronology/) | Positive | Full text got 98.57% touching and 11.28% with gaps, versus 56.63% and 6.18% for Split without teacher targets. Ignoring boundary costs gave 14.86% across gaps. |
| [00370-subword-offset](./00370-subword-offset/) | Negative | Training with lexical distractors gave 389 hits against Rare’s 387, costing .00251 extra bits per prediction. Random distractors raised hits to 442, but the gain in prediction was uncertain. |
| [00371-subword-longpieces](./00371-subword-longpieces/) | Mixed | The 16-ID predictor ordered 56.23% from original children but 34.30% from recovered children. The closed 32-ID parent got 5.21%. Re-encoding kept the original rate. |
| [00372-subword-binding](./00372-subword-binding/) | Blocked | Two of 4,608 child reads failed the required exact reconstruction. They were one sentence in two orders. No actor training ran. |
| [00373-subword-scales](./00373-subword-scales/) | Passed | Sharing prediction training across two tree levels raised direct 32-ID ordering from 5.19% to 49.01%. Short accuracy fell from 68.64% to 62.83%. No whole earlier roots survived. |
| [00374-subword-usefulbits](./00374-subword-usefulbits/) | Negative | The best new 824-byte message gave 250 paired wins against 372 with 823 bytes of exact recent text. RandomFour matched all 374 wins in count but needed 2,104 bytes. |
| [00375-subword-actors](./00375-subword-actors/) | Negative | Matching synthetic pairs let a new readout align all 5,120 actor pairs on two main panels. Choice accuracy reached 81–83%. The required ten-point advantage over controls failed. |
| [00376-subword-width](./00376-subword-width/) | Inconclusive | Searching 64 branches raised correct shortlists by 10.03 points over a literal lookup. The extra .00088 bits saved per ID remained uncertain. The reader refused 803 correct winners. |
| [00377-subword-handoff](./00377-subword-handoff/) | Negative | The matcher picked 84.64% correctly in matching forms but 16.08% on reversed roles. No inverse pair was correct in both directions. All 1,792 sentences decoded exactly. |
| [00378-subword-seller](./00378-subword-seller/) | Negative | An explicitly taught role matcher got 99.71% on new symbols in familiar constructions. Inverse transfers reached 33.20% on new verbs and 19.53% on charged versus paid. |
| [00379-subword-arrange](./00379-subword-arrange/) | Passed | A reader trained to order pairs of frozen messages reached 17.64% exact with 16 subwords missing at each join, versus 13.31% judging each separately. The original local predictor still won on touching pieces. |
| [00380-subword-accept](./00380-subword-accept/) | Negative | Calibrating the reader nearly doubled prediction savings. Two reader costs did about as well as adding learned similarities. No clear prediction gain came from those similarities. |
| [00381-subword-traverse](./00381-subword-traverse/) | Passed | With an exact quote, opening one path found 97.45% of the locations in a 192-byte root. Exact eight-ID answers reached 12.24% versus 12.53% with the address supplied. |
| [00382-subword-alias](./00382-subword-alias/) | Negative | With the words hidden, four contexts produced 31.77% verb and 28.65% adjective classification. Combining them located 8.99% of 64 new instructions. TF-IDF reached 9.84%. |
| [00383-subword-finalists](./00383-subword-finalists/) | Passed | Checking two of four candidates preserved 93.75% of continuation savings with 41.92% fewer reader positions. The paired lower bound barely cleared the target. Median retention across 24 alternative splits was 88.32%. |
| [00384-subword-switchboard](./00384-subword-switchboard/) | Negative | The local score often looked strong on interrupted fragments. Switching lost 1.05 points to the original predictor. The alternative fixed mixture reached 30.22%, against 33.72% told the distance. |
| [00385-subword-fusion](./00385-subword-fusion/) | Negative | Combining literal and learned scores gave 33.07% against 30.73% for literal alone. The interval covered zero. The placement of 16 support words gave 18.75% versus 18.72% for random placements. |
| [00386-subword-confirm](./00386-subword-confirm/) | Passed | Two checks retained 95.21% of the four-check benefit on 3,840 new stories. The smaller reader budget helped again. The learned search advantage over literal matching remained uncertain. |
| [00387-subword-sidecue](./00387-subword-sidecue/) | Negative | A clean quote helped repair a continuation. The routed reader got 13.81% exact versus 12.94% for denoising. It fixed 2,771 and damaged 1,745 original answers. |
| [00388-subword-transferread](./00388-subword-transferread/) | Passed transfer | Changing the frozen writer from copying to hidden prediction raised touching order from 37.34% to 61.22%. Split reached 68.91% touching but 9.71% with gaps. |
| [00389-subword-streambank](./00389-subword-streambank/) | Passed | With ongoing writes and hidden distances, Two saved .01954, .01402 and .01353 bits at gaps 0, 32 and 96. Rebuilding the learned indexes cost more than all queries and reads. |
| [00390-subword-reassemble](./00390-subword-reassemble/) | Negative | The short specialist sorted 22.94% of eight touching pieces exactly. A two-level writer got 15.18% using child forecasts and 14.22% after adding candidate parents. |
| [00391-subword-hedge](./00391-subword-hedge/) | Passed | When a passage was accepted, averaging its predictions with recent text kept 99.00% and 97.20% of savings. Abstaining on the rest limited the extra reader positions to under 1.7%. |
| [00392-subword-donor](./00392-subword-donor/) | Passed | Tree Soft saved .01876 bits per subword when present, .00385 more than literal retrieval. Swapping the same winners among questions cost .00561. Rotating the two halves preserved most of the gain. |
| [00393-subword-repairloss](./00393-subword-repairloss/) | Negative | Text-only correction recovered 9,553 whole answers. Adding a hidden target lost 505 on net. The latent-only checkpoint stopped at 4,000 updates. |
| [00394-subword-gaptransfer](./00394-subword-gaptransfer/) | Negative transfer | Giving a writer equal practice at both distances yielded 9.51% ordering across gaps, against 9.66% on Near. Accuracy on touching pieces fell from 74.38% to 67.01%. |
| [00395-subword-streammix](./00395-subword-streammix/) | Mixed transfer | With 96 subwords missing, mixing the two views raised savings from .01353 to .02041 bits per subword. The tree beat matched literal retrieval at gaps 32 and 96. Its advantage at zero was uncertain. |
| [00396-subword-stableforecast](./00396-subword-stableforecast/) | Passed one update | Practicing the old format on current text restored 1,920/2,048 earlier roots against zero for ordinary two-level training. Of 1,870 correct earlier reads, 26 broke. Parent order reached 50.38%. |
| [00397-subword-unitread](./00397-subword-unitread/) | Negative scale repair | Normalizing hidden-only predictions left 101 complete answers, down from 102. Undoing a synthetic stretch recovered 1,800 answers. Length mattered but could not explain the failure. |
| [00398-subword-twinroots](./00398-subword-twinroots/) | Passed at equal bytes | Two smaller roots returned 13,964 of 65,536 eight-subword answers at the right address versus 8,022 for one at 192 bytes. Nearly all the gain was in decoding. |
| [00399-subword-ordercost](./00399-subword-ordercost/) | Passed continuation | Putting the predicted final piece last captured 93.84% of the ordering gain. Just 16 true recent subwords beat all 128 in predicted order by .10606 bits per subword. |
| [00400-subword-backtrack](./00400-subword-backtrack/) | Negative on names | Two preceding records raised Tree Soft name wins from 10 to 53 of 384. They gained 46 distant wins and one nearby but gave up 110 near wins relative to the recent window. |
| [00401-subword-weightupdate](./00401-subword-weightupdate/) | Negative on universal gain | A fixed mix captured most of the gain from two views. At gap 96, savings rose from .01353 to .01852 bits per ID, then to .02041 with online updates. |
| [00402-subword-pinned](./00402-subword-pinned/) | Passed earlier order | Given the latest 16 subwords, ordering the other seven pieces saved .07425 bits per target, 71.15% of the remaining opportunity. Walking greedily got 66.03% of that saving. |
| [00403-subword-generations](./00403-subword-generations/) | Latest failed, First passed | The original writer read 1,946 of 2,048 oldest records against 1,757 when protecting the latest. Touching 32-ID order reached 58.25% and 58.03%. |
| [00404-subword-protected](./00404-subword-protected/) | Negative on matched cases | Protecting 160 subwords retained all 116 near wins and added 28 distant wins. Just 8 repeated the earlier 46. Literal lookup added 29. |
| [00405-subword-bankread](./00405-subword-bankread/) | Passed shortlist | With all 16,384 halves in competition, first choice found 25.29%, top 16 found 61.53%. Correct location plus complete answer fell to 5.55%. |
| [00406-subword-keydrift](./00406-subword-keydrift/) | Negative on old keys | Practice read 1,920 old records exactly but retrieval fell from 24.80% to 11.58%. Rebuilding the keys from those roots restored 39.38%, near 39.51% from fresh originals. |
| [00407-subword-fallback](./00407-subword-fallback/) | Passed on matched names | Extending only the recent fallback raised Tree Soft wins from 53 to 163 of 384. It kept 114/116 near wins and 45/46 earlier distant wins. Rare scored 157. |
| [00408-subword-payload](./00408-subword-payload/) | Negative learned payload | A 96-byte learned root kept 45.65% of the prediction benefit. A literal 95-byte tail kept 85.66%. All 64 IDs fit in about 76 bytes on average with variable-length coding. |
| [00409-subword-keymap](./00409-subword-keymap/) | Passed query map | Pairs of old and new keys from current text let a ridge map recover 59.74% of the decline against the original index. It raised retrieval to 19.48%, still below a full refresh. |
| [00410-subword-rerank](./00410-subword-rerank/) | Passed reranking | Scoring child keys on 16 candidates before opening one path raised correct passage from 25.24% to 50.10% and complete answers in place from 5.55% to 10.72%. |
| [00411-subword-pairpractice](./00411-subword-pairpractice/) | Passed on three formats | Practicing with both writers preserved 1,942 original, 1,931 intermediate and 1,943 fresh records of 2,048 each. It broke 15 previously correct original reads. |
| [00412-subword-packetbeam](./00412-subword-packetbeam/) | Negative at small budget | Grouped search at 382 comparisons kept 41.35% of dense joint answers. With 1,182 it kept 69.83%. At 382 it beat chronological grouping 2,905 to 571. |
| [00413-subword-freshnames](./00413-subword-freshnames/) | Passed new stories | On 192 new stories the 160-subword fallback kept 59 recent and 22 older wins and added one. Tree reached 82 against 75 for literal search. |
| [00414-subword-indexbits](./00414-subword-indexbits/) | Both passed | Four-bit search kept 1,278 sources among two finalists against 1,283 at full precision and saved 74.30% of index bytes. Two bits retained 86.70% of prediction gain. |
| [00415-recsa-pool](./00415-recsa-pool/) | Replacement failed | Frozen F258, 800 pooler updates. Learned keys saved .13957 bits per subword over mean keys but trailed Dense by 86 of 512 name pairs. |
| [00416-subword-twotrees](./00416-subword-twotrees/) | Dual missed. Grouped passed | Of 11,520 source-present queries, splitting search by time and similarity lost 620 true finalists and gained 189 against similarity alone. The scrambled second tree gave a similar result. |
| [00417-subword-vintages](./00417-subword-vintages/) | Saved failed, refresh passed | After two changes, Pair found zero of 8,192 original targets when both dates competed. Refreshing all keys from old roots restored 45.02% against 45.14% from original text. |
| [00418-subword-bridge](./00418-subword-bridge/) | Transfer passed. Practical comparison missed | Seven adapters on 8,192 open stories. Sibling saved .1673 bits over copying and .2829 over an exchanged message with the same two final IDs. Both predictive writers lost to pooling. |
| [00419-subword-datecal](./00419-subword-datecal/) | Negative | Calibrating by writing date restored 833 original hits and lost 913 intermediate ones. Perfect date selection could reach only 15.00% on original targets, versus 45.02% after a rebuild. |
| [00420-recsa-adapt](./00420-recsa-adapt/) | Adaptation helped. Dense gap missed | At 800 matched updates Learned went from 285 to 377 paired wins against 377 dense. Its .0972 extra bits per token exceeded the .02 limit. Latest solved five. |
| [00421-subword-timeread](./00421-subword-timeread/) | Dual missed. Predecessor replication passed | On F407 and F413, Grouped Walk won 71/384 older pairs. The time index added three wins net and missed its twelve-win target. Replacing predecessors with unrelated context cost 66 wins. |
| [00422-subword-openquota](./00422-subword-openquota/) | Negative | Four refreshed candidates per date reached 1,989 original hits against 3,688 with a full rebuild. Even picking perfectly could reach only 2,630. Reopening 128 cost a full rebuild every eight queries. |
| [00423-recsa-kernel](./00423-recsa-kernel/) | Gather speed passed. Dense still faster | F415 frozen keys. Median 1K prefill fell from 82.82 to 7.07 ms. Dense took 3.00. Both 32K timings favored Dense. No long accuracy measurement. |
| [00424-subword-anchor](./00424-subword-anchor/) | Tree and direct missed | Ten adapters on 8,192 stories. Permuting the reader’s axes stayed within .02 bits. Separating the first ID instead of the last cost .4229. Tree with the last ID lost .2978 to pooling. |
| [00425-subword-indirect](./00425-subword-indirect/) | Search passed, prediction failed | For later passages with no four-ID source overlap, reindexing gave 124 of 531 original targets among eight from zero. Using the winner cost .11590 bits over Recent. Lexical found 320 and saved .08964. |
| [00426-subword-indexbatch](./00426-subword-indexbatch/) | Exact batching passed. Fewer refinements missed | Batched splits by depth reproduced all F421 probabilities and gave a 24.1× build speedup, 4.60× overall. Two projections saved only 10.49% over five and changed 235 paired results. |
| [00427-recsa-local](./00427-recsa-local/) | Joint target missed | Near4 saved .01996 bits per subword and fell from 377 to 352 paired wins. Near2 saved .01352 and kept 366. Neither cleared both requirements. |
| [00428-subword-peer](./00428-subword-peer/) | Adapted inconclusive. Frozen failed | Two TinyStories listeners, 48,421 updates each. Changing writers cost 1.55 and 1.46 bits per target frozen. Fitting six adapters cut peer penalties to .0063 and .0170. One upper bound reached .0223. |
| [00429-recsa-scale](./00429-recsa-scale/) | Speed passed from 65,536 | The fused tree beat dense prefill by 1.31× at 65,536 and 4.47–4.49× at 262,144 after losing at 32,768. It used 22% more temporary memory on a 3090. |
| [00430-subword-trust](./00430-subword-trust/) | Both criteria missed | Compared with Recent, gating six lexical plus two learned candidates saved .15710 bits per predicted subword on adjacent continuations. Missing cost .00685, over .005. Gated lexical alone saved .16069. |
| [00431-recsa-distance](./00431-recsa-distance/) | Distant recall failed | At 65,536 the tree won 76/128 when the extra stories preceded the name and zero when they interrupted the passage. Dense scored one and zero. The tree never opened the distant name in Gap. |
| [00432-subword-neighbor](./00432-subword-neighbor/) | Adaptive missed. Checking predecessors passed | Back saved .031568 bits per new subword against .029514 for Wide and .031054 for a margin switch. Checking predecessors costs 6 MiB extra per bank. A broken supplied reference stopped the first attempt. |
| [00433-recsa-backward](./00433-recsa-backward/) | Training fidelity and speed passed | Fused differentiation reduced 800 updates from 187.53 to 20.66–20.82 seconds, with .79 GiB peak against 8.80. Dense still led at 9.56 seconds. |
| [00434-subword-lexmap](./00434-subword-lexmap/) | Negative | A ridge fit on 2,048 aligned words removed 64.39% and 70.27% of the frozen penalty. Orthogonal identified 17.66% and 18.20% of held-out words but missed 80% recovery. Blind matching lost to a constant. |
| [00435-recsa-length](./00435-recsa-length/) | Interrupted recall missed, Dense local passed | Dense recovered 52 intact 4K pairs with longer training but solved zero across a break. The 4K-trained tree solved one interrupted pair and lost nine intact wins. |
| [00436-subword-backoff](./00436-subword-backoff/) | All three policies passed on replay | Strict refusal retained 94.50–94.57% of savings, harming only 4–6 of 2,048 missing cases. Causal blending kept 99.96–101.36%, with more small losses and a two-bit cap. Same F430 stories. |
| [00437-subword-backtest](./00437-subword-backtest/) | Fixed and Soft confirmed. Strict inconclusive | Both blends confirmed on 1,536 different stories without recalibration. Updating weights retained 100.07–102.49% of present savings. Strict missed the retention bound on Mixed. |
| [00438-recsa-force](./00438-recsa-force/) | Privileged access passed | The correct address raised 4K interrupted wins from 1 to 55, versus 15 for a neighboring group. At 16K the counts were 1, 45 and 5. This intervention needs a supplied address. |
| [00439-subword-timefold](./00439-subword-timefold/) | Both tests passed | Regroup used one summed key and chose 3,212 of 7,680 sources versus 2,565 with anchor keys. It saved .036267 bits per subword over recent input on the two F432 banks. |
| [00440-subword-courier](./00440-subword-courier/) | Natural continuation passed. Syntax blocked | On two panels a second language model reading Joint saved .1988 and .2028 bits over a recency-weighted mean. Predict gained .0123 and .0111 more but lost about 30 points of ordered readback. |
| [00441-recsa-locate](./00441-recsa-locate/) | Learned lookup passed | Learned retrieval raised interrupted wins from 1 to 26 at 4K and from 1 to 17 at 16K. It cost eight and five intact stories. Even correct first addresses still failed often. |
| [00442-subword-lifespan](./00442-subword-lifespan/) | Two snapshots passed. Latest failed | After three more changes First, Bookends and Rotate preserved all six formats. Latest kept only 11 perfect original reads despite 93.59% of subwords correct. |
| [00443-subword-repfold](./00443-subword-repfold/) | Both registered tests passed, long missing guard narrow | Regroup saved an extra .004894 bits at gaps 0 and 32 on F376. Its .004742 advantage at gap 96 passed, but dropping 39 partial-batch stories moved the missing-source lower bound to −.001032. |
| [00444-recsa-index](./00444-recsa-index/) | Both gates missed | The 16K content index solved 12/128 interrupted pairs for 18.83% of scan comparisons versus 17 with a scan. Time solved eight and shuffled grouping ten. |
| [00445-recsa-reread](./00445-recsa-reread/) | Copy missed retention, neighbors helped | Reading the 49-token passage raised 4K interrupted recall from 26 to 60 and 16K from 17 to 38. At 4K intact recall fell from 85 with recent text to 62, missing retention. |
| [00446-recsa-resume](./00446-recsa-resume/) | Both missed recovery | At 4K, Dense gained 32 interrupted wins but lost 34 intact versus matched intact practice. Tree gained seven and lost 37. Both solved zero interrupted pairs at 16K. |
| [00447-subword-padfold](./00447-subword-padfold/) | Prediction, paired controls and both missing-source limits passed | Full batches on all 1,396 stories left all source choices unchanged. Regroup gained .004822 bits at gap 96. The missing-source lower bound stayed above −.001 at −.000943. |
| [00448-recsa-accept](./00448-recsa-accept/) | Both blending goals missed | The adaptive gate put just 13.58% mean weight on retrieval at interrupted 4K queries. It solved 85 intact and 16 interrupted pairs against 82 and 48 for a fixed blend. |
| [00449-subword-chain](./00449-subword-chain/) | Four failed. Mixed MeanB passed | Four Joint messages cost .2126 and .3254 extra bits over one but saved .8500 and 1.0610 on early repeats over two. Three MeanB messages followed by 16 literals saved .03949 and .02646 bits over the latest 22 IDs. |
| [00450-recsa-near](./00450-recsa-near/) | Hard missed, blend retained, advantage uncertain | Relative blending retained 90% of each stronger view across all four settings. Its 4K gain over averaging was five combined pairs [−2, 12]. The primary hard rule missed at 16K. |
| [00451-subword-runs](./00451-subword-runs/) | Both online merges missed retention and coverage | Log kept 86.58% of Static savings. Linear merges kept 68.17%, below fixed chunks at 84.41%. Log chose 263 of the oldest 700 correctly, matching Static, but lost 50 wins in the newer half. |
| [00452-recsa-unseen](./00452-recsa-unseen/) | Relative retained, other gates missed | On 384 other stories Relative solved 270 intact and 170 interrupted at 4K. Its 24-win advantage over averaging shrank to nine over shifted weights. Bounded fell to 98 versus 118 interrupted wins at 16K. |
| [00453-subword-rehearse](./00453-subword-rehearse/) | Primary failed. Thirteen mixed passes | Joint Blend saved .2841 and .3690 bits when reading four messages over matched one-message training but cost .0770 and .0711 more when reading one. Three older MeanB messages plus 16 literals saved .0886 and .0790 over 22 literals. |
| [00454-recsa-varied](./00454-recsa-varied/) | Mixed practice failed | Mixing half intact and half interrupted examples recovered 11–16 intact pairs versus all interruptions. Every arm solved at most one interruption in 128 at 4K and zero at 16K. |
| [00455-subword-runfair](./00455-subword-runfair/) | All four missed 95% retention | Fair doubled slots for recent records but won only three more. Pages kept 92.24% of Static savings within O(N log N) total work. A half-finished page left the newest records unvisited in 27% of trials. |
| [00456-recsa-append](./00456-recsa-append/) | Passed incremental fidelity | Append one token at a time. At 65K a tree preserves 99.51% of full tree choices with immutable completed nodes. KV uses 439 MiB versus 256 dense. Rare loss shifts reach 3.06 bits at 4K. |
| [00457-subword-reindex](./00457-subword-reindex/) | Refresh and the separate lexical index passed | Saved keys recovered 1 of 1,536 original passages. Rebuilding from intact roots recovered 425 and lexical search 913. Lexical preserved at least 99.40% of literal savings. |
| [00458-recsa-latency](./00458-recsa-latency/) | Both timing modes passed | At 262,144 a fixed CUDA graph added known tokens in .349 ms for the tree versus 1.719 dense. Python dispatch gave 1.19 times throughput. Tree KV cost 1.71 times dense. |
| [00459-recsa-ordinary](./00459-recsa-ordinary/) | All missed ordinary cost | On 15,360 ordinary positions, Relative cost .1838 bits. Protecting every ID outside 404 name-like types cut cost to .02364 but left .61756 extra bits per actual name-like token. |
| [00460-subword-pageclose](./00460-subword-pageclose/) | Half inconclusive, Cap negative | Closing a half page lifted selections from 39 to 75 of 238. Earlier losses cancelled the forecast gain overall. Cap matched eager retrieval at full size with 29.8% fewer projections and kept 93.17% of static savings. |
| [00461-recsa-address](./00461-recsa-address/) | Access learned, recovery missed | 4K interrupted wins rose from seven to 34 versus 13 for displaced labels. Training the whole reader lost 25 intact wins and added .08493 bits on ordinary 4K targets against the start. |
| [00462-recsa-limit](./00462-recsa-limit/) | Primary and top choice missed | A .04-bit cap raised interrupted 4K name probability about fourfold and top-ten accuracy from 216 to 360 of 768. First choices stayed at 40. No fixed cap kept both recall and ordinary language. |
| [00463-subword-envelope](./00463-subword-envelope/) | 28-byte packet passed | JointBit and 14 literals saved .06114 and .08023 bits per subword over 16 literals at equal bytes and reader positions. Huffman saved .16072 and .16785 more with about 25 positions at those bytes. |
| [00464-recsa-compact](./00464-recsa-compact/) | Fidelity and size passed, routing failed | Storing live tree keys in BF16 preserved at least 99% of first choices at four lengths while reducing cache size by a third. At 65K only 814 of 2,048 queries kept all head paths. |
| [00465-recsa-permit](./00465-recsa-permit/) | Joint test failed, permission signal passed | The learned permission restored first choices after interruption, from 40 to 122 of 768 at 4K. Its ordinary cost was .00648 bits per token against .002 allowed. |
| [00466-subword-keypairs](./00466-subword-keypairs/) | Replication and matched pairs passed | JointBit saved .08555 bits over 16 literals in 8,192 fresh cases. Swapping learned signs within 2,048 pairs with identical keywords cost .24930 bits overall and .19835 on new targets. |
| [00467-subword-depthbudget](./00467-subword-depthbudget/) | Both reallocations negative | Keep the flat beam. Moving comparisons earlier cost 14 and five correct choices. Moving them later gained nine and lost 15. The flat beam reached 487 and 359 true records that final ranking discarded. |
| [00468-recsa-rolling](./00468-recsa-rolling/) | Advancing graphs passed | With a graph per carry depth the compact tree reproduced every eager logit in 10,240 generated steps. Switching key precision changed 31 of 32 stories by step 256. |
| [00469-subword-bitmerge](./00469-subword-bitmerge/) | Negative for the tree. Direct passed | At 28 bytes and 16 positions Direct saved .03546 / .03869 bits over recency. The binary tree missed its matched controls. Reusing the merge on four leaves raised costs. |
| [00470-recsa-strength](./00470-recsa-strength/) | All three joint tests negative | Absolute evidence and interruption classification both missed 162 paired wins at 4K. Ordinary loss increased by at least .00529 bits over Recent in every variant. |
| [00471-subword-tags](./00471-subword-tags/) | Compact and migrated addresses passed | 16 rare IDs plus one shared rarity table found 993 of 1,536. Rebuilding from G5 retained 99.78–100.24% of the gain. Eight IDs led on this panel. |
| [00472-subword-lexvote](./00472-subword-lexvote/) | Combined vote passed | Reranking only the second finalist lifted correct selections by 74 and 56 on two reused panels. Literal alone gained 139 and 119 but narrowly missed the missing-source lower margin on one. |
| [00473-recsa-sampled](./00473-recsa-sampled/) | Sampled throughput passed | Generating 256 actual samples at 262,144 gave 4.68× steady throughput in both sweeps. Tree first use took 27.57 seconds then .85 versus 5.04 then 5.03 for Dense. |
| [00474-subword-keychain](./00474-subword-keychain/) | Oldest-date repair passed, six-date balance failed | Mapping new queries to older keys raised the oldest coverage from 1 to 325 of 1,536 but reduced the newest from 503 to 41. Neither chain balanced six dates. |
| [00475-recsa-nominate](./00475-recsa-nominate/) | Joint tests negative, individualized gates positive | Single-name votes lost information. With the same evidence a broad correction reached 133 of 768 interrupted first choices, versus 109 from one name. Neither protected ordinary text. |
| [00476-subword-tagtest](./00476-subword-tagtest/) | Benefit confirmed, missing risk failed | Eight IDs beat sixteen by 77 hits and 0.00781 bits on 3,072 new questions. High weights went to wrong records 6.54% of the time with the source absent. |
| [00477-subword-edgewidth](./00477-subword-edgewidth/) | Binary primary missed. FP16 alternatives passed | Two 28-value FP16 children came within .00131 / .00231 bits of Direct at a fixed hard root. The 112-bit tree missed .01 tolerance. Earlier evidence helped in both. |
| [00478-subword-lexbank](./00478-subword-lexbank/) | Literal confirmed, no tree advantage | Keeping the learned first and voting by literal overlap on the second improved 819 to 956. Retrieving by rare terms first and using keys second found 988. |
| [00479-subword-budgetpost](./00479-subword-budgetpost/) | Budget passed, larger scale failed | Rescoring eight tags at 65,536 recovered 402 of 1,536 versus 408 exhaustive while reading 4.35× fewer postings. At 524,288 the same rule reached 136 versus 221. |
| [00480-recsa-layerwise](./00480-recsa-layerwise/) | Local text quality improved while name retention fell | Four exact local layers beat Dense by .02452 bits at 4K. They solved 66 intact pairs at 16K against 63 for the tree. All original questions fit in local reach. |
| [00481-subword-pairpost](./00481-subword-pairpost/) | All 221 source hits retained | Indexing pairs of eight tags retained every Full hit at 524,288 records but lost 417 at 1,024 where single matches still mattered. |
| [00482-subword-keymetric](./00482-subword-keymetric/) | Original weakness confirmed, two repairs failed | The first writer found only 93 of 1,536 original records using its own queries. Current queries with old keys found 117 and rebuilding found 447. Both metric changes failed. |
| [00483-subword-silence](./00483-subword-silence/) | Transfer narrowly missed, assignment passed | The new cutoff gave high weight to 31 wrong passages versus 201. Skipping the rest hurt 25 missing queries versus 2,654 but kept only 89.39% of the gain. |
| [00484-subword-edgepack](./00484-subword-edgepack/) | Four-bit child messages passed | Two 14-byte messages preserved useful prediction on three panels. At the same storage, rounding Soft28 beat the trained 112-sign model by .00846 / .00679 / .00881 bits. |
| [00485-recsa-onehead](./00485-recsa-onehead/) | One-head mechanism passed and retention failed | Changing 0.4844% of the Transformer taught a head to find 165 of 256 earlier mentions. Interrupted wins rose to 27 versus 12 displaced. Intact wins fell from 69 to 31. |
| [00486-subword-delayread](./00486-subword-delayread/) | Delayed benefit replicated, strict use fell sharply | With 96 hidden subwords, the true record won 2,328 of 3,150 times offered. Selective used 298 of those wins. Supplying it still saved 0.206 and 0.207 bits per subword. |
| [00487-subword-edgelevel](./00487-subword-edgelevel/) | Practiced recursion passed. Shallow retention inconclusive | Practicing a shared Q4 parent on four leaves saved .01071 to .01214 bits over matched short practice. Frozen transfer missed. Earlier repeats improved. New targets showed no clear gain. |
| [00488-subword-pairread](./00488-subword-pairread/) | Prediction preserved, permission failed | The pair index preserved Full forecast utility at 65,536 and 524,288. At the latter size, stricter permissions retained 76.02% of original gain but cut missing-source harm from 1,192 to 7. |
| [00489-recsa-relay](./00489-recsa-relay/) | One address helped at 4K and missed at 16K | At 4K the trained head sent the right group on both edits for 34 pairs. A second reader solved 25 interrupted pairs versus one alone, keeping 84 intact. At 16K it solved eight interrupted. |
| [00490-subword-lateaccess](./00490-subword-lateaccess/) | Later permission helped but failed transfer | A single late opportunity improved on permanent silence at both large sizes but did not meet the joint transfer guard. At a gap of 96 it more than doubled Selective savings while retaining only about a third of Soft. |
| [00491-subword-edgemix](./00491-subword-edgemix/) | Mixed practice passed. Three-leaf transfer missed | Quarter short practice kept two- and four-leaf gains within the original margins. No three-leaf bracket passed. The earlier pair helped older repeats and the later pair helped overall. |
| [00492-recsa-tail](./00492-recsa-tail/) | Tree then local stayed competitive and Local led | Tree then local and Local beat a 4K dense reset at both 16K and 65K. Replacing 61K earlier positions changed 154 tree-then-local choices with no clear average gain from the original past. |
| [00493-subword-visible](./00493-subword-visible/) | Visible evidence helped after gaps but missed transfer | Visible candidate savings over Recent helped more than rotating the same permissions. The gap panels improved on the original lead by .00330 and .00268 bits, with only the first interval clear. At 524,288, 75 of 1,536 missing cases were harmed. |
| [00494-recsa-delegate](./00494-recsa-delegate/) | Address reuse transferred at 4K, subset uncertainty remained | On 384 other pairs Relay solved 87 interruptions versus two unassisted and 30 for either control. It gained 59 paired wins over Sender across placements. Name-like costs remained uncertain. |
| [00495-recsa-storytime](./00495-recsa-storytime/) | Stopped at the short-story control | Five readers solved 46–58 of 64 nearby pairs. Even Dense solved zero with a short story in between. The test stopped before evaluating distant attention. |
| [00496-subword-replay](./00496-subword-replay/) | Prediction ranking missed | One frozen subword capture ranked candidates by head error. It got six of ten forecast comparisons right, and two in the last quarter. Time8 best imitated Dense. Recent had the smallest overall loss among alternatives. |
| [00497-subword-edgefill](./00497-subword-edgefill/) | Negative. Repetition changed which details survived | No frozen three-passage arrangement passed both gates. Repeating a passage favored its own repeats at a cost elsewhere. The new open shard confirmed the tradeoff. |
| [00498-subword-fidelity](./00498-subword-fidelity/) | Imitation passed, prediction missed | F498 on 262,144 targets confirmed an imitation advantage of three pairs [3, 3]. Validation loss using 16 other rows ranked all ten pairs correctly on actual cost. All five replacements met the practical margins. |
| [00499-recsa-swap](./00499-recsa-swap/) | Improved by count, missed on the same stories | In frozen DenseLong the eight-way tree rose from 41 to 78 pairs with original rotary positions and group size. It kept 65 of the same 78 dense pairs. Ordinary costs missed parity. |
| [00500-recsa-linebreak](./00500-recsa-linebreak/) | Short control failed again | Removing two newline IDs raised Dense from zero to five short wins of 64. LLTT got one. The control still failed before any distant test. |
| [00501-subword-edgepractice](./00501-subword-edgepractice/) | Negative on practiced and unseen shapes. Older skills retained | One eighth three-leaf practice retained the original tasks. Both the trained and unseen groupings missed. Right favored average cost and Left favored older repeats, under either schedule. |
| [00502-subword-namecheck](./00502-subword-namecheck/) | Imitation missed exact retention | F502 head fidelity ranked seven of ten pairs [7, 7] by retained name decisions. Recent preserved all 78 Full wins. Local lost 13 and added 11, masking a failure on all 24 cues just outside its direct window. The interrupted panel lacked a usable dense baseline. |
| [00503-recsa-position](./00503-recsa-position/) | Three rotary adjustments missed | The 16K dense deficit remained after three rotary adjustments. Graded recovered 7.30% of the ordinary excess. Bands solved eight intact pairs against 17 unscaled and 78 at 4K. |
| [00504-recsa-nearest](./00504-recsa-nearest/) | Wider replacement passed, forced priority missed | Search16 kept 73 of 78 dense wins and passed the .02-bit and .005-error guards at 4K. Padded scores grew from 192 to 320. Forced recent reservations missed at both widths. |
| [00505-recsa-frontier](./00505-recsa-frontier/) | Bounding old weights helped but Local still led | At 16K a chronological frontier with 16 keys per active scale cost 4.25257 bits. Capping old mass and age cut this to 2.22352. Local alone cost 2.14304 and answered nine more pairs. |
| [00506-recsa-aging](./00506-recsa-aging/) | Give each occupied scale the weight of one block | Giving every occupied scale a fixed weight helped at both exact widths. Age4 preserved 77/78 original answers. Local4 alone solved one more story and both missed all interrupted pairs. |
| [00507-subword-edgecount](./00507-subword-edgecount/) | Negative. Child sizes changed messages without a reliable gain | Explicit child sizes left the three-leaf tradeoff intact. Correct counts had no consistent advantage over flipped or erased counts. All overall comparisons with F501 included zero. |
| [00508-recsa-width](./00508-recsa-width/) | Wider content search passed the standard replacement on other stories | Search16 kept 256/275 dense identities and cost .00936 extra bits. It solved 278 pairs to Recent16’s 96 with the same opening budget. The strict overlap margin crossed zero. |
| [00509-recsa-donor](./00509-recsa-donor/) | Independent donor text matched the wide reader | Swapping older summaries at four blocks changed 340 first choices. The .002122 gain over Local was fully matched by an unrelated history. One block gave a small .001692 advantage over Donor. |
| [00510-recsa-reopen](./00510-recsa-reopen/) | Near passed, distant failed | The right eight items solved 70/128 after shifting keys closer and zero at their actual distance. The wrong group solved zero at both distances. |
| [00511-recsa-fixedage](./00511-recsa-fixedage/) | Access passed, retention failed | Fixed age 256 solved 39/128 and 153/384 but kept only 38/70 and 145/238 original-distance wins. Age 128 was stronger on the first panel. |
| [00512-recsa-relocate](./00512-recsa-relocate/) | Eight gains fell short | F512 at 16K recovered eight interrupted pairs [3, 14] over both controls with learned addresses at age 256. The target was ten. Group retained 81 of 83 intact wins but showed no advantage over shuffling. |
| [00513-recsa-exchange](./00513-recsa-exchange/) | Both schedule alignment tests passed | Exchange solved 70 to Search16’s 278 and Recent16’s 96. Keeping the reader’s own opening schedule saved .14120 bits [.13563, .14702] over the swap. |
| [00514-recsa-confirmage](./00514-recsa-confirmage/) | Confirmed with supplied addresses | With a supplied address age 128 solved 297/384 versus 153 at age 256 and zero with displaced groups. It kept 231/238 original-distance wins. |
| [00515-recsa-closer](./00515-recsa-closer/) | Age shift passed, grouping missed | F515 placed the same learned-address keys at age 128 and kept all eight Gap wins from 256, adding 11 [5, 17]. It retained 76 of 83 intact Age4 wins. Group tied Shuffle at 19 interrupted wins and Scan got 27. |
| [00516-recsa-transferage](./00516-recsa-transferage/) | Learned short-distance reading passed on the other stories | At 16K the tree found 112/384 addresses and used 88 successfully. It kept 274/295 intact wins. At true positions the same groups solved zero. Scan solved 103. |
| [00517-recsa-permission](./00517-recsa-permission/) | Confidence protected old answers but missed the combined target | Choose and Blend kept 285/295 intact wins and 83/88 or 87/88 recovered interruptions. Both missed ten extra wins. A rotation matched the mixed total. |
| [00518-recsa-stratify](./00518-recsa-stratify/) | Inconclusive assignment gain | Hard choices gained 5.026 wins against within-stratum reassignment, p=.0952. Attribution remains uncertain. |
| [00519-recsa-diversity](./00519-recsa-diversity/) | Multiple trees did not improve recall | F519 used 280 scores per question. One, two and four trees solved 24, 23 and 24 interrupted pairs on the same 128 stories. The four-tree selector left nine possible wins unused. |
| [00520-recsa-mining](./00520-recsa-mining/) | Hard negatives helped the scan | Mining a competing mention raised scan hits from 132 to 157 versus 137 after matched random training. Group rose from 112 to 126 with uncertainty. |
| [00521-recsa-trigger](./00521-recsa-trigger/) | Negative on recall | A .10 probability trigger called on 6.51% of ordinary prefixes, kept 51/88 distant pairs and 13/31 both-first. Equal on all kept 87/88 but just 16/31 both-first. |
| [00522-recsa-rerank](./00522-recsa-rerank/) | Reranking gain survived displaced queries | Hard Group reached 150/384 versus 126 originally and 148 when the correction received a different question. |
| [00523-recsa-minedread](./00523-recsa-minedread/) | Full scan passed, tree inconclusive | F523 confirmed all F520 interrupted gains with the actual reader. Hard Scan kept 103 and added 24 wins. It met the intact floor exactly. The updated tree gained 30 and lost 20 against its own baseline. |
| [00524-recsa-utility](./00524-recsa-utility/) | Prediction and objective passed | Learning predictive utility saved .02432 bits on present stories versus .01876 for Soft. The matched identity model favored eight more correct passages but predicted worse. |
| [00525-recsa-call](./00525-recsa-call/) | Learned call passed | The learned caller retained 82/88 interrupted answers and 31/31 both-first at 14.13% calls. Displaced calls retained 82 and 27. |
| [00526-recsa-keyprior](./00526-recsa-keyprior/) | Key-only correction retained most of the gain | A precomputed key score retained 21 of 24 net reranking gains. A question-free scan still hit 57 groups, warning that story openings may be a shortcut. |
| [00527-recsa-assignment](./00527-recsa-assignment/) | Assignment passed both budgets. Linear passed Three, inconclusive at Two | Question-specific trust beat fitted constants with one or two old passages. A 43-parameter linear rule retained 96.86% of the three-forecast gain. Two-forecast retention was uncertain. |
| [00528-recsa-openings](./00528-recsa-openings/) | Reader passed, later retrieval missed | The stored score raised reader wins by 14, all on early introductions. Later hits fell by two, and retrieval missed its registered floor. |
| [00529-recsa-branch](./00529-recsa-branch/) | Residual passed, weighting missed | Changing only parent messages raised shortlist hits from 199 to 240 and first choices from 126 to 143 at essentially the same search cost. |
| [00530-recsa-decoy](./00530-recsa-decoy/) | Misleading duplicate check passed | Changing only a copied name made Learned lose 76 correct pairs. A stronger local match blocked all direct copies, cutting this loss to three while giving up four of 82 distant wins. |
| [00531-recsa-stream](./00531-recsa-stream/) | Forecast, practical transfer and exact pricing passed | The learned reader beat Soft by .002242 balanced bits on a growing bank, at 1.41% extra time. Sharing exact computations saved 14.12%. A single pass changed 29 decisions. |
| [00532-recsa-follow](./00532-recsa-follow/) | No advantage from following the first match | Following the best matches by time or word overlap did not beat a wide tree. Event reached 312/384 groups but selected 150 versus 156 using the question directly. |
| [00533-recsa-branchread](./00533-recsa-branchread/) | Shortlist passed, first hits and answers failed | F533 transferred a +25 [12, 39] shortlist gain. Only nine extra solvable groups reached the beam. Raw first hits changed by +4, reader wins by +3 and later wins by −5. |
| [00534-recsa-words](./00534-recsa-words/) | Natural words passed. Mining gain uncertain | The adapted locator found 127/384 earlier groups versus 75 before adaptation. Correct next words rose from 40 to 65. Random competitors found 122 groups. |
| [00535-recsa-naturalguard](./00535-recsa-naturalguard/) | Nearby check reduced harm but failed missing names | Guard kept 4,176 of 8,426 calls and cut extra bits from .001791 to .000857. Uniform thinning expected .000860. The missing-name cost exceeded .010. |
| [00536-recsa-reciprocal](./00536-recsa-reciprocal/) | Question dependence missed | Training on groups where each passage answered one question gave 97 wins against 98 raw and 99 on exchanged questions. |
| [00537-recsa-selective](./00537-recsa-selective/) | Primary quality, protection and time passed. Transfer spent nearly all calls | Checking candidates kept 90.01% of the benefit for 26.58% less time. Missing harms fell from 1,451 to 561. The same gate admitted 96.8% on RareKeys. |
| [00538-recsa-chain](./00538-recsa-chain/) | Combined key passed, chained searches failed | Keeping consecutive passages together found 778/3,072 older sources. Following a retrieved event found 455 versus 616 directly. Supplying the right event gave 799. |
| [00539-recsa-visible](./00539-recsa-visible/) | Visible evidence detected context but missed the reader target | Visible words distinguished matching questions. The extra signal cost 3,072 candidate sequences for 384 cases. It improved strict wins by only two [−8, 13] over Key. |
| [00540-recsa-canopy](./00540-recsa-canopy/) | Learned parents missed both targets | Mean found 745 first, Local 734 and Recursive 737 on 3,072 queries at 1,342 comparisons. Full scan found 816. The half-cost test also failed. |
| [00541-recsa-floor](./00541-recsa-floor/) | Individual loss bounded, few extra first choices | A .05-bit per-ID floor preserved 64% of F534 savings but only three of the 25 additional correct first choices. |
| [00542-recsa-calibration](./00542-recsa-calibration/) | Negative on prediction. Budget and protection passed | Changing search moved fixed admissions from 54.05% to 96.92%. A past-only median cut RareKeys admissions to 52.64% and halved harms, retaining 67.64% of savings. Cosine kept 79.00%. |
| [00543-recsa-continuous](./00543-recsa-continuous/) | Continuous prediction passed, intact text lost slightly | Protected retrieval saved .01548 bits/ID on interrupted passages and cost .00065 on intact text. The tree retained 90.25% of scan savings at 12.81% of comparisons. |
| [00544-recsa-pointer](./00544-recsa-pointer/) | One-pass pointer passed | One pass plus a pointer saved .02312 present and .00633 missing. Counting words saved .00312 and .00086. Most individual continuations still lost probability. |
| [00545-recsa-interaction](./00545-recsa-interaction/) | Forced-source training failed | Combining word and key features failed with only 2/3,072 first hits on Rare. On the tree simple cosine found 907 versus 745 for sums. |
| [00546-recsa-sharedprice](./00546-recsa-sharedprice/) | Forecast, missing-source and timing checks passed | Shared scored visible and future words together. Reader time fell 50.91%, total time 5.53%. Balanced savings rose from .021398 to .021883 bits. Search dominated. |
| [00547-recsa-unitkey](./00547-recsa-unitkey/) | Address, prediction and precision passed | Unit directions beat sums by 163 first hits and .00333 bits on present questions with unchanged storage and search. Ordered FP16 and FP64 pairs matched in 6,141/6,144 cases. |
| [00548-recsa-admitted](./00548-recsa-admitted/) | Natural shortlist training repaired the ranking | Found beat cosine by 195 top-two hits on Fold and 63 on Rare. Forcing the target trained the same model to pick from the bottom four cosines on 6,020 of 6,144 Rare searches. |
| [00549-recsa-repeatread](./00549-recsa-repeatread/) | Shared replicated. Pointer and the joint test missed | On 3,072 separate stories Shared beat Three by .000532 bits with RareKeys and .000623 with Even. Pointer kept only 58.61% and 39.85% of Three savings. |
| [00550-recsa-fastpost](./00550-recsa-fastpost/) | Exact native lookup reduced end-to-end time | The same 1,755,562 scored candidates and all reader inputs were preserved. Shared took 135.3 and 133.3 ms per 128 questions, still over nine times the prompt alone. |
| [00551-recsa-finalists](./00551-recsa-finalists/) | Better finalist pairs improved both readers | Found improved Shared by .003801 [.002766, .004900] balanced bits on the tree and .001311 [.000554, .002298] with Rare. Pointer improved on both. |
| [00552-recsa-grid](./00552-recsa-grid/) | Regular anchors passed without a dictionary at inference | With 1,024 regular anchors, retrieval needed no candidate dictionary at inference. It saved .01660 bits per subword after interruptions and cost .00055 on intact stories. |
| [00553-recsa-streamrank](./00553-recsa-streamrank/) | Frozen ranking improved Shared on separate stories | Found improved Shared by .003181 [.002126, .004249] balanced bits over exact cosine on Even and .001262 [.000318, .002298] on RareKeys. Pointer passed on Even and was inconclusive on RareKeys. |
| [00554-recsa-reconnect](./00554-recsa-reconnect/) | Reread helped after interruption but failed intact safety | Rereading one neighborhood every 32 subwords with a long-context fallback saved .09405 on interrupted text. Local96 alone saved .13806 versus Local512. Intact safety failed. |
| [00555-recsa-blendlist](./00555-recsa-blendlist/) | Mixing smaller searches improved Shared | Mix gained .002797 [.001529, .004031] balanced bits over the full tree and .001878 [.000597, .003293] over full lexical search. It uses both indexes, 671 vector scores and 43.96 lexical scans on average before 16 nominee comparisons. |
| [00556-recsa-nested](./00556-recsa-nested/) | Resetting trust in a changing passage helped a protected reader | Resetting trust on each new passage saved .04933. Retrieval beat a strong short-context control by .03893 but cost .00595 against Local512 intact. |
| [00557-recsa-liverank](./00557-recsa-liverank/) | Recomputing half keys preserved ranking within budget | Computing the 16 pairs of half keys on demand saved 24 MiB per bank. Recomputed Found Shared took 4.25% and 4.36% longer than Cached, preserving all 12,288 decisions. |
| [00558-recsa-protected](./00558-recsa-protected/) | Cautious retrieval adds to adaptive local prediction on different stories | On different stories the fixed grid and conservative mixture saved .07115 over adaptive local, .06929 specific to having the earlier passage. Intact cost versus 512 was .00440. |
| [00559-recsa-span](./00559-recsa-span/) | Wider exact reading passed, averaging lost, striding inconclusive | At fixed retrieved addresses, 32 exact keys saved .02355 bits per interrupted subword, eight means .00664 and eight evenly sampled keys .01761. |
| [00560-recsa-vote](./00560-recsa-vote/) | Nearby votes found fewer sources than the first ranked hit | F560 lost .00322 versus taking the first hit. A trail of earlier lookups helped only against a weaker current-list vote. |
| [00561-recsa-doublebank](./00561-recsa-doublebank/) | Order mattered at double size, pooled transfer fell short | Mix saved .000693 [−.000348, .001735] over full lexical and .004547 [.003490, .005636] over the full tree. Uniform sampling recovered 51 of 92 pair hits lost to posting order and 31.8% of the predictive loss. |
| [00562-recsa-livepost](./00562-recsa-livepost/) | Fast individual inserts and exact growing lookup | Near 49,152 records insert time fell to 1.81% and 1.79% of native eager. Lookup took 100.42% and 100.44%. One chronological insert took 91 ms. |
| [00563-recsa-lookback](./00563-recsa-lookback/) | Recent local prices reduced intact lookups | History saved .06939 over adaptive local, skipping 71.47% of intact and 25.51% of overall calls. Missing sources induced the same calls as present. |
| [00564-recsa-phase](./00564-recsa-phase/) | Retrieval gains survived unfamiliar alignment to the reset clock | History retained 69.2% savings with unknown return phase. Median first post-return contact came after 47 tokens among 1,915 of 2,048 reached stories. |
| [00565-recsa-mixcost](./00565-recsa-mixcost/) | Mixed lookup passed through the final forecast | Mix retained all F555 decisions and took 12.46% longer than Even, 21.64% less than RareKeys and 31.44% less than Wide. The compiled traversal cut total Mix time by 13.44%. |
| [00566-recsa-spread](./00566-recsa-spread/) | More clues at fixed visits cost sources and bits | With the same visits, doubling the clues lost 142 reader pairs and .001397 [.000880, .001906] balanced bits. AllFair16 saved .022116 at 108.12 visits versus .021302 at 65.41 for Sample. |
| [00567-recsa-tape](./00567-recsa-tape/) | Uninterrupted text did not confirm the memory advantage | Retrieval lost .000842 on unedited TinyStories. On Shakespeare it helped over Local but tied displaced reads. The model itself is weak on the plays. |
| [00568-recsa-headcache](./00568-recsa-headcache/) | Shared coverage failed. Value selection helped but exceeded intact cost. | Selecting by value norm saved .03111 bits per interrupted subword vs .02355 for all 32 and .01624 for shifted offsets. The .00115 intact cost exceeded the .001 target. |
| [00569-recsa-echo](./00569-recsa-echo/) | Causal continuation votes helped both streams and preferred different horizons | Longer continuation memory lost .00165 on uninterrupted stories but gained .60966 on the plays. Compare to simpler frequency and single-token controls before interpreting. |
| [00570-recsa-backoff](./00570-recsa-backoff/) | Speaker lines explain most extra phrase gains in the plays | In the plays 83.6% of additional phrase savings came from speaker lines. The votes lost .08973 bits per whole-word ID elsewhere. |
| [00571-recsa-pairclue](./00571-recsa-pairclue/) | Unordered pairs improved interrupted predictions at equal posting visits | At 98,304 records Half gained 130 [91, 167] correct pairs and .001231 [.000655, .001839] balanced bits over Sample. It used 65.41 posting visits, plus 120 pair requests and 996 column comparisons. |
| [00572-recsa-vspans](./00572-recsa-vspans/) | Literal copying and reopening a passage each helped | The passage reader saved .04646 beyond copying and copying added .01305 to the reader. 79% of the original reader gain occurred without a correct literal vote. |
| [00573-recsa-selectread](./00573-recsa-selectread/) | The ranking lead failed to target second reads | Giving half a batch a second read kept 90.14% of Mix savings versus 89.89% expected at random. Gap kept 88.43%. Both missed the 95% and harm targets. |
| [00574-recsa-warrant](./00574-recsa-warrant/) | A protected reader kept the interruption benefit | Starting with 95% recent memory kept 99.2% of passage-specific interrupted savings. It cost .000036 on ordinary stories and paid for all lookups. |
| [00575-recsa-defer](./00575-recsa-defer/) | Local evidence eliminated most passage calls on ordinary stories | Four retained .03840 of .04514 source-specific bits while making 123 versus 15,525 calls on ordinary TinyStories. The plays missed the extra cost test. |
| [00576-recsa-secondvalue](./00576-recsa-secondvalue/) | Learning the value of second readings beat random but missed 95% | Visible retained 93.32% of Mix gains, beating random by .000847 bits per target. Address retained 93.38%. All missed 95% at 20.02% fewer hidden and 18.18% fewer output rows. |
| [00577-recsa-damped](./00577-recsa-damped/) | Confirmation passed on different stories | Two-thirds protected Value saved .02546 bits per interrupted subword and cost .00016 intact. It retained 109.1% of the source advantage of protected Full at 26.89% of the exact reopening cache. |
| [00578-recsa-pairstop](./00578-recsa-pairstop/) | Exact early stopping compressed the pair search | Both kept every F571 decision at 64.64% of the pair storage, 23.36% of comparisons and 33.05% of logical traffic. Paired median lookup time fell 10.8% on one CPU thread. |
| [00579-recsa-permute](./00579-recsa-permute/) | Counting from the first returning word exposed delayed calls | Four saved .01051 beyond removal versus .02413 Original, retaining 43.6% at immediate returns. It used 71 intact calls versus 11,704. Most lost gain came in the first 32 positions. |
| [00580-recsa-firstprior](./00580-recsa-firstprior/) | Positive single-passage calibration cannot change which continuations lose | Positive one-passage weights changed the size of losses, never which continuations lost. Visible went from 93.32% to 93.23% and Address from 93.38% to 93.67%. |
| [00581-recsa-alarm](./00581-recsa-alarm/) | Earlier suffix evidence helped but missed joint retention and cost | The two-bit suffix detector kept 66.3% at 1,458 calls. A half-bit threshold reached 85.3% with 5,940 intact calls, twice the budget. |
| [00582-recsa-changeprice](./00582-recsa-changeprice/) | Local surprise recovered early passage value but the 80% bound remains open | Detect retained 82.98% at 2,339 of 11,704 intact calls. Peak retained 82.15% at 2,384. Their difference included zero and both missed the lower bound for 80% retention. |
| [00583-recsa-paircost](./00583-recsa-paircost/) | Pair lookup through the final forecast | Half reproduced every F571 selection at 1.012 times Sample, 0.690 times Wide and 8.84 times Recent. A 10.8% pair lookup saving became 0.48% end to end. |
| [00584-recsa-transfergate](./00584-recsa-transfergate/) | Frozen trigger transfers on a different open shard | Detect retained 89.06% at 20.19% of the original intact lookups on a different shard. Peak kept 87.31% and Total 88.14%. |
| [00585-recsa-changeclock](./00585-recsa-changeclock/) | Real remote skips saved a tenth of prediction time on intact histories | Detect cut calls from 489 to 94 on 64 intact windows and saved 10.01% of total time. Peak kept 102 and saved 10.57%. Interrupted savings were 4.37% and 5.30%. |
| [00586-recsa-period](./00586-recsa-period/) | Clean sentence returns retained most passage value with uncertainty at the 80% floor | After full stops Detect kept 85.82% at 1,159 of 5,721 intact calls. Total kept 82.31%, Peak 70.41%. Detect missed the 80% lower bound by .000157 bits per token. |
| [00587-recsa-bucket](./00587-recsa-bucket/) | Passed for rare returns | An eight-call reserve kept 86.15% at 21.89% of the original calls with one return in 16 jobs. It met the hard quarter limit throughout. More frequent returns cut retention to 70.57% or 54.39%. |
| [00588-recsa-wholejoin](./00588-recsa-wholejoin/) | Detector missed the 80% test when a story introduction stayed visible | Detect kept 74.26% at 24.04% of intact calls. Total kept 70.96%. Every source and return shared a story and the introduction stayed visible. |
| [00589-recsa-topicjoin](./00589-recsa-topicjoin/) | A nearby introduction changed the benefit of retrieving the same source | Shifting recent text to another story raised Detect’s source benefit by .036586 [.033367, .039539]. Prediction still cost .4178 more per token. Peak and Four passed. Detect was inconclusive on spending. |
| [00590-memory-reader](./00590-memory-reader/) | Qualify the two-record reader | Inverse English solved 88/128 complete scenes. Direct English solved 65/128 and missed the row floor. Compact text solved 87/128. |
| [00591-memory-bridge](./00591-memory-bridge/) | Fit an independent adapter on answer supervision | Both adapters solved 0/128 complete scenes after 1,024 updates. |
| [00592-memory-ground](./00592-memory-ground/) | Ground four lexical positions independently | A frozen reader solved 76/128 complete scenes from continuous vectors with punctuation. Removing punctuation left 8/128. Compact text solved 87/128. |
| [00593-memory-transfer](./00593-memory-transfer/) | Reuse the exact message across questions | The same vectors solved 26/128 scenes in reverse versus 94 with English. Changing both verbs left 0/128 forward scenes versus 84 with English. |
| [00594-memory-objective](./00594-memory-objective/) | Compare three signals for choosing words | Teaching the word roles solved 88/128 scenes with changed verbs. Answer labels and teacher probabilities each solved zero. |
| [00595-memory-reuse](./00595-memory-reuse/) | Reuse a saved conclusion after new evidence | A saved conclusion solved 249/512 location groups versus 83 with one read of the original facts. Direct color matching solved 364. |
| [00596-memory-covariance](./00596-memory-covariance/) | Discover a shared key from neighboring records | Paired events recovered every familiar role in three starts. Shuffled events also passed every local lookup. One start reversed both roles. |
| [00597-memory-index](./00597-memory-index/) | Index an association and keep the old versions | At 131,072 writes a lookup visited at most 20 nodes. Discrete roles found 65,536/65,536 familiar versions and 64,032 with unseen words. |
| [00598-memory-recall](./00598-memory-recall/) | Return to an activity after other writes | The learned key found 1,024/1,024 familiar records and 924 with new words. Four stored word IDs supported 77 and 61 complete scenes out of 128. |
| [00599-memory-repair](./00599-memory-repair/) | Let a predicted name choose the next read | A predicted owner recovered 77/128 complete scenes with updated schedules. The distilled helper and an exact join each solved 128. With replacement words they each solved 108. |
| [00600-memory-width](./00600-memory-width/) | Test the two-choice shortcut on larger sets | The original fit got every binary answer right and every first box wrong on familiar words. With four boxes it got 1,185/2,048. A positive start gave 2,040. |
| [00601-memory-insufficient](./00601-memory-insufficient/) | Know when a summary lacks evidence | Greedy vectors solved 254/256 familiar and 247/256 replacement panels with missing and conflicting evidence. Ordinary sentence means solved 254 and 256. |
| [00602-memory-transfer-roles](./00602-memory-transfer-roles/) | Preserve who gave what to whom | Saving the previous and current owners solved 120/128 panels per vocabulary. Asking Qwen later with all facts solved 104 and 87. Sentence means solved zero. |
| [00603-memory-transfer-history](./00603-memory-transfer-history/) | Return after two handovers | Frozen Qwen, seed 603, 64 paired histories per verb family. Ordered records gave 2,044/2,048 correct answers with the right evidence. Direct English gave 704. A grammar rule gave 2,048. |
| [00604-memory-reader-choices](./00604-memory-reader-choices/) | Which record should I open? | Frozen Qwen, menu seed 604, 64 matched situations. Qwen chose sufficient evidence and answered correctly on 193/2,048 valid questions. Supplied records gave 1,214 correct answers and the F603 script gave 2,044. |
| [00605-memory-role-display](./00605-memory-role-display/) | Label the two sides of a handover | Frozen Qwen on all F604 questions, four renderings. With supplied evidence, labels improved 1,214 to 1,678 of 2,048 valid answers. Reversing the lines gave 1,862. |
| [00606-memory-question-program](./00606-memory-question-program/) | Translate a question into two choices | Two choices and a checked executor on the F603 journal. Four examples improved reliable interpretation from 206 to 339 of 768 questions. A keyword rule got 544. |
| [00607-memory-concrete-queries](./00607-memory-concrete-queries/) | Ask about a miniature example first | Translate a small answer into a program. Change the people and reverse record order. On new phrasings, fictional examples gave 421/768 correct requests versus 289 for abstract choices. A keyword rule got 368. |
| [00608-memory-reading](./00608-memory-reading/) | Returning to an interrupted story | One searchable local archive, changing one earlier character name at a time. The reader recovered 192/192 stories with the right passage. Searching 16,384 passages gave six. A supplied group of three narrowed search enough to recover 172. |
| [00609-memory-note-rank](./00609-memory-note-rank/) | Choose a memory by predicting the return | Score the observed words against earlier candidates before asking the question. Ranking and answering from short notes solved 63/192 returns versus six using the original search and 42 with improved word search. Ranking full passages solved 94. |
| [00610-memory-pickup](./00610-memory-pickup/) | Pick up an activity and follow a changing fact | Rank notes by the returning fragment, reopen four originals and verify both observation numbers. With a supplied book, the reader recovered the story, person and updated city on 339/384 paired returns. Global search solved 115. |
| [00611-associative-memory](./00611-associative-memory/) | Reference verified | The notebook found some supporting evidence on 2,028/2,417 MuSiQue questions and all of it on 307 at depth four. The isolated NoLiMa target had zero hits at either length. Retrieval only on public inputs. |
| [00612-e5-retrieval](./00612-e5-retrieval/) | Verified | Flat E5 recovered full evidence on 633/2,417 MuSiQue questions against 307 for the notebook. Supported exact copies fell from 24 to 20 of 24. Only 5/405 four-hop sets were complete. Access and scoring both changed. |
| [00613-e5-tree](./00613-e5-tree/) | Verified | The E5 similarity tree kept 345/392 flat LongMemEval wins at 38.8% of comparisons. Pruning removed a required source on 43 of the 47 lost wins. Time kept 332. Both trees missed 90% retention and were slower on LongMemEval. Rebuilding each snapshot is expensive. |
| [00614-e5-pairs](./00614-e5-pairs/) | Verified | One layer of E5 pairs kept 354/392 flat LongMemEval wins in time order and 365 in similarity order, up from 332 and 345 with deep routing. Both used 56.1% of flat comparisons. The original bottom groups were 94.9% singletons. At four required sources, time kept 2 and similarity 4 of 7 flat wins. |
| [00615-e5-short](./00615-e5-short/) | Verified | Shortening E5 windows from 480 to 120 tokens raised complete LongMemEval retrieval from 365 to 382/470 with time pairs and from 374 to 392 with similarity pairs. The paired methods used 3.47 times the original comparisons. Similarity fell from 633 to 623 on MuSiQue. More short windows can compete for the same return slots. |
| [00616-e5-direct](./00616-e5-direct/) | Verified | Direct E5 summaries of four windows kept 368/382 chronological and 377/392 similarity pair successes on LongMemEval with 42.3% fewer comparisons. The similarity result was 390/470 with 150,112 comparisons. The original 480-token scan got 392 with 133,692. The top scan is still linear. |
| [00617-e5-parents](./00617-e5-parents/) | Verified | With similarity grouping, LongMemEval complete retrieval was 391/470 for the normalized mean, 390 for direct E5 and 388 for the learned parent. No reliable gain from the Transformer. In time order both child-only methods scored 378 against 381 direct. One merge and one training seed were tested. |
| [00618-e5-octets](./00618-e5-octets/) | Verified | Four levels found all LongMemEval evidence on 388/470 with 119,168 comparisons. Three levels got 391 with 150,117 and the original scan 392 with 133,692. The fourth level missed the target by two. All eight losses against three levels needed several sessions. Median cached lookup took .444 ms against .246 for the original scan. |
| [00619-e5-routing](./00619-e5-routing/) | Verified | Seed 619, 4,096 updates per learned merger. On LongMemEval, averaging found all evidence on 388/470, learned weighting on 384, a Transformer on 379 and two learned vectors on 363 against 361 for two fixed vectors. At a fixed 16-window capacity on 8,439 held-out SQuAD questions, the Transformer gained 548 over averaging at its second trained merge and lost 230 at the unseen third. On LongMemEval an unmerged window beat every merged top vector in 64/64 singleton cases for both Transformers. |
| [00620-e5-geometry](./00620-e5-geometry/) | Verified | F619’s single-vector Transformer retained higher effective rank than averaging within all 500 LongMemEval histories at merge three. Its top choice agreed with averaging on 42.4% of queries over complete groups. Matching cosine rose from .108 to .913 after centering. A common shift changes competition with raw passages but cannot explain new winners among fully merged groups. |
| [00621-e5-repair](./00621-e5-repair/) | Verified | On LongMemEval, averaging kept all evidence on 388/470, the original Transformer on 379, the hybrid on 383, alignment on 377 and mixed-depth training on 380. All three changes improved held-out SQuAD retrieval but missed 390 on conversation memory. Mixed training cut lone-window wins from 64 to 2 of 64. Every method still got 46/58 on the supported subset. |
| [00622-e5-middle](./00622-e5-middle/) | Verified | Frozen seed 619, no updates. Learned scores only in the middle recovered 387/470 LongMemEval questions against 388 for averaging and 383 for the hybrid. Mean pair scores recovered six of seven targeted misses but kept only two of the hybrid’s five gains. Both conversation intervals include zero. |
| [00623-e5-budget](./00623-e5-budget/) | Verified | Opening 16 pairs reached 392/470 on LongMemEval. Opening 40 groups of eight reached 388 at the same 127,168 comparisons. The wider last selection gained 11 and lost seven against 388 for the narrower tree. Its paired interval includes zero. |
| [00624-e5-growth](./00624-e5-growth/) | Verified | At 131,072 windows both online trees used 1,010 comparisons. Time retained 267/580 exact old hits and Near retained 199. Both missed 90% retention. The first block favored Time. On newer targets Near retained 28/146 and Time seven. |
| [00625-e5-latent](./00625-e5-latent/) | Verified | Masked prediction retrieved 7,948/8,439 article targets at the end of search but recovered 383/470 conversations against 388 for averaging. At the unseen merge it got 5,058 against 5,074 with a displaced target from the same article. It missed the primary test. |
| [00626-e5-links](./00626-e5-links/) | Verified | A title mentioned only in the first result raised complete MuSiQue evidence from 633 to 835 of 2,417. It fixed 209 and broke seven. Only 9/405 four-step questions had all evidence. The method saw every title in a supplied pool. |
| [00627-e5-reader](./00627-e5-reader/) | Verified | One E5 event transcribed into eight Qwen positions gave 1,014/1,024 ownership answers and 118/128 complete panels. Text gave 1,015 and 119. The direct city pilot failed even on text with 382/512 and zero complete panels. Main city testing stopped. |
| [00628-e5-bridge](./00628-e5-bridge/) | Verified | With a correct generated owner, asking about “that person” still got only 298/512 city answers. Qwen chose the first listed city 390 times. Zero of 16 complete panels on text blocked the recalled-vector test. Exchanging the generated name cost only 66 answers. |
| [00629-e5-explicit](./00629-e5-explicit/) | Verified | Explicitly repeating a generated owner gave 3,938/4,096 correct owner and city chains from E5, versus 3,942 from text. A program supplies the address and rewrites the question. The reader missed 118 cities even after a correct recalled name. |
| [00630-e5-prefix](./00630-e5-prefix/) | Verified | A four-slot prefix preserved the sign of all 192 transfer reversals in hidden states. Qwen got 392/1,024 ownership answers. The damaged control got 440. Neither solved a panel, versus 118/128 with supervised transcription. |
| [00631-e5-graph](./00631-e5-graph/) | Verified | HNSW width 32 retained 561/580 old hits at 131,072 windows, averaging 739 comparisons per query. Time retained 267 and Near 199 at 1,010 each. Building the graph cost 428 million comparisons. Counting writes, the graph spent 1.94 times flat work across 6,296 requests. |
| [00632-e5-dual](./00632-e5-dual/) | Verified | Two trees retained 381/580 exact hits against 325 and 291 for single wider trees at 2,020 comparisons. Scattering the same passages reversed that lead. WideNear retained 211 and Dual 127. Dual preserved only 45 across all four placements. |
| [00633-e5-second](./00633-e5-second/) | Verified | With half the second searches, low first similarity recovered 56.8% of 114 available old hits. A small score gap recovered 61.2% against 50% by chance. Low missed its 60% target. The gap fell to 53.8% and 50.1% after scattering the same passages. |
| [00634-e5-codes](./00634-e5-codes/) | Verified | Four-bit coordinates kept 8,109 of 8,154 original top-four lookups for 388 bytes per key. Product codes kept 7,596 for 32 bytes plus a 786,432-byte book. One ID from 4,096 choices kept only 3,090. Residual product coding lost 14.14 points against direct coding despite better reconstruction cosine. |
| [00635-e5-rolecodes](./00635-e5-rolecodes/) | Verified | Direct eight-bit coordinates kept 114 of 118 correct ownership panels. Four-bit kept 41 despite 99.45% retention in passage retrieval. All 384 four-bit records were distinct but names degraded. Product codes kept 93.16% of passage hits and zero ownership panels. |
| [00636-e5-drift](./00636-e5-drift/) | Verified | The reader learned 101 of 128 new ownership panels. It kept only 59 of 118 old successes at 16 updates and none at 64. After 4,096 updates it answered 992 of 1,024 new questions and just 14 old ones. The records and both large models stayed fixed. |
| [00637-e5-moments](./00637-e5-moments/) | Verified | A 528,392-byte second moment of hidden activations kept 112 of 118 Old panels, versus zero with no protection. Full learned 46 New panels and Diagonal 20. Neither reached 60 on New. Even without protection the fixed features gave just 41. The Old advantage over Diagonal did not exclude zero. |
| [00638-e5-lexical](./00638-e5-lexical/) | Verified | Using one list of 81 training tokens with the protected projection kept all 118 previously correct Old panels and raised New from 46 to 84. Rotating the predicted names erased every panel. Removing protection lost every Old panel. All words were familiar and the system reconstructed a fixed template. |
| [00639-e5-cap](./00639-e5-cap/) | Verified | A graph with hard limits on inserts and reads kept 545 of 580 exact old hits and used 90.83 million scores including writes. Flat used 222.04 million. Limiting search on the stock graph kept its 561 hits. Cheaper graph construction cost 16 net hits. No complete four-record chains were recovered. |
| [00640-e5-placement](./00640-e5-placement/) | Verified | The cheaper graph kept 545, 514, 519 and 517 of 580 old hits in four orders. Only 458 were common, against 528 for stock and 45 for two trees. Each order cost less than a flat scan in similarity scores, but all three new orders missed 522 hits. Dual surpassed the cheaper graph when old targets arrived last. |
| [00641-e5-vocab](./00641-e5-vocab/) | Blocked | Full vocabulary admission stopped at 252 of 256 out-of-pool self-matches. In Qwen 1,926 ordinary IDs share 56 input embeddings. All 81 training words passed. Four sampled IDs failed. No ownership questions were scored. |
| [00642-e5-edge](./00642-e5-edge/) | Verified | Preserving two-step paths kept 460 of 580 old hits across all four orders versus 458 before. The change gained 21 and lost 19. The paired interval ranged from −1.88 to +2.74 points. Last and Shuffle missed the 522 per-order target despite fewer isolated passages. |
| [00643-e5-continue](./00643-e5-continue/) | Blocked | On training questions the four-slot reader matched 34 of 64 answers after 128 updates. Text got all 5,376. The required 48 matches were unmet at this checkpoint. Two of eight panels passed. The full comparison stopped before transfer. One alternate wording failed all 16 text pilot panels. |
| [00644-e5-canonical](./00644-e5-canonical/) | Blocked | All 337 Qwen probes reproduced the input bytes and every next-token score. Two gaps between distinct inputs were below the required 1e−12. Only 252 of 256 unfamiliar token IDs were restored. The margin check stopped the ownership comparison. |
| [00645-e5-expand](./00645-e5-expand/) | Verified | A second lookup raised complete evidence on the harder MuSiQue cases from 143/1,165 to 172 following a new link or 166 reading the original runner-up. Only 44 returns differed. The paired interval for Follow versus Parallel included zero. Protected slots blocked 299 of 405 four-source questions. |
| [00646-e5-acquire](./00646-e5-acquire/) | Verified | Four slots learned 60/64 red-box answers at 1,024 updates. They scored 179/448 on the same people and actions with other box colors. The previous checkpoint missed the 48-answer floor by one. No complete panel survived the color change at the end. |
| [00647-e5-certify](./00647-e5-certify/) | Verified | All 11,520 full-vocabulary choices matched the 81-token pool. The protected projection kept 118/118 old successes and solved 84 New panels. Old names with new verbs passed with 99/128 panels. New names with old verbs failed with 11. Both names survived in 215/384 of those records. |
| [00648-e5-colors](./00648-e5-colors/) | Verified | Training on four box colors raised answers on four unused colors from 99 to 153 of 256 at 1,024 updates. Complete panels rose from zero to five of 32. Red fell from 60 to 48 of 64. Only the final checkpoint passed. At 768 both unused panels came from one pair of names. |
| [00649-e5-pending](./00649-e5-pending/) | Verified | Continuing from waiting graph candidates raised common old hits across four orders from 458 to 482 of 580. All 458 survived. The middle-rank control reached 474 at equal scores. The lead was uncertain. Last reached 520, two below the floor. |
| [00650-e5-actors](./00650-e5-actors/) | Verified | Restoring both original names raised new-name, old-verb panels from 11 to 119 of 128. The repaired reader matched text on all 4,096 choices. Restoring the verb and preposition alone changed no choice. The first name was wrong 162 times and the second 49 in 384 events. |
| [00651-e5-identity](./00651-e5-identity/) | Verified | A direct E5 path into two actor positions raised new-name, old-verb panels from 11 to 87 of 128. It kept 118/118 original successes and solved 120 New panels. Shuffling the added inputs yielded nine on the hard combination. Sending continuous actor vectors yielded 24 versus 87 with closest words. |
| [00652-e5-deferred](./00652-e5-deferred/) | Verified | Reserving chronological links for a stall raised the worst placement from 520 to 529 of 580 on Cheap. It kept 493 common hits, up from 482 at the same 1,010 scores. Every lookup spent its full allowance on semantic search without using the fallback. The Path graph improved from 488 to 492 with an interval through zero. |
| [00653-e5-folded](./00653-e5-folded/) | Verified | All 4,608 name choices and 6,144 reader predictions matched F651 under full ordinary token selection. Keeping 81 choices instead allowed a 664,848-byte readout with identical results. The compact matrix only handles the fixed word bank. Both variants retained all errors, including 41 missed panels out of 128 for new names with old verbs. |
| [00654-e5-persist](./00654-e5-persist/) | Verified | At 2,048 updates four training colors yielded 199/256 unused-color answers and 13/32 panels against 104 and zero for red only. Eight panels passed both final checks. Only one of the five panels solved at 1,024 stayed correct at every later observation. The varied reader scored 61/64 on red against 64 for red only. |
| [00655-e5-walk](./00655-e5-walk/) | Verified | Semantic search kept 96.21% or more of exact old hits at each of eight sizes. It spent 91.44 million similarity scores with construction, against 222.04 million for flat search. Only 539/580 exact hits survived all eight sizes against 540 with immediate chronological links. Deferral inspected 16.4% more edges. No real fallback occurred. |
| [00656-e5-mixed](./00656-e5-mixed/) | Verified | On previously unpaired people from two learning phases, direct E5 features solved 442/512 combinations across both wordings, against 213 with the earlier readout and 483 on text. The aligned reader missed 41 combinations that text solved. All names were familiar, addresses supplied and the 81-token bank fixed. |
| [00657-e5-stages](./00657-e5-stages/) | Verified | Across six orders of changing search decisions, the middle cut accounted for 32 of the 35 extra article hits from predicting the true hidden paragraph. On open histories using that training at the last two cuts yielded 379/470 against 372 for the displaced targets and 376 for changing only the top. Both paired intervals included zero. |
| [00658-e5-quant](./00658-e5-quant/) | Verified | At 131,072 passages four-bit E5 keys kept 545/580 exact old hits at 16.96% of raw graph storage. Building and searching cost 89.13M scores against 122.42M for a scan. Raw graph search retained 558. The compact graph never scored 32 of its 35 misses at the base. Runtime still expanded every key to float32. |
| [00659-e5-slots](./00659-e5-slots/) | Verified | On larger MuSiQue pools, releasing a protected result changed 31 hard returns but completed one set and broke one. Both rules recovered 143/1,165. The new slot made 18 additional misses repairable in principle. A matching title occurred for only 39 repairable cases under either rule. |
| [00660-e5-held](./00660-e5-held/) | Verified | The four-slot projection solved 13/32 practiced pair and unused color panels but 0/232 when familiar people had new partners. Text solved all 232. On those new pairings the four-color answer count fell from 410 to 367 of 1,856 between 1,024 and 2,048 updates. No new pair was solved even on practiced colors. |
| [00661-e5-orders](./00661-e5-orders/) | Verified | Four-bit retrieval kept 545, 514, 520 and 529 of 580 exact hits. Last and Shuffle fell below the 522 floor. The same-ID intersection fell from 493 raw hits to 460 compressed. Even perfect ranking of the Last candidates could reach only 519. |
| [00662-e5-cues](./00662-e5-cues/) | Verified | A hand-coded index of recovered names, roles and colors chose 8,099/8,192 right events. It preserved 418/442 previously solved combinations with the address hidden. The archive boundary, grammar and question forms were supplied. Familiar names appeared with new partners. This did not test automatic role discovery. |
| [00663-e5-six](./00663-e5-six/) | Verified | Six-bit graphs kept 557, 533, 536 and 538 of 580 exact old hits in four orders. All cleared the 522 floor at about 22.9% of raw disk size. Only 492 of the same hits survived every order against 493 raw and 460 at four bits. The native graph still expands to 504.5 MB. |
| [00664-e5-partners](./00664-e5-partners/) | Verified | Rotating partners raised the four-slot reader from 150 to 296 correct answers out of 672 on excluded pairs and unused colors. It solved 0/84 complete panels. Giving the first answer for both questions also scored 296. Text solved every panel. |
| [00665-e5-confirm](./00665-e5-confirm/) | Verified | Checking the known participant in four E5 results raised grounded answers from 4,288 to 7,994 of 8,192 and complete combinations from 1 to 409 of 512. Wrong-role confirmation solved zero. A hand-written role and color key within four solved 429. Every archive had an answer. |
| [00666-e5-absent](./00666-e5-absent/) | Verified | Checking the known role grounded 7,974/8,192 answers but rejected only 3,723/8,192 matched deletions. The role and color rule grounded 8,026 and rejected 8,158. Of 4,469 false accepts with the role check, 4,387 had the right person and role but the wrong color. The rule also changes the role readout. |
| [00667-e5-colorcheck](./00667-e5-colorcheck/) | Verified | Adding one predicted color token to the same role check raised rejection from 3,723 to 8,133 of 8,192 and grounded answers from 7,974 to 7,982. The color token was correct on all 4,096 records at a fixed position. The full grammar rule solved 56 more pairs. |
| [00668-event-roles](./00668-event-roles/) | Verified | F263 Mean, one seed, 8,000 updates. At 32 subwords the direct reader solved 6/12,288 transfers at an unseen position. Decoding the same roots with grammar rules solved 12,043. At 64 only 68,868/98,304 decoded triples had all three literal fields intact, even given their locations. |
| [00669-event-geometry](./00669-event-geometry/) | Verified | Copy and Pair, one seed, 8,000 updates each. Paraphrase training solved 2,400/3,072 groups at eight subwords versus zero for noisy copies. New verbs passed 768/768. Double-object and passive wording passed 96/768. At 64 only 92/24,576 groups passed and none at withheld locations. |
| [00670-event-writer](./00670-event-writer/) | Verified | Two 64-wide slots, one seed, 8,000 updates. The shared event writer solved 11,807/12,288 familiar transfers at unseen positions at 64 subwords versus 2 for F668 direct. At those positions it solved 4,061/6,144 new-verb cases and 210/6,144 shifted constructions. Failures began before merging. |
| [00671-event-features](./00671-event-features/) | Verified | Four frozen input paths, seed 670, 8,000 updates each. At eight pieces, contextual E5 solved 2,717/3,072 shifted constructions against 524 with contextual TinyStories. E5 solved just 478/1,536 “took” cases. At 64, 6,428 quartets passed cosine alone and 42 passed role recovery alone. |
| [00672-event-pointer](./00672-event-pointer/) | Verified | Four linear fits, seed 672, 2,000 updates each. A 12-byte E5 pointer solved 90,886/98,304 long transfers. All errors were on “took”. At eight, “took” scored 609/1,536 versus 1,536/1,536 with TinyStories contextual. The latter chose all three words from the transfer in only 40,145/98,304 long cases. |
| [00673-event-fusion](./00673-event-fusion/) | Running | Can balanced evidence from two frozen pointers repair role direction without promoting background words? |

## Improvement Ideas: Encouraging Delayed Generalization

Based on [Generalization Beyond Overfitting on Small Algorithmic Datasets](https://mathai-iclr.github.io/papers/papers/MATHAI_29_paper.pdf) (Power et al., ICLR 2021 MathAI Workshop):

- **Weight decay (AdamW, wd=1)** — the single most effective technique; dramatically improves data efficiency and generalization speed
- **Weight decay towards initialization** — variant where weights are regularized towards their initial values rather than the origin
- **Dropout (residual dropout = 0.1)** — helps but less impactful than weight decay
- **Gaussian weight noise (σ = 0.01)** — injecting noise into parameters during forward pass provides regularization
- **Increasing training data fraction** — more data consistently reduces the optimization steps needed to generalize (roughly exponential relationship)
- **Longer optimization budgets** — delayed generalization can take 100–1000× more steps than memorization; training longer is essential
- **Learning rate tuning** — suboptimal hyperparameters severely limit generalization
- **SGD-based optimizers (Adam/AdamW) over full-batch methods** — mini-batch stochasticity helps find generalizing solutions

## Open Questions

- How does attention complexity relate to thalamic sorting?
- Can we visualize attention patterns as "correlation maps"?
- What's the minimum viable architecture for coherent text?
- Can we observe delayed generalization in our small-scale experiments?

## References

- Karpathy, A. "Let's build GPT: from scratch, in code, spelled out." YouTube, 2023.
- Vaswani, A., et al. "Attention Is All You Need." NeurIPS, 2017.
