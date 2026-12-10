---
layout: post
title: "DFly2: Sharing Sparse Attention for Long-Context Speculative Decoding"
date: 2026-12-09
categories: [LLM, Inference, Speculative Decoding]
tags: [DFly2, Sparse Attention, KV Cache, Long Context, DFlash, DSpark, LLM Serving]
---

Reading notes on:

- [DFly2: Turbocharging Long-Context Speculative Decoding by Sharing the Target's Sparsity](https://arxiv.org/pdf/2611.34776v1)

On DeepSeek-V4.1-Flash, the 512 positions selected by the query just before a draft block retain about **88%** of the index-score mass that later queries put on their own top 512. A window of the same size retains **15–18%**. DFly2 uses that earlier selection to read the target model's existing KV cache. In the paper's high-concurrency serving tests, that design delivers **62% more throughput on CodeSpan 64K** and **81% more on SWE 64K** than DSpark at the same per-user decode speed.

---

## 1. A drafter has two choices about context

In [speculative decoding]({% post_url 2024-12-15-speculative-decoding %}), a smaller model proposes a block and the target verifies it in one pass. The target emits the accepted prefix plus one token of its own, using the usual verification rule to preserve its output distribution. Let $\tau$ be the mean number of tokens emitted per round, including that extra token. With $m$ context positions read by the drafter, the paper models decode time per token as

$$
T_{\mathrm{tok}} = \frac{T_{\mathrm{draft}} + T_{\mathrm{verify}}}{\tau},
\qquad
T_{\mathrm{draft}} = T_0 + T_{\mathrm{attn}}(m).
$$

DFly2 proposes five tokens per round, so $\tau$ ranges from 1 to 6. Reading more context can improve the proposals and raise $\tau$. It can also increase the time spent drafting each block.

**Which cache supplies the context?** [DFlash and DSpark]({% post_url 2026-06-29-DFlash-DSpark-Diffusion-Speculative-Decoding %}) project target hidden states into their own keys and values. DFlash reads the full history and DSpark reads a recent window. A full cache for a three-layer drafter adds **3.4 KiB per context token** on top of DeepSeek-V4.1-Flash's **4.4 KiB** in the paper's BF16 accounting. Removing those extra entries raises estimated KV-limited concurrency at 32K to **1.73×** that of a full-cache drafter. Sharing also lets prefill skip the draft cache build and lets the drafter reuse the target's prefix-cache hits.

**Which positions does the drafter read?** A drafter that shares the target's cache can still pay to read the entire history. At 128K on DeepSeek, full-history drafting takes **14–23%** of a decode step, depending on load. A bounded read takes **4–6%** across the tested lengths and loads. A recent window gives that bound at the cost of missing older instructions or tool responses. DFly2 instead takes the locations returned by the target's existing sparse indexer, so it can reach any part of the context with a fixed number of reads.

---

## 2. How long does one selection hold?

The previous verification pass produced the anchor at row $A$ from the target query at row $A-1$. That query's top-512 set is available when drafting starts. To measure how well it serves a later query at row $t$, the authors run the target on the actual continuation. They use $S_t$ for that query's own top-512 set and $p_t(s)$ for the index-score distribution over positions. Their coverage metric is

$$
\operatorname{Cov}(t) =
\frac{\sum_{s \in S_{A-1}} p_t(s)}{\sum_{s \in S_t} p_t(s)}.
$$

The denominator is the largest mass any 512 positions can capture for that query. On **158,638 blocks** from the DeepSeek-V4.1-Flash evaluation, mean coverage increases slightly from **87.3%** at 16–32K to **88.0%** at 64–128K, while the equally sized recent window drops from **17.5%** to **14.7%**. Even at the fifth slot in the deepest paired layer, the reused selection retains **81.1%** at 64–128K. These percentages weight positions by index score.

Rotating the same query to each later row leaves its top-512 unchanged in all 72 combinations of slot, layer, and context length tested. This points to changes in query content as the source of the drift across slots. [IndexCache]({% post_url 2026-06-27-IndexCache-Cross-Layer-Index-Reuse %}) exploits a related stability across layers for one query. DFly2 relies on stability across nearby queries within a paired layer.

---

## 3. What each draft layer reads

![The target query at row A minus one produces the anchor and records the indices. Each DFly2 layer gathers the corresponding KV latents from its paired target layer and uses the same selected context across all five draft slots.](/assets/images/dfly2_shared_context.svg)

Each of DFly2's three layers pairs with a sparse attention layer in the target. For draft layer $i$, paired with target layer $L_i$, the read set is

$$
R_i = S_{A-1}^{(L_i)} \cup N,
$$

where $N$ is a separately stored near window when the target has one. The draft layer uses its own trained projections on the selected target KV latents and attends to them alongside its own temporary block latents. It starts training with the paired layer's attention projections, norms, and a subset of its routed experts. Copying the query down-projection starts the drafter in the query space used by that target layer's indexer.

| Target | Paired layers | Sparse selection | Separate window | Positions including the six block rows |
| --- | --- | --- | --- | ---: |
| DeepSeek-V4.1-Flash | 28, 32, 36 | 512 positions | 128 positions | 646 |
| GLM-5.3-Flash | 35, 39, 43 | 512 pools of four positions | None | 2,054 |
| Hy4 flash | 33, 37, 41 | 2,048 positions | None | 2,054 |

On DeepSeek, the paired layers each contribute a distinct selection over [shared long-range latents]({% post_url 2026-09-14-DeepSeek-V4.1-Flash-KV-Cache-Compression %}). Pairing with layers 37–39 gives all three draft layers the selection from layer 36 and costs **4.6%** in mean accepted length in the ablation. GLM's [IndexPool]({% post_url 2026-08-28-GLM-5.3-Flash-Hybrid-Attention-Vision-In-The-Loop %}) groups four positions under each index, and the indexed cache already includes recent positions.

Two paths supplement the shared cache. A gate feeds the target's final hidden state into the anchor slot, giving the drafter the representation that produced the anchor. After the parallel stack, a small sequential correction uses the proposed token from the preceding slot. It can attend to the shared context again and to the draft prefix. Removing those two attention reads reduces accepted length by **2.8%** in the DeepSeek ablation, and the reads account for **under 1%** of a decode step on the tested eight-way tensor-parallel engine.

Training freezes the target and recomputes its selections with frozen copies of the paired indexers. A weighted distillation objective combines KL divergence and total variation distance at each slot. The weights use earlier-slot draft probabilities to account for whether verification is likely to reach a slot. At serving time vLLM passes the selections from verification and reads the existing KV pages, without registering a separate KV group for the drafter.

---

## 4. From accepted tokens to serving throughput

The authors train all drafters with the same recipe at **32K** and test long contexts up to **128K**. The table below gives the paper's family averages as greedy / sampled accepted length, with thinking disabled. Sampled temperature is 1, or 0.9 for Hy4 flash. The baseline is the best by accepted length within each row among full-cache DFlash, windowed DFlash, and DSpark.

| Target | Workload | Best baseline | DFly2 |
| --- | --- | --- | ---: |
| DeepSeek-V4.1-Flash | General | DSpark 3.81 / 3.51 | **4.12 / 3.88** |
| DeepSeek-V4.1-Flash | Long context | DFlash 3.40 / 2.88 | **3.74 / 3.32** |
| DeepSeek-V4.1-Flash | Agentic | DFlash 3.55 / 3.25 | **4.06 / 3.75** |
| GLM-5.3-Flash | General | DSpark 3.68 / 3.35 | **3.96 / 3.69** |
| GLM-5.3-Flash | Long context | DSpark 3.05 / 2.64 | **3.85 / 3.36** |
| GLM-5.3-Flash | Agentic | DSpark 3.10 / 2.99 | **4.03 / 3.68** |
| Hy4 flash | General | DSpark 3.81 / 3.73 | **3.96 / 3.95** |
| Hy4 flash | Long context | DSpark 3.20 / 3.01 | **3.63 / 3.46** |
| Hy4 flash | Agentic | DSpark 3.16 / 2.95 | **4.11 / 3.88** |

The margin over the best baseline grows from **3.9–10.5%** on general workloads to **10.0–31.5%** on long-context and agentic workloads. In the DeepSeek ablation, reading only the near window lowers the long-context average from **3.62 to 2.76** across four settings. Removing only the near window takes it to **3.50**. The selected long-range positions account for most of the difference.

Prefill can change the serving result even when decode is much faster. On the DeepSeek agentic sets at concurrency one, full-cache DFlash achieves **2.78×** average decode speedup and **0.90×** end-to-end speedup versus the target alone. DFly2 achieves **3.10×** and **1.50×**, respectively. The windowed DFlash baseline still builds the full draft cache at prefill in this experiment. DFly2 skips that build, with only one extra hidden-state vector per request to pass from prefill to decode.

In the separate DeepSeek concurrency sweep on H20 GPUs, DFly2's throughput at matched per-user decode speed is **28% higher** on short text, **62% higher** on CodeSpan 64K, and **81% higher** on SWE 64K versus DSpark. At matched aggregate throughput, per-user decoding is **15%, 23%, and 24% faster**, respectively. The two 64K runs use eight prefill instances per decode instance, and aggregate throughput counts the whole deployment.

---

## Takeaway

DFly2 turns the target's sparse selection into an input to the next draft block. Reusing the indices bounds the drafter's attention even as prompts grow. Reusing the KV behind those indices avoids a second cache build and saves memory across requests. The target still does its own selection and verification, so the reported serving gains depend on how much time and memory drafting and prefill consume in that deployment.
