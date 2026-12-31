---
layout: post
title: "Embedding Skip Connections for Cheaper Residual Stream Expansion"
date: 2026-12-25
categories: [LLM, Architecture, Training]
tags: [Transformers, Residual Streams, Embedding Skip Connections, mHC, Attention Residuals, Gated Residuals]
---

Reading notes on:

- [Residual Stream Expansion in Practice: Costs, Trade-offs, and Embedding Skip Connections](https://arxiv.org/pdf/2612.36000)

A standard transformer carries the input embedding through depth inside a running sum of sublayer outputs. Later layers can also get a fresh copy of that embedding through a learned skip connection. Meta's study finds that this small change matches the baseline's validation loss with **about 11% fewer training FLOPs** at the largest model tested for each of two data budgets. It also lets several expanded residual designs keep less state while reaching similar loss.

---

## 1. Three ways to give a layer more information

**Manifold-Constrained Hyper-Connections (mHC)** let sublayers read from, write to, and mix multiple residual streams. The study uses **mHC-lite**, which builds a doubly stochastic mixing matrix from a weighted sum of permutation matrices. This avoids iterative Sinkhorn projection. Each sublayer still processes a single hidden-width vector, but transporting the widened state adds memory traffic. [Manifold-Constrained Hyper-Connections]({% post_url 2026-01-06-mHC %})

**Gated Residuals** also maintain multiple streams. Each sublayer reads the normalized streams through per-token, per-channel gates, then writes the same sublayer output back to each stream with a separate scalar gate. Each stream keeps its own identity path. The controller adds about **17%** to parameter count and **15%** to FLOPs per token in the 6B four-stream run. [The four-stream design in Qwen3.8-Flash-Next]({% post_url 2026-08-27-Qwen3.8-Next-GDN-QSA-Gated-Residual %})

**Block Attention Residuals (Block AttnRes)** retrieve earlier representations with attention over depth. The sublayer reads the embedding, completed block summaries, and the running sum for its current block. Keeping block summaries reduces storage and reads compared with retaining every sublayer output. A two-phase implementation batches much of the work over completed blocks. At 6B, the paper's plain PyTorch implementation adds **74%** to training step time, while the compiled two-phase implementation adds **7%**. [Attention Residuals]({% post_url 2026-03-16-attention-residuals %})

---

## 2. Normalize the embedding once and reuse it

Let $u$ be the original token embedding and $e$ be its RMS-normalized version. Embedding Skip Connections (ESC) initialize the residual stream with a learned scaling of $u$. Each later block adds its own learned multiple of $e$ just before attention.

$$
h^{(0)} = \alpha_0 u, \qquad e = \operatorname{RMSNorm}_E(u), \qquad
\tilde h^{(\ell)} = h^{(\ell)} + \alpha_\ell e \quad (1 \le \ell < L).
$$

![The original embedding initializes the first block. A shared RMSNorm computes an embedding that is added to each later block with its own learned scalar.](/assets/images/embedding_skip_connections.svg)

The shortcut enters the persistent residual stream, so the feed-forward sublayer and subsequent layers also receive its contribution. The single-stream model adds one learned scalar per layer, including the initial scale, and one shared RMSNorm. The authors test **300M to 6B** parameters at **20 tokens per parameter (TPP)** and **300M to 3B** at **100 TPP**. The roughly **11%** matched-loss FLOP saving holds at **6B and 20 TPP** and **3B and 100 TPP**. These comparisons interpolate between trained model sizes at a given data budget.

---

## 3. What explicit embedding access buys

For **mHC** and **Gated Residuals**, the normalized embedding gets a separate learned scale for each stream at each layer. At 20 TPP and from 500M parameters upward, two-stream mHC with ESC matches the four-stream design at comparable training compute. Two-stream Gated Residuals with ESC match or improve on the four-stream version over the same tested range. For **Block AttnRes**, ESC injects a cumulative embedding contribution after depth attention. At **100 TPP**, about four blocks with ESC match or improve on about eight blocks without it. At **20 TPP**, halving the block count already gave similar loss and adding ESC did little.

Table 10 measures step-time and peak allocated memory overhead relative to a standard residual model. The 30B workloads used **128 GB300 GPUs**, with **8,192 tokens per GPU** in the main configuration. These runs benchmark system cost. The matched-loss model comparisons above cover training runs up to 6B.

| 30B configuration | Step-time overhead | Peak memory overhead |
| --- | ---: | ---: |
| ESC | +0.4% | +0.2% |
| mHC, four streams | +14.6% | +38.4% |
| mHC, two streams with ESC | +6.6% | +23.1% |
| Gated Residuals, four streams (estimate) | +19.2% | +88.9% |
| Gated Residuals, two streams with ESC | +11.4% | +44.0% |
| Block AttnRes, about eight blocks | +4.5% | +9.4% |
| Block AttnRes, about four blocks with ESC | +3.5% | +8.1% |

The four-stream Gated Residuals run exceeded available memory at 8,192 tokens per GPU, so the authors estimated its overhead from a run at **4,096 tokens per GPU**. Figure 4 applies the 30B step-time overheads to the 20 TPP loss curves. In that projection, four-stream mHC saves **7% to 9%** in wall-clock time at matched loss and two-stream mHC with ESC saves **13% to 20%**. ESC alone saves **11% to 15%**. The wall-clock ordering depends on both the loss curve and the cost of each training step on this setup.

---

## Takeaway

Giving each layer direct access to the same embedding recovers part of the benefit of retaining more information across depth. In these dense models, that leaves the expanded residual machinery with less work to do. The mHC comparison is the clearest example, with similar validation loss from two streams plus a shortcut and roughly half the measured step-time overhead of four streams.
