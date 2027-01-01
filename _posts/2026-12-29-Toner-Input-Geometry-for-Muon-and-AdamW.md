---
layout: post
title: "Toner Makes Muon and AdamW Aware of Layer Inputs"
date: 2026-12-29
categories: [LLM, Optimization, Pretraining]
tags: [Toner, Muon, AdamW, Preconditioning, Input Geometry, Large-Batch Training]
---

Reading notes on:

- [Toner: Improving Muon and AdamW with Input Geometry](https://mohamad-amin.github.io/blog/toner/)

A weight update can look balanced as a matrix and still change a layer's outputs mostly along a handful of input directions. After **2.7B training tokens**, the strongest input direction in each of 32 attention layers of Marin 130M carried **85 to 156 times** the energy of the average direction in that layer. **Toner** uses those input statistics to change how an optimizer updates hidden weight matrices. In the reported runs, the gain over Muon is most visible as the batch gets larger.

---

## 1. Equal responses can produce uneven feature changes

For a linear layer $y=Wx$, a weight update changes the output by $\Delta W x$. Muon computes a momentum matrix $M$ and approximates its polar factor with Newton-Schulz iterations. If $M$ has full column rank, the exact polar factor preserves the length of every input vector. For a wide matrix, the exact factor includes a projection, and a finite approximation can also change lengths. [How Muon and SOAP normalize matrix updates]({% post_url 2026-07-26-SOAP-Muon-Higher-Order-Optimizers %})

Actual inputs occupy some directions more strongly than others. Write $C=\mathbb E[xx^\top]$ for the **uncentered input second moment**, with eigenvectors $v_i$ and eigenvalues $\lambda_i$. Along each eigenvector, the contribution to the mean squared output change is the input energy times the squared response to a unit vector.

$$
\mathbb E\|\Delta W x\|_2^2 = \sum_i \lambda_i\|\Delta W v_i\|_2^2.
$$

Under ideal full-column-rank Muon, each response has unit length before learning-rate scaling, and the shares of output-change energy follow the shares of input energy. In the Marin sample, roughly **80%** of directions were below the mean, and the leading direction alone accounted for a median **21%** of the energy. The step therefore gives very different weight to the inputs the layer actually receives, even when its response to every unit vector has the same length.

---

## 2. Precondition before and after the polar operation

Toner estimates $C$ from sampled activations using an exponential moving average. It scales the mean eigenvalue to one, adds damping, and normalizes inverse powers to a fixed Frobenius norm. For a matrix with $n$ input coordinates, the ideal MuonT update is

$$
\begin{aligned}
A &= \frac{nC}{\operatorname{tr} C} + \epsilon I, \\
R_q &= \frac{\sqrt{n}\,A^{-q}}{\|A^{-q}\|_F}, \\
D &= \operatorname{polar}(M R_a)R_b, \\
\Delta W &= -\eta\bigl(sD+\lambda W R_b^2\bigr).
\end{aligned}
$$

The inner factor changes how input directions influence the polar operation. With exact, full-column-rank polar factors, changing this factor can rotate the response to a direction while preserving its length. The outer factor sets that length along each input eigenvector. Ignoring damping, the resulting feature energy along direction $i$ scales as $\lambda_i^{1-2b}$, so increasing $b$ flattens the energy distribution. With wide matrices, the inner factor can also affect response lengths through the projection.

Matching the two factors follows from taking a step in transformed input coordinates and mapping it back. With both powers set to **½** in the undamped, positive-definite case, the corresponding step-size constraint bounds the largest RMS feature change along any output direction. The main recipe uses **½ inside and ⅛ outside**, giving the two operations separate strengths. The Marin implementation uses damping **0.001** and an EMA coefficient of **0.938**, applies Muon's matrix-shape multiplier $s$ to the adaptive update, and multiplies the base hidden-matrix learning rate by $\sqrt{2}$. Embeddings, the output head, and normalization parameters retain their baseline optimizer updates.

Weight decay also uses the outer factor. Multiplying by $R_b^2$ shrinks weights less along high-energy input directions. With the adaptive update held fixed, this shaped decay improved validation loss over ordinary decay at all four tested batch sizes in the nanoGPT ablation. **AdamT** uses **¼** for both factors. It tracks the first moment of the original gradient and the second moment of the transformed gradient, then maps the adaptive step back while preserving its Frobenius norm. [Shampoo and SOAP use related matrix preconditioning built from gradient statistics]({% post_url 2026-06-23-SOAP-Shampoo-Adam-Eigenbasis %}).

---

## 3. Large batches make the difference visible

The Marin tests cover **130M, 300M, 520M, and 1.2B** non-embedding parameters, with base budgets from **2.7B to 24.2B tokens**. At the smallest tested batches, Muon and MuonT reached similar losses. Across the four models at a **4M-token batch**, estimated savings at matched loss span **13% to 24%**. The largest model used a smaller search over baseline settings, with settings transferred to the 2M and 8M batches.

![At a fixed 24.2B-token budget on Marin 1.2B, the Muon and MuonT loss curves start close at 1M tokens per update. As batch size rises to 8M, Muon's C4 loss rises to 2.9492 and MuonT's rises to 2.9117.](/assets/images/toner_marin_batch_loss.svg)

At **8M tokens per update**, the 1.2B MuonT run gives an estimated **22.5%** token saving over Muon at the same batch size. Appendix A2 also reports **26.4%** under a different interpolation. Both estimates use the measured loss and a reference curve to infer how long Muon would take to reach it. The article separately reports about **1.5%** additional training time in the 1.2B comparison. The preconditioner adds state, but computing it from activations lets some of the work overlap backpropagation.

The authors also tested increasing the batch while keeping the total token budget fixed. On Marin 130M, moving from **0.5M** tokens per step with Muon to **0.75M** with MuonT reduced the number of updates from **5,120 to 3,413**, and C4 loss fell from **3.4621 to 3.4571**. On the 1.2B model, MuonT reached **2.8936** at a 4M batch and Muon reached **2.8986** at a 2M batch. These comparisons suggest that larger batches can remain useful with MuonT. The exact critical batch size depends on the target loss and how much extra token cost the training run can tolerate.

MuonT also retained estimated savings of **10% to 13%** on the 130M runs when both training length and batch size increased, up to **21.5B tokens**. AdamT improved the tuned AdamW baseline as well, with estimated savings of **about 24%** at 130M and **15%** at 300M using 2M-token batches.

---

## 4. Balancing feature energy explains only part of the gain

The authors used the same measured input spectra to calculate how much feature-change energy falls on the leading direction. Its median share fell from **21%** for ideal Muon to **7.9%** with the main MuonT recipe. The **¼ inside, ¼ outside** variant brought it down further to **2.5%**, yet the main recipe trained better in several tests.

One continuation experiment started from a common nanoGPT checkpoint and changed the orientation of selected Muon responses while approximately preserving their lengths. Changing the responses to high-energy inputs improved loss by **0.0037 nats**, close to the **0.0042** improvement from changing all directions in the square and tall matrices. Changing only low-energy responses improved loss by **0.0006**. That makes a case for the inner factor independently of the outer rescaling. The experiments give less evidence about why the advantage grows with batch size.

---

## Takeaway

Toner uses layer inputs to control both the orientation and strength of hidden-matrix updates. In the Marin runs, this expanded the range of batch sizes that reached comparable validation loss at a fixed token budget. The wall-clock benefit of taking fewer steps depends on how efficiently the hardware can process the larger batches and overlap the extra preconditioning work.
