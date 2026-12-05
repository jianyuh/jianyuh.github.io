---
layout: post
title: "Perplexity and Intelligence: What Pretraining Loss Can Tell Us"
date: 2026-11-22
categories: [LLM, Pretraining, Evaluation]
tags: [Perplexity, Cross-Entropy, Scaling Laws, AI Safety, Chain of Thought]
---

Reading notes on:

- [Perplexity and Intelligence](https://openai.com/index/perplexity-and-intelligence/) by Jakub Pachocki

GPT-3.5 scored **0.986** and GPT-6.2 Astra scored **0.761** on the same held-out snapshot of OpenAI's internal codebase. Those numbers measure next-token prediction, yet the models span a change from fluent conversation to solving open problems in mathematics. Pachocki argues that a stable measure of pretraining progress could help labs decide when to expand capability testing and when to pause development until oversight catches up.

---

## 1. What log-perplexity measures

To score a base model, give it each prefix from a held-out corpus and record the probability it assigns to the actual next token. Using natural logarithms gives the average cross-entropy loss in nats per token. Perplexity is the exponential of that loss.

$$
L = -\frac{1}{N}\sum_{i=1}^{N} \log p_\theta(x_i \mid x_{<i}),
\qquad \mathrm{PPL} = \exp(L).
$$

Perplexity is the reciprocal of the geometric mean probability assigned to the observed tokens. A loss reduction of 0.1 nats therefore raises that geometric mean by about 10.5%. The compression connection comes from coding theory. With a model-based sequence code, a token assigned probability $p$ contributes about $-\log_2 p$ bits once coding overhead is amortized. A predictor that assigns higher probabilities to unseen data can encode it with fewer bits. That gives a concrete interpretation to the loss curves in [The Architecture of Scaling Laws]({% post_url 2026-06-25-The-Architecture-of-Scaling-Laws %}).

---

## 2. What changed as the loss fell

Using a fixed code snapshot lets OpenAI compare successive generations even when the task benchmarks change. Pachocki traces the progression from coherent paragraphs with GPT-2 to learning from examples in the prompt with GPT-3. On the current evaluation, GPT-3.5 supported fluent conversation at about **0.99**, and GPT-4 could use chain-of-thought prompting productively at about **0.91**. OpenAI reports stronger capabilities in mathematics and cybersecurity below **0.80**. When the lab switched to a model near **0.76**, it began seeing solutions to open math problems it had been using as evaluations.

![OpenAI's held-out code loss falls from 0.986 for GPT-3.5 to 0.761 for GPT-6.2 Astra. A separate internal model scores 0.732, above the forecast range of 0.68 to 0.70.](/assets/images/perplexity_and_intelligence.svg)

*The chart uses release or evaluation dates and values from [OpenAI's interactive figure](https://openai.com/index/perplexity-and-intelligence/#base-model-log-perplexity).*

The plotted loss briefly rises after GPT-4.5, then falls fastest in 2026. OpenAI attributes most of that acceleration to earlier investments in research and compute, with automation contributing a smaller share. The release dates can lag the end of pretraining, though. If that lag shrank, part of the apparent acceleration would come from how the checkpoints are dated. [OpenAI's analysis](https://openai.com/index/perplexity-and-intelligence/) · [METR's analysis of the trend](https://metr.org/blog/2026-11-24-interpreting-a-recent-acceleration-in-pretraining-loss/)

Pachocki sees a possible change in 2027 if models begin making fundamental advances in pretraining research itself. He singles out **0.68–0.70** on OpenAI's evaluation as a forecast range for further capabilities. The historical pairings leave open which capabilities would emerge there and when. The proposal for an industry limit leaves its numerical value for labs to agree on. [Pachocki's forecast and proposal](https://openai.com/index/perplexity-and-intelligence/)

---

## 3. What a cross-lab comparison would require

**The evaluation corpus defines the score.** OpenAI points out that an internal codebase is a poor proxy for the general capabilities of GPT-2 and GPT-3, given their training mixtures. Even on identical raw text, loss per token varies with how the tokenizer segments the text. A comparison across tokenizers can use **bits per byte**, the total negative log probability in bits divided by the number of raw bytes. A shared protocol would still need common evaluation data, rules for context and document boundaries, and checks for training overlap. Microsoft's results illustrate how to report several domains on the same byte scale. [MAI-Base-2 pretraining notes]({% post_url 2026-10-18-MAI-Base-2-Frontier-Pretraining %})

**The mean can hide where the model improved.** A drop in aggregate loss can come from better prediction of common tokens, hard examples, or a mix of both. Per-domain or per-document results would reveal more of that distribution. The irreducible loss floor is also unknown and depends on the data and the context available to the model. Reading changes near that floor would require evidence about which predictions improved.

**The base-model score holds the inference setup fixed.** More reasoning time, post-training, or tools can improve task performance at a given pretraining loss. That makes loss a way to track the base model while task evaluations measure what the deployed system can do under specified conditions. [Reasoning effort and inference scaling]({% post_url 2026-07-19-Reasoning-Effort-Inference-Scaling %})

---

## 4. What would justify crossing a limit?

Pachocki proposes that frontier labs agree on an initial development limit using perplexity alongside other measurements. Before crossing it, labs would need to demonstrate a concrete advance in oversight, such as a successor to chain-of-thought monitoring. He also calls for shared standards for evaluating models, stress-testing safety cases and disclosing results. [Perplexity and Intelligence](https://openai.com/index/perplexity-and-intelligence/)

Chain-of-thought monitoring gives a concrete example of why both measurements matter. OpenAI's related study found that models with lower base-model perplexity performed better on tasks without a written reasoning trace. That result suggests a monitor that depends on reading the trace may have less evidence to work with as models improve. A successor would need to show directly that it can detect the behavior of concern under those conditions. [OpenAI's study of chain-of-thought monitorability](https://openai.com/safety-alignment/cot-monitorability-model-lifecycle/)

Jared Kaplan later published Anthropic's own loss curve and compared both labs' finished models on a benchmark aggregate. The follow-up looks at model pairs that a loss-based limit would rank differently from the benchmark aggregate, and at what an independent evaluator would need to test before a lab proceeds. [Why Pretraining Loss Alone Cannot Pace the AI Frontier]({% post_url 2026-12-04-Why-Pretraining-Loss-Alone-Cannot-Pace-the-Frontier %})

---

## Takeaway

A shared loss series could tell labs when to re-run capability and oversight evaluations. The hard part of the proposal is agreeing in advance on what those evaluations must demonstrate before training proceeds.
