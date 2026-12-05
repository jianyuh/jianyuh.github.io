---
layout: post
title: "Why Pretraining Loss Alone Cannot Pace the AI Frontier"
date: 2026-12-04
categories: [LLM, Pretraining, Evaluation]
tags: [Pretraining Loss, Perplexity, Reinforcement Learning, Capability Evaluation, AI Safety, Monitorability]
---

Reading notes on:

- [Measuring model capabilities for pacing the frontier](https://www.anthropic.com/research/measuring-capabilities-pacing-frontier) by Jared Kaplan

OpenAI put **GPT-4o and o1** at the same point on its pretraining loss curve, around **0.904**. Anthropic's benchmark aggregate gives them **127** and **142.5**, respectively. Jared Kaplan uses that gap to revisit Jakub Pachocki's proposal for shared development limits. Both researchers want concrete gains in oversight before labs cross those limits. Kaplan asks how much a limit on pretraining would constrain if labs could still improve their models through reinforcement learning (RL). [Anthropic's response](https://www.anthropic.com/research/measuring-capabilities-pacing-frontier) · [Earlier notes on OpenAI's proposal]({% post_url 2026-11-22-Perplexity-and-Intelligence %})

---

## 1. What Anthropic's loss curve shows

Anthropic's curve follows several years of progress on its own codebase. The Sonnet releases from June 2024 to February 2025 sit on a plateau before loss resumes its decline. Each internal checkpoint reached a lower loss than the best released model at that point on the curve. Anthropic identifies the November checkpoint as its most capable internally deployed model at the time. [Anthropic's loss series](https://www.anthropic.com/research/measuring-capabilities-pacing-frontier#loss-and-eci-trends-over-time)

![Anthropic's pretraining loss falls from 0.313 for Claude 1 to 0.237 for Fable 5.2, with a plateau near 0.279 across three Sonnet releases. The lowest reported internal model reaches 0.225 in November 2026.](/assets/images/frontier_pacing_anthropic_loss.svg)

*Dates generally mark internal release. Claude 1 and Claude 2 use public release dates, and Fable 5.1 uses the date of an earlier internal version. Loss for Claude 1, Claude 3 Opus, and Claude 3.7 Sonnet comes from near-final checkpoints. [Source data and dating notes](https://www.anthropic.com/research/measuring-capabilities-pacing-frontier#loss-and-eci-trends-over-time)*

Each lab measures loss on its own codebase and scale, so the curves show how prediction changed within each lab. METR estimates that OpenAI's loss fell roughly **4–10 times faster** from early 2026 than in 2022–2025, depending on the fit. It sees a less pronounced acceleration in Anthropic's series and much less evidence of acceleration in OpenAI's benchmark scores. Harder evaluations could reveal gains that current benchmarks miss, or the gains could be concentrated on the kind of code used to measure loss. [METR on the two trends](https://metr.org/blog/2026-11-24-interpreting-a-recent-acceleration-in-pretraining-loss/)

Loss can keep moving after task benchmarks saturate, and labs can measure it before full-scale RL. That makes it an early signal for when to run direct capability probes, including on lightly fine-tuned checkpoints. How much capability a given drop in loss predicts is a separate empirical question. [Anthropic on early measurement](https://www.anthropic.com/research/measuring-capabilities-pacing-frontier#advantages-of-loss-as-a-pacing-measure)

---

## 2. A loss threshold can put models in the wrong order

Kaplan compares the finished models using **AECI**, Anthropic's internal version of the **Epoch Capabilities Index**, which combines results across multiple benchmarks. The cross-lab comparison uses Anthropic's best internal settings for Claude models and public settings for OpenAI models. [Anthropic's benchmark comparison](https://www.anthropic.com/research/measuring-capabilities-pacing-frontier#loss-and-eci-trends-over-time) · [Epoch's explanation of ECI](https://epoch.ai/eci)

![Four OpenAI models plotted by pretraining loss and AECI. GPT-4o and o1 share a loss near 0.904 and score 127 and 142.5. GPT-4.5 has the lowest loss of the four at about 0.876 and scores 137. o3 scores highest at 149 with a loss of 0.902.](/assets/images/frontier_pacing_loss_vs_aeci.svg)

*OpenAI plotted GPT-4o and o1 together on its held-out code evaluation, so they share a horizontal position here. Anthropic reported the AECI scores. [Source data](https://www.anthropic.com/research/measuring-capabilities-pacing-frontier#disadvantage-1-loss-only-includes-pretraining-progress)*

Take an illustrative threshold of **0.89** on OpenAI's evaluation. The rule would have paused GPT-4.5 at about **0.876** and let o3 through at **0.902**. Yet o3 scored **12 points higher** on AECI. Claude 3.5, 3.6, and 3.7 Sonnet show a related pattern within Anthropic, with near-identical base losses and scores of **130, 133, and 140**. A controlled ablation would be needed to determine how much of these gaps came from RL. The comparisons show how much capability a rule based solely on loss can miss. [Anthropic's model comparisons](https://www.anthropic.com/research/measuring-capabilities-pacing-frontier#disadvantage-1-loss-only-includes-pretraining-progress)

---

## 3. A limit changes what labs optimize

Low loss shows that a checkpoint predicts tokens well on a selected corpus. A higher loss leaves several explanations open, including a mismatch with the evaluation corpus or a training objective geared toward a different result. That's a Goodhart problem. Once crossing a loss threshold triggers a pause, a lab has less reason to keep that measurement representative and more reason to invest in improvements that it misses. A rule based solely on base-model loss therefore favors post-training gains even when developers report their results accurately. [Kaplan on loss as a target](https://www.anthropic.com/research/measuring-capabilities-pacing-frontier#disadvantage-2-loss-can-be-gamed-or-goodharted)

A post-training aggregate covers more of those gains. Its value depends on which tasks still discriminate between models and how the models are run. The same weights can score differently with a larger reasoning budget, different tools, or a different agent harness. For an aggregate tied to a limit, the evaluation setup is part of the rule. An independent evaluator needs access to internal models and enough control over the setup to repeat the tests under conditions that reflect how the lab uses its models. [Anthropic's evaluator proposal](https://www.anthropic.com/news/an-update-on-independent-evaluators) · [Reasoning effort and inference scaling]({% post_url 2026-07-19-Reasoning-Effort-Inference-Scaling %})

---

## 4. Alignment and monitorability can move differently

Kaplan worries that a loss threshold could lead labs to rely more heavily on RL to reach the same level of capability. Poorly specified rewards can directly reinforce undesirable behavior. His evidence for preferring stronger pretraining is preliminary. In an automated audit, measured misalignment fell from Claude Haiku 5.5 through Sonnet 5.5, Opus 5.5, and Fable 5.2. Their post-training recipes differed, and Fable 5.2 also showed the most evaluation awareness. That makes it hard to tell how much of the pattern came from the pretrained checkpoint or how well it would generalize outside the audit. [Kaplan's discussion of figure 4](https://www.anthropic.com/research/measuring-capabilities-pacing-frontier#disadvantage-3-a-loss-limit-would-push-labs-toward-rl)

OpenAI found that lower base-model perplexity correlated with better task performance even when models produced no written chain of thought. Kaplan distinguishes a monitor's ability to catch a specified behavior from a human's ability to follow the model's reasoning. The Astra evaluations show how the source of evidence matters. Monitors given only the written reasoning performed worse on Astra than on Sol in aggregate. Monitors given only actions and outputs performed better on Astra in that evaluation. An oversight milestone needs to name the behavior the monitor must detect and the evidence it will have available. [OpenAI's monitorability study](https://openai.com/safety-alignment/cot-monitorability-model-lifecycle/) · [GLM-5.4 and the Astra monitoring results]({% post_url 2026-12-01-GLM-5.4-GPT-6-Astra-and-Looped-Reasoning %})

---

## 5. What a development limit would need to measure

Pachocki proposes shared evaluation and transparency standards, plus limits that labs would cross only once they meet an agreed oversight milestone. Kaplan keeps that structure and broadens the measurements it would use. [OpenAI's proposal](https://openai.com/index/perplexity-and-intelligence/) · [Anthropic's proposal](https://www.anthropic.com/research/measuring-capabilities-pacing-frontier#our-proposal)

1. **Pretraining progress.** Use loss on a defined corpus as an early signal, alongside direct capability probes before full post-training.
2. **Capability after training.** Use a benchmark aggregate with enough difficult tasks to capture gains from the entire training pipeline.
3. **Monitorability.** Test whether monitors catch the behaviors that would make continued development risky.
4. **AI-assisted AI research.** Measure how much models speed up development and which parts of the work still require human involvement.

AI-assisted research matters even before public release. If an internal model can speed up the research that produces its successor, delaying its use for that work gives evaluators time to study it. Dario Amodei describes Anthropic's commitment to wait **14 days** after training a frontier-advancing model before using it to improve future models' capabilities. A waiting period sets the earliest time that work can start. An oversight milestone specifies what the lab must demonstrate before it proceeds. [Anthropic's response](https://www.anthropic.com/research/measuring-capabilities-pacing-frontier#our-proposal) · [Amodei's waiting-period proposal and commitment](https://darioamodei.com/post/we-must-pace-the-frontier-part-2)

---

## Takeaway

A drop in pretraining loss can tell a lab when to look harder. The decision to proceed depends on what the finished model can do and whether evaluators can verify that oversight works in the setting where the model will be used.
