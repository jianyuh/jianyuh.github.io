---
layout: post
title: "AutoClimb: Training Long-Horizon Agents with Evolving Rubrics"
date: 2026-12-28
categories: [LLM, RL]
tags: [AutoClimb, GRPO, Reward Shaping, Rubrics, Coding Agents, Computer Use, Post-Training]
---

Reading notes on:

- [AutoClimb: Recursive Rubric Self-Improvement for Long-Horizon Agents in Coding, Computer Use, and Auto Post-Training](https://facebookresearch.github.io/RAM/blogs/autoclimb/)

Two coding agents can fail the same test suite for different reasons. One reproduces the bug and narrows it down to the right function. The other edits an unrelated file. An outcome-only reward gives both attempts zero. A rubric can give the first agent partial credit, but a criterion such as running tests loses value once almost every attempt satisfies it. **AutoClimb uses recent successes and failures to rewrite the rubric while the agent is still training.** The same model attempts tasks, scores trajectories, and proposes revisions. The environment's outcome determines whether a revision earns its place.

---

## 1. A rubric changes how GRPO ranks attempts

For each prompt, the agent samples a group of trajectories. In the coding experiments, tests supply the binary outcome. The model acting as judge reads the whole transcript and the current rubric, and can also see the tests and reference patch. The acting agent sees the task without the rubric. For groups with mixed outcomes, the training reward combines the outcome and the judge's score, which lies between 0 and 1.

$$
r(\tau) = r_\omega(\tau) + \lambda\, r_\rho(\tau), \qquad
A_i = \frac{r(\tau_i) - \mu}{\sigma + \varepsilon}.
$$

Here, $\mu$ and $\sigma$ are the mean and standard deviation of the rewards within the prompt group. Setting $\lambda = 0$ gives outcome-only RL. In the binary setting, the rubric term is also skipped when every attempt in a group has the same outcome. Within a mixed group, a criterion that adds the same score to every attempt cancels out when GRPO subtracts the mean. A criterion that distinguishes two failed attempts can therefore change their advantages even when the outcome score is identical. [How GRPO uses group-relative rewards]({% post_url 2026-11-04-Training-On-Outcomes-GRPO-Family-IFStruct %})

---

## 2. Recent rollouts decide which rubric to keep

![In the RL loop, the agent samples attempts, the judge scores them with the current rubric, and GRPO updates the policy. In the rubric loop, a rolling buffer supplies contrasting attempts to the generator. The quality gate sends a revised rubric back to the judge only if it widens the score gap between successes and failures.](/assets/images/autoclimb_reward_loops.svg)

AutoClimb starts with hand-written criteria. A rolling buffer stores recent trajectories, verified outcomes, and rubric scores. Every few rollout steps, the system selects groups with the highest outcome standard deviation. With binary outcomes, those are the groups closest to an even split between passes and failures. The generator sees the task, the current rubric, and the contrasting attempts in each group. It proposes edits for each group, then a second call merges the proposals into a single rubric with a cap on the number of criteria.

The generator looks for criteria that increase the standard deviation of rubric scores. The **quality gate** checks whether the spread favors successful attempts. On an evaluation subset from the buffer with equal numbers of successes and failures, the judge scores trajectories using both rubrics. For each prompt group $g$, the gate subtracts the mean score of the failed attempts from that of the successful attempts. It averages those gaps across prompts and adopts a candidate only if the average grows.

$$
\mathrm{sep}(\rho) = \frac{1}{|\mathcal{G}|}\sum_{g \in \mathcal{G}}
  \left(\overline{r}_{\rho,g}^{+} - \overline{r}_{\rho,g}^{-}\right),
\qquad \text{accept } \rho' \text{ if } \mathrm{sep}(\rho') > \mathrm{sep}(\rho).
$$

A check for whether the agent ran any tests might become a check for whether a targeted test fails before the patch and passes after it. The gate measures how well that distinction tracks success on the sampled rollouts. The outer loop searches over criteria while the inner loop updates weights. [Meta-Harness applies an outer search loop to the agent's runtime]({% post_url 2026-04-14-Meta-Harness %})

---

## 3. Coding results across model size and context

The coding runs train on SWE-Gym. The table uses the four-benchmark averages from Tables 1 and 2. Each benchmark's Avg@8 is the mean success rate across eight attempts. The Qwen3.5 and Qwen3.8 evaluations share SWE-bench Verified, SWE-bench Pro, and SWE-rebench. Qwen3.5 also uses held-out SWE-Gym, while Qwen3.8 uses DeepSWE 1.1.

| Model | Before RL | Outcome-only RL | Static rubric | AutoClimb |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-4B | 31.53 | 34.64 | 34.80 | **37.22** |
| Qwen3.5-27B | 49.08 | 51.49 | 51.12 | **53.57** |
| Qwen3.5-397B-A17B | 53.18 | 54.53 | not reported | **55.44** |
| Qwen3.8-27B (128K) | 59.88 | 59.83 | 60.80 | **62.28** |
| Qwen3.8-27B (256K) | 60.04 | 60.86 | not reported | **62.48** |
| Qwen3.8-2.4T-A95B (256K) | 66.37 | not reported | not reported | **68.20** |

Across these runs, AutoClimb raises the benchmark average by **2.8% to 18.1% relative to the checkpoint before RL**. For the three Qwen3.5 comparisons in the table, that works out to **about 1.7× to 1.9× as much improvement as outcome-only RL**. The 2.4T run shows a gain over its own starting checkpoint. The article reports no matched outcome-only run at that size. Figure 4 also shows why the ratio depends on training budget. On Qwen3.5-397B-A17B at **1B, 2B, and 4B RL tokens**, the relative improvements from AutoClimb were **2.4%, 2.4%, and 4.3%**. Outcome-only RL yielded **2.1%, 1.7%, and 2.6%**, respectively.

The static rubric helped Qwen3.5-27B on held-out SWE-Gym, where it beat outcome-only RL by **0.82 points**. It trailed outcome-only RL by **2.50 points** on SWE-rebench. On SWE-bench Pro and SWE-rebench, AutoClimb beat outcome-only RL by **1.02 to 3.29 points** across the three Qwen3.5 models. That comparison matters because the rubric gate only sees training rollouts, while these benchmarks test how the trained policy transfers.

---

## 4. Computer use and automated post-training

| Evaluation on Qwen3.8-27B | Before RL | Outcome-only RL | Static rubric | AutoClimb |
| --- | ---: | ---: | ---: | ---: |
| Held-out CUA-Gym (Avg@8) | 35.00 | 42.04 | 44.34 | **46.17** |
| OSWorld v2.1 (Avg@3) | 17.28 | 20.99 | 23.15 | **25.00** |
| PostTrainBench (48-task average) | 19.77 | 30.81 | 33.96 | **38.67** |

In computer use, the judge can inspect screenshots. A rubric generator that read only the transcript performed similarly to one that also saw screenshots in the reported CUA-Gym run. The transcript records what the agent observed, so the text-only generator could still write criteria about what happened on screen. **10 of its 16 final criteria** referred to visual evidence or properties. Averaged across CUA-Gym and OSWorld, the gain over the starting checkpoint was **9.45 points** with AutoClimb and **5.38 points** with outcome-only RL, about **1.8×** as much.

In automated post-training, the agent gets **10 hours** to train and submit a target model. The outcome reward is the submitted model's benchmark score, with zero assigned when a run is flagged for breaking the rules. The rubric judge can inspect the submitted artifacts for up to **30 minutes**. The evaluation includes **24 training tasks and 24 tasks with an unseen target model, benchmark, or both**. AutoClimb adds **18.90 points** over the starting agent, compared with **11.04 points** from outcome-only RL, about **1.7×** as much. [An autoresearch case study with Inkling 2 Small]({% post_url 2026-11-10-Inkling-2-Small-594B-MoE-Joint-RL %})

---

## 5. What the rubric learns over time

The generator refines criteria, splits broad criteria into narrower ones, and merges criteria that have begun to overlap. By the end of the four coding runs tracked in Figure 8, **70% to 98% of the rubric text** was new or revised. The share of proposals that passed the gate fell from **50%** in the first third of training to **34%** in the last. Figure 7 sums gains from accepted revisions, each measured on that round's buffer sample. Since the samples change and only positive changes are accepted, the cumulative curve measures accepted edits and cannot quantify progress on a fixed evaluation set.

Rubric length can change just as sharply. In the text-only computer-use run, the rubric grew from **401** to **15,754 tokens** by version 23. Version 24 merged and shortened it to **1,922 tokens**, an **88% reduction**, passed the gate, and held its CUA-Gym performance. The system capped the number of criteria, while the generator had no text-length limit.

---

## Takeaway

The same tasks can yield a different training signal as the agent improves. Verifiable outcomes give AutoClimb a way to test which rubric changes distinguish successful attempts from failures on recent experience. In matched comparisons, the evolving rubric improved average benchmark scores over outcome-only RL and, where measured, a fixed rubric.
