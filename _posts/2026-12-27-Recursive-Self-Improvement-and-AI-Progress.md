---
layout: post
title: "How Recursive Self-Improvement Could Change the Pace of AI Progress"
date: 2026-12-27
categories: [LLM, AI Safety, Economics]
tags: [Recursive Self-Improvement, AI R&D, AECI, Compute, Scaling, Frontier Pacing]
---

Reading notes on:

- [Recursive Self-Improvement and the Pace of AI Progress](https://www.anthropic.com/research/working-papers/2026-04/recursive-self-improvement-and-the-pace-of-ai-progress.pdf)

The fitted pace of Anthropic's capability index rose from **15.3 to 32.3 points per year** around October 2025. One explanation is that better models are speeding up the research that produces their successors. Another is that rising compute and researcher headcount are pushing the frontier toward a higher steady pace. This working paper builds an economic model that can produce either outcome, then asks what the recent acceleration can tell us about the years ahead.

---

## 1. Better models make research compute more productive

The **Anthropic Epoch Capabilities Index (AECI)** combines benchmark results on a scale the paper treats as logarithmic in capability. A straight line on the index corresponds to a constant percentage growth rate in the model's underlying capability measure. The paper uses the December 4 data, with the latest internal model at about **186**. Extending the **32.3-point** slope gives about **254** at the end of 2028 and reaches **300** in June 2030. Those dates provide a reference for what happens if the pace holds steady. [How Anthropic compares AECI with pretraining loss]({% post_url 2026-12-04-Why-Pretraining-Loss-Alone-Cannot-Pace-the-Frontier %})

The growth model treats research input as a combination of human researchers and compute. A lab can add chips, and a stronger model can also get more research done on the same chips. In the simplest version, each unit of compute for AI R&D becomes proportionally more productive as capability rises. That creates feedback even with partial automation. For example, agents can run more experiments while researchers retain responsibility for deciding which ideas to pursue. [A bounded autoresearch experiment with Inkling 2 Small]({% post_url 2026-11-10-Inkling-2-Small-594B-MoE-Joint-RL %})

For capability growth $g_Q$, Equation 6 separates growth in physical inputs from the feedback due to progress itself.

$$
\frac{d\ln g_{Q,t}}{dt}
= \lambda g_{\kappa,t} + (\lambda s_{K,t} - \beta)g_{Q,t}.
$$

Here $g_\kappa$ is the growth of research compute and researcher headcount, weighted by their local contributions to research input. The return to more input is $\lambda$, and the sensitivity of research input to compute is $s_K$. The term $\beta$ captures the rising difficulty of making further gains. With constant elasticities and positive input growth, $\lambda s_K < \beta$ yields a finite steady growth rate. The pace can rise substantially before it settles. If $\lambda s_K > \beta$, higher capability growth reinforces itself and the model has a finite-time singularity. The paper uses that mathematical result to distinguish growth regimes. The simulated paths put no physical ceiling on capability.

---

## 2. The same acceleration supports opposite explanations

A single slope change in October 2025 fits the observed scores better than the fitted feedback equation, with **1.36 versus 1.66 points** of root-mean-square error. To explore continued acceleration, the authors assume roughly **5× annual growth** in compute and **2×** in researchers. They use these estimates to constrain how much of the observed change came from inputs. The data leave the return to those inputs, $\lambda$, uncertain. Equation 11 illustrates the trade-off at **1.4 log points per year** of input growth. As $\lambda$ rises, input growth accounts for more of the observed **0.48 log points per year** of acceleration, leaving a smaller contribution for net feedback.

![Using the paper's illustrative input growth of 1.4 log points per year, the implied net feedback contribution falls from positive at low returns to research inputs to negative at high returns, crossing zero near 0.34.](/assets/images/rsi_feedback_calibration.svg)

Figure 5 shows what this means in practice. With a fixed compute elasticity of **0.75**, four fits to the same benchmark history are close in sample. At $\lambda=0.25$, outside input growth explains relatively little of the observed acceleration, so the fit needs positive net feedback and eventually becomes explosive. At $\lambda=0.5$, input growth explains more than the observed acceleration and the fit settles at **80 AECI points per year**. That is still about **5.2 times** the 2025 pace. A large near-term gain is compatible with either growth regime.

---

## 3. The result depends on which research tasks improve

When models take on a larger share of research tasks, the paper allows compute's elasticity to rise. That makes further capability gains more consequential for research output. In Figure 2, **44%** of the **108** constant-elasticity scenarios reach 300 by the end of 2028. The share rises to **94%** of the **108** rising-elasticity scenarios. Across the two grids, the share is **69%**. These percentages count selected parameter combinations. Changing the grid or fitting to different benchmark resamples changes the result. At the low and high ends of the estimated slope change, the corresponding shares are **39%** and **96%**. An AECI of 300 is itself a large extrapolation beyond the observed scores. Its practical meaning depends on how far benchmark performance transfers to the kinds of work that set the pace of research.

The picture changes again when AI improves unevenly across tasks. Generating code or running a well-specified experiment can get cheaper while choosing a promising research direction remains hard. With complementary tasks, a growing share of compute eventually goes to the work that improves slowest. In the paper's long-run model, even with full automation, the feedback strength approaches $\lambda\theta$, where $\theta$ measures improvement on the slowest tasks. A sufficiently low $\theta$ can make growth settle after an initial surge.

In three illustrations in Figure 11, the authors vary how much research spending starts on slow tasks and where those tasks fall in the order of automation. All three eventually settle at **2.1 times the 2025 pace**. Their end-of-2028 index scores still range from **260 to 335**. Both the severity of the bottleneck and how long it takes to bind matter for near-term progress.

---

## 4. Freezing inputs and delaying model use affect different terms

An input freeze holds compute and researcher headcount fixed. It removes the direct contribution from growing inputs, while the models already doing research can still make those inputs more productive. A waiting period keeps the latest model out of capabilities research for a specified time. The frontier can keep advancing while research uses an older model. At **32 points per year**, a one-month lag corresponds to about **2.7 index points**. At **120 points per year**, the same calendar lag corresponds to **10 points**. [How capability and oversight thresholds could pace development]({% post_url 2026-11-22-Perplexity-and-Intelligence %})

![Median delay in reaching AECI 300 by policy and baseline regime. A freeze buys 3.4 months in explosive scenarios and 67.4 in transition scenarios. A three-month wait buys 7.9 and 9.1 months, respectively.](/assets/images/rsi_pacing_delays.svg)

In Table 1, the policy simulations start on **January 1, 2027**. Across the **216** constant- and rising-elasticity scenarios, waiting **one, two, or three months** delays reaching 300 by a median of **3.5, 6.4, or 9.0 months**, respectively. The delay can exceed the wait because each successive model enters the research loop late. Freezing inputs has a median delay of **12.6 months** overall, with the larger effect in scenarios where growth relies on expanding compute and staffing. Combining a freeze with a three-month wait changes the share reaching 300 by the end of 2028 from **69% to 20%** in the paper's grid.

When ideas get harder to find, a fixed wait also removes the model's finite-time singularity. Each successive interval uses models that already exist, so the progress made in any one interval is finite. The growth rate can still keep rising.

---

## Takeaway

The observed speedup constrains the sum of input growth and net feedback. How much came from each remains uncertain. As models take on more research work, the pace will depend on whether they improve at the tasks that still constrain the whole workflow. That uncertainty matters for pacing policy because a compute freeze acts on input growth, while a delay in using new models acts directly on the feedback loop.
