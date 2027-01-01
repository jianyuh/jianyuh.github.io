---
layout: post
title: "ReVal Learns from Old Rollouts Using the Model's Own Logits"
date: 2026-12-26
categories: [LLM, Post-Training, RL]
tags: [ReVal, Off-Policy RL, Replay Buffer, Bellman Residual, GRPO, RLVR]
---

Reading notes on:

- [Off-Policy Value-Based Reinforcement Learning for Large Language Models](https://arxiv.org/pdf/2603.23355)

A model sampling eight math solutions may find the only correct one on the last attempt. After an optimizer step, that solution came from an older policy, even though the verifier's reward still applies. **ReVal** fits a Bellman objective to rewarded trajectories, including ones sampled from earlier checkpoints. It uses the same model's logits as token-action values, so the replay loop can train without a separate value network.

---

## 1. Why the logits can serve as action values

The state is the prompt plus the tokens generated so far. The action is the next token, and the verifier supplies a reward for the completed response. In ReVal, the model's logits give one soft action value for each possible next token. The log-sum-exp over the vocabulary gives the state value, and applying softmax yields the token policy. [How outcome-based policy gradients use the same kind of verifier]({% post_url 2026-11-04-Training-On-Outcomes-GRPO-Family-IFStruct %})

$$
Q_\theta(s,a) = \operatorname{logit}_\theta(s,a), \qquad
V_\theta(s) = \log \sum_a \exp Q_\theta(s,a), \qquad
\log \pi_\theta(a \mid s) = Q_\theta(s,a) - V_\theta(s).
$$

Two logit vectors can give identical token probabilities and different state values. Adding a common offset to every logit at a prefix leaves the softmax unchanged and shifts the log-sum-exp. That makes the state-value term important when fitting the loss, even though it disappears from the sampling policy.

---

## 2. Match the reference when the verifier supplies no reward

The paper starts from Trajectory Bellman Residual Minimization (TBRM). Its objective includes the trainable model's value for the initial prompt. Even when the trainable and reference models have identical weights and the trajectory has zero reward, that term can drive an update. ReVal introduces reference-based reward shaping, which makes the initial-state term a **difference** between the two models' values.

$$
\mathcal L_{\mathrm{ReVal}}(\theta) =
\frac{1}{|\mathcal D|} \sum_{\tau \in \mathcal D}
\left[
V_\theta(s_1) - V_{\mathrm{ref}}(s_1)
+ \log \frac{\pi_\theta(\tau)}{\pi_{\mathrm{ref}}(\tau)}
- \frac{r_{\mathrm{rule}}(\tau)}{\beta}
\right]^2.
$$

This is Equation 2 written with a single log ratio. The tokenwise Bellman residuals sum along the response, so the intermediate state values cancel and the trajectory log ratio sums over its tokens. At initialization with matching weights and zero verifier reward, the residual is exactly zero. Once the policy moves, a zero-reward trajectory can still pull it toward the reference. In the Qwen2.5-Math-7B ablation, centering scores by each prompt's mean gave the best reported result among the tested reward variants. With mixed outcomes, this gives failed responses an explicitly negative target.

---

## 3. A replay buffer decouples sampling from updates

![Each fresh rollout batch feeds one update and enters a FIFO buffer. A sample from the buffer feeds a second update with the same ReVal loss.](/assets/images/reval_replay_buffer.svg)

The main runs collect **128 prompts × 8 responses**, or **1,024 trajectories**, per iteration. The FIFO buffer holds **5,120 trajectories**, equivalent to five batches at that collection rate. Section 4.3 describes a general loop that draws update batches from the buffer. Appendix A gives the schedule for the reported main runs. The first update uses the fresh batch, and the second uses a sample from replay. Both fit the same objective. The stored answer and its verifier result can be reused while the current model reevaluates the trajectory probabilities.

The reward scale $\beta$ sets the size of the verifier signal relative to the reference terms. With longer responses, the log ratio sums over more tokens. The paper used **0.002** for the 1.5B distilled model, whose responses ran about **5,000 tokens**, and **0.02** for the 7B math model, which generated about **600 tokens**. In the 7B reference-reset ablation, refreshing the reference every **200 steps** worked best among the tested schedules. Replay controls which responses the trainer sees, and the reference controls the baseline against which it scores them. [How asynchronous RL systems manage rollout staleness]({% post_url 2026-11-06-Async-RL-16-Libraries-Keep-Tokens-Flowing %})

---

## 4. How much replay helped

The paper trains both models on DeepScaleR for **650 iterations** and averages correctness over **16 responses per evaluation prompt**. The following cells come from Table 1. The last column is the reported average over all seven benchmarks.

| Model | Method | AIME 2024 | AIME 2025 | GPQA | Seven-benchmark avg. |
| --- | --- | ---: | ---: | ---: | ---: |
| DeepSeek-R1-Distill-Qwen-1.5B | GRPO | 29.4 | **24.4** | 28.8 | 43.4 |
| DeepSeek-R1-Distill-Qwen-1.5B | TBRM | 26.9 | 22.1 | 27.3 | 42.3 |
| DeepSeek-R1-Distill-Qwen-1.5B | ReVal | **32.1** | 23.8 | **33.3** | **45.6** |
| Qwen2.5-Math-7B | GRPO | **34.8** | 12.3 | 20.4 | 38.4 |
| Qwen2.5-Math-7B | TBRM | 30.8 | 10.0 | 19.9 | 36.9 |
| Qwen2.5-Math-7B | ReVal | 34.0 | **13.3** | **24.8** | **39.6** |

On the 1.5B model, ReVal gains **2.7 points** on AIME 2024 and **4.5 points** on GPQA relative to GRPO, while AIME 2025 drops **0.6 points**. On the 7B model, the seven-benchmark average rises **1.2 points**. These runs combine changes to the objective and the sampling schedule. The one-prompt experiments in Figure 3 vary the number of updates between generations and give a more direct view of how increasing reuse affects convergence.

In a separate experiment with **one fresh rollout per prompt** on the 1.5B model, Figure 6 reports **470** average generation rounds for ReVal with eight updates per round and **580** for GRPO. The figure gives **6.2 hours versus 7.5 hours**, with a reported time saving of **about 18%**. The prose gives **6.3 hours** for ReVal. Both times support the same approximate conclusion for this setup. The authors report **2.8 seconds per update** and **36.8 seconds per trajectory**, which explains how more updates can still cost less overall.

---

## Takeaway

ReVal gives an older verified response another chance to influence training through a value-based objective. The evidence comes from two small math models and a limited-rollout timing experiment. The trade-off matters when generation dominates the budget and the replay buffer still contains trajectories the current model can learn from.
