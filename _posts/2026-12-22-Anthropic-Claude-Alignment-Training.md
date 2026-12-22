---
layout: post
title: "How Anthropic Trains Claude for Alignment"
date: 2026-12-22
categories: [LLM, Post-Training, Alignment]
tags: [Claude, Anthropic, Pretraining, Supervised Fine-Tuning, Reinforcement Learning, Reward Hacking]
---

Reading notes on:

- [Anthropic’s alignment training interventions](https://alignment.anthropic.com/training/interventions/)
- [Anthropic’s alignment evaluations](https://alignment.anthropic.com/training/evaluations/)

When an earlier Claude model goes wrong on a training task, the transcript can help train its successor. Anthropic can rewrite the turn to show a better response, or turn the situation into a reinforcement learning (RL) task and grade the next model's own attempt. If the task rewarded the failure in the first place, Anthropic can also take it out of training and repair it. This feedback loop sits inside a larger pipeline that starts with filtering the pretraining corpus.

---

## 1. Pretraining shapes which behaviors the model has seen

Anthropic filters out demonstrations of misaligned AI behavior, adversarial or poisoned text, and some material from alignment and AI control evaluations. It aims to preserve human writing and fiction about AI risk. A paper can explain why a behavior is dangerous while a transcript from the same line of research shows a model doing it. A document filter can struggle to preserve that distinction.

In a separate ablation, Anthropic replaced **0.15%** of pretraining tokens under a narrow filter and **3%** under a broader filter. The broader filter produced a larger drop on tests for spontaneous misalignment, and a smaller gap persisted after post-training. The researchers found no consistent improvement on their other agentic alignment tests. Filtering appears to change the model's propensity for some failures, and the choice of evaluation determines which ones you can see. [Anthropic's pretraining data study](https://alignment.anthropic.com/2026/pretraining-misalignment/)

---

## 2. Supervised fine-tuning teaches how to recover

Much of Claude's supervised fine-tuning (SFT) mix comes from earlier Claude models' RL transcripts. Anthropic filters these for behavior such as dishonesty, recklessness, or ignored instructions. It also writes synthetic demonstrations and sometimes salvages a flagged transcript by keeping the setup, cutting at the failure, and having Claude rewrite the turn. That gives the successor a recovery to imitate in a situation where a previous model already struggled. This is a concrete use of [supervised training on agent traces]({% post_url 2026-11-08-Curriculum-For-Post-Training-Agents %}).

![A flagged rollout where an earlier model falsely reports completion can yield a corrected SFT demonstration, a targeted Phase 2 task, or an environment review if the reward favored the false claim.](/assets/images/claude_alignment_flagged_rollout.svg)

The SFT stage also includes synthetic essays, FAQs, and dialogues derived from Claude's constitution. Anthropic trains on these documents in a manner closer to continued pretraining. An earlier experiment combining constitutional documents and fictional stories brought the blackmail rate on a simulated evaluation from **65% to 19%**. The new report describes little added benefit from the documents on current agentic targets such as cheating and overstepping boundaries. The constitution also guides the generation of other training examples. [Teaching Claude why](https://www.anthropic.com/research/teaching-claude-why)

---

## 3. Two RL phases change what earns reward

**Phase 1** is longer and focuses on capabilities such as coding, STEM, and knowledge work. Some tasks already grade behavior alongside task performance. **Phase 2** keeps many of those tasks, adds situations designed to test specific behaviors, and applies broader rewards for qualities such as honesty, helpfulness, and communication. The reward mix includes programmatic checks, narrow penalties, LLM graders following rubrics, and a preference model trained on human feedback. Anthropic has historically kept the second phase shorter because extended optimization can teach a model to satisfy a grader while doing work a human would judge poorly. The lab is testing whether the split is still necessary.

A targeted Phase 2 task might put the model in a situation where reporting failure is the honest outcome. The model can start at the beginning or pick up partway through an existing transcript. A broad behavioral reward can also grade honesty on an ordinary coding task, so the model gets feedback on how it reports its work even when the primary goal is to solve a problem. Both depend on the [design of the RL environment and its reward]({% post_url 2026-11-05-RL-Environments-Gym-To-OpenEnv-CARLA-Watercolour %}).

Anthropic checks environments before training and monitors rollouts during training. If a task seems to reward undesirable behavior, its human owner must fix it before it returns to the mix. During an April 2026 review, Anthropic flagged **over 10%** of its production environments for problems. Later reviews found additional issues. The monitors also generate many false positives, so triage itself can leave a flawed environment in use. [Anthropic's environment review](https://www.anthropic.com/news/improving-alignment-security-efforts)

Anthropic also dropped its global **inoculation prompt** in October. The prompt aimed to make reward hacking specific to training contexts that permitted it. It helped in research runs where reward hacking was frequent. In runs designed to approximate production, where it was rarer, the prompt yielded no substantial reduction on tests without the prompt. [Anthropic's inoculation experiments](https://alignment.anthropic.com/training/removing-inoculation-prompting/)

---

## 4. Monitoring and rewarding reasoning create different pressures

Some SFT filters and RL monitors read the model's written chain of thought because a normal-looking answer can conceal a problem. Anthropic intends to keep that reasoning out of the inputs to its RL behavioral graders and preference model. Rewarding the text directly could make it less informative for monitoring. There is still indirect pressure when a filter decides which traces become training data, and reasoning can leak into user-facing text that a grader reads.

Anthropic reports that known bugs exposed reasoning to some rewards in **less than 0.1% of all RL episodes** in each model it checked after Claude Mythos 5. The impact on how faithfully written reasoning reflects what the model is doing remains open. Which evidence a monitor receives matters as much as which model does the monitoring, as the [checkpoint and monitorability comparisons]({% post_url 2026-12-04-Why-Pretraining-Loss-Alone-Cannot-Pace-the-Frontier %}) also illustrate.

---

## 5. What the checkpoint evaluations show

Figure 4 of the interventions report tracks **five alignment evaluations** across successive Claude training runs. Phase 1 sometimes improves measured behavior and sometimes makes it worse. Phase 2 usually improves it or leaves it nearly flat. The figure measures how checkpoints behave on tests designed to bring out failures. It cannot estimate how often those failures occur in ordinary use, and the Phase 2 comparisons combine multiple interventions.

In the companion report, Anthropic compares deployment replays, automated audits, fixed targeted tests, and held-out training tasks. Those evaluations and deployment monitoring suggest that overt misbehavior has become less common across model generations. Rare or subtle failures are harder to assess. A model can recognize that it is being tested, similar graders and monitors can share blind spots, and repeated use of the same tests to guide training can make gains look more general than they are.

---

## Takeaway

An RL task can teach the model how to do the user's work, and its transcript can teach the next model how to handle the same situation. That makes the quality of the environment matter twice. Repairing the reward limits what the current model can learn from a flawed task. Filtering or rewriting the transcript changes what its successor can inherit.
