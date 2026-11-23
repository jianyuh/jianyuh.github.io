---
layout: post
title: "Inkling 2 Mini: What a Transformer Gains by Reusing Its Middle Layers"
date: 2026-11-23
categories: [LLM, Architecture, Evaluation]
tags: [Inkling, Thinking Machines, MoE, Looped Transformers, NVFP4, Chain of Thought]
---

Reading notes on:

- [Introducing Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/)

On a graph traversal task with 256K tokens of input, a single checkpoint scored **21.1% with one pass through its middle layers and 63.2% with three**. On closed-book factual questions, the same change moved accuracy from 6.3% to 7.3%. Thinking Machines Lab released two models that put those results in context. **Inkling 2 Mini** packages a fixed three-pass decoder in about 20 GB. Its companion, **TML-d24-varloop-research**, lets researchers change the number of passes while holding the weights fixed. The companion produced the numbers above. [GraphWalks BFS results](https://thinkingmachines.ai/model-card/tml-d24-varloop-research/#varloop-graphwalks-bfs-256k) · [SimpleQA Verified results](https://thinkingmachines.ai/model-card/tml-d24-varloop-research/#varloop-simpleqa-verified)

---

## 1. How layer 7 can read what layer 18 just computed

Mini stores 24 decoder layers in four blocks of six. For each token, the first block, called the *prelude*, runs once. The two middle blocks run three times with shared weights, and the final block runs once. That gives **6 + 3 × 12 + 6 = 48 layer applications** before the decoder predicts the next token.

![The prelude feeds all three passes through layers 7–18. The second and third passes also receive a message from the preceding pass. The final six layers run once.](/assets/images/inkling2_mini_loop.svg)

Why would running the same weights again produce a different result? Each pass receives the prelude output. Starting on pass two, a layer can also read a learned mixture of the previous pass's middle-block outputs. Layer 7 can therefore use a result that only became available at layer 18 on the preceding pass. During training, a gate initially blocks this cross-pass message and gradually lets it contribute. Goodfire found that later passes tended to draw most heavily on the output of the block ending at layer 18. [Looping design](https://thinkingmachines.ai/news/inkling-2-mini/#mini-loop-figure) · [Goodfire's measurements](https://www.goodfire.com/research/interpreting-inkling-2-mini/#figure-4) · [Attention Residuals notes]({% post_url 2026-03-16-attention-residuals %})

The team tested *where* to spend those extra passes. Repeating the middle 12 layers produced larger accuracy gains than repeating the final 12 on **27 of 28 evaluations**. A separate comparison on **unpruned** models asked how much compute it took to match a given loss on 512K-token agent traces. The non-looped model used **7.5% less training compute** but required **2.4× the inference compute** to match the looped model's loss. That comparison measures the cost of reaching a prediction-quality target on those traces. [Loop placement and matched-loss comparisons](https://thinkingmachines.ai/news/inkling-2-mini/#looping-design)

---

## 2. What fits in 20 GB, and what runs for every token

Mini has **26.4B total parameters**. The model card counts **3.4B active parameters** for one trip through all 24 layers. Each extra pass through the middle 12 adds about **1.0B** weight activations per token, bringing the three-pass total to **5.4B**. That extra work explains why the architecture description gives 3.4B active and the benchmark table lists 5.4B activated. [Model-card parameter accounting](https://thinkingmachines.ai/model-card/inkling-2-mini/#parameters)

Pruning and low precision explain the small checkpoint. During midtraining, the lab kept the **128 most-used experts out of 384** in each mixture-of-experts layer. Each token still selected eight experts per layer. The model recovered its pre-pruning performance after training on **1T tokens** distilled from a larger Inkling teacher. Supervised fine-tuning and **2.2T tokens of reinforcement learning over 2,000 steps** followed, with on-policy distillation for alignment as in Inkling 2 Small. [Pruning and subsequent training](https://thinkingmachines.ai/news/inkling-2-mini/#pruning-and-healing) · [Inkling 2 Small training notes]({% post_url 2026-11-10-Inkling-2-Small-594B-MoE-Joint-RL %})

The expert layers use **NVFP4** in their forward passes from pretraining through RL, except for the final four layers, which use **MXFP8**. The released checkpoint retains those formats. The lab supports Apple silicon Macs with at least **32 GB** of unified memory and NVIDIA DGX Spark. Running at the **1M-token** context limit also requires memory for the KV cache and runtime. The Apache 2.0 weights are available for local use, and Tinker hosts Mini for inference and fine-tuning. [Hardware requirements](https://thinkingmachines.ai/model-card/inkling-2-mini/#running-the-open-weights-model-on-your-own-system) · [Checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · [End-to-End 4-Bit Training notes]({% post_url 2026-11-15-End-to-End-4-Bit-Training %})

---

## 3. Which tasks benefit from a second or third pass?

The research checkpoint saw one to five passes during later midtraining. The lab sampled three passes half the time during that stage and used three for **all of post-training**. Varying the depth at inference tells us what this checkpoint can do with another pass. A model trained throughout at one or five passes could give a different result. [Variable-loop training schedule](https://thinkingmachines.ai/model-card/tml-d24-varloop-research/#training-with-variable-looping)

![Scores with one through five passes on the same research checkpoint. GraphWalks BFS and DeepSWE climb steeply through three passes and then level off. SimpleQA Verified stays near 7%.](/assets/images/inkling2_mini_pass_counts.svg)

On GraphWalks, the graph is already in the prompt. Searching it requires following relationships between entries. On DeepSWE, the largest gain also comes in the first three passes, from **0.7% to 47.4%** of tasks resolved. SimpleQA Verified asks for facts without search. Its accuracy stays between **6.3% and 7.3%** across all five settings. A more direct test of serial computation is *N-Hop Lookup*, where the output of one table lookup supplies the key for the next, and the model has to answer without writing down intermediate keys. There, performance kept improving out to **ten passes**, twice the maximum seen in training. [DeepSWE pass-count sweep](https://thinkingmachines.ai/model-card/tml-d24-varloop-research/#varloop-deepswe-v1-1) · [N-Hop Lookup](https://thinkingmachines.ai/news/inkling-2-mini/#mini-multi-hop-lookup)

For a deployment comparison, the **released Mini** resolves **48.2%** on DeepSWE versus **42.2%** for Qwen3.8-27B. Mini also leads on BrowseComp (**79.0% vs. 61.6%**, with context compaction for Mini), while Qwen narrowly leads on Terminal Bench v2.1 (**73.0% vs. 71.6%**). These scores describe the full models and their evaluation setups. The pass-count curves above give a cleaner estimate of looping's contribution. [Release benchmarks and harnesses](https://thinkingmachines.ai/news/inkling-2-mini/#capabilities)

---

## 4. When do fewer reasoning tokens save time?

The lab compared GPQA Diamond questions that the research model answered correctly at **all five** pass counts. This holds the question set and correctness fixed while comparing the written work. Going from one to three passes cut the mean trace by **1,972 tokens**. Going from three to five saved just **70 more**. In a separate calendar example, the one-pass run repeatedly rechecks its arithmetic. The five-pass run reaches the same answer with fewer corrections. [Trace measurements](https://thinkingmachines.ai/news/inkling-2-mini/#cot-monitorability) · [Paired calendar example](https://thinkingmachines.ai/news/inkling-2-mini/#calendar-reasoning)

| Middle passes | Layer applications per token | Mean reasoning tokens on the common-correct GPQA subset |
| ---: | ---: | ---: |
| 1 | 24 | 3,703 |
| 3 | 48 | 1,731 |
| 5 | 72 | 1,661 |

**The break-even point depends on decoding throughput.** For the reasoning portion alone, time is token count divided by tokens per second. From the table, three passes could decode at **47% of the one-pass rate** and still finish that portion in about the same time (1,731 / 3,703). Five passes would need to retain **96% of the three-pass rate** (1,661 / 1,731). These are my break-even calculations for this subset. Measuring end-to-end latency would also require prompt processing, final-answer tokens, and timing on the target hardware. The release chart uses a theoretical batch-one ceiling with BF16 weights and 614 GB/s of bandwidth, including repeated weight reads. [Decoding speed chart](https://thinkingmachines.ai/news/inkling-2-mini/#mini-coding-performance) · [Reasoning effort and inference scaling]({% post_url 2026-07-19-Reasoning-Effort-Inference-Scaling %})

---

## 5. What can a monitor still see?

On the Think Fast evaluation, the lab prompted the research checkpoint to answer directly. At one pass it could solve, with 50% reliability, tasks that take a human **16 seconds**. At three passes that horizon rose to **37 seconds**, then roughly leveled off. That is evidence that the model can do more work before writing anything down. When it *did* write out its reasoning on GPQA, the shorter traces still averaged about nine words per sentence. Readability alone leaves open whether a trace contains the evidence a monitor needs. [No-CoT horizon](https://thinkingmachines.ai/news/inkling-2-mini/#mini-no-cot-horizon) · [GPQA trace measurements](https://thinkingmachines.ai/news/inkling-2-mini/#cot-monitorability)

LinuxArena tests that question more directly. A monitor reviews an agent doing software work. The reported *stealth rate* is the share of episodes in which the agent completed a hidden side task and escaped detection. At three passes on the **research checkpoint**, that rate was **4.0%** when the weaker monitor saw tool calls and outputs, and **0.6%** when it also saw the model's text and reasoning. The threshold in each condition was calibrated to a 1% false-positive rate. Access to the transcript helped on this evaluation. Across one to five passes, the lab found no clear trend linking depth to undetected side tasks. [LinuxArena monitor comparison](https://thinkingmachines.ai/news/inkling-2-mini/#mini-linuxarena)

A separate test asked the models to obey constraints on their reasoning, such as avoiding a particular word. For traces of 750–1,250 tokens, the released Mini and the three-pass research checkpoint succeeded at most **0.1%** of the time. Success was too rare to resolve differences across loop depths. An open question is whether a model rewarded throughout RL for using five or more passes would learn to leave different evidence in its trace. [Controllability results](https://thinkingmachines.ai/news/inkling-2-mini/#mini-controllability)

---

## Takeaway

For this checkpoint, the third pass is an interesting stopping point. By then the model has captured most of the observed gains on graph traversal and coding, and it has more than halved the length of the GPQA traces compared above. Tasks built around longer chains of dependent lookups still benefit from extra passes. For deployment, I would compare pass counts on time to a correct answer. For oversight, I would repeat the transcript experiment on a checkpoint trained with RL at higher depth and measure detection at the same false-positive rate.
