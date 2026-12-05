# L15 · Post-training and evaluation

> **Goal:** understand how a raw pre-trained model becomes a helpful assistant (supervised fine-tuning, reward models, RLHF, DPO, RL from verifiable rewards), and how to evaluate models honestly (benchmarks, pass@k, contamination, LLM-as-judge and confidence intervals).

## 1. From base model to assistant

A pre-trained **base model** continues text. Ask it a question and it may answer, or continue with more questions. Post-training changes its *behaviour*:

1. **Supervised fine-tuning (SFT):** train on curated (prompt, ideal response) pairs with the usual next-token loss, usually only on the response tokens. It teaches the conversational format, instruction following and the style of a good answer. Thousands to millions of examples.
2. **Preference optimisation:** teach the model which of two responses is *better* (more helpful, more honest, safer), something hard to capture in demonstrations alone.
3. **Reinforcement learning on tasks with checkable answers:** maths, code with tests, puzzles. This teaches long step-by-step reasoning.

## 2. Reward models and Bradley–Terry

Collect comparisons: for a prompt x, people (or a model guided by written principles) choose the better of two responses, y_w (winner) over y_l (loser). A **reward model** r(x, y) is trained so that

$$P(y_w \succ y_l) = \sigma\big(r(x, y_w) - r(x, y_l)\big)$$

the **Bradley–Terry** model: only reward *differences* matter, and a difference of Δ means a win probability σ(Δ). The loss is −log σ(r_w − r_l).

<!-- viz L15 -->

## 3. RLHF

Reinforcement learning from human feedback optimises the policy π (the LLM) to get high reward while staying close to the SFT reference π_ref:

$$\max_\pi\; \mathbb{E}_{y\sim\pi}\,[r(x,y)] \;-\; \beta\,\mathrm{KL}\big(\pi(\cdot\mid x)\,\|\,\pi_{\text{ref}}(\cdot\mid x)\big)$$

The KL term is a leash. Without it the policy finds outputs the reward model over-rates (**reward hacking**: verbose, sycophantic or exploiting quirks of the reward model) and drifts into degenerate text. PPO, a policy-gradient algorithm, was the classic optimiser; it needs the policy, a value model, the reward model and the reference all in memory.

## 4. DPO: preferences without a separate reward model

Direct Preference Optimisation (Rafailov et al., 2023) shows that the RLHF objective's optimal policy satisfies r(x, y) = β log(π(y|x)/π_ref(y|x)) + const. Substituting into Bradley–Terry gives a loss on the policy directly:

$$\mathcal{L}_{\text{DPO}} = -\log\sigma\!\left(\beta\Big[\log\frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \log\frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}\Big]\right)$$

Raise the winner's log-probability relative to the reference, lower the loser's. The gradient weight is σ(−margin): pairs the model already ranks correctly with a big margin barely contribute, so it focuses on mistakes. Simple, stable, and no sampling during training, which made it very popular.

## 5. RL with verifiable rewards and reasoning

For maths, code and other checkable tasks, the reward is simply "is the final answer right / do the tests pass". Sample several attempts per problem, reward the correct ones, and update the policy to make them likelier (GRPO, for example, compares each sample with the group average instead of training a value model). Trained this way, models learn to produce long chains of reasoning, check their work and backtrack. Spending more tokens thinking at inference time then becomes another axis of scaling.

## 6. Evaluation: what and how

- **Benchmarks:** multiple-choice knowledge (MMLU-style), maths word problems, code with unit tests, long-context retrieval, agentic tasks. Each measures a slice; none measures "intelligence".
- **pass@k for code:** generate n ≥ k samples, count c correct, and use the unbiased estimator (Chen et al., 2021)

$$\text{pass@}k = 1 - \binom{n-c}{k}\Big/\binom{n}{k}$$

the probability that at least one of k random samples (without replacement) from the n passes.

- **LLM-as-judge:** a strong model grades open-ended answers. Cheap and scalable, but judges have biases: favouring the first-presented answer (position bias), longer answers, and their own style. Mitigate by swapping order, using rubrics and checking agreement with humans.
- **Contamination:** benchmark questions leaked into pre-training data inflate scores. Check n-gram overlap, use held-out or freshly written test sets, and compare with performance on perturbed versions.

<!-- viz L15/1 -->

## 7. Confidence intervals: is a difference real?

An accuracy p̂ on n questions has standard error ≈ √(p̂(1 − p̂)/n). With 500 questions and p̂ = 0.7: SE = 0.0205, so the 95% interval is about ±4 points. Two models at 70% and 73% on the same 500 questions may not differ meaningfully. Paired comparisons (the same questions for both) are much more sensitive than comparing two independent intervals (StatsNuke module 07 covers paired tests).

<!-- viz L15/2 -->

## Check yourself

1. A reward model gives r_w − r_l = 1.5. What preference probability does Bradley–Terry imply?
   <details><summary>Answer</summary>σ(1.5) = 0.818.</details>
2. n = 10 samples, c = 3 correct. What is pass@1? pass@5?
   <details><summary>Answer</summary>pass@1 = 1 − C(7,1)/C(10,1) = 0.3. pass@5 = 1 − C(7,5)/C(10,5) = 1 − 21/252 = 0.917.</details>
3. Why does RLHF include a KL penalty to the reference model?
   <details><summary>Answer</summary>To stop the policy drifting into outputs that exploit the reward model's errors (reward hacking) or degrade language quality; it keeps the policy near the well-behaved SFT model.</details>

## Practical

`docs/learn/tracks/llm/exercises/ex15_alignment.py`: implement the Bradley–Terry loss, the DPO loss and its gradient weight, the unbiased pass@k estimator and a Wilson confidence interval.

```bash
uv run python docs/learn/tracks/llm/exercises/ex15_alignment.py
```
