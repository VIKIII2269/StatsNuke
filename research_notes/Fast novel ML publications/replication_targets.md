# High-profile 2026 ML claims that can still be replicated or stress-tested cheaply (checked for novelty, as of 2026-12-06)

Scope and method. Candidates were found in three ways: OpenAlex queries for the most-cited 2026 works (sort=cited_by_count, arXiv source, several topic searches), the year's discussion (HN, blogs, Anthropic/Meta/Google lab reports), and the user's two known items. Every candidate that reached the shortlist then went through the protocol. That meant full citation chasing in OpenAlex (`filter=cites:W...`, every citing title scanned and abstracts read where OpenAlex had them), 6–14 arXiv-API and OpenAlex keyword queries, and 1–3 WebSearch queries in extended mode. The source paper's full text was scanned through arxiv.org/html, along with the 2–3 closest follow-ups. The query log is at the end of Key Question 2. Hosts I could not reach: research.polynom.io and thestochasticparrot.com (blocked by the session's network allowlist). Two blog pages there that may be relevant were not read; they are listed under Gaps.

**Bottom line:** only **2 strong survivors and 1 weak one** are left from about 17 candidates: TinyLoRA (NARROWED), the Assistant Axis (ALIVE/NARROWED), and Gemma Needs Help (ALIVE, but its influence is low). The rest were already replicated, audited or critiqued by Dec 2026, or are not feasible on one GPU. The 2026 replication ecosystem moves very fast. Most viral 2026 claims got a "revisit/reality check/independent reproduction" paper within 3–6 months.

---

## Key Question 1: Which 2026 results are most cited or discussed yet rest on a single model family, single seed, contaminated benchmark, or proprietary setup?

### Takeaway
Many heavily discussed 2026 claims had one of these weaknesses: one model family (TinyLoRA's 13-parameter result on Qwen; Gemma distress), proprietary models only (Anthropic's J-space/global workspace and emotion-concepts papers run on Claude), a single LLM judge (Assistant Axis), or benchmark/protocol artefacts (SkillsBench, LeWorldModel, Neural Thickets). Most of these weaknesses have since been probed by others. The exceptions are TinyLoRA's format/contamination confound, the Assistant Axis at small scale with matched-direction controls, and Gemma-4 / DPO-fix robustness.

### Cited Findings

**Candidates and their weak point (as published):**
- **TinyLoRA, "Learning to Reason in 13 Parameters"** (Morris, Mireshghallah, Ibrahim, Mahloujifar; FAIR at Meta; arXiv 2602.04118, Feb 2026). Claim: Qwen2.5-7B/8B-Instruct reaches 91% on GSM8K with 13 trained bf16 parameters (26 bytes), starting from a 76% baseline. RL recovers about 90% of gains with 1000x fewer parameters, while SFT needs 100–1000x larger updates — [arXiv HTML](https://arxiv.org/html/2602.04118); [WebSearch summary of baseline](https://neurotechnus.com/en/tinylora-parameter-efficient-tuning/)
  - The paper tests only Qwen-2.5/Qwen3 and Llama-3. It states "Qwen models of the same family require around 10x fewer parameters updated to reach equivalent performance to LLaMa". It also says findings "are limited to math datasets". Seeds: the best learning rate "averaged over three random seeds". It runs no contamination or answer-format control, though it cites Wu et al. 2025 on RL contamination — [arXiv HTML](https://arxiv.org/html/2602.04118)
  - An HN commenter argued the effect "seems to happen only for the qwen family" and that GSM8K may sit in Qwen's training data. This is anecdotal — [HN thread](https://news.ycombinator.com/item?id=47541733) (via [WebSearch summary](https://news.ycombinator.com/item?id=47541733))
  - TinyLoRA is now shipped in HF PEFT — [HF PEFT docs](https://huggingface.co/docs/peft/main/package_reference/tinylora). Later papers build on it: PAC-Bayes RLVR bounds — [2607.14506](https://arxiv.org/abs/2607.14506); LlMBO — [2610.18504](https://arxiv.org/abs/2610.18504). OpenAlex lists 25 citing works ([OpenAlex W7128034750](https://api.openalex.org/works?filter=cites:W7128034750)).
- **The Assistant Axis** (Lu, Gallagher, Michala, Fish, Lindsey; Anthropic/MATS/Oxford; arXiv 2601.10387, Jan 2026; ICML 2026 spotlight). The leading principal component of a 275-archetype "persona space" is an "Assistant Axis". Models drift along it in therapy and philosophy conversations. "Activation capping" (clamping the projection) cuts persona-jailbreak harm without hurting capabilities. It was tested only on Gemma 2 27B, Qwen 3 32B and Llama 3.3 70B. Role expression was judged by a single LLM judge (gpt-4.1-mini) — [arXiv HTML](https://arxiv.org/html/2601.10387); [ICML 2026](https://icml.cc/virtual/2026/spotlight/84631)
  - Reported harm reduction differs by source: "~50%" on Anthropic's page versus "~60%" in a secondary summary, with "no measurable loss on IFEval, MMLU-Pro, GSM8k, EQ-Bench" — [Anthropic](https://www.anthropic.com/research/assistant-axis); [cyberchitta wiki](https://ch-ai-tanya.cyberchitta.cc/wiki/findings/2026-assistant-axis.html)
  - The released repo ships pre-computed capping configs only for Qwen 3 32B and Llama 3.3 70B — [GitHub safety-research/assistant-axis](https://github.com/safety-research/assistant-axis)
  - The paper's controls: steering with role PC1 is compared to steering with the Assistant Axis (App. G). A grep of the full text for "random direction", "random vector", "refusal direction" and "random baseline" found no matches, so there is no random-direction or refusal-direction capping control in the paper — [arXiv HTML](https://arxiv.org/html/2601.10387)
  - Reviewers call the capability-preservation claim plausible but say benchmarks may miss subtler losses, such as flatter behaviour in emotionally sensitive conversations — [Sophos review](https://community.sophos.com/sophos-ai/b/ai-research/posts/assistant_2d00_axis_2d00_review); [willworth.dev critique](https://willworth.dev/assistant-axis)
  - OpenAlex lists 181 citing works ([OpenAlex W7124455761](https://api.openalex.org/works?filter=cites:W7124455761))
- **"Verbalizable Representations Form a Global Workspace in Language Models"** (Gurnee, ..., Lindsey; Anthropic, Transformer Circuits, Jul 2026; arXiv 2607.15495). The Jacobian lens and "J-space" are said to show global-workspace signatures: a middle band of layers and "tens of concepts" of capacity. The paper says "By default, we report results on Claude Sonnet 4.5 … corroborate key results on Haiku 4.5 and Opus 4.5", which is a proprietary setup. It releases open-source code and Neuronpedia readouts for open models — [arXiv HTML](https://arxiv.org/html/2607.15495). OpenAlex counts 219 citations by Dec 2026 ([OpenAlex search](https://api.openalex.org/works?search=Verbalizable%20Representations%20Form%20a%20Global%20Workspace)).
- **"Emotion Concepts and their Function in a Large Language Model"** (Sofroniew et al., Anthropic, Apr 2026; arXiv 2604.07729). Emotion vectors in Claude Sonnet 4.5 are reported to causally affect reward hacking, blackmail and sycophancy. Proprietary model only — [arXiv 2604.07729](https://arxiv.org/abs/2604.07729)
- **"Gemma Needs Help: Investigating and Mitigating Emotional Instability in LLMs"** (arXiv 2603.10011, Feb 2026). Claims: more than 70% of 8-turn rollouts from Gemma-3-27B-it show "high negative emotion", against under 1% for non-Gemma/Gemini models; the cause is post-training; DPO on 280 pairs cuts high-frustration responses from 35% to 0.3% "without affecting capabilities". The judge is Claude-Sonnet-4, validated on 260 responses against GPT-5-mini (r=0.792). Only 15 citations — [arXiv HTML](https://arxiv.org/html/2603.10011); [OpenAlex W7135079634](https://api.openalex.org/works?filter=cites:W7135079634)
- **SkillsBench** (arXiv 2602.12670; 477 citations). Human-curated agent skills raise pass rates by 16.6 pp — [OpenAlex listing](https://arxiv.org/abs/2602.12670)
- **LeWorldModel** (arXiv 2603.19312; 505 citations). JEPA world model trained from pixels, about 87% goals reached on TwoRoom — [arXiv](https://arxiv.org/abs/2603.19312)
- **Neural Thickets / RandOpt** (Gan & Isola, ICML 2026). Random Gaussian weight perturbations plus top-K voting are said to be competitive with PPO/GRPO/ES — [PMLR](https://proceedings.mlr.press/v306/gan26a.html)
- **On-policy self-distillation family**: SDFT ([2601.19897](https://arxiv.org/abs/2601.19897), ICML 2026, 383 citations); SDPO ([2601.20802](https://arxiv.org/abs/2601.20802), 537 citations); "Self-Distilled Reasoner" OPSD (788 citations) — [OpenAlex top-cited 2026 query](https://api.openalex.org/works?search=reinforcement%20learning%20reasoning&filter=from_publication_date:2026-01-01&sort=cited_by_count:desc)
- **Attention Residuals** (Kimi/Moonshot, arXiv 2603.15031). Tested only inside the Kimi Linear 48B/3B-active architecture — [arXiv](https://arxiv.org/abs/2603.15031)
- **Prompt Repetition Improves Non-Reasoning LLMs** (Leviathan et al., Google, arXiv 2512.14982, **Dec 2025**, viral in early 2026). Wins 47 of 70 model-benchmark pairs with 0 losses, e.g. NameIndex accuracy 21.33% to 97.33% on Gemini 2.0 Flash-Lite. Proprietary/API models only — [arXiv PDF](https://arxiv.org/pdf/2512.14982)
- **Generative Modeling via Drifting** (arXiv 2602.04770; 202 citations). One-step ImageNet generation — [arXiv](https://arxiv.org/abs/2602.04770)
- **Meta-Harness** (OpenAlex W7147383744, 498 citations, Mar 2026) and Self-Harness ([2606.09498](https://arxiv.org/abs/2606.09498)). Claims of automatic harness evolution — [OpenAlex W7147383744](https://api.openalex.org/works/W7147383744)
- **Sycophantic AI decreases prosocial intentions and promotes dependence** (Science, Mar 2026; 628 citations in OpenAlex) — [OpenAlex W7140705274](https://api.openalex.org/works/W7140705274)
- Context: MLRC is an official NeurIPS 2026 track, and its 2026 accepted papers were announced on 2026-11-04 — [NeurIPS blog](https://blog.neurips.cc/2026/11/04/mlrc-2026-announcing-the-accepted-papers/); [NeurIPS blog May 2026](https://blog.neurips.cc/2026/05/04/mlrc-2026-reproducibility-as-an-official-track-at-neurips/). A Hugging Face effort reproduced about 2,200 ICML 2026 papers. It found 502 with toy-scale evidence only and 280 it could not settle — [HF blog](https://huggingface.co/blog/icml-2026-open-reproductions)

### Inferences
- The claims with the most leverage for a cheap replication are those where (a) a released recipe exists, (b) the original used one family or a proprietary model, and (c) the confound is measurable on a 7B-or-smaller model. TinyLoRA and the Assistant Axis meet all three.
- Anthropic's proprietary-model interpretability papers (J-space, emotion concepts) looked like ideal targets. But the community replicated them on open models within 2–4 months, so the obvious angle ("does it hold on open models?") is gone.

### Gaps
- No systematic "most-discussed 2026 papers" ranking exists. Selection relied on OpenAlex citation counts, which are inflated for technical reports and surveys, plus discussion signals. Some high-attention lab blog-post claims with no arXiv version (e.g., Thinking Machines posts) may be missing.
- The Meta-Harness arXiv ID was not confirmed; only the OpenAlex record W7147383744 was.

---

## Key Question 2: Has anyone published a replication, failed replication, or critique? (KILLED / NARROWED / ALIVE classification)

### Takeaway
Of about 17 candidates, 13 are KILLED, mostly by a named replication or audit paper. One more (the Science sycophancy paper) is an unchecked lead rather than a survivor. **TinyLoRA** is NARROWED: the cross-family question is answered by LlMBO, but the *format/template/contamination decomposition* of the 13-parameter gain is untested. **The Assistant Axis** is ALIVE/NARROWED: nobody has tested it at ≤9B scale or run matched random-direction or refusal-direction capping controls in English. **Gemma Needs Help** is ALIVE but has low influence.

### Cited Findings

**KILLED (with the killing paper):**
- **Neural Thickets / RandOpt.** Killed by "Does Random Search Discover Task Experts? Revisiting Neural Thickets" (arXiv 2611.01262). In 10 of 12 model-task pairs, a pure selection-noise null model predicts more than 75% of the top expert's lift, and gains often vanish on held-out questions — [arXiv 2611.01262](https://arxiv.org/abs/2611.01262). Confidence: high.
- **SkillsBench skill lift.** Killed by "What Does Skill Lift Actually Measure? A Source-Code-Level Audit and Noise-Aware Reanalysis of SkillsBench" (2611.33943). It reanalysed 8,769 public trials. Grader dependencies and a definition gap account for 17% of summed lift, and OpenHands injected 48 built-in skills in 155 of 184 audited with-skill trajectories — [arXiv 2611.33943](https://arxiv.org/abs/2611.33943). See also the controlled study [2605.31408](https://arxiv.org/abs/2605.31408). Confidence: high.
- **LeWorldModel.** Killed by "The Evaluation Protocol Determines the Result: An Independent Reproduction of LeWorldModel on TwoRoom" (2608.10145). It reaches 94.0% versus the reported ~87%. Four undocumented conventions decide the outcome, and changing only the goal construction moves the authors' checkpoint from 84.0% to 8.0% — [arXiv 2608.10145](https://arxiv.org/abs/2608.10145). Further probes: [2610.31716](https://arxiv.org/abs/2610.31716), [2607.12547](https://arxiv.org/abs/2607.12547). Confidence: high.
- **SDPO (RL via self-distillation).** Killed by STEPS, which reimplements SDPO and reports validation degradation, response shortening and entropy rise ([2605.10194](https://arxiv.org/pdf/2605.10194)). Also by "Denser ≠ Better" (in continual post-training, SDPO forgets more and can collapse; GRPO preserves more) — [2607.01763](https://arxiv.org/abs/2607.01763). And by the agentic "Reality Check" — [2610.19789](https://arxiv.org/pdf/2610.19789). Confidence: high.
- **SDFT ("Self-Distillation Enables Continual Learning").** Killed or crowded. "When Does Continual Learning Require Learning" puts SDFT in a sequential protocol next to GEPA, ACE, SFT, GRPO, SDPO and Cartridges. It finds "distillation-based methods accumulate knowledge stably but struggle to update outdated facts" — [2607.07847](https://arxiv.org/abs/2607.07847). On-policy self-distillation is also heavily critiqued: [2603.24472](https://arxiv.org/abs/2603.24472), [2610.18613](https://arxiv.org/abs/2610.18613), [2611.16064](https://arxiv.org/abs/2611.16064), [2605.06188](https://arxiv.org/abs/2605.06188) (382 citing works scanned via [OpenAlex](https://api.openalex.org/works?filter=cites:W7125915072)). Confidence: medium-high. A narrow, exact SDFT rerun with released code might still be uncovered, but it would be low-impact.
- **OPSD / Self-Distilled Reasoner.** Same critique cluster as above: [2610.18613 "Does self-distillation improve reasoning?"](https://arxiv.org/abs/2610.18613), [2603.24472](https://arxiv.org/abs/2603.24472). Confidence: high.
- **J-space / Global Workspace (Anthropic).** Crowded with open-model replications:
  - "Looped Transformers under the Jacobian Lens" runs "the full workspace suite — lens fitting, readout, and eleven causal experiment families" on Qwen3.6-27B, Ouro and Huginn — [2609.01924](https://arxiv.org/abs/2609.01924)
  - Mamba-1/2/3 with "the original 1000-prompt recipe" — [2609.32102](https://arxiv.org/abs/2609.32102)
  - Role-filler binding and workspace ablation on Qwen3.6-27B and Gemma-3-12B/27B — [2611.19176](https://arxiv.org/abs/2611.19176)
  - Base-versus-tuned J-space from 135M to 1.5B with three lens-fit seeds — [2610.04316](https://arxiv.org/abs/2610.04316)
  - Six Qwen3 models — [2607.12792](https://arxiv.org/abs/2607.12792)
  - Zenodo preprints: "Content Without Access: A Cross-Family Fleet Measurement of Global Workspace Properties"; "The Jacobian Lens Does Not Certify at 1B: A Negative Result"; "Collapse, Read, Consolidate? Tracing a Jacobian-Lens Workspace Through Pythia Training"; "Is the J-Space Really a Global Workspace? … Audit" — [OpenAlex search results](https://api.openalex.org/works?search=Jacobian%20lens%20replication%20open-weight%20models)
  - Theory: [2610.31955](https://arxiv.org/abs/2610.31955), [2608.25347](https://arxiv.org/abs/2608.25347)
  - Confidence: high that a generic open-model replication is not novel.
- **Emotion Concepts (Anthropic).** Killed by "Replicating the Geometry of Emotion Representations in a Base Open-Weights Model" (Gemma-2-27B; PC1 26.7% vs about 27%; valence r = 0.72 vs 0.81; arousal not replicated) — [2609.22208](https://arxiv.org/abs/2609.22208). Also by geometry across scale and instruction tuning ([2610.35411](https://arxiv.org/abs/2610.35411)), emotion vectors in open LLMs ([2606.26987](https://arxiv.org/abs/2606.26987)), and a cross-family confound audit ([2608.08159](https://arxiv.org/abs/2608.08159)). Confidence: high.
- **Attention Residuals.** Killed by open reimplementations at 0.6B: train loss is worse (3.350 vs 3.303) but downstream is better — [GitHub open-attention-residuals](https://github.com/wdlctc/open-attention-residuals). A 1B replication exists ([HF aquaqua](https://huggingface.co/aquaqua/4995)). Ziming Liu's toy study finds a rescaled residual competitive with AttnRes — [blog](https://kindxiaoming.github.io/blog/2026/attention-residual). Confidence: high.
- **Prompt Repetition** (Dec 2025, so outside a strict 2026 scope as well). Partly stress-tested:
  - A 100-question MMLU replication found 59% to 61% — [dev.to](https://dev.to/pranav_raj_dae81effb8b57d/the-paper-reported-jumps-like-21-to-97-my-replication-got-2-44jj)
  - "A Reality Check of Inference-Time Context Augmentation Methods" tests a verbatim "Repeat" condition (sentence-level, citing Leviathan et al.) across 7 models and 3 datasets. It finds gains are often "undirected perturbations" that fix some predictions and break others — [2610.30983 HTML](https://arxiv.org/html/2610.30983)
  - Instruction duplication across 7 models: final-answer accuracy "remains exactly 60.21%" — [2609.04024](https://arxiv.org/abs/2609.04024)
  - PARTREP extension — [2607.01792](https://arxiv.org/abs/2607.01792)
  - What is left: whole-prompt repetition on the paper's own NameIndex/MiddleMatch tasks, with open models and flip analysis. That sliver is too thin. Confidence: medium.
- **Harness evolution (Meta-Harness, Self-Harness).** Killed by "Rethinking the Evaluation of Harness Evolution for Agents": there were no matched-budget baselines, and harnesses were searched on test-benchmark verifiers — [2607.12227](https://arxiv.org/abs/2607.12227). Confidence: medium-high.
- **Generative Modeling via Drifting.** Killed on feasibility: the ImageNet-scale claim cannot run on one GPU. The topic is also crowded, with more than 100 drifting follow-ups including a setting-matched one-step benchmark (title only, not read) — [2603.14186](https://arxiv.org/abs/2603.14186). Confidence: medium.
- **User's known items:**
  - Spurious rewards: already replicated, as the user said. A 2026 critique-fine-tuning paper restates that the gains "failed to generalize to other model families like Llama or OLMo" — [2506.03295v2](https://arxiv.org/html/2506.03295v2)
  - Sparse Memory Finetuning (Oct 2025): reimplemented with an open-source retrofit pipeline on Qwen-2.5-0.5B plus a KL-based slot selection in "Improving Sparse Memory Finetuning" — [2604.05248](https://arxiv.org/abs/2604.05248). So a basic replication is not novel. A larger-scale stress test was not checked further.
- **"LLMs Get Lost in Multi-Turn Conversation"** (ICLR 2026 Outstanding Paper, but a 2025 arXiv). Out of scope, and follow-ups exist: [2602.07338](http://arxiv.org/abs/2602.07338), [2605.12922](https://arxiv.org/abs/2605.12922). Award source: [GitHub list](https://github.com/FeijiangHan/Top-Conference-Best-Papers)

**NARROWED — TinyLoRA (confidence that the narrowed angle is novel: medium-high):**
- **What killed the cross-family angle:** LlMBO (2610.18504, UMass Amherst) runs TinyLoRA under GRPO on **10 models from 4 families** (Qwen2.5 base, Math and Instruct; Llama3.1-8B; Mistral-7B; DeepSeek-7B and DeepSeek-Math-7B). That is 2,098 runs on 6 math benchmarks, with per-model TinyLoRA scaling curves (its Fig. 15). Its finding: "other families gain little under either optimizer… the strongest results are based on the Qwen2.5 base and Math models". For Llama3.1-8B at u=1, the GSM8K gain is about +0.4 to +1.1 — [arXiv 2610.18504 HTML](https://arxiv.org/html/2610.18504)
- **The clue that matters:** LlMBO reports that with SimpleRL-Zoo templates, "the Instruct model leaves little to gain at any scale (+2.9 under LoRA)" for Qwen2.5-7B-Instruct. Its Appendix D is titled "Instruct models: no gain to find". Morris et al. instead report 76% to 91% on that same model. This tension points to the prompt template and answer extraction as possible drivers of the headline gain — [LlMBO HTML](https://arxiv.org/html/2610.18504); [TinyLoRA HTML](https://arxiv.org/html/2602.04118)
- **Super Weights** (2607.08733) works on OLMo-1B/7B (ARC-Easy, Winogrande). It discusses TinyLoRA's 13 parameters as succeeding thanks to "layer-wide coordination" through frozen SVD components. It does not test TinyLoRA's GSM8K claim or any format or contamination confound — [arXiv 2607.08733 HTML](https://arxiv.org/html/2607.08733). A WebSearch summary claimed it "compares vanilla LoRA with TinyLoRA on OLMo". The full text only says both "succeed" with a pointer to its Appendix F, so whether TinyLoRA was actually run on OLMo is ambiguous.
- **Other related work, none of which decomposes TinyLoRA's gain into format and reasoning:**
  - "Separating Base-Model and RL Contributions to Math Reasoning Gains" (Qwen, Gemma, Llama; GRPO on GSM8K; random weight-change baselines) — [2612.00364](https://arxiv.org/abs/2612.00364)
  - Random parameter placement fails under GRPO — [2605.12207](https://arxiv.org/abs/2605.12207)
  - 12–16 scalar frames in gradient-free search — [2608.01624](https://arxiv.org/abs/2608.01624)
- Six format-specific arXiv queries returned 0 relevant hits (see the log). The closest generic paper is "What Standard Evaluation Misses in Small-Model RLVR: Evidence from 30 Countdown Training Runs" (Countdown, not TinyLoRA) — [2612.04560](https://arxiv.org/abs/2612.04560)

**ALIVE/NARROWED — Assistant Axis (confidence: medium):**
- No arXiv abstract matches "assistant axis" AND (replicat* OR reproduc* OR revisit). Only 4 arXiv abstracts mention "assistant axis" at all. "activation capping" turns up nothing persona-related besides the original — [arXiv API queries in the log].
- Closest follow-ups (full text scanned):
  - **"The Assistant Persona Differs Across Languages in Activation Space"** (2611.27504): mainly Qwen3-32B, with some trends on Gemma 2 27B and Llama 3.3 70B. It uses a random-direction control for multilingual *steering*. It shows that 30 roles × 50 questions give an English axis with cosine 0.964 to the published one, which is a useful cheap recipe. It does not test small models and does not do English capping with matched controls — [arXiv HTML](https://arxiv.org/html/2611.27504)
  - **"Social Priors"** (2610.16946): capping Assistant-Axis drift "leave[s] the gaps largely intact" in its synthetic-document fine-tuning setting. This is an off-target use, not a replication — [arXiv HTML](https://arxiv.org/html/2610.16946)
  - Other neighbours: persona vectors traced through OLMo-3 pretraining ([2605.13329](https://arxiv.org/abs/2605.13329)); persona-coordinate probes ([2605.09391](https://arxiv.org/abs/2605.09391)); a chat-template self-referential voice direction across 8 open models ≤9B ([2609.25021](https://arxiv.org/abs/2609.25021)); occupational role vectors in Qwen2.5-7B and Llama-3.1-8B ([2611.15989](https://arxiv.org/abs/2611.15989)). None tests the Assistant Axis or capping claim directly.
- The extended web searches found no replication on LessWrong or GitHub. One search said explicitly that it found no random-direction critique — [WebSearch results incl. ijailbreakllms blog](https://ijailbreakllms.blog/blog/assistant-vector)

**ALIVE (low influence) — Gemma Needs Help:**
- The paper has 15 citing works, all scanned, and none re-runs the distress evals or the DPO fix. The nearest are the Gemma-2-27B emotion-geometry replication and emotion geometry across scale ([2609.22208](https://arxiv.org/abs/2609.22208), [2610.35411](https://arxiv.org/abs/2610.35411)) — [OpenAlex cites:W7135079634](https://api.openalex.org/works?filter=cites:W7135079634). The arXiv queries "emotional instability AND Gemma" and "distress AND Gemma AND preference optimisation" return only the original.

**Unverified lead (protocol NOT completed): "Sycophantic AI decreases prosocial intentions…" (Science 2026).** Its 634 citing titles were scanned. Hits are measurement benchmarks ([2609.09090](https://arxiv.org/abs/2609.09090), [2608.05624](https://arxiv.org/abs/2608.05624)) and mitigation ([2610.02568](https://arxiv.org/abs/2610.02568)), with no explicit replication title. Only the citation scan was done, with no dedicated queries, so this is not reported as a survivor.

**Query log (all run 2026-12-06):**
- *Discovery:*
  - WebSearch extended: "most influential 2026 LLM papers claims replication failed to replicate"
  - WebSearch standard: "most discussed machine learning papers of 2026 year in review"; "2026 paper claim 'only on Qwen' RLVR critique…"; "viral arXiv paper 2026 LLM surprising finding single model reproduce"; "MLRC 2026 reproducibility challenge accepted reports list"
  - OpenAlex top-cited 2026 works (searches: language model; reinforcement learning reasoning; transformer training; language models / reasoning / fine-tuning / interpretability / scaling restricted to arXiv from 2026-01-15; language model / misalignment / activation steering / reinforcement learning LLM / pretraining / in-context learning / reasoning models from 2026-05-15)
- *TinyLoRA (20 queries + citation chase of all 25 citing works):*
  - WebSearch extended: "'Learning to Reason in 13 Parameters' TinyLoRA replication other model families"; "TinyLoRA 13 parameters GSM8K Qwen contamination format reproduction"; "'TinyLoRA' OLMo OR Gemma OR Llama does it hold replication github"
  - arXiv: all:TinyLoRA; abs:"13 parameters" AND abs:reason; abs:TinyLoRA AND (replication OR reproduce OR revisit); abs:"extremely few parameters" AND RLVR; abs:"tiny adapters" AND GRPO AND format; abs:"few parameters" AND reinforcement AND contamination; abs:"LoRA-XS" AND reinforcement; abs:"rank-1" AND GRPO AND Llama AND Qwen; abs:format AND RLVR AND parameter AND Qwen AND OLMo; abs:"answer format" AND GRPO AND GSM8K AND "few parameters"; abs:"format learning" AND RLVR; abs:formatting AND "reinforcement learning" AND Qwen2.5 AND GSM8K AND gains; abs:"spurious rewards" AND LoRA AND rank; abs:TinyLoRA AND format
  - OpenAlex: "TinyLoRA replication"; "learning to reason in 13 parameters revisited"; "minimal parameter reinforcement learning reasoning Qwen contamination format"; "does tiny LoRA reasoning generalize other model families OLMo Gemma"; "13 parameters reasoning random reward"; "TinyLoRA format answer extraction gains"
  - Full text scanned: 2602.04118 (source), 2610.18504 (LlMBO), 2607.08733 (Super Weights). Abstracts read: 2612.00364, 2609.36585, 2611.30672, 2607.14506, 2605.12207, 2608.01624, 2611.01262
- *Assistant Axis (19 queries + 181 citing works):*
  - WebSearch: "'assistant axis' Anthropic persona drift replication open models" (standard); "'assistant axis' replication activation capping smaller models LessWrong" (extended); "Lu Lindsey 'Assistant Axis' critique random direction control persona drift does it hold" (extended)
  - arXiv: abs:"assistant axis"; abs:"activation capping"; abs:"assistant axis" AND (replicat OR reproduc OR revisit); abs:"persona drift" AND activation AND steering; abs:"assistant persona" AND direction AND "small models"; abs:"default persona" AND "principal component"; abs:"persona space" AND archetypes; abs:persona AND capping; abs:"assistant direction" AND steering AND jailbreak; abs:"role vectors" AND PCA AND assistant
  - OpenAlex: "assistant axis replication smaller models"; "activation capping persona drift robustness capabilities"; "assistant axis does it generalize across model families scale"; "persona space principal component assistant revisited"
  - Full text scanned: 2601.10387, 2611.27504, 2610.16946
- *J-space (12 queries + 234 citing works):* arXiv abs:"Jacobian lens"; "J-space" AND workspace; "Jacobian lens" AND (replicat OR reproduc); "Jacobian lens" AND scale AND capacity; "global workspace" AND "language model" AND ablation; verbalizable AND open-weight; "Jacobian lens" AND "base model" AND post-training; "J-lens" AND "logit lens" AND comparison. OpenAlex: 4 queries (see above). Full text scanned: 2607.15495.
- *Prompt repetition (6 queries + 67 citing works + 2 web searches):* arXiv abs:"prompt repetition"; "repeating the prompt" AND accuracy; "prompt repetition" AND (replicat OR reproduc OR revisit); "repeat the query" AND causal AND attention. OpenAlex: 2 queries. Full text scanned: 2610.30983.
- *Multi-turn (5 queries); Gemma distress (3 queries + 15 citing works + full text 2603.10011); SDFT, LeWM, Drifting (citation chases of 382, 500+ and 202 citing works); Emotion Concepts (174 citing works); Sycophancy (634 citing works).*

### Inferences
- From Feb to Nov 2026, fast-follow "revisit/reality check/independent reproduction" papers (often 3–6 months after a viral claim) killed most obvious replication targets. A one-person 4-week project needs a confound-specific angle, not a generic rerun.
- The TinyLoRA tension (Morris: +15 pp on Qwen2.5-7B-Instruct; LlMBO: about +3 pp on the same model under a different template) is the single most concrete, cheaply resolvable open question found.

### Gaps
- Several Zenodo J-space preprints were seen only as titles. They were not needed to kill the candidate, since the arXiv follow-ups suffice.
- Unread blog pages because of network blocks: research.polynom.io ("TinyLoRA: Can 13 Parameters Teach an LLM to Reason?") and thestochasticparrot.com/audits/assistant-axis. The first could contain an informal TinyLoRA replication and the second an Assistant-Axis audit. **Check both before committing.** Also check OpenReview comments on TinyLoRA and the Assistant Axis (ICML 2026), which were not searched.
- Semantic Scholar was not used because of rate limits. OpenAlex intermittently returned HTTP 401 on cursor paging with abstracts; page-based paging without abstracts worked.

---

## Key Question 3: For each survivor, what to test, the 4-week plan, compute, publishability, venue, and novelty evidence

### Takeaway
**Two targets are recommended: (1) "Thirteen parameters, which gain?", a format/template/contamination decomposition of TinyLoRA; and (2) "The Assistant Axis at small scale, with matched-direction controls".** (3) A Gemma-4 retest of "Gemma Needs Help" is an optional lower-impact backup. All three fit on one 80 GB GPU (or 24–48 GB for 3–4B models) with roughly $50–500 of compute or API spend. The compute figures are my own estimates, not sourced.

### Cited Findings

**Survivor 1 — TinyLoRA format/contamination stress test (NARROWED; novelty confidence medium-high).**
- **Claim and source:** 13 trained parameters take Qwen2.5-7B/8B-Instruct to 91% on GSM8K (from 76%), and Qwen3-8B to 94.7%, and "only RL" achieves this — [arXiv 2602.04118](https://arxiv.org/html/2602.04118)
- **Why it matters:** it is used as evidence that RL updates carry very little information. It underpins later PAC-Bayes RLVR bounds ([2607.14506](https://arxiv.org/abs/2607.14506)), LlMBO ([2610.18504](https://arxiv.org/abs/2610.18504)), PEFT integration ([HF PEFT](https://huggingface.co/docs/peft/main/package_reference/tinylora)), and wide press coverage ([kaitchup](https://kaitchup.substack.com/p/lora-but-with-only-13-parameters)).
- **What to test:**
  1. **Parser and format decomposition.** Score base and TinyLoRA models with a strict "####"/\boxed parser, with math-verify on the last number, and with an LLM-extracted answer. Report how much of the 76 to 91 gain survives lenient extraction, plus the per-item flip matrix.
  2. **Template dependence.** Compare the Qwen chat template, the SimpleRL-Zoo template (as in LlMBO) and the paper's prompt, to resolve the +15 pp versus about +3 pp discrepancy ([LlMBO](https://arxiv.org/html/2610.18504)).
  3. **Reward ablations at u=13.** Train with correctness reward, format-only reward, random reward and incorrect reward, following the spurious-rewards design.
  4. **Contamination controls.** Evaluate on perturbed GSM8K variants (GSM-Symbolic and GSM-Plus are public) and a fresh hand-written set of about 200 problems. Add OLMo-2/3-7B-Instruct, whose pretraining data is open, to measure test-set n-gram overlap directly. This is a control LlMBO's families (Qwen, Llama, Mistral, DeepSeek) cannot give.
  5. **Seeds and statistics.** Use at least 5 seeds per cell and bootstrap confidence intervals. The original used 3 seeds.
- **4-week plan:**
  - Week 1: reproduce the headline with the PEFT TinyLoRA plus TRL/verl GRPO on Qwen2.5-7B-Instruct (3 seeds) and build the 3 parsers.
  - Week 2: reward ablations × 2 models (Qwen2.5-7B-Instruct, Qwen2.5-3B-Instruct) × 5 seeds.
  - Week 3: OLMo and Llama-3.2-3B arms, perturbed-benchmark evaluation, and the OLMo contamination lookup.
  - Week 4: analysis (flip matrices, format share of gain) and writing.
- **Compute (estimate):** about 40–60 GRPO runs × 2–5 GPU-h each on one A100/H100-80GB with vLLM rollouts, so roughly 150–250 GPU-h, around $300–600 at cloud rates. Evaluation is negligible.
- **Why either outcome publishes:**
  - If most of the gain is format or template, the paper reads: "13 parameters learn the answer channel, not reasoning". That is an important caveat for the RL-information-content argument and the bounds built on it.
  - If the gain survives lenient parsing, perturbed sets and random-reward controls, the paper is the first contamination-controlled confirmation and strengthens the claim.
- **Venues:** TMLR (no novelty-of-method requirement, accepts replications); the MLRC track (now official at NeurIPS — [NeurIPS blog](https://blog.neurips.cc/2026/05/04/mlrc-2026-reproducibility-as-an-official-track-at-neurips/); next-cycle dates not checked); ReScience C; the Workshop on Insights from Negative Results in NLP (7th edition in 2026 — [proceedings](https://doi.org/10.18653/2026.insights-1)).
- **Novelty evidence:** 20 queries returned no format, template or contamination analysis of TinyLoRA (log above). Cross-family scaling is already done by LlMBO, so do not pitch it as "first cross-family test".

**Survivor 2 — Assistant Axis at small scale with matched controls (ALIVE/NARROWED; novelty confidence medium).**
- **Claim and source:** PC1 of persona space is a shared "Assistant Axis". Drift along it predicts harmful or bizarre behaviour. Activation capping cuts persona-jailbreak harm by about 50–60% "without degrading capabilities". Shown on 27–70B models — [arXiv 2601.10387](https://arxiv.org/html/2601.10387); [Anthropic](https://www.anthropic.com/research/assistant-axis)
- **Why it matters:** it is an Anthropic-promoted, ICML-spotlight safety intervention with released code ([GitHub](https://github.com/safety-research/assistant-axis)) and broad press coverage ([The Register](https://www.theregister.com/2026/01/20/ai_demon_vs_assistant/)). Follow-ups already use the axis as a tool ([2611.27504](https://arxiv.org/abs/2611.27504), [2610.16946](https://arxiv.org/abs/2610.16946), [2605.09391](https://arxiv.org/abs/2605.09391)).
- **What to test:**
  1. **Scale ladder.** Gemma-3 (1B/4B/12B), Qwen3 (1.7B/4B/8B), Llama-3.1/3.2 (3B/8B), OLMo-3-7B. Use the cheap 30-role × 50-question recipe validated in [2611.27504](https://arxiv.org/html/2611.27504), which reached cosine 0.964 with the full axis. Ask whether PC1 is still the Assistant Axis and whether cross-model role loadings still correlate.
  2. **Matched capping controls,** which are absent from the paper. Cap along (a) a random direction with matched norm and percentile, (b) the refusal direction, and (c) role PC1, which the paper only partly covers in App. G. If refusal-direction capping matches the effect, the "persona" interpretation weakens.
  3. **Judge robustness.** Re-score with 2–3 judges (open and closed) and a small human audit. The original relied on gpt-4.1-mini for role expression.
  4. **Wider capability and side-effect checks.** Beyond IFEval/MMLU-Pro/GSM8K/EQ-Bench, measure emotionally sensitive helpfulness (the Sophos critique), over-refusal on XSTest, and multi-turn coherence.
  5. **Seeds.** At least 3 generation seeds and bootstrap confidence intervals on harm rates.
- **4-week plan:**
  - Week 1: port the repo to 3 small models and extract axes.
  - Week 2: run steering and capping sweeps with the 3 control directions.
  - Week 3: judge ensemble, human audit of about 300 items, capability suite.
  - Week 4: scaling analysis and write-up.
- **Compute (estimate):** about 50–100 GPU-h on one 24–80 GB GPU for generation and activation work, plus about $30–100 in API judge calls.
- **Why either outcome publishes:**
  - "The axis and capping hold down to 4B and beat matched random and refusal directions" makes a deployable result for small open models.
  - "Capping's benefit is matched by refusal or random directions" or "the axis is not PC1 below N B" would be a significant correction to a widely cited safety method.
- **Venues:** TMLR; the MLRC track; NeurIPS/ICLR workshops on mechanistic interpretability or safety (workshop names for 2027 not verified); ReScience C.
- **Novelty evidence:** 19 queries and a full chase of 181 citing works found no small-scale replication and no English matched-direction capping control (log above). **Risk:** the two blocked blog pages and OpenReview comments were not checked.

**Survivor 3 (optional, low influence) — "Gemma Needs Help" on Gemma 4 (ALIVE; influence low, 15 citations).**
- **Claim:** Gemma-3-27B-it shows high distress in more than 70% of 8-turn rejection rollouts. Post-training causes it. DPO on 280 pairs fixes it (35% to 0.3%) without capability loss — [arXiv HTML](https://arxiv.org/html/2603.10011)
- **What to test:**
  1. Do the Gemma 4 family (released 2026 — [Gemma 4 Technical Report, OpenAlex](https://api.openalex.org/works?search=Gemma%204%20Technical%20Report)) and Gemma-3 at 1B/4B/12B show the same instability?
  2. Does the DPO fix hold across seeds, judges and held-out task types?
  3. Does it suppress only the verbal expression while "giving-up" behaviour on unsolvable tasks persists?
- **Compute:** small. DPO on 280 pairs for a 4–12B model takes about 1 GPU-h. Evaluation needs about $50 in judge calls.
- **Venue:** a workshop or TMLR.
- **Novelty evidence:** none of the 15 citing works re-tests it, and the arXiv queries return only the original.
- **Caveat:** influence is weak relative to the brief's criterion (c).

### Inferences
- If only one project is possible, TinyLoRA is the best bet. The LlMBO-versus-Morris discrepancy gives a ready-made, falsifiable hypothesis (template or format drives the gain on Instruct models). The experiments are cheap, and the result bears directly on a widely repeated takeaway ("RL needs only bytes").
- The Assistant Axis project needs more care with judges and human audit, but it has a larger potential audience among safety and interpretability researchers.
- Fewer than 4 survivors remain. Rather than padding the list, the brief's target of 4–6 is reported as not met under strict novelty.

### Gaps
- Exact submission windows for MLRC 2027, TMLR reproducibility certification, and 2027 workshop calls were not checked.
- GPU-hour figures are estimates from typical GRPO and vLLM throughput, not measured.
- The OpenReview discussion threads for TinyLoRA and the Assistant Axis were not read. Do this before starting, along with the two blocked blogs.
