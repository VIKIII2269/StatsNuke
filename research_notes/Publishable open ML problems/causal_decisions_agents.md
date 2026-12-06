# Publishable Open Problems: Causal ML, Decision-Focused Learning, LLM Agents and Small-Scale RL (as of Dec 2026)

Method note: arxiv.org could not be fetched from this session (DNS blocked), so arXiv content below comes from search-engine snippets of arXiv/NeurIPS/ICLR/PMLR pages, not full-text reads. Numbers from snippets are flagged where they could not be checked against a primary page. Several 2026 agent-leaderboard numbers come only from third-party blogs and are flagged as low-reliability. "Compute", "success metric" and "venue" in the problem cards are my own judgments (Inferences), not sourced facts.

## Causal ML: CATE evaluation, causal discovery on real data, causal foundation models, LLM causal reasoning, OPE, sensitivity analysis

### Takeaway
Causal ML has three solo-tractable gaps: (1) choosing and validating CATE models when there is no ground truth; (2) causal foundation models (Do-PFN, CausalPFN, CausalFM), which have no head-to-head benchmark and a documented failure mode ("prior-induced confounding bias"); (3) real-data causal discovery and LLM causal-reasoning benchmarks, which existing work says are either synthetic, leak through memorization, or test only a narrow slice. All three can be done on CPU or one GPU with public data.

### Cited Findings
**Causal foundation models / amortized inference**
- Do-PFN is pre-trained on millions of sampled structural causal models (SCMs). From observational data alone, with no causal graph, it predicts conditional interventional distributions (CIDs). A later version proves it approximates the CID optimally *with respect to the chosen prior* — [Do-PFN arXiv 2506.06039](https://arxiv.org/html/2506.06039v3)
- CausalPFN (Balazadeh, Kamkari et al., NeurIPS 2025) is trained once on simulated data-generating processes that satisfy ignorability. It then estimates effects on new observational datasets "out of the box" and gives calibrated uncertainty — [NeurIPS 2025 poster](https://neurips.cc/virtual/2025/loc/san-diego/poster/118013); [arXiv 2506.07918](https://arxiv.org/html/2506.07918v2)
- CausalFM (LMU Munich) proposes priors built from causality-inspired Bayesian neural networks. It covers back-door, front-door and instrumental-variable (IV) settings — [arXiv 2506.10914](https://arxiv.org/html/2506.10914v2)
- A 2026 paper on frequentist consistency reports that PFN-based ATE estimators, used as Bayesian estimators, can suffer "prior-induced confounding bias" — [arXiv 2603.12037](https://arxiv.org/pdf/2603.12037) (snippet only; not full-text verified)
- The search found no head-to-head benchmark of Do-PFN vs CausalPFN vs CausalFM — (absence of results across searches; see Gaps)

**CATE evaluation without ground truth**
- A benchmark of CATE estimators on real (non-simulated) outcomes found that on many datasets they fail to beat a constant-effect baseline. Orthogonality-based models win only a minority of the time. The paper describes two evaluation workarounds: simulated potential outcomes, and subsampling an RCT to create observational-style training data — [arXiv 2410.07021](https://arxiv.org/html/2410.07021v2)
- Curth and van der Schaar (2023) found that no single factual or pseudo-outcome model-selection criterion is best across settings (the "model selection dilemma") — [arXiv 2302.02923](https://ar5iv.labs.arxiv.org/html/2302.02923)
- Proposed fixes include a distributionally robust, model-free metric for selecting CATE estimators — [arXiv 2402.18392](https://arxiv.org/html/2402.18392v1). Another (Guo and Gao, Nov 2025) treats HTE estimator selection as multiple testing, with cross-fitted, exponentially weighted statistics and provable error control — [arXiv 2511.18464](https://arxiv.org/pdf/2511.18464v1.pdf)

**Causal discovery on real data**
- CausalRivers (ICLR 2025) is a real-world time-series discovery benchmark built from river discharge data: 666 stations in eastern Germany and 494 in Bavaria. Ground-truth graphs come from multiple sources. Full graphs exceed 1,000 nodes, so the benchmark provides subgraph sampling. Simple strategies prove robust where many discovery methods struggle. The authors argue synthetic benchmarks inflate performance — [arXiv 2503.17452](https://arxiv.org/html/2503.17452v1); [ICLR 2025 paper](https://proceedings.iclr.cc/paper_files/paper/2025/file/a205fda871b0f6c1e18a7ad7325eb6cf-Paper-Conference.pdf)
- CausalBench (single-cell CRISPR perturbation data, RPE1 and K562 cell lines) has no fully known graph, so it scores methods with biologically motivated metrics — [arXiv 2210.17283](https://arxiv.org/pdf/2210.17283)
- "Since Faithfulness Fails" (2025) reports "concerningly low" performance for neural causal discovery even on synthetic data where assumptions hold. Performance tracks λ-strong faithfulness — [arXiv 2502.16056](https://arxiv.org/pdf/2502.16056)

**LLMs for causal reasoning**
- Corr2Cause has more than 200K samples, and LLMs score near random on it. Its graphs have only 2–6 nodes — [arXiv 2306.05836](https://arxiv.org/pdf/2306.05836)
- A critical review argues that CLadder's stories let models fall back on prior knowledge, and that the causal direction may already be in training data — [arXiv 2407.08029](https://arxiv.org/pdf/2407.08029); CLadder: [arXiv 2312.04350](https://arxiv.org/pdf/2312.04350)
- A 2026 preprint says CLadder targets narrow symbolic tasks and Corr2Cause tests only causal direction. CLadder and CRASS label claims correct or incorrect but do not annotate *why* a claim is invalid — [arXiv 2602.08939](https://arxiv.org/html/2602.08939v1)
- CausalPitfalls (2025) tests Simpson's paradox, selection bias and similar traps, and finds "significant limitations" in LLM statistical causal inference — [arXiv 2505.13770](https://arxiv.org/html/2505.13770v2)
- A 2025 benchmark built from economics and finance papers reports a best-model accuracy of 60.58%, with no consistent gain from model scale — [arXiv 2510.07231](https://arxiv.org/pdf/2510.07231v2) (attribution of this number to this arXiv ID is from the snippet; verify)

**OPE and sensitivity analysis**
- A Feb 2026 preprint argues that omitted-variable bias from unobserved variables distorts both evaluation and optimization of LMs. It builds on the bounds of Chernozhukov et al. (2024) and their extension by Lin et al. (2025) — [arXiv 2602.16784](https://arxiv.org/html/2602.16784v1)
- A Mar 2026 study found that ChatGPT, Claude and Gemini reproduce E-values accurately, while DeepSeek is weaker — [arXiv 2603.14273](https://arxiv.org/html/2603.14273v1)
- OTROPE (NeurIPS 2026) does optimal-transport-based robust OPE for LLMs under distribution shift. It is not framed around unobserved confounding — [NeurIPS 2026 poster](https://neurips.cc/virtual/2026/poster/149690)
- APRIL (ML4H 2025) uses LLM-generated counterfactual annotations to improve OPE in healthcare, but only "up to a point" — [arXiv 2511.17818](https://arxiv.org/pdf/2511.17818v1) (ID from snippet; verify)

### Inferences
Problem cards (my synthesis; compute, metric and venue are judgment calls):

1. **Stress-testing causal PFNs out of prior.**
   - *Why open:* PFN optimality holds only relative to the training prior. The 2026 "prior-induced confounding bias" result shows a concrete failure, and no head-to-head benchmark exists.
   - *Solo contribution:* Benchmark Do-PFN, CausalPFN and CausalFM (all have released checkpoints, per their papers) against DML, causal forests and other baselines on (a) RCT-subsampled real data (the 2410.07021 protocol), (b) out-of-prior DGPs (heavy tails, positivity violations, high dimension, discrete treatments), and (c) calibration of credible intervals. Add a cheap fix such as DML-style debiasing of PFN outputs or prior-mixture fine-tuning.
   - *Compute:* inference-only on 1 GPU. Fine-tuning is feasible for small PFNs.
   - *Metric:* PEHE/ATE bias on RCT-anchored data; interval coverage.
   - *Venue:* CLeaR, UAI, TMLR, or NeurIPS Datasets and Benchmarks.

2. **Ground-truth-free CATE selection with guarantees.**
   - *Why open:* No selection criterion dominates. On real outcomes, CATE models often lose to a constant-effect baseline.
   - *Solo contribution:* A large-scale empirical study of selection metrics (R-loss, DR pseudo-outcome, the robust metric of 2402.18392, the testing procedure of 2511.18464) on RCT-anchored datasets. Alternatively, a theory-plus-experiment paper on when *any* selector can beat the constant baseline (a detectability or effect-heterogeneity SNR threshold).
   - *Compute:* CPU.
   - *Metric:* regret of the selected model vs oracle; rate of correctly detecting "no heterogeneity".
   - *Venue:* CLeaR, AISTATS, Journal of Causal Inference.

3. **Real-data causal discovery beyond synthetic.**
   - *Why open:* CausalRivers shows simple baselines rival sophisticated methods, and neural methods fail even when faithfulness holds weakly.
   - *Solo contribution:* Evaluate causal PFNs or amortized discovery models on CausalRivers subgraphs. Or study how faithfulness, measured on real data, predicts method ranking.
   - *Compute:* CPU or 1 GPU.
   - *Venue:* CLeaR, TMLR.

4. **Contamination-resistant LLM causal reasoning benchmark with invalidity rationales.**
   - *Why open:* Existing benchmarks leak through prior knowledge (CLadder), test only direction (Corr2Cause), and lack "why invalid" labels.
   - *Solo contribution:* Procedurally generate anonymized-variable scenarios with real-data-derived statistics, labeled by identification failure type (confounding, collider, selection, positivity). Measure whether a code-execution tool (running DoWhy) closes the gap.
   - *Compute:* API budget roughly US$100–500 (estimate).
   - *Venue:* ACL/EMNLP Findings, NeurIPS Datasets and Benchmarks.

5. **Sensitivity analysis for LLM-judge-based OPE.**
   - *Why open:* LLM counterfactual annotations help OPE only up to a point, and omitted-variable bounds for LM evaluation are just emerging.
   - *Solo contribution:* Apply E-value or omitted-variable-bias bounds to OPE of prompt or policy variants using logged chat data. Report when conclusions flip.
   - *Venue:* CLeaR, an ICML workshop, TMLR.

### Gaps
- The search found no direct Do-PFN vs CausalPFN vs CausalFM benchmark. Whether one appeared in late 2026 is unknown.
- arXiv 2603.12037 ("prior-induced confounding bias") was seen only as a snippet. Exact scope and authors are unverified.
- No 2025–2026 source specifically reports CausalBench single-cell results for newer methods.
- I did not find a 2025–2026 open-problems list or position paper for causal ML (e.g., from CLeaR 2026).

## Decision-focused learning (DFL) / predict-then-optimize

### Takeaway
The field's own benchmarks ("no silver bullet") say DFL does not reliably beat two-stage prediction-focused learning. The live questions are *when* it helps (characterizing conditions), scaling to MILPs without a solver call every step, and risk-aware or robust objectives. Those combinations appear under-explored in available tooling (PyEPO), and all of it is CPU/1-GPU work.

### Cited Findings
- The JAIR survey by Mandi, Kotary et al. empirically evaluates 11 DFL methods on 7 problems and releases a benchmark at github.com/PredOpt/predopt-benchmarks. It names smooth surrogates for discrete, discontinuous solution mappings (and their differentiation) as a key research direction — [JAIR article](https://jair.org/index.php/jair/article/view/15320); [arXiv 2307.13565](https://arxiv.org/html/2307.13565v4)
- "There is No Silver Bullet: Benchmarking Methods in Predictive Combinatorial Optimization" compares predict-then-optimize with predict-and-optimize. It concludes that superiority must be tested case by case and offers design factors and deployment tips rather than a winner — [arXiv 2311.07633](https://arxiv.org/html/2311.07633v3)
- A 2026 INFORMS TutORial (Mo Liu), "Decision-Focused Learning: When and Why Traditional Prediction Models Fail", argues that better predictive accuracy does not in general improve decision quality. It also argues that tools such as uncertainty-driven data collection may be ill-suited to decision-focused settings — [INFORMS 10.1287/educ.2026.0303](https://pubsonline.informs.org/doi/10.1287/educ.2026.0303); [arXiv 2606.21773](https://arxiv.org/abs/2606.21773)
- Mandi et al. (2025) argue that minimizing surrogate losses can beat directly minimizing regret through a differentiable solver. They test this on MILPs with DYS-Net — [arXiv 2508.11365](https://arxiv.org/pdf/2508.11365)
- A 2025 preprint uses the optimizer's dual variables so the solver is called only periodically, targeting DFL's training cost — [arXiv 2511.04909](https://arxiv.org/html/2511.04909v1)
- Robust losses for DFL (Schutte, Postek, Yorke-Smith; IJCAI 2024) are built with an optimizer that is robust to mean-estimation error — [arXiv 2310.04328](https://arxiv.org/html/2310.04328v2); [IJCAI 2024](https://ijcai.org/proceedings/2024/538.md)
- Differentiable distributionally robust optimization (DRO) layers support decision-focused contextual DRO — [arXiv 2406.16571](https://web3.arxiv.org/pdf/2406.16571)
- PyEPO is a PyTorch library for LP/IP predict-then-optimize, with SPO+, perturbation methods, black-box solvers, and regret / "unambiguous regret" metrics. The search found no risk-averse or CVaR module — [arXiv 2206.14234](https://arxiv.org/html/2206.14234v3)
- A 2025–26 portfolio study reports that decision-focused training consistently improves risk-adjusted performance over predict-then-optimize in real markets — [arXiv 2601.04062](https://arxiv.org/html/2601.04062v3)
- Surrogate families in current surveys include SPO+, risk-calibrated losses (Ho-Nguyen and Kılınç-Karzan), and the LAVA, WISE and PEAR losses — per a 2026 survey snippet, [arXiv 2606.21773](https://arxiv.org/pdf/2606.21773) (attribution uncertain)

### Inferences
Problem cards:

1. **A predictive theory and diagnostic for "will DFL beat two-stage here?"**
   - *Why open:* Benchmarks show no universal winner, and the 2026 tutorial frames *when* as central.
   - *Solo contribution:* Define cheap pre-training diagnostics — solution-mapping sensitivity, model misspecification level, degeneracy or ties in the optimal solution, noise heteroscedasticity, data size. Show on PyEPO and PredOpt benchmarks (shortest path, knapsack, TSP, energy scheduling) that they predict the DFL-minus-two-stage regret gap. Positive or negative, a well-run study is publishable.
   - *Compute:* CPU plus Gurobi academic or HiGHS.
   - *Metric:* rank correlation of the diagnostic with realized regret gap; normalized regret.
   - *Venue:* CPAIOR, CP, INFORMS Journal on Computing, IJCAI, AAAI.

2. **Risk-aware DFL for combinatorial problems.**
   - *Why open:* Robust losses and DRO layers exist, but no CVaR or chance-constraint DFL surfaced in PyEPO, nor a 2025–26 paper pairing risk-averse DFL with MILP surrogates.
   - *Solo contribution:* Add a CVaR-regret objective or uncertain constraints (not just uncertain objectives, a long-standing gap) to PyEPO. Compare SPO+, perturbation and DYS-Net surrogates.
   - *Compute:* CPU or 1 GPU.
   - *Venue:* AAAI, IJCAI, Operations Research Letters, EJOR.

3. **Solver-call-efficient DFL at MILP scale.**
   - *Why open:* Solver calls dominate cost, and dual-based periodic solving and surrogate-first approaches are only beginning.
   - *Solo contribution:* A systematic study of warm-starting, solution caching, and dual reuse vs regret on larger instances (e.g., 100+ node routing).
   - *Metric:* regret vs wall-clock Pareto front.

4. **Negative-result or reproducibility study.**
   - Re-run DFL claims in a real domain (energy, inventory, portfolio) with strong tuned two-stage baselines — gradient boosting, quantile and conformal prediction plus stochastic programming. The portfolio claim is a natural target.

### Gaps
- Could not read the JAIR survey's future-work section in full (arXiv fetch blocked). Its full list of open challenges (e.g., uncertain constraints, non-linear objectives, multi-stage) is from memory/snippet and should be verified at the JAIR link.
- The search surfaced no NeurIPS/ICML 2025–26 DFL paper directly answering "when does it beat two-stage" beyond the INFORMS tutorial.
- PyEPO feature status as of late 2026 (GitHub) was not checked.

## LLM agents: evaluation reliability, long horizon, memory, multi-agent failures, tool-use robustness, cost; saturated vs open benchmarks

### Takeaway
By late 2026 the original flagship agent benchmarks (SWE-bench Verified, GAIA, OSWorld-Verified, and τ²-bench nearly) are reported saturated or contaminated. The frontier has moved to SWE-bench Pro, OSWorld 2.0, Terminal-Bench and METR long tasks. The most solo-friendly publishable work is evaluation science: benchmark validity audits (ABC-style), trivial/exploit-agent baselines, pass^k reliability, cost-aware leaderboards, memory benchmarks for procedural/agentic memory, and MAST-style failure diagnosis. All are feasible with an API budget and open-weight models.

### Cited Findings
**Benchmark validity**
- The Agentic Benchmark Checklist (ABC) separates "outcome validity" from "task validity". On SWE-bench Verified, agents pass without correct patches on 5.2% of tasks (insufficient tests). On τ-bench, a trivial agent passes 38% of airline tasks with no knowledge of the rules, and empty responses "succeed" on impossible tasks. An agent scored 100% on SWE-Lancer without resolving any tasks. WebArena overestimates by 5.2% from string matching. Such flaws can misestimate performance by up to 100% relative. Applying ABC to CVE-Bench cut overestimation by 33% — [arXiv 2507.02825](https://arxiv.org/html/2507.02825v5); [NeurIPS 2025 slides](https://neurips.cc/media/neurips-2025/Slides/121769.pdf)
- The Holistic Agent Leaderboard (HAL) argues for shared infrastructure for agent evaluation, including cost tracking — [arXiv 2510.11977](https://arxiv.org/pdf/2510.11977) (snippet only)

**Saturation (low-reliability, mostly blogs; numbers conflict)**
- OpenAI reportedly stopped reporting SWE-bench Verified in Feb 2026, calling it "effectively saturated and also highly contaminated". Top Verified scores are reported around 96–97%, and vals.ai reportedly archived it — [modelhive blog](https://blog.modelhive.ai/en/2026/08/11/swe-bench-is-saturated-how-coding-models-actually-compare-now-2/); [nativefirst.ai](https://nativefirst.ai/blog/swe-bench-update-june-2026/); [buildmvpfast](https://www.buildmvpfast.com/blog/benchmark-contamination-ai-coding-leaderboard-swe-bench-2026) (unverified against OpenAI primary source)
- SWE-bench Pro is the successor, with mostly vendor-reported top scores around 80%. An audit found models scored "substantially worse" once leaked gold solutions and hidden evaluation information were removed; a "SWE-Bench Pro Verified" paper exists — [arXiv 2609.08149](https://arxiv.org/pdf/2609.08149) (snippet only)
- GAIA (~94%) and OSWorld-Verified (~90%; another source says 79.6%) are reported at or above human baselines as of Oct 2026. τ²-bench text is reportedly "near ceiling" (~88% pass^1). Still-discriminating benchmarks cited: OSWorld 2.0, SWE-bench Pro, Terminal-Bench, τ³-Banking. Sources conflict — [decodethefuture](https://decodethefuture.org/en/ai-agent-benchmarks-2026/); [capitalandcompute](https://capitalandcompute.net/md/ai-agent-benchmarks-2026.md); [waggertron notes](https://waggertron.github.io/tech-learning/topics/ai/benchmarks/agent-benchmarks/) (all third-party; low reliability)
- One source claims an exploit agent scored about 100% on SWE-bench Verified, about 98% on GAIA and 73% on OSWorld while solving no tasks — same aggregators as above (unverified; possibly paraphrasing the ABC or Berkeley exploit work)

**Long horizon (METR)**
- The original METR study found 50%-time-horizons doubling about every 7 months from 2019 to 2025 — [arXiv 2503.14499](https://ar5iv.labs.arxiv.org/html/2503.14499); [METR blog](https://metr.org/blog/2025-03-19-measuring-ai-ability-to-complete-long-tasks/)
- Time Horizon 1.1 (Jan 2026) raised the number of 8h+ tasks from 14 to 31, but only 5 of the 31 have measured human baselines. The post-2023 doubling time is 131 days under TH1.1 vs 165 under TH1 — [METR TH1.1](https://metr.org/blog/2026-1-29-time-horizon-1-1)
- METR's Q4 2026 update (Nov 20, 2026) reportedly shows doubling about every 110 days, or about 3.6 months on the combined suite. Models lag on judgment-heavy work, and tasks that are costlier to turn into RL environments are harder at equal human duration — [METR Q4 2026](https://metr.org/blog/2026-11-20-q4-2026-capability-update/); secondary: [unite.ai](https://unite.ai/metr-finds-ai-time-horizons-doubling-as-research-judgment-lags), [fourweekmba](https://fourweekmba.com/ai-metr-claude-gpt-6-task-horizons-double-every-3-6-months/) (110-day figure not verified on the primary page)

**Multi-agent failures**
- MAST (Cemri et al., NeurIPS 2025) defines 14 failure modes in 3 categories: specification issues, inter-agent misalignment, and task verification. Annotator agreement is κ = 0.88. MAST-Data holds 1,642 annotated traces from 7 frameworks, plus an LLM-judge annotator. Many failures stem from system design, not model limits. Resources are open source — [arXiv 2503.13657](https://arxiv.org/html/2503.13657v3); [NeurIPS 2025](https://neurips.cc/virtual/2025/poster/121528)

**Memory**
- MemoryAgentBench (ICLR 2026) defines four competencies: accurate retrieval, test-time learning, long-range understanding and selective forgetting. No current method masters all four. Reviewers questioned whether the synthetic forgetting task generalizes, and noted the QA-only scope with no action-heavy or procedural domains. The authors criticize LongMemEval for low topical diversity — [arXiv 2507.05257](https://arxiv.org/html/2507.05257v3); [review notes](https://cseweb.ucsd.edu/~jmcauley/reviews/iclr26c.pdf)

### Inferences
Problem cards:

1. **Validity audits of 2026 "still-open" benchmarks** (SWE-bench Pro, OSWorld 2.0, Terminal-Bench, τ³).
   - *Why open:* ABC showed up to 100% relative misestimation on 2024–25 benchmarks, and the successors have not been audited the same way. One audit already found leakage in SWE-bench Pro.
   - *Solo contribution:* Apply ABC; build trivial/null and exploit agents; measure grader false positives with human-checked samples; release patched graders.
   - *Compute:* API spend of roughly US$200–2,000 (estimate), or open-weight models on 1 GPU for null baselines.
   - *Metric:* % of tasks passable without capability; score delta after fix.
   - *Venue:* NeurIPS Datasets and Benchmarks, ICLR, COLM.

2. **Reliability (pass^k) and variance of agent evaluations.**
   - *Why open:* Leaderboards report pass^1 and conflicting numbers across snapshots.
   - *Solo contribution:* Quantify run-to-run variance, harness or scaffold sensitivity and seed effects. Give confidence intervals and the minimal number of repeats needed for valid rankings, using statistical methods (bootstrap, IRT) on public trajectories (HAL, MAST-Data).
   - *Compute:* mostly CPU on released logs.
   - *Venue:* TMLR, ICML, NeurIPS Datasets and Benchmarks. Strong fit for a statistics-oriented researcher.

3. **Cost-aware evaluation.**
   - *Solo contribution:* Pareto frontiers of accuracy vs $ and tokens, and of simple vs complex scaffolds, on τ²/τ³ and Terminal-Bench subsets. Test whether a cheap model with verification plus retries matches frontier models.
   - *Venue:* COLM, EMNLP.

4. **Procedural or agentic memory benchmark.**
   - *Why open:* MemoryAgentBench reviewers flagged the missing action-heavy and procedural domains.
   - *Solo contribution:* A benchmark where memory must carry tool-use skills or environment state across episodes (e.g., text games or a mock API), with selective-forgetting tasks grounded in real edits.
   - *Compute:* 1 GPU with open models, plus a small API budget.

5. **Automated multi-agent failure attribution and repair.**
   - *Solo contribution:* Train or prompt a small model to predict MAST failure modes from traces; test whether targeted structural fixes (verifier agent, spec clarifier) reduce specific modes. Data is released.
   - *Metric:* attribution F1; task success after fix.

6. **Explaining METR horizon gaps.**
   - *Why open:* METR found judgment-heavy tasks, and tasks costly to turn into RL environments, are harder at equal human duration. Most long tasks lack measured human baselines.
   - *Solo contribution:* A small study of task features (verifiability, messiness) predicting model success at fixed duration, using METR's public task metadata if available.

7. **Tool-use robustness.**
   - Perturb tool schemas, error messages and latency in τ-bench-style environments and measure degradation. No dedicated 2025–26 source surfaced in my searches (see Gaps), so novelty should be checked.

### Gaps
- Saturation numbers (GAIA, OSWorld-Verified, τ²-bench, SWE-bench Pro) come from third-party blogs that disagree. Check the official leaderboards (HF GAIA, os-world.github.io, taubench.com, swebench.com) before citing.
- I could not verify OpenAI's Feb 2026 statement on SWE-bench Verified from a primary source.
- No source was found specifically on tool-use robustness benchmarks or cost-efficient agents in 2025–26 (searches were not run due to budget).
- The METR Q4 2026 primary post was only partly visible.

## Small-scale RL: RL for LLM reasoning on 1 GPU, and classic RL (offline RL generalization, world models)

### Takeaway
RLVR (RL with verifiable rewards) for reasoning is unusually solo-friendly. Key 2025 results (spurious/random rewards, 1-shot RLVR, entropy collapse, clipping bias) were obtained on 1.5B–7B Qwen models, and they remain contested: pretraining prior vs contamination vs clipping artifact. That makes careful cross-model-family replications and mechanism studies publishable. In classic RL, OGBench's stated limitations (no dynamics shift, no novel-object visual generalization) are explicit open problems.

### Cited Findings
- Spurious Rewards (Shao et al.): RLVR with *random* rewards raised Qwen2.5-Math-7B's MATH-500 score by about 21.4 points, vs 29.1 with ground-truth rewards. The effect does not transfer to Llama3 or OLMo2. The mechanism offered is "code reasoning" (reasoning in code without executing it), which rose from 65% to over 90% of responses — [arXiv 2506.10947](https://arxiv.org/abs/2506.10947?context=cs); [PMLR v306](https://proceedings.mlr.press/v306/shao26d.html)
- Contamination counterpoint: Qwen2.5-Math-7B completes the last 40% of MATH-500 problems from the first 60% with 54.6% exact match. On a clean benchmark, random rewards give no reliable gains — [arXiv 2507.10532](https://arxiv.org/html/2507.10532v2)
- Clipping/entropy: Chen et al. (ICLR 2026) attribute spurious-reward gains to clipping bias, which lowers policy entropy, and argue entropy reduction alone does not guarantee improvement. They claim effects are not confined to Qwen-Math (unverified) — [arXiv 2512.16912](https://www.arxiv.org/pdf/2512.16912); [NeurIPS 2025 "Exploration vs Exploitation" listing](https://neurips.cc/virtual/2025/loc/san-diego/131155)
- A 2026 paper describes entropy collapse as early overconfidence in a narrow set of solutions, and distinguishes "informative" from "spurious" entropy — [arXiv 2604.04894](https://arxiv.org/pdf/2604.04894v1)
- 1-shot RLVR (Wang et al., NeurIPS 2025): one example lifts Qwen2.5-Math-1.5B on MATH500 from 36.0% to 73.6%, matching a 1.2k-example subset. Test accuracy keeps improving after training accuracy saturates, with overfitting only after about 1.4k steps. Gains replicate on Llama3.2-3B-Instruct and R1-Distill-Qwen-1.5B with both GRPO and PPO. Policy-gradient loss drives the effect, and an entropy bonus is critical. Code is at github.com/ypwang61/One-Shot-RLVR — [arXiv 2504.20571](https://arxiv.org/html/2504.20571v3); [NeurIPS 2025](https://nips.cc/virtual/2025/poster/118838)
- OGBench (ICLR 2025): 8 environment types, 85 datasets, 6 reference offline goal-conditioned RL algorithms. It probes stitching, long horizon, and high-dimensional or stochastic inputs. Its stated limitations: train and test dynamics are identical, there is no test of visual generalization to new objects, and synthetic datasets were used to cut compute — [arXiv 2410.20092](https://arxiv.org/abs/2410.20092); [ICLR 2025](https://iclr.cc/virtual/2025/poster/29950)

### Inferences
Problem cards:

1. **A decisive test of the spurious-reward debate.**
   - *Why open:* Three competing explanations — pretraining prior / code reasoning, contamination, and clipping bias — remain unreconciled.
   - *Solo contribution:* A factorial study crossing reward type (true, random, format, incorrect), clipping (on/off, asymmetric), and model family (Qwen2.5-Math, Llama, OLMo, newer 2026 small models) on contamination-clean held-out sets (fresh or perturbed problems). Use 0.5B–1.5B models with LoRA.
   - *Compute:* 1×A100/H100, roughly days per sweep (estimate).
   - *Metric:* gain on clean vs contaminated sets; behavior shifts (code-reasoning rate, entropy).
   - *Venue:* ICLR, NeurIPS, COLM, TMLR.

2. **Which single examples work in 1-shot RLVR, and why?**
   - *Solo contribution:* Predict example utility from cheap features (base-model pass rate, entropy, difficulty). Test on non-math verifiable domains (code, logic puzzles) and non-Qwen models.
   - *Compute:* 1 GPU at 1.5B.

3. **Principled entropy control.**
   - *Why open:* The "informative vs spurious entropy" distinction and the finding that entropy reduction is not sufficient leave the objective open.
   - *Solo contribution:* Compare entropy bonus, clip-higher, KL-cov and token-level entropy targets under a fixed budget, with pass@k (exploration) as well as pass@1.

4. **Offline goal-conditioned RL under dynamics shift.**
   - *Why open:* OGBench explicitly excludes this.
   - *Solo contribution:* Add dynamics-shifted evaluation variants to OGBench tasks (friction, mass, layout) and benchmark the 6 reference algorithms plus a small world-model method.
   - *Compute:* 1 GPU (JAX).
   - *Venue:* RLC (Reinforcement Learning Conference), ICLR, NeurIPS Datasets and Benchmarks.

### Gaps
- Single-GPU feasibility of the RLVR papers was not confirmed from their experimental sections (arXiv blocked). The compute estimates above are my own.
- No 2025–26 survey or open-problems list for world models or offline RL generalization was found within the search budget.
- The claim that clipping-bias effects extend beyond Qwen-Math (arXiv 2512.16912) is unverified.
- Whether newer 2026 small open models (beyond Qwen2.5) show spurious-reward effects was not found.
