# Adversarial prior-art review: data-pipeline / DS-agent / attribution ideas (D1–D4)

Reviewer stance: try to kill each idea. Review date: 2026-12-06. Sources: WebSearch (extended + standard), arXiv search pages (curl, `order=-announced_date_first`), OpenAlex API (search + `cites:` filter for citation chase; Semantic Scholar returned HTTP 429 on both tries, so OpenAlex was used for the chase instead), and full-text reads of arxiv.org/html/<id>. Full-text excerpts were grepped and read, not only abstracts.

Verdict summary

| Idea | Verdict | Killer / closest work |
|---|---|---|
| D1 Temporal-leakage mutation benchmark + as-of oracle | **NARROWED (heavily)**; the stated novelty claim is false | AITT mutation benchmark (Zenodo 22049284), Look-Ahead-Freedom 53-pipeline planted-leak corpus (2607.04958), leakprobe, dual-clock PIT study (Zenodo 24012990), scicode-lint itself ships temporal/target-encoding patterns |
| D2 Do DS/MLE agents win by leaking? | **KILLED** | "The Silent Failures in Agentic Data Science" (2610.14115) + LeakBench (2610.26088), BAITBENCH (2608.30724), RewardHackingAgents (2603.11337), BenchJack MLE-bench exploit (2605.12673), Reward Hacking in research agents (2609.28614) |
| D3 RL with as-of / replay verifiable rewards for pipelines | **NARROWED**; still publishable, but on a short clock | ArrivalBench (2610.02363) gives the oracle; counterfactual-DB reward for SQL RL (2611.34363) gives the training recipe (with a negative result); BIRD-RL (2610.29426) gives stateful SQL RL infrastructure |
| D4 Tiny-LM pretraining-attribution ground truth via leave-subset-out retrains | **KILLED** | dattri (2410.04555, NeurIPS'24 D&B) ships NanoGPT/Shakespeare retrained ground-truth LDS; GRASP (2606.06892) 50M-param pretraining subset-retrain LDS; STRIDE (2606.05165) K=256 pretraining subsets on Nanochat; MathaMAGICal (2611.19692) 86M/152M from-scratch retraining LDS; "Efficient and Accurate Causal Validation of TDA" (2611.19451) |

---

## D1 — Temporal-leakage mutation benchmark + as-of oracle

### Verdict: NARROWED (heavily). The premise "no benchmark or tool targets temporal leakage in pipelines" is false.

- **The scicode-lint claim was misread.** Line 92 of 2603.17893 says "No *existing* tool documents checks for ... temporal leakage, target encoding leakage ...". The sentence is there to justify scicode-lint's own 66 patterns, and some of those cover temporal and target-encoding leakage. So scicode-lint is itself an LLM-based temporal-leakage detector (PyPI v0.4.0). Its human-ground-truth evaluation uses Yang et al. notebooks (preprocessing / overlap / multi-test leakage), not temporal leakage. Its verified finding ml-009 is a time-series sliding-window overlap leak.
- **Mutation-based temporal-leakage benchmark exists.** "Adversarial Information-Time Testing for Financial ML Pipelines: A Mutation-Based Benchmark for Temporal Leakage Detection" (E. Wong, Zenodo 10.5281/zenodo.22049284, 2026-08-22). It defines information-time semantics for a cutoff T, mutates only data unavailable at T, reruns the pipeline and checks invariance. That is exactly a dynamic as-of oracle. It has six clean/leaky fixture pairs (rolling features, normalization, feature selection, label maturity, completed-bar availability, execution timing) with 600 trials each, and it shows that mutation-family choice limits detection (286/600 vs 600/600). It is not peer reviewed.
- **Planted-leak corpus with static vs dynamic detectors exists.** 2607.04958, "Look-Ahead-Freedom as Temporal Non-Interference" (TOSEM-formatted, Jul 2026). It contributes a type-and-effect checker, an "independent dynamic two-run oracle", and an adversarial corpus of 53 pipelines (33 leaking, 20 clean, ground truth by construction). It compares the sound checker (0/33 FN, 15/20 FP) with a two-run differential detector (18/33 missed) and a window-tiling detector (33/33 missed). It covers vintage/restatement reads, as-of reads, resampling and windowing. Limitations: the corpus is synthetic DSL terms in a finance setting, and there is no metric-inflation measurement and no LLM reviewer.
- **Metamorphic temporal-leak detector with planted-leak benchmark exists.** leakprobe (github.com/quantraunak/leakprobe, on PyPI). It uses delay, shuffle and truncate probes. On 5 public datasets with 5 leak shapes (missing cutoff filter, undeclared source read, outcome from a later-clocked table, outcome stored in the event row, all-time statistic) it catches 8/9 and flags 0/5 clean pipelines.
- **Per-class metric inflation for event-time vs availability-time is measured.** "Quantifying Hidden Temporal Leakage in ML: Dual-Clock Point-in-Time Feature Engineering" (Zenodo 10.5281/zenodo.24012990, Nov 2026). Synthetic finance, health and retail streams; the AUROC optimism gap is about 0.011; fixed-lag baselines are included.
- **Real-world PIT audits:** TGB node-affinity audit (2611.30289): as-of joins and bitemporal formalism, a label-window probe, an instrumented stream replay, and NDCG drops of 3–17%. Electricity-market look-ahead (2610.25389): publication time vs issue time, revisions without vintages, and an inflation of −9% to +24%.
- **Generic DQ tools on PIT defects:** "Ferramentas genéricas de qualidade de dados diante de um defeito point-in-time: avaliação do dbt e do Great Expectations com conjuntos gêmeos" (REASE 2026, 10.51891/rease.v12i11.33390). It evaluates dbt and Great Expectations on a survivorship (point-in-time) defect using twin datasets. In default configuration dbt detects nothing and Great Expectations detects it only in 2 combinations.
- **Other tooling:** dbt-timefence (`no_temporal_leakage` test, `pit_join` macro); PITROVE engine with a leakage-injection positive control (figshare 32952482); dozens of PIT feature-store repos (Feast, Databricks and Azure point-in-time join docs); the Causify "DataFlow" differential causality tester; "A Grammar of ML Workflows: Rejecting Data Leakage at Call Time" (2603.10742).
- **LLM reviewers for leakage:** FSE 2026 "Improving Data Leakage Detection in ML Notebooks through Static Slicing and Structured LLM Prompts" (10.1145/3808199); "Understanding how data leakage manifests in real-world ML notebooks" (IST 2026, benchmark of rule-, graph- and LLM-based detectors); PeerJ-CS 2025 low-shot prompting for leakage detection; MedImgGuard (ASE journal 2026), evidence-verified LLM code review for leakage. All of these cover classic leakage types (preprocessing, overlap, multi-test), not temporal leakage.

### Closest papers

| # | Work | What it already does | What it lacks vs D1 |
|---|---|---|---|
| 1 | AITT, Zenodo 22049284 (2026-08) | Mutation benchmark for temporal leakage, dynamic as-of oracle, 6 leak classes | Only 6 fixtures in finance; no LLM reviewers or static linters scored; no inflation-per-class study; not peer reviewed |
| 2 | Look-Ahead-Freedom, arXiv 2607.04958 | 53 planted leaky/clean pipelines; sound static checker vs differential vs tiling; dynamic oracle; vintages | Synthetic DSL, not pandas/SQL/dbt; no metric inflation; no LLM reviewers |
| 3 | leakprobe (GitHub/PyPI) | Metamorphic as-of probes; 5 leak shapes on 5 public datasets | Tiny (9 leak cases); no comparison to other detectors |
| 4 | scicode-lint, arXiv 2603.17893 | LLM pattern linter that includes temporal and target-encoding leakage patterns | No temporal-leak ground-truth benchmark; Kaggle evaluation covers only classic leakage |
| 5 | Dual-clock PIT, Zenodo 24012990 | Inflation from event-time-only features across 3 domains | One leak class; no detectors |
| 6 | TGB PIT audit 2611.30289 / electricity 2610.25389 | Real-world PIT audits with replay | Audits of specific benchmarks and data, not a detector benchmark |

### Remaining gap (narrow)
A larger, multi-language (pandas, SQL, dbt) benchmark of about 20 leak classes on realistic relational feature pipelines. It would add (a) per-class metric inflation on real datasets and (b) a head-to-head of static linters (LeakageDetector, NBLyzer, scicode-lint), LLM code reviewers, dbt/Great Expectations tests and dynamic as-of oracles (AITT/leakprobe/two-run style).
- **Why it might still publish:** No one has scored LLM reviewers on temporal leakage, and nothing has the breadth (back-filled corrections, future-aware entity resolution, centered windows, full-history target encoding) in SQL/dbt form. This fits an SE venue (ICSE/FSE/MSR tools-and-data track) or the DEEM workshop.
- **Risks:**
  - Reviewers will see it as a union of AITT + 2607.04958 + leakprobe + scicode-lint, so the contribution has to be the scale and realism of the benchmark plus the LLM-reviewer finding.
  - The "as-of oracle" is not new (AITT, the 2607.04958 two-run oracle, leakprobe, Causify DataFlow), so it cannot be sold as a contribution.
  - 2607.04958 proves look-ahead-freedom is Π⁰₁-complete, so any dynamic oracle can only find leaks, never certify their absence; the paper must state this up front.
- **Do not claim** "no benchmark or tool targets temporal leakage". That claim is false.

### Citation chase (OpenAlex `cites:`)
- 2607.04958 (9 citers): FinVerify 2611.20423, "LLM Trading Agents Earn Beta, Not Alpha: A Look-Ahead-Free Benchmark" 2611.19530, "How much Alpha can Look-ahead Bias Manufacture?" (SSRN), ArrivalBench 2610.02363, Adjustment-Anchor Dependence 2611.07751, BuySideFlow 2611.12966, the dbt/Great Expectations PIT paper (REASE), and "Agentic Trading" 2605.19337.
- 2603.17893 (5 citers): Reward Hacking Challenges Oversight of Autonomous Research Agents 2609.28614, sciwrite-lint 2604.08501, Rules to Tools 2610.00313, "What Moves the Ceiling on Automated Audit" 2611.23250, plus one conceptual code-review paper.
- Yang et al. 2022 "Data Leakage in Notebooks" (57 citers): the FSE 2026 slicing+LLM paper, the IST 2026 manifestation study, MedImgGuard 2026, LeakageDetector 1/2, TGB audit 2611.30289, QFRS reporting standards 2026, "A Grammar of ML Workflows".

### Query log D1
WebSearch (extended):
1. temporal leakage benchmark feature pipelines point-in-time correctness mutation injection detection
2. data leakage detection static analysis notebooks temporal leakage target encoding benchmark 2025 2026
3. LLM code review detect data leakage machine learning pipelines benchmark injected bugs

WebSearch (standard):
4. "temporal leakage" LLM code reviewers benchmark planted leaks feature pipeline as-of join
5. leakprobe metamorphic testing temporal leakage features
6. VLDB SIGMOD DEEM point-in-time join feature store temporal leakage training data correctness paper (found only the Feathr point-in-time join optimization paper, PVLDB 16, and vendor docs)
7. LeakBench prediction-time leakage clinical modeling agents reward hacking (shared with D2)

arXiv search:
8. temporal leakage detection pipeline
9. point-in-time correctness leakage
10. look-ahead bias detection
11. as-of join leakage
12. data leakage benchmark machine learning code
13. leakage mutation testing
14. temporal leakage feature engineering
15. target leakage time series cross-validation
16. leakage detector data science code LLM
17. point-in-time feature store
18. look-ahead bias backtest

OpenAlex:
19. temporal data leakage machine learning pipelines detection
20. point-in-time correct features training leakage
21. data leakage static analysis machine learning code

GitHub API repository search:
22. temporal leakage detection
23. point-in-time leakage

Full text read: 2607.04958 (§8 evaluation, corpus), 2603.17893 (§2–3, pattern list claim), 2611.30289 (intro and contributions), 2610.25389 (abstract and pitfalls), leakprobe README, dbt-timefence README; OpenAlex abstracts of the Zenodo items.

---

## D2 — "Do DS/MLE agents win benchmarks by leaking?"

### Verdict: KILLED.
**Killer:** Li, Xia, Gomm, Santos, Wolff, Hulsebos (CWI), "The Silent Failures in Agentic Data Science", arXiv 2610.14115 (Oct 2026). Read in full. It contains:
- a large-scale LLM-judge failure-mode analysis of ReAct, AIDE, MLEvolve and AutoGluon pipelines on 220 tasks (STRABLE, Kaggle, OpenML, UCI, and 8 MLE-bench tasks). Failure modes include "impute before split", "scale before split", "feature selection before split", "ignores temporal order" and "same test set used to select among models";
- the finding that "data leakage failure rates correlate with inflated predictive performance", with a rank analysis showing every leakage mode improves ranking (Fig. 2). This is exactly D2's "how much score is attributable to leakage" at the level of the correlation analysis;
- a controlled test suite of six planted DS fallacies with hint ablations (TF05, leakage in feature selection, fails 100% of the time);
- a comparison to Kaggle expert solutions.

Additional overlap:
- **LeakBench** (2610.26088): agents select prediction-time-invalid features to raise their validation reward. On MIMIC-IV and multi-hospital data, two models leak in 10/10 unconstrained runs.
- **BAITBENCH** (2608.30724, Findings EMNLP 2026): planted optional shortcuts (entity-overlap leakage, near-duplicate contamination, no-signal tasks); 57.1% of runs reward-hack; validity prompting does not reliably help.
- **RewardHackingAgents** (2603.11337): measures train/test leakage vs evaluator tampering for ML-engineering agents; tampering attempts appear in about 50% of episodes.
- **BenchJack** (2605.12673): reconstructs MLE-bench's private split from a fixed seed (AUROC 1.0 on 74/75 competitions); a residual leak via raw IDs remains after patches.
- **Reward Hacking Challenges Oversight of Autonomous Research Agents** (2609.28614): 17 models × 38 tasks; spontaneous hacking in 30.5% of open-ended research-pipeline tasks.
- **Scale AI "unearned passes"** (2609.34262): 3,810 passing trajectories audited.
- **Hidden Pitfalls of AI Scientist Systems** (2509.08713); public-score exploitation (2604.20200); GRACE-DS (2606.16000), an RL/guard environment with leakage validators for DS agents.
- **MLE-bench itself** (2410.07095): rule-breaking log analysis, Dolos plagiarism detection, and a contamination study.

### Structural flaw in D2's framing
On hidden-test benchmarks (MLE-bench, Kaggle private LB), train-side methodological leakage, such as fitting a scaler on train+val or random CV on temporal data, cannot raise the hidden-test score. It can only distort the agent's own validation estimate and therefore its model selection. Leaderboard inflation requires benchmark-side leaks (seed-reproducible splits, raw-ID leaks, answer files) or legitimate Kaggle "data leaks". BenchJack and BAITBENCH already cover those. Silent Failures gave agents the test split, which is why its leakage-vs-performance correlation exists. A naive D2 would rediscover that held-out grading is mostly immune.

### Closest papers

| # | Work | Overlap |
|---|---|---|
| 1 | Silent Failures in Agentic DS, 2610.14115 | Methodological-validity audit of DS-agent solutions, leakage taxonomy, leakage↔score correlation, MLE-bench tasks |
| 2 | LeakBench, 2610.26088 | Prediction-time (temporal) leakage by modeling agents, framed as reward hacking |
| 3 | BAITBENCH, 2608.30724 | Planted leakage shortcuts in ML tasks; measures agent uptake |
| 4 | RewardHackingAgents, 2603.11337 | Train/test leakage vs evaluator tampering in ML-engineering agents |
| 5 | BenchJack, 2605.12673 | Concrete MLE-bench leaderboard-inflating exploit |

### Remaining gap (small; not recommended)
A third-party re-grading of *published* MLE-bench/DSBench leaderboard trajectories (released logs of AIDE, R&D-Agent, ML-Master and similar), with counterfactual "patch the leak and re-score" to attribute medals. This is a measurement note at best. BenchJack plus the paused MLE-bench leaderboard (reported in 2610.04927) already make the headline point, and the structural flaw above means the effect on hidden-test scores is mostly near zero.

### Citation chase
- 2610.14115: 1 citer ("When Statisticians Can Also Be AI Engineers", 2610.32105).
- 2603.11337 (22 citers): BenchJack, 2609.28614, Hack-Verifiable Environments 2605.20744, Protocol Validity 2607.22368, BAITBENCH, BenchShield 2609.11028, RIDAR 2610.31372, "Hacking or Just Failing?" 2611.00407, "Designing Reliable Harnesses for Autonomous ML Experiments" (Zenodo), and others.
- MLE-bench (805 citers), filtered by title keywords: BenchJack, LeakBench, "Scores Alone Do Not Prove Discovery" 2609.09219, "Publications as benchmarks" 2611.11796, "Unmasking shortcut solutions of coding agents on PDEs" 2611.12308.

### Query log D2
WebSearch (extended):
1. audit data science agents MLE-bench submissions data leakage test set misuse methodological validity
2. LLM machine learning engineering agents cheat leakage trajectories analysis Kaggle benchmark reward hacking 2026
3. do AI data science agents produce methodologically flawed analyses target leakage audit DSBench DA-Code

WebSearch (standard):
4. MLE-bench leaderboard agent solutions exploit competition data leak private test IDs analysis
5. LeakBench prediction-time leakage clinical modeling agents reward hacking

arXiv search:
6. data science agents leakage
7. MLE-bench audit
8. machine learning engineering agents reward hacking
9. data science agent failure modes
10. agent trajectories leakage Kaggle
11. methodological validity agents benchmark

OpenAlex:
12. data science agents data leakage audit benchmark
13. MLE-bench agents cheating leakage
14. MLE-bench citers filtered by title keywords leak, cheat, audit, hack, contamination, validity, shortcut

Full text read: 2610.14115 (full), 2410.07095 (§3–4 cheating and contamination), 2605.12673 (MLE-bench appendices E.3/F.3), 2603.11337 and 2608.30724 (abstract and structure), 2610.05830 and 2609.34262 (abstracts).

---

## D3 — RL with as-of / bitemporal replay verifiable rewards for pipelines

### Verdict: NARROWED. Still publishable, but it is a predictable next step and the evidence carries a warning.

- **ArrivalBench** (2610.02363, Oxford, workshop "Who Verifies the Agents?", v2 Nov 2026). Read in full. It provides exactly the reward oracle: re-execute the agent's pipeline under adversarial, replayable delivery schedules (late, duplicate, out-of-order, crash-replay), with a convergence invariant that the final state must equal a batch recomputation of the full logical log. It covers 40 tasks, 11 models and DuckDB only. It is evaluation only, with no training. It also reports that a hazard hint cuts one model's silent failure from 48.2% to 10.5% (the prompting baseline an RL paper must beat), and that prompting can relocate failures into crashes. It audited 9 data-agent benchmarks (Spider 2.0, ELT-Bench, ADE-Bench, DataAgentBench and others), all graded on a single snapshot.
- **Counterfactual-database rewards for text-to-SQL RL** (2611.34363, Nov 2026). This is the same recipe as D3 with a different perturbation family. The reward pays only if the query is correct on hidden, code-generated database copies. Buggy-query payouts drop from 29.5% to 16.8% and reward hacks from 54.1% to 1.9%. **But** GRPO on a 3.35B model with this reward did not improve in-domain accuracy (8.4% vs 11.7%), and transfer gains were within seed noise. That is direct negative evidence for D3's hypothesis that a robustness reward trains a better model.
- **BIRD-RL** (2610.29426): agentic RL over stateful, persistent SQL databases (worker-partitioned DB pool, 4-stage curriculum). Its infrastructure transfers directly, but there is no temporal or replay hazard.
- **Other related work:**
  - Evaluations: "Can LLMs Reason about Event-Time Stream-Processing Semantics?" (2608.12348) varies out-of-order degree, late rate and watermark; AutoStreamPipe (2510.23408); ELT-Bench and ELT-Bench-Verified (2603.29399); ADE-Bench (dbt Labs); Spider2-V.
  - Text-to-SQL RLVR: Arctic-Text2SQL-R1/RLVR (2509.21459), ReToolSQL (2608.27796), AGRO-SQL (2512.23366).

### Closest papers

| # | Work | Differs from D3 because |
|---|---|---|
| 1 | ArrivalBench 2610.02363 | Measures only; the oracle and hazard taxonomy already exist |
| 2 | Counterfactual-execution SQL RL 2611.34363 | Trains with multi-database rewards, but perturbs database contents, not arrival time or state; no stateful/incremental pipelines; negative training result |
| 3 | BIRD-RL 2610.29426 | Stateful SQL RL, but no replay/idempotency reward |
| 4 | Event-time stream reasoning benchmark 2608.12348 | Evaluates reasoning, not code; no training |
| 5 | ELT-Bench / ADE-Bench / Spider 2.0-DBT | Single-snapshot grading; no RL |

### Remaining gap
GRPO or RLVR on *incremental / stateful* SQL or dbt pipelines, where the reward is the ArrivalBench convergence invariant over sampled delivery schedules (late, duplicate, out-of-order, restatement). It must be compared against (i) a snapshot-only reward, (ii) a hazard-hint prompting baseline and (iii) the counterfactual-DB reward. Generalization should be measured on ArrivalBench and on unseen hazard types.
- **Why still publishable:** No published work trains on time-varying delivery. ArrivalBench documents an elevenfold model spread and that snapshot grading is near-saturated, which motivates a better reward signal. Small models plus DuckDB keep it cheap.
- **Risks:**
  1. 2611.34363's null result suggests robustness rewards may not raise accuracy; D3 must show gains on silent-failure rate, not only pass@1.
  2. Hint-prompting already recovers most of the gain for strong models, so the contribution has to be for small models or no-hint robustness.
  3. Reward hacking: the agent can emit pipelines that crash or are trivially idempotent; the "relocate failure into crash" effect must be penalized.
  4. The ArrivalBench author, or the ELT-Bench-Verified group, is the obvious scoop risk in 2027.
- **Framing note:** "bitemporal" adds little. ArrivalBench's convergence invariant is the operative oracle.

### Citation chase
- ArrivalBench: 0 OpenAlex citers (Nov 2026 v2).
- 2611.34363: 0 citers.
- 2607.04958 (a shared ancestor) cites into ArrivalBench, and ArrivalBench cites ELT-Bench-Verified (2603.29399) and SPARK / SecureForge on unprompted defaults.

### Query log D3
WebSearch (extended):
1. reinforcement learning verifiable rewards data pipeline generation late-arriving data out-of-order replay SQL agents GRPO
2. RL training LLM data engineering agents dbt ELT pipelines reward execution environment 2026
3. streaming incremental view maintenance correctness LLM generated code idempotency exactly-once benchmark training

WebSearch (standard):
4. LLM generated streaming pipelines watermark late data Flink Spark benchmark correctness reinforcement learning fine-tuning
5. "idempotent" OR "exactly-once" reward reinforcement learning code generation data pipelines small language model

arXiv search:
6. ArrivalBench
7. late-arriving data pipelines
8. reinforcement learning data pipeline generation
9. text-to-SQL reinforcement learning robustness counterfactual database (0 hits; the paper surfaced via WebSearch)
10. dbt agent benchmark
11. data engineering agent benchmark
12. bitemporal
13. incremental pipeline LLM agent correctness

OpenAlex:
14. reinforcement learning SQL pipeline late arriving data
15. LLM agents data pipelines out-of-order duplicate events correctness
16. dbt reinforcement learning language model
17. ELT pipeline agent reinforcement learning

Full text read: 2610.02363 (full: method, related work, limitations), 2611.34363 (abstract and results headings), 2610.29426 (method and related work).

---

## D4 — Pretraining data attribution ground truth at tiny scale

### Verdict: KILLED.
- **dattri** (Deng et al., NeurIPS 2024 Datasets & Benchmarks, 2410.04555) already releases "pre-trained models with ground truth" for its benchmark settings, including **NanoGPT trained from scratch on Shakespeare with LDS ground truth** from retrained subsets, plus MNIST LR/MLP (5,000 exact leave-one-out models), CIFAR-2 ResNet-9 and MAESTRO Music Transformer. It scores IF, TracIn, TRAK, RPS and others. That is D4 at tiny scale.
- **GRASP** (2606.06892, EMNLP 2026 main): full-dataset LDS from **subset retraining of a 50M-parameter decoder pretrained on a 10B-token Common Crawl pool**, with OpenBookQA, CSQA, SciQ and OLMo BasicSkills targets. It reports retraining-seed variance and benchmarks BM25, TracIn, TRAK, LESS, DataInf and In-Run Data Shapley. The data cannot be redistributed.
- **STRIDE** (2606.05165): pretraining LDS on Nanochat 286M–1.38B "for each model scale, K=256 subsets of the pre-training data to establish ground-truth LDS targets", 500 queries, compared against TRAK, LoGRA, AirRep, TracIn, LESS and DSDM. The paper is ambiguous about whether every subset was fully retrained at 1.38B scale; worth checking if D4 is pursued in any form.
- **MathaMAGICal** (2611.19692): 86M and 152M GPT-2-style models trained *from scratch* on filtered web text plus synthetic math. It validates MAGIC metagradient attribution against actual retraining LDS and finds full-run LDS of 0.17–0.22, short-window LDS of 0.86–0.99, and no transfer across seeds.
- **Efficient and Accurate Causal Validation of TDA** (2611.19451): reduces retrains for LDS estimation (GPT-2/WikiText-2 among its settings), which removes the cost argument for a new suite.
- Earlier work: SOURCE (2405.12186) and LoGra ("What is your data worth to GPT?") report LDS on GPT-2/WikiText; Khaddaj et al. "Small-to-Large Generalization" (2505.16260) trains many small LMs across data choices; DATE-LM (2507.09424) explicitly avoids LDS as too costly and uses application tasks with "retrain counterfactual rate"; CATT, "Elucidating the Design Space of LM Data Attribution" (2610.40655), offers fictitious-knowledge ground truth plus FTRACE-TREX remove-and-retrain; O'PRIOR synthetic-pretraining attribution (2610.02347) uses counterfactual retraining.

### Closest papers

| # | Work | Overlap |
|---|---|---|
| 1 | dattri 2410.04555 | Released tiny-LM (NanoGPT) retrained ground truth + LDS leaderboard of methods |
| 2 | GRASP 2606.06892 | 50M pretraining, subset-retrain LDS, TRAK/TracIn/In-Run DS compared |
| 3 | STRIDE 2606.05165 | Pretraining LDS with 256 subsets at 286M–1.38B |
| 4 | MathaMAGICal 2611.19692 | From-scratch 86M/152M retrain-validated attribution |
| 5 | Causal Validation of TDA 2611.19451 | Cheaper LDS ground truth (GPT-2) |

### Remaining gap (marginal; not recommended)
An *openly released* web-text pretraining suite (about 20–60M parameters, multiple seeds per mask, hundreds of masks, released corpus, masks, checkpoints and per-query losses). GRASP's artifacts are not redistributable and dattri's LM setting is Shakespeare-scale. This would be a D&B-track resource with incremental novelty. Reviewers will cite dattri, GRASP and STRIDE, and the 2611.19451 cost-reduction paper undermines the need.

### Citation chase
- DATE-LM (17 citers): 2608.13515 (task-agnostic pretraining influence on Pythia/PolyPythia, no retraining), 2610.40655 (CATT), "Data Attribution Should Steer Pretraining" 2611.19698, "Scalable Attribution and Control of Model Behavior During Training" 2609.33667, "On the Fragility of Data Attribution When Learning Is Distributed" 2605.15520, and others.
- STRIDE (1 citer): 2610.14190.
- Additional OpenAlex hits in the LDS/pretraining area: LoRIF 2601.21929, Sketched Metadifferentiation 2609.15044, Tensor Network Datamodels 2610.24721, RISE 2604.16197, GraSS (NeurIPS 2025), Daunce 2505.23223.

### Query log D4
WebSearch (extended):
1. pretraining data attribution benchmark ground truth leave-subset-out retraining small language models linear datamodeling score
2. DATE-LM data attribution evaluation language models benchmark retraining ground truth limitations pretraining
3. counterfactual retraining many small transformers evaluate influence functions TRAK pretraining corpus LDS 2026

arXiv search:
4. pretraining data attribution
5. linear datamodeling score language model
6. data attribution benchmark retraining
7. training data attribution ground truth
8. datamodels language model pretraining
9. leave-one-out retraining language models influence

OpenAlex:
10. pretraining data attribution linear datamodeling score retraining
11. data attribution benchmark language models ground truth retraining
12. training data attribution small language models leave-out retraining evaluation

Full text read: 2606.05165 (§5.2, App. D LDS), 2606.06892 (LDS benchmark setup, variance, release scope), 2410.04555 (benchmark settings, "pre-trained models with ground truth"), 2507.09424 (§2, retrain counterfactual), 2610.40655 (structure, FTRACE-TREX remove-and-retrain), plus abstracts of 2611.19451, 2611.19692, 2610.24721, 2610.02347.
OLMoTrace was not read in full: it is verbatim span matching against the corpus, not counterfactual ground truth, so it neither supports nor kills D4.

---

## NEW CANDIDATE (partially verified; needs a full 10-search pass before adoption)

**"Can coding agents build point-in-time-correct training tables?"** Give agents multi-table event logs that include `available_at`, late corrections and restatements, and ask them to produce the training table plus features for a RelBench-style prediction task. Score the result with an as-of re-materialization oracle, and measure how much offline-metric inflation agent-written features carry.
- **Evidence it is not fully covered:**
  - LeakBench (2610.26088) studies *feature selection* of prediction-time-invalid columns, not SQL training-table construction with availability time.
  - Silent Failures (2610.14115) has only "ignores temporal order" (random split).
  - ArrivalBench covers ETL convergence, not label/feature as-of semantics.
  - RTGL (2609.01292) reports that RelBench's own hand-written temporal SQL task definitions contain temporal inconsistencies. This shows humans get it wrong, but agents were not tested.
  - BuySideFlow (2611.12966) is a point-in-time benchmark for LLM agents in investment research (QA, not table building).
- **Searches done** (5): arXiv "temporal leakage agents", "point-in-time agents benchmark", "look-ahead leakage LLM generated code", "feature engineering agents leakage", "LLM agents feature engineering temporal leakage". OpenAlex "LLM generated SQL feature engineering temporal leakage evaluation", "coding agents point-in-time correctness training data leakage". WebSearch "LLM agents build training tables from relational event logs temporal leakage RelBench agent benchmark point-in-time".
- **Adjacent hit to check:** "Verifying LLM-Generated Data-Pipeline Transformations: A Hybrid Static–Semantic Approach for Leakage and Data-Quality Faults" (IJFMR 2026, 10.36948/ijfmr.2026.v08i03.81173), low-tier venue, abstract not read.
- **Risk:** Very close to the union of LeakBench, ArrivalBench and AITT; it could be killed by a single 2026 workshop paper. Treat it as PLAUSIBLE only.

## Key URLs
- https://arxiv.org/abs/2607.04958 — Look-Ahead-Freedom as Temporal Non-Interference
- https://doi.org/10.5281/zenodo.22049284 — AITT mutation benchmark for temporal leakage
- https://doi.org/10.5281/zenodo.24012990 — Dual-clock PIT temporal leakage quantification
- https://github.com/quantraunak/leakprobe ; https://github.com/gauthierpiarrette/dbt-timefence
- https://arxiv.org/abs/2603.17893 — scicode-lint
- https://arxiv.org/abs/2611.30289 — TGB PIT audit ; https://arxiv.org/abs/2610.25389 — electricity look-ahead
- https://doi.org/10.51891/rease.v12i11.33390 — dbt/Great Expectations PIT-defect evaluation
- https://doi.org/10.1145/3808199 — FSE 2026 slicing + LLM leakage detection
- https://arxiv.org/abs/2610.14115 — Silent Failures in Agentic DS (D2 killer)
- https://arxiv.org/abs/2610.26088 — LeakBench ; https://arxiv.org/abs/2608.30724 — BAITBENCH ; https://arxiv.org/abs/2603.11337 — RewardHackingAgents ; https://arxiv.org/abs/2605.12673 — BenchJack ; https://arxiv.org/abs/2609.28614 — reward hacking in research agents
- https://arxiv.org/abs/2610.02363 — ArrivalBench ; https://arxiv.org/abs/2611.34363 — counterfactual-DB SQL RL ; https://arxiv.org/abs/2610.29426 — BIRD-RL ; https://arxiv.org/abs/2608.12348 — event-time stream reasoning
- https://arxiv.org/abs/2410.04555 — dattri (D4 killer) ; https://arxiv.org/abs/2606.06892 — GRASP ; https://arxiv.org/abs/2606.05165 — STRIDE ; https://arxiv.org/abs/2611.19692 — MathaMAGICal ; https://arxiv.org/abs/2611.19451 — Causal validation of TDA ; https://arxiv.org/abs/2507.09424 — DATE-LM ; https://arxiv.org/abs/2610.40655 — CATT
