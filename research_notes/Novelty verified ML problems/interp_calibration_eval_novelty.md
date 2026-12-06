# Adversarial prior-art review: M1–M4 (interpretability, calibration, evaluation)

Review date: 2026-12-06. Reviewer stance: try to kill each idea.

How the search was run. WebFetch could not resolve arxiv.org or api.openalex.org in this session, so the arXiv and OpenAlex searches went through `curl`:
- arXiv: export.arxiv.org API (field-scoped `abs:`/`ti:`/`all:` queries, relevance sort).
- OpenAlex: `/works?search=` for searches, `filter=cites:` for citation chasing.
- Semantic Scholar: rate-limited (HTTP 429) after one call, so OpenAlex `cites:` was used for citations.
- Full texts: fetched from `arxiv.org/html/ID` and read in the relevant sections.

## Summary

| Idea | Verdict | Killer / closest |
|---|---|---|
| M1 Othello-GPT on real event streams | **NARROWED** (the sports-specific gap is real but small) | 2512.23722 (poker, synthetic, probes only); 2603.21546 (Atari world models, probes + interventions); "Do Transformers Learn to Count Cards?" (NeurIPS 2026, blackjack, probes + interventions); ICML 2026 MIMIC-IV EHR SAE + activation patching; 2602.07030 (real MLB "world model", no probing) |
| M2 Ordinal calibration error | **KILLED** as claimed; only a thin estimator gap remains | Threshold calibration (Gneiting & Ranjan; Gneiting & Resin 2023, 2108.03210); Resin–Yang–Gneiting 2026 §3.2 "linearly ordered, discrete outcomes" (2606.03245); isotonic CORP decomposition of mean CRPS/RPS for finite-support forecasts (2311.14122); Candille & Talagrand 2005 DRPS decomposition; ordinal HL / Lipsitz / Pulkstenis–Robinson GOF tests (Fagerland & Hosmer 2013/2016/2017); Edlinger et al. 2022 ordinal calibration; recalibration: CORDIAL 2609.29807, SQM 2611.00447, ORCU 2410.15658, UnicornNet 2612.05653 |
| M3 Simultaneous rank CIs / FDR for ML leaderboards | **KILLED** | Neuhof & Benjamini 2024 and 2607.16259; 2606.08679 (hierarchical rank intervals, TabArena/MMLU); 2609.32211 (anytime-valid rank confidence sequences); 2603.03336 (MRSW-style rank sets for LLMs); RankCert 2612.04061 (FDR-controlled leaderboard decisions); BenchAudit (SSRN, BH-FDR on MMLU/SWE-bench) |
| M4 TSFM in-context algorithm identification | **NARROWED, high risk** | 2602.01605 (ICML 2026 spotlight: attention as Nadaraya–Watson kernel regression + head ablations causally tied to parroting and seasonality bias); 2609.34316 (nine TSFMs, trend/frequency/AR "dynamical parameters", hidden-state causal interventions); 2603.10071 (SAE + 392 causal ablations on Chronos); 2505.11349 (context parroting = copy algorithm); 2602.18679 (transfer-operator algorithm in-context, toy transformer) |
| NEW: TSFM "Bayes gap" on their own synthetic priors | **Preliminarily ALIVE** (only 8 queries, needs a full pass) | Nothing found comparing Chronos/TiRex/TimesFM to exact GP/ARMA posterior predictives on KernelSynth-type data; the PFN line (Müller 2022; TempoPFN 2510.25502) uses the framing but not for production TSFMs |

---

## M1 — "Othello-GPT for real event streams"

### Verdict: NARROWED

The claim "no interpretability or world-model study exists on transformers trained on real stochastic event sequences" is **false** in its general form:
- Real EHR event streams: an ICML 2026 paper (MIMIC-IV) runs SAEs plus activation patching. 2605.04072 applies SAEs to INSPECT and MIMIC-IV.
- Real life-event sequences: life2vec (2306.03009) probes concept directions.
- Stochastic and partially observed games: 2512.23722 (poker) and NeurIPS 2026 "Do Transformers Learn to Count Cards?" (blackjack). Both train on simulated, not real, data.
- Probe-then-intervene recipe: done for learned world models in 2603.21546 (Atari).

What survives is a **sports-specific** claim: **no paper found trains a transformer on real sports play-by-play (StatsBomb, NBA PBP, MLB pitch-by-pitch) and runs probes plus causal edits of latent game state.** The sports sequence models exist but report only predictive accuracy:
- LEM / Large Events Model: 2402.06820, 2402.06815
- Foundation Model for Soccer: 2407.14558
- EventGPT/ScoutGPT: 2512.17266
- Neural Sabermetrics "world model": 2602.07030
- TabTransformer event representation: 2606.09327

### Remaining gap and risk

The defensible contribution is a world-model study on real, non-simulable, partially observed sports event data with a validated causal-edit test. Three things are needed:
1. Latent targets that are **not trivially tokenized**. StatsBomb events already carry timestamps, locations and possession team, and score is a deterministic count of goal tokens. Probing those is close to a tokenizer test. Better targets are win probability or expected threat, or state beyond the context window: the score when early goals are truncated, or fatigue/tempo.
2. Edits checked against an external reference model: an in-game win-probability model, or bookmaker odds.
3. Controls: shuffled sequences, and a counterfactual-consistency check (edit the score, then check that the shift in predicted shot rate matches empirical game-state effects).

Risks:
- Reviewers will call this "Othello in a new domain".
- The poker and blackjack papers already establish probing for stochastic, partially observed latent state.
- Publishable as a workshop paper or a sports-analytics venue paper (MIT SSAC, MLSA@ECML). A main-track ML paper needs a new methodological point, for example how to define coherent causal edits when the ground-truth simulator does not exist.

### Closest papers

| Paper | Data | Probes | Causal edits | Why it differs from M1 |
|---|---|---|---|---|
| Emergent World Beliefs (poker), arXiv 2512.23722 | Synthetic PHH (2M simulated hands) | Linear and MLP | No | Simulated, not real; no interventions |
| Do Transformers Learn to Count Cards? (NeurIPS 2026, neurips.cc/virtual/2026/164225) | Blackjack transcripts (simulated players) | Yes | Yes | Simulated card game |
| What Do World Models Learn in RL? arXiv 2603.21546 | Atari (simulator) | Linear and MLP | Yes (probe-direction shifts) | Simulator data; score is a pixel |
| Probing Clinical Concepts in an EHR FM via SAEs (ICML 2026); arXiv 2605.04072 | Real MIMIC-IV / INSPECT | SAE features | Activation patching | Clinical concepts, not latent world state or a coherent-edit test |
| Neural Sabermetrics with World Model, arXiv 2602.07030 | Real MLB pitch sequences (LLM continued pretraining) | No | No | Calls itself a "world model" only behaviourally |
| EventGPT/ScoutGPT, arXiv 2512.17266 | Real EPL events | No | Player-embedding swaps (input-level counterfactual) | No internal probing |
| life2vec, arXiv 2306.03009 | Real Danish registry life events | Concept directions | No | Not game state |

### Full texts read
2512.23722, 2602.07030, 2603.21546.

### Citation chase (OpenAlex/S2, 2025–2026 citers)
- 2512.23722 → 2610.08129 (LLM partner representations), 2605.11436 (Agent-BRACE). Neither is a real-data sports study.
- 2602.07030 → 0 citers.
- 2512.17266 → TacticGen 2604.18210 (generation, no interpretability).

### Query log (M1)
1. WS-ext: transformer trained on soccer event data world model probing interpretability latent game state
2. WS-ext: Othello-GPT style world model probing transformer trained on real-world event sequences (sports, EHR, poker)
3. WS-ext: linear probe win probability score possession internal representation sequence model basketball play-by-play
4. WS: probing electronic health record foundation model transformer internal representation patient state interpretability
5. WS: "large event model" football StatsBomb transformer probing representations
6. WS: emergent world model transformer stochastic partially observed sequences causal intervention probe 2026
7. WS: EventGPT player impact team action sequences GPT football counterfactual
8. WS: "does the model know the score" OR "world model" next-event prediction sports transformer mechanistic interpretability activation patching
9. WS: probing transformer trained on user clickstream or transaction sequences latent state world model interpretability
10. WS: transformer trained on baseball pitch sequences or tennis point sequences probe internal representation of count, score
11. WS: "Do Transformers Learn to Count Cards" blackjack probing residual stream
12. WS: world model probing transformer trained on real human game logs (Hanabi, bridge, StarCraft replays, Dota) linear probe causal intervention
13. WS: activation patching steering "foundation model" football OR soccer OR NBA event data latent representation of score possession 2026
14. arXiv: all:"world model" AND all:soccer
15. arXiv: all:probing AND all:soccer · all:probing AND all:football AND all:transformer · all:probe AND all:basketball
16. arXiv: all:"emergent world" AND all:stochastic · abs:"world model" AND abs:probe AND abs:poker
17. arXiv: abs:interpretability AND abs:"event sequence" AND abs:transformer · abs:"linear probe" AND abs:"game state"
18. arXiv: abs:Othello AND abs:"real-world" · abs:bridge AND abs:transformer AND abs:probing · abs:"user behavior" AND abs:probing AND abs:"world model"
19. arXiv: abs:"sparse autoencoder" AND (soccer|football|basketball) · abs:"world model" AND abs:"play-by-play" · abs:probing AND abs:"electronic health" AND abs:"activation patching" · abs:"large event model" · abs:emergent AND abs:"world model" AND abs:"real-world data" AND abs:probe
20. OpenAlex: probing world model transformer soccer event data · emergent world representation sports sequence model · interpretability large event model football · linear probe transformer play-by-play

---

## M2 — "Ordinal calibration error"

### Verdict: KILLED (as stated). A thin estimator gap remains (near-dead).

The claim "no ordinal-specific calibration error metric or estimator exists" is **false** on every component.

1. **Concept (cumulative-probability calibration).**
   - "Threshold calibration" asks that P(Y ≤ k | F(k)) = F(k) for every threshold. It was defined in the isotonic distributional regression paper (1909.03725) and developed in Gneiting & Resin 2023 (2108.03210), with population reliability diagrams.
   - Resin, Yang & Gneiting 2026, "Hierarchies of Calibration" (2606.03245), has a dedicated **§3.2 "The case of linearly ordered, discrete outcomes"**. It relates threshold, probabilistic and double-PIT calibration for ordinal outcomes.
2. **Decomposition.**
   - The RPS equals a sum of threshold-wise Brier scores, which is the discrete CRPS.
   - Candille & Talagrand (QJRMS 2005) decompose the discrete RPS into reliability and resolution.
   - Arnold, Walz, Ziegel & Gneiting (2311.14122) give isotonicity-based (CORP/IDR) MCB–DSC–UNC decompositions of the mean CRPS. Appendix D.1 covers forecast distributions with finite support, and they apply it to the ordinal Wine-quality outcome.
   - Foulley (2106.14345) decomposes scores for home/draw/away football forecasts.
3. **Finite-sample tests.**
   - Ordinal Hosmer–Lemeshow (Fagerland & Hosmer 2013, Stat Med; 2016, JSCS).
   - Lipsitz test (1996) and Pulkstenis–Robinson tests.
   - Stata `ologitgof` (Stata J 17(3) 2017); R `generalhoslem` and `gofcat`.
4. **Calibration assessment for ordinal risk models.** Edlinger, van Smeden, …, Van Calster (Stat Med 2022; 2104.09282) use calibration intercepts and slopes, flexible calibration plots and ECI across cumulative, adjacent-category, continuation-ratio and stereotype logit models.
5. **Recalibration that respects order.**
   - CORDIAL (2609.29807, Sep 2026): a Bayesian 5-parameter channel with a proof that it preserves first-order stochastic order, for LLM ordinal outputs.
   - Streaming Quantile Matching (2611.00447, Oct 2026): optimal-transport recalibration of ordinal LLM-judge scores.
   - ORCU (2410.15658): an ordinal-aware calibration loss.
   - UnicornNet (2612.05653, Dec 2026): unimodal output plus post-hoc σ-scaling.
   - Galdran (2309.08701) argues that ECE is the wrong metric for ordinal problems and recommends the RPS.

### Remaining gap

The ML papers above (ORCU, UnicornNet, CORDIAL) still **report** top-label, classwise or adaptive ECE. None of them adopts a cumulative or threshold calibration error. So the only open piece is an ML-facing **estimator paper**:
- a debiased, binning-free threshold-calibration error, e.g. the mean over k of an L2 isotonic or kernel estimate on P(Y ≤ k), with consistency and rates;
- a test with finite-sample validity;
- an empirical argument that it reorders models relative to classwise ECE.

Why this is weak:
- The statistics literature already holds the population quantity (threshold calibration), the decomposition (CORP on RPS) and GOF tests.
- Kernel calibration tests for general predictive distributions (Widmann et al. 2021, "Calibration tests beyond classification") also apply.
- A NeurIPS reviewer would call it "apply the CRPS/RPS CORP decomposition to ordinal classifiers".

Best case is a TMLR or benchmark-style note. **Do not pursue as a main contribution.**

### Closest papers

| Paper | What it covers | What it leaves |
|---|---|---|
| Resin, Yang, Gneiting 2026, arXiv 2606.03245 | Notion hierarchy incl. ordinal discrete outcomes | Estimators and tests for ML |
| Arnold et al., arXiv 2311.14122 (CORP CRPS decomposition) | MCB/DSC/UNC for finite-support forecasts (= RPS) | Not framed as an "ordinal ECE" for classifiers |
| Gneiting & Resin 2023, arXiv 2108.03210 | Threshold calibration, reliability diagrams, CORP | Real-valued focus |
| Edlinger et al. 2022, arXiv 2104.09282 | Calibration of ordinal risk models | Per-category curves, no cumulative ECE estimator theory |
| Fagerland & Hosmer 2013/2016/2017 | Ordinal GOF tests | Model-fit framing, not ML calibration error |
| CORDIAL, arXiv 2609.29807 | Order-preserving recalibration with few labels | Evaluates by NLL/ECE, not an ordinal calibration metric |
| ORCU, arXiv 2410.15658 | Ordinal-aware calibration loss | Uses SCE/ACE |
| Galdran 2309.08701 | Argues against ECE for ordinal; RPS | Proper score, not a calibration-error estimator |

### Full texts read
2410.15658, 2609.29807, 2612.05653, 2309.08701, 2311.14122, 2606.03245, 2611.00447.

### Citation chase (2025–2026 citers)
- 2410.15658 (ORCU) → UnicornNet 2612.05653, CORDIAL 2609.29807, Unimodality-Promoting Regularized Learning 2608.08359, plus applications. None defines an ordinal calibration-error estimator.
- 2309.08701 → "Aleatoric and Epistemic Uncertainty Measures for Ordinal Classification Through Binary Reduction" (Mach Learn 2025), Multi-Rater Calibrated Segmentation 2605.02437, ADABORD, plus applications.
- 2104.09282 → 31 citers, all applied or clinical; none is a new metric.

### Query log (M2)
1. WS-ext: calibration error metric for ordinal classification cumulative probabilities expected calibration error ordinal
2. WS-ext: ranked probability score decomposition reliability resolution uncertainty ordinal forecasts calibration CORP
3. WS-ext: calibrated ordinal regression deep learning unimodal calibration ordinal ECE recalibration method
4. WS: calibration of ordinal outcome risk prediction models proportional odds calibration plots Van Calster Edlinger
5. WS: goodness-of-fit test ordinal logistic regression Hosmer-Lemeshow Lipsitz Fagerland cumulative probabilities
6. WS: threshold calibration isotonic distributional regression ordinal outcomes reliability diagram Gneiting Resin conditional calibration
7. WS: "ordinal ECE" OR "ordinal expected calibration error" OR "cumulative calibration error" ordinal classifier
8. WS: calibration home draw away football forecasts ordinal reliability diagram cumulative probabilities bookmaker
9. WS: Candille Talagrand evaluation of probabilistic prediction systems for a scalar variable reliability ranked probability score decomposition
10. arXiv: abs:calibration AND abs:ordinal AND abs:"cumulative"
11. arXiv: ti:calibration AND ti:ordinal
12. arXiv: abs:"ranked probability score" AND abs:decomposition
13. arXiv: abs:"ranked probability score" AND abs:calibration AND abs:football
14. arXiv: abs:"calibration error" AND abs:ordinal
15. arXiv: abs:ordinal AND abs:calibration AND abs:Likert AND abs:"language model" · abs:"isotonic distributional regression" AND abs:ordinal · abs:"threshold calibration" AND abs:ordinal (all empty)

---

## M3 — "Simultaneous rank CIs / FDR for ML leaderboards"

### Verdict: KILLED

Every component is published, most of it in 2024–2026.

1. **Simultaneous rank CIs for ML models and leaderboards.**
   - Neuhof & Benjamini 2024 (rank CIs from pairwise tests with simultaneous FWER control).
   - Neuhof & Benjamini, "Quantifying Ranking Uncertainty in LLM Benchmarks" (2607.16259, ICML 2026 workshop, MMLU).
   - "Rank Intervals for Leaderboards: A Hierarchical Framework" (2606.08679; TabArena and PromptEval/MMLU; task-level rank CIs plus conformal leaderboard-level rank prediction intervals).
   - Foucart et al. 2025; Valdeira & Soares 2025 (cited in 2607.16259).
2. **MRSW-style rank inference for LLMs.** "Prompt-Dependent Ranking of LLMs with Uncertainty Quantification" (2603.03336) builds marginal and simultaneous rank confidence sets from simultaneous CIs on contextual-BTL utility differences, using Chatbot Arena-type data.
3. **Rank sets under adaptive or online evaluation.**
   - "Rank Confidence Sequences: Anytime-Valid Leaderboards" (2609.32211): simultaneous over models and time, any dependence across items.
   - "Anytime-Valid LLM Leaderboards via … e-Processes" (2609.32248).
4. **FDR.**
   - RankCert: "Certifying Close Comparisons in AI Leaderboards with FDR-Controlled Deployment Decisions" (2612.04061).
   - BenchAudit (SSRN 6905759): item-bootstrap null plus BH-FDR on MMLU and SWE-bench Verified.
5. **Saturated and small benchmarks.** "Coding Agents Have Converged: Why the SWE-bench Leaderboard Can No Longer Order Its Top Entries" (2609.17394). evalci (2607.04429) and evalstats (2609.35815) cover small-sample evaluation statistics.
6. **Prediction-powered rank sets.** Chatzi et al. 2024 (prediction-powered ranking of LLMs); 2611.13186 (adaptively collected human feedback); PRECISE 2601.18777.
7. **Arena BT bootstrap critiques.** Leaderboard Illusion 2504.20879; 2508.11847; 2605.15761.

### Remaining gap
None worth a paper. The obvious variants are all taken: anytime validity, hierarchical/conformal, contextual, FDR, prediction-powered, and the saturated SWE-bench case. A possible coverage audit of all of these methods on real leaderboards is a benchmark note at most.

### Closest papers

| Paper | What part of M3 it kills |
|---|---|
| 2607.16259 Neuhof & Benjamini (MMLU rank CIs) | Rank CIs on LLM benchmarks with FWER/simultaneous control |
| 2606.08679 Rank Intervals for Leaderboards | Simultaneous task-level rank CIs plus leaderboard-level intervals, coverage verified in simulation |
| 2603.03336 Prompt-dependent LLM ranking | MRSW-style marginal and simultaneous rank sets for LLMs |
| 2609.32211 Rank Confidence Sequences | Finite-sample simultaneous rank sets, anytime-valid |
| 2612.04061 RankCert | FDR-controlled leaderboard comparisons |

### Full texts read
2607.16259, 2606.08679, 2609.32211, 2603.03336 (abstracts, introductions and related work).

### Citation chase (2025–2026 citers)
- 2606.08679 → RankCert 2612.04061; Conformal ordering 2610.40340; 2609.37873; 2609.32248; 2609.32211; SWE-bench convergence 2609.17394; fail-closed certification 2606.24996.
- 2603.03336 → 2611.13186; 2610.38015; 2609.32248; 2609.32211; 2609.19599 (human-anchored inference for ranking new models); 2606.08679; 2605.29395 (low-rank task-specific LLM ranking with uncertainty).

### Query log (M3)
1. WS-ext: simultaneous confidence sets for ranks LLM leaderboard Mogstad Romano Shaikh Wilhelm benchmark
2. WS-ext: ranking inference large language models Chatbot Arena confidence intervals ranks Bradley-Terry uncertainty quantification
3. WS-ext: false discovery rate multiple comparisons machine learning benchmark leaderboard statistical significance model rankings
4. arXiv: abs:rank AND abs:confidence AND abs:leaderboard
5. arXiv: abs:ranking AND abs:uncertainty AND abs:"large language models" AND abs:"confidence sets"
6. arXiv: abs:"false discovery rate" AND abs:leaderboard
7. arXiv: abs:"prediction-powered" AND abs:ranking
8. arXiv: abs:saturated AND abs:benchmark AND abs:"confidence intervals"
9. arXiv: abs:"small benchmarks" AND abs:"error bars" (empty)
10. arXiv: au:Neuhof AND au:Benjamini
11. OpenAlex: confidence intervals for ranks machine learning models benchmark
12. OpenAlex: rank uncertainty leaderboard large language models

---

## M4 — "TSFM in-context algorithm identification"

### Verdict: NARROWED (high risk)

The premise "TSFM interpretability is only at the probing stage; no causal algorithm identification exists" is **false**.

- **Universal Redundancies in TSFMs** (Bao, Vattikuti, Lai, Gilpin; 2602.01605; ICML 2026 spotlight)
  - Frames attention heads as **Nadaraya–Watson kernel regressors**: sharp heads act as small-bandwidth kernels.
  - Uses ablations and direct logit attribution.
  - **Causally identifies the heads that implement context parroting and seasonality bias**; removing one sharp head breaks parroting.
  - This is algorithm identification (kernel smoothing / copying) with causal evidence on Chronos, TimesFM-2.5 and others.
- **Dynamical Parameters** (2609.34316, Sep 2026)
  - Nine frozen TSFMs; trend slope, oscillation frequency and AR dependence across 13 generating laws.
  - Measures probe accessibility versus forecast response.
  - Uses **direct hidden-state interventions ("causal geometry")**, with classical estimators as the reference response.
- **Dissecting Chronos** (2603.10071): SAEs plus 392 causal single-feature ablations, with a depth hierarchy that includes change-detection features.
- **Context parroting** (2505.11349, ICLR 2026): behavioural algorithm identification. TSFMs copy matching context motifs, linked to induction heads.
- **Transformers for dynamical systems learn transfer operators in-context** (2602.18679): the in-context algorithm is delay embedding plus transfer operator. Small transformer, not a production TSFM.
- Probing and steering:
  - 2511.15324 (internal semantics, linear recoverability of AR(1), trend, level shift);
  - 2409.12915 (steering Chronos and MOMENT between periodic and trend concepts);
  - "What Does an Observability FM Know?" 2610.05577;
  - TSFM-Lens (zenodo 2026, comparative mechanistic interpretability).

### Remaining gap

Untaken: a **hypothesis-testing study that discriminates between competing in-context algorithms** on stochastic, non-chaotic processes with known Bayes-optimal predictors. The candidate algorithms are:
- (a) Bayesian model averaging, i.e. the posterior predictive over the pretraining prior;
- (b) a fixed-bandwidth kernel smoother;
- (c) parroting;
- (d) STL/ETS-like decomposition.

The test design:
- Choose processes where the candidates make **diverging** predictions, e.g. ARMA with ambiguous order, GP mixtures with competing kernels, ETS with regime ambiguity.
- Combine behavioural matching with interchange interventions or causal abstraction: patch the "seasonal component" representation between series and test whether the forecast changes as the decomposition hypothesis predicts.

This differs from Dynamical Parameters, which tests single-parameter response, and from Universal Redundancies, which identifies heads for failure modes and does not adjudicate the full algorithm.

Risks:
- Universal Redundancies already owns the "kernel regression" story.
- Dynamical Parameters already owns "hidden-state intervention versus classical reference".
- A reviewer will say "incremental over 2602.01605 + 2609.34316" unless the BMA-versus-kernel adjudication is decisive.
- Mixed architectures (Chronos-2 encoder, TiRex xLSTM, TimesFM decoder) complicate any single "algorithm" claim.

### Closest papers

| Paper | Probing | Causal | Algorithm claim | Difference from M4 |
|---|---|---|---|---|
| 2602.01605 Universal Redundancies | DLA | Layer and head ablations | Kernel regression; parroting heads | No BMA/decomposition adjudication; failure-mode focus |
| 2609.34316 Dynamical Parameters | Yes | Hidden-state interventions | Accessibility vs. response gap | No algorithm identification; parameter-wise |
| 2603.10071 Dissecting Chronos | SAE | 392 ablations | Change-detection reliance | Chronos-T5 only; feature-level |
| 2505.11349 Context parroting | Behavioural | No | Copying / induction-like | Chaotic systems; behavioural only |
| 2602.18679 Transfer operators in-context | Yes | Yes (toy) | Delay embedding + transfer operator | 2-layer toy, deterministic dynamics |
| 2511.15324 Internal semantics | Linear probes | No | None | Probing only |

### Full texts read
2602.01605, 2609.34316, 2603.10071 (plus abstracts of 2511.15324, 2409.12915, 2602.18679, 2606.19560, 2610.40188).

### Citation chase (2025–2026 citers)
- 2602.01605 → 2609.34316 (Dynamical Parameters); 2602.18679 (transfer operators); 2610.19552 (recurrent depth for in-context dynamics); 2610.01831 (decomposing group attention in-context); 2602.02239 (semantic alignment); 2609.13956 Tabby; SSRN 7239524.
- 2603.10071 → 2609.34316; 2605.05151 ("Superposition Is Not Necessary: MI analysis of transformers for TS forecasting"); 2611.03420 (temporal island SAEs); 2610.12240.
- 2511.15324 → 2610.05577; 2609.39445; 2602.01605; 2609.34316.

### Query log (M4)
1. WS-ext: mechanistic interpretability time series foundation model in-context algorithm Chronos TimesFM activation patching
2. WS-ext: what algorithm do time series foundation models implement in context seasonal decomposition kernel smoothing Bayesian model averaging probing
3. WS-ext: sparse autoencoder or circuit analysis Moirai TiRex Chronos-2 internal representations trend seasonality steering
4. WS: context parroting time series foundation models copying induction heads chaotic systems zero-shot forecasting mechanism
5. WS: time series foundation model attention heads mechanism how forecasts are computed interpretability 2026 Chronos-2 TimesFM 2.5 circuits
6. WS: transformers implement Kalman filter or ARMA estimation in-context time series mechanistic evidence pretrained forecasting model
7. WS: are time series foundation models Bayes-optimal forecasters synthetic ARMA known generating process posterior predictive comparison Chronos TimesFM
8. WS: "time series foundation models" implicitly perform exponential smoothing OR "seasonal-trend decomposition" in-context analysis of forecasts behavior equivalence classical methods
9. arXiv: abs:"time series foundation model" AND abs:interpretability
10. arXiv: abs:"time series foundation models" AND abs:mechanistic
11. arXiv: abs:"time series foundation model" AND (activation patching | causal intervention)
12. arXiv: abs:"time series foundation model" AND abs:in-context AND abs:mechanism
13. arXiv: abs:Chronos AND abs:"sparse autoencoder" · abs:TimesFM AND abs:"attention heads" · TS FM probing seasonality · TS FM Bayesian in-context implicit · forecasting transformer in-context kernel regression
14. OpenAlex: mechanistic interpretability time series foundation model · in-context learning algorithm time series foundation model

---

## NEW CANDIDATE — "Bayes gap of TSFMs on their own pretraining priors"

**Question.** Chronos samples about 10% of its pretraining data from KernelSynth (GP kernel compositions), and TiRex about a third from an extended KernelSynth. On fresh draws from those exact priors (and from ARMA/ETS priors with conjugate or tractable posteriors), how far are TSFM predictive distributions from the **exact posterior predictive**? The gap would be measured as:
- CRPS regret against Bayes;
- KL divergence to the posterior predictive;
- PIT calibration relative to Bayes.

**Why it matters.** It gives a clean, operational test of the "TSFMs = amortized Bayesian inference" framing used by the PFN line, and a reference point for M4-style algorithm identification:
- if the model matches Bayes, look for BMA-like internals;
- if it does not, characterise the systematic deviations (parroting, single-frequency bias).

**Status: preliminarily ALIVE.** This rests on only 8 queries; it needs a full 10+ query pass before use.
- No paper found compares production TSFMs to exact GP/ARMA posteriors.
- TempoPFN (2510.25502) and TimePFN use the Bayesian framing for their own synthetic-prior models.
- 2610.40188 proves Bayes optimality for a stylised axial-attention predictor, which is theory, not an evaluation.
- Müller et al. 2022 (PFNs) compared PFN outputs to exact GP posteriors, but not for production TSFMs.
- Check before committing: the Chronos, Chronos-2 and TiRex technical-report appendices; the GIFT-Eval synthetic splits; "Beyond Accuracy: Are TSFMs Well-Calibrated?" (2510.16060), which compares against ARIMA, not Bayes.

**Queries run.**
1. WS: time series foundation model compared to Gaussian process posterior predictive Bayes-optimal KernelSynth in-context Bayesian inference evaluation
2. WS: Chronos TiRex forecasts versus exact Gaussian process posterior on synthetic GP data distance to Bayes posterior calibration gap
3. WS: are time series foundation models Bayes-optimal forecasters synthetic ARMA… (M4 query 7)
4. arXiv: abs:"foundation model" AND abs:"time series" AND abs:"Bayes-optimal"
5. arXiv: TS FM posterior predictive Gaussian process
6. arXiv: prior-fitted time series Bayesian forecasting
7. arXiv: abs:KernelSynth AND abs:posterior; approximate Bayesian inference AND time series foundation; TS FM Bayesian GP in-context (all empty)
8. OpenAlex: time series foundation models Bayes optimal posterior predictive Gaussian process synthetic

**Risk.** It is close to an evaluation note. To be publishable it needs a mechanistic or theoretical follow-through: where in the network the Bayes gap arises, or a scaling law of the gap against context length and model size.
