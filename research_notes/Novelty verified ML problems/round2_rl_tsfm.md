# Round 2: second adversarial prior-art review of S3 (RL update capacity vs p_base) and S4 (TSFM Bayes gap)

Date: 2026-12-06. Reviewer stance: try to kill both ideas. The first reviewer judged both "ALIVE (narrow)" after about 8 queries each. See `rl_reasoning_novelty.md` (NEW candidate) and `interp_calibration_eval_novelty.md` (NEW candidate).

Method:
- arXiv export API (relevance and date-sorted), arXiv HTML full texts fetched with curl, OpenAlex (search and `cites:` filters), Semantic Scholar citation lists, and WebSearch.
- neurips.cc and proceedings.mlr.press are blocked in this sandbox, so the two Donoway et al. papers were read through their OpenAlex abstracts and the arXiv companion paper (2601.04728, full text).

## Summary

| Idea | Verdict | Confidence that no prior work does the exact version | Main new threats the first pass missed |
|---|---|---|---|
| S3: minimal update capacity to reproduce RL's held-out gain as a function of exact p_base | **NARROWED** (substantially; the core hypothesis is now qualitatively anticipated) | medium | 2609.34344 (capacity ordering full > LoRA > steering appears as the teacher–student gap grows); Donoway et al. *Bits That Count* (ICML 2026) + 2601.04728 (elicitation vs teaching have distinct capacity thresholds, about 0.01–0.1 vs 1+ bits per parameter, which predict when LoRA < full fine-tuning; SFT only); Donoway et al. NeurIPS 2025 *Quantifying Elicitation of Latent Capabilities* (minimal number of random parameters as an elicitation measure); 2611.26627 (steering recovers 97.7% even on prompts the base model rarely solves, which is counter-evidence); 2611.26084 (from-scratch models with exact prior; the RL take-off threshold is already characterized) |
| S4: TSFMs vs the exact Bayes posterior predictive on their own synthetic priors | **NARROWED** (moderately; the specific version remains) | medium | Chronos paper §5.7 (Chronos vs the ground-truth AR model on AR(1)–AR(4)); 2609.22820 (frozen Chronos-2/TimesFM/Moirai/TTM/Time-MoE scored by distance to an analytic oracle conditional mean on known-DGP stress tests); 2609.09586 (closed-form conditional forecast distributions for KernelSynth and the TempoPFN generators, used as pretraining targets); 2610.31869 (production TSFMs vs a Bayes-optimal closed-form reference line); 2609.34316 (nine TSFMs vs posterior-mean "Bayes ceiling" references); 2606.01999 (context length as Bayesian process identification); GRAIN 2612.05032 (pretraining as empirical-Bayes risk under the corpus prior) |

Neither idea was killed outright: no paper found does the exact experiment. Both are now clearly "the specific version of something adjacent work already shows", which makes them moderate-novelty submissions at best.

---

## S3: capacity of the RL update vs exact base probability

### Verdict: NARROWED (medium confidence that the exact version is undone)

### What is already published

1. **The capacity-vs-gap ordering is already shown for RL-derived updates.** *Learning to Steer, Steering to See* (2609.34344; full text read):
   - Their "Effective Manifold Capacity" property says that one input-invariant vector per layer recovers more than 85% of the RL gain, and that "this compressibility has clear limits. The first arises from the teacher–student distribution gap: when the two distributions are close, a single-vector intervention suffices, whereas a widening gap requires more flexible parameterizations."
   - Fig. 2(d) shows full-parameter, LoRA and steering perform comparably at a small gap, with the ordering full > LoRA > steering at a large gap. They explain it by "required corrections become more input-dependent as the gap widens."
   - The gap is varied by teacher type (RL vs non-RL teachers, off-policy distillation), not by p_base. The setting is pretrained LLMs (DeepSeek-R1-Distill, Qwen3), not from-scratch models.
   - S3's qualitative prediction ("steering suffices in sharpening; input-dependent capacity is needed in creation") is the same claim with a different gap variable.
2. **Elicitation vs teaching capacity thresholds are already measured, but for SFT.** Donoway, Joren, DeWeese, Perez, Schulman, Roger, Leike, *Bits That Count: Quantifying and Predicting Capabilities of Language Models* (ICML 2026, PMLR v306; abstract via OpenAlex W7238620735):
   - "elicitation and teaching exhibit distinct EDL signatures … elicitation requires orders of magnitude less information than teaching … These capacity limits … robustly predict when parameter-efficient fine-tuning methods (e.g., LoRA) will underperform full fine-tuning."
   - The companion theory paper 2601.04728 (full text read) gives the thresholds: "parameter capacity threshold differs systematically between elicitation (~0.01–0.1 bits/parameter) and teaching (~1+ bits/parameter)." It states the limitation: "our analysis focuses on supervised fine-tuning. Extensions to reinforcement learning … require additional development."
   - This is the strongest threat. "Update capacity as a signature of creation vs elicitation" is a published idea. Only the RL version and the exact-p_base axis remain.
3. **Donoway et al., NeurIPS 2025, *Quantifying Elicitation of Latent Capabilities in Language Models*** (OpenAlex W7196967280; NeurIPS page blocked here; summary via WebSearch):
   - It recasts elicitation as information-constrained fine-tuning and gives "upper bounds on the minimal number of parameters needed to achieve specific task performances."
   - Training 10–100 random parameters recovers up to 50% of the gap; this is offered as a way to tell elicitation from teaching.
   - The minimal-capacity ladder exists, but for SFT.
4. **Counter-evidence (the "creation needs capacity" hypothesis may fail).** *RL Post-Training in Diffusion Transformers Is Activation Steering* (2611.26627; full text checked): "The recovery also holds on prompts that the base model rarely solves". On prompts the base model fails in 3 of 4 seeds (14.9% success at the held-out seed), GenEval steering recovers 97.7% of the gain. Of the prompt–seed pairs the base model fails and RL solves, steering solves 91.4% (GenEval) and 75.3% (OCR). A reviewer will cite this as "steering suffices even where base success is low". The rebuttal: 15% is not creation (p ≫ 1/N).
5. **The "creation boundary" in from-scratch models with exact priors is already characterized behaviorally.** *RL Can Only Reinforce What It Sees Succeed* (2611.26084; full text checked):
   - Small GPTs (1.3M–85M parameters) are trained from scratch on games by a Bayesian player, so the prior is exact.
   - RL take-off is predicted by the expected number of groups containing a success (about 35 for even odds) across 910 runs.
   - It has no capacity or LoRA/steering analysis. But it pre-empts the "sharp transition at p_base ≈ 1/N" framing, and implies that below the boundary RL often does not learn at all, so there may be no gain to reproduce.
6. **RL-specific capacity results that a reviewer will cite:**
   - TinyLoRA (2602.04118; full text read): 13 parameters reach 91% on GSM8K. The paper's info-theoretic argument (RL carries k·H(R) bits per prompt) predicts low capacity regardless of p_base.
   - Thinking Machines "LoRA Without Regret": rank-1 is enough for RL, O(1) bits per episode.
   - 2512.23165 (ICML 2026): Rank-1 and VeRA "severely bottleneck" RLVR, and ranks 16–32 beat rank 1.
   - 2601.06677: r = 8 "consistently fail[s]" while r = 256 unlocks RL gains in small models, and the outcome depends on initialization.
   - 2611.10866: deleting <0.05% of weights matches full fine-tuning under RLVR.
   - 2509.06608: per-layer steering vectors trained with RL.
   - 2609.18587: bias-only TTRL.
   - 2605.16362: when rank-1 steering is cheap, with a "concept granularity" measure.
   - 2602.15829: task complexity, meaning the shortest program conditioned on the pretrained model.
   - 2603.12228 / 2611.01262: neural thickets.
   - 2607.21612: procedural SFT updates have effective rank 761–1026, so LoRA fails.
7. **The conceptual framing is taken.** 2605.08368 ("accessible support": reweighting within the support is elicitation, changing the support is creation; updates close to the base model mostly reweight). 2612.00364 (GRPO's gains sit where the base model is uncertain, and the skill is "often already in the base model").

### Closest papers
| Paper | Does | Does not (the remaining gap for S3) |
|---|---|---|
| 2609.34344 trainable steering vectors | capacity ordering vs teacher–student gap; steering ≥85% of RL gain | gap is not p_base; distillation of RL teachers rather than RL itself; pretrained LLMs; no creation regime |
| Bits That Count (ICML 2026) + 2601.04728 | elicitation vs teaching capacity thresholds in bits per parameter; predicts LoRA < full FT | SFT only (RL explicitly left open); no exact p_base; not from scratch |
| 2611.26627 diffusion RL = steering | steering recovers most of RL's gain, including on prompts the base model rarely solves | images; p_base ~15%, not ≪ 1/N; no capacity ladder vs p_base |
| 2611.26084 RL sees success | from scratch, exact prior, RL threshold count | no capacity or adapter analysis |
| 2602.04118 TinyLoRA | k-parameter ladder for RL | pretrained LLM math; not conditioned on p_base |

### What precisely remains
An RL capacity ladder (steering → TinyLoRA-k → LoRA-r → full) measured against **exact p_base on held-out compositions in from-scratch models**. The test is whether the minimal capacity jumps where p_base crosses the RL discovery boundary (as 2611.26084 locates it). In effect, it is the RL analogue of *Bits That Count*, using exact probability instead of EDL.

### How a reviewer would attack
- (a) "Donoway et al. already showed that teaching needs far more capacity than elicitation, and 2609.34344 showed that capacity grows with the gap. This is the RL replication on toy models."
- (b) Selection problem: below the creation boundary, RL often does not learn at all (2611.26084, 2608.24949). The capacity measurement is therefore conditional on RL succeeding, and the successful creation-regime cases may be those where cross-prompt generalization made p_base effectively larger during training.
- (c) Confound: in tiny models, full fine-tuning is itself small, and LoRA rank is tied to width.
- (d) 2611.26627 counter-evidence: steering works even when the base model rarely succeeds.

To survive, the work should:
- report bits per parameter (EDL-style) alongside parameter counts, to connect to Donoway et al.;
- use matched-difficulty controls;
- explicitly test whether the transition sits at the p_base·N_groups ≈ constant boundary of 2611.26084.

### Query log (S3)
- WebSearch (extended): "minimal update capacity needed to reproduce RL gains steering vector vs LoRA rank vs full fine-tuning depends on base model probability of correct answer"
- WebSearch (extended): "LoRA rank required for reinforcement learning depends on task novelty: low-rank suffices when base model already can solve, high rank needed for new capability"
- WebSearch: "RL updates low capacity: what parameter budget does reinforcement learning need when base model probability of success is near zero (creation vs sharpening)"
- WebSearch: "\"steering\" recovers RL gains on easy problems but not hard problems where base model accuracy is low"
- WebSearch: "small transformer pretrained from scratch synthetic tasks then RL fine-tuning LoRA versus full fine-tuning held-out compositions"
- WebSearch: "intrinsic dimension of RL fine-tuning depends on how far target behavior is from base model distribution"
- WebSearch: "activation steering cannot create new capability: steering only works when base model has latent ability; fine-tuning needed for novel skill, controlled experiment"
- WebSearch: "\"rank\" OR \"parameter count\" needed for RLVR scales with problem difficulty base pass rate zero hard subset LoRA capacity bottleneck 2026"
- WebSearch: "minimum description length of fine-tuning update as measure of new knowledge versus elicitation language model"
- WebSearch: "Donoway \"Bits That Count\" excess description length elicitation teaching experiments LoRA full fine-tuning synthetic"
- WebSearch: "\"held-out compositions\" OR \"compositional generalization\" reinforcement learning steering vector LoRA rank sweep \"exact\" probability synthetic task transformer"
- WebSearch: "phase transition in adapter capacity required as function of base model success probability RL fine-tuning elicitation regime vs learning regime"
- arXiv API, relevance-sorted:
  - abs:"steering vector" AND abs:"reinforcement learning" AND abs:reasoning
  - abs:LoRA AND abs:rank AND abs:"reinforcement learning" AND abs:"base model" AND abs:capability
  - abs:"intrinsic dimension" AND abs:"reinforcement learning" AND abs:"language model" (0 results)
  - abs:"parameter-efficient" AND abs:RLVR AND abs:capacity
  - abs:"low-rank" AND abs:RLVR AND abs:new AND abs:capabilit* (0 results)
  - abs:minimal AND abs:update AND abs:"reinforcement learning" AND abs:steering
  - abs:elicitation AND abs:teaching AND abs:parameters
  - abs:"excess description length"
  - abs:"randomly chosen parameters" AND abs:elicitation
- arXiv API, date-sorted (newest): abs:"reinforcement learning" AND (LoRA OR steering) AND capacity; abs:RLVR AND ("steering vector" OR "rank-1" OR TinyLoRA)
- OpenAlex: title searches for "Quantifying Elicitation of Latent Capabilities" and "Bits That Count"
- Citation chase:
  - S2 citers of 2602.04118 TinyLoRA (26); 2505.18706 bias-only steering (23); 2609.34344 (2); 2609.15064 (2); 2601.04728 EDL (3)
  - OpenAlex citers of W7196967280 Quantifying Elicitation (12) and W7238620735 Bits That Count (1)
  - Scanned items: 2612.00364, 2602.15829, 2607.14506, 2603.12228, 2611.01262, 2609.34599, 2611.10866, 2605.16362, 2611.17784, 2609.32792, 2611.40372, 2611.30672, 2610.21376
- Full or partial texts read: 2609.34344 (intro, §2, theory appendix, related work); 2602.04118 (related work, §3); 2505.18706; 2509.06608; 2611.26627; 2611.26084; 2601.04728

---

## S4: TSFMs vs the exact Bayes posterior predictive on their own synthetic priors

### Verdict: NARROWED (medium confidence that the exact version is undone)

### What is already published
1. **Chronos itself ran a ground-truth-model comparison** (2403.07815 §5.7 "Autoregressive processes", full text read). It generated AR(1)–AR(4) series and compared Chronos-T5-Base forecasts against "(a) the ground truth AR model that was used to generate the time series; (b) an AR model with the correct order fitted …; (c) AutoARIMA" (Figs. 14 and 21). It reports MSE: AR models win on AR(1)/(2), and Chronos is on par with the fitted AR at AR(3)/(4). Also, for i.i.d. N(100, 10) series "the predicted 80% interval coincides with the ground truth 80% interval."
   - This is a qualitative oracle check, not a posterior over the prior: point MSE, a few series, and no context-length sweep or KernelSynth.
   - A reviewer will still say "the Chronos authors already compared against the true DGP".
   - The Chronos-2 (2510.15821, 2610.41956), TiRex (2505.23719), TimesFM (2310.10688), Moirai (2402.02592) and Toto (2505.14766) reports were scanned in full. None compares against an exact posterior or an oracle on synthetic data.
2. **Oracle-distance benchmarks for frozen TSFMs on known DGPs.** *Beyond Average Error through Oracle-Informed Stress Tests* (2609.22820; full text checked):
   - It decomposes MSE into environmental risk and "forecast–oracle distance" using "an origin-conditioned predictive oracle" with "analytic evaluator-conditioned means".
   - It covers 24 forecasters, including frozen Chronos-2, TimesFM, Moirai, TTM and Time-MoE (Table 14), with an evaluator-only oracle row.
   - Differences from S4: the oracle knows the DGP parameters and regime (it is not the Bayes posterior under the model's prior); the loss is squared only; the DGPs are stress mechanisms, not the models' pretraining generators.
3. **Closed-form conditional forecast distributions for the production pretraining generators already exist.** *Distillation of Synthetic Data for TSFMs* (2609.09586; full text checked):
   - Table 3 lists which TSFM pretraining generators are closed-form, including KernelSynth GP (Gaussian conditional with GP mean and variance), regime-switching OU, and linear SDEs (Kalman). "Rows one to five are the TempoPFN generators, which subsume KernelSynth and ForecastPFN."
   - It uses them as Rao-Blackwellized training targets for Toto-2 architectures trained from scratch (4M–2.5B) on GP data, and reports held-out CRPS.
   - The conditional is given the known kernel. It is not a posterior over kernel compositions and hyperparameters, and production checkpoints are not evaluated against it.
   - The machinery S4 needs is published. Only the evaluation question is new.
4. **Production TSFMs against Bayes-optimal closed-form references on preregistered synthetic grids.** *Forecasting Associations, Not Interventions* (2610.31869; full text checked) audits Chronos-2, TiRex-2, TabPFN-TS and TimesFM-2.5 against "a Bayes-optimal observational predictor" and an in-context least-squares reference line, and replays "the model's own pretraining prior". The template is the same; the question (causal/interventional) differs.
5. **Posterior-mean "Bayes ceiling" references across nine TSFMs.** *Dynamical Parameters* (2609.34316; full text checked) normalizes probe accessibility by E[z | x_{1:T}, law, nuisance] and forecast response by a law-conditioned reference response across nine frozen TSFMs and 13 laws. Its target is parameter accessibility and the response to parameter changes, not the gap between the predictive distribution and the posterior predictive.
6. **Context length as Bayesian process identification.** *Why Do Time Series Models Need Long Context Windows?* (2606.01999; full text checked) writes the optimal forecast as a posterior average over processes ("generative process identification"). It proves W > P is needed for the minimum attainable error, shows that multi-domain-trained GRUs need longer windows, and probes Moirai2/TimerXL on real data. It never measures production TSFMs against the exact posterior on synthetic data. This pre-empts S4's "context-length" storyline conceptually.
7. **The framing of TSFMs as amortized Bayes under the pretraining prior is standard:**
   - TempoPFN 2510.25502 (App. A.1);
   - Timestral 2610.37585 §2.1 ("the network amortises posterior inference … approximates the ppd"), which also lists the synthetic shares (TimesFM 20% ARMA-type; Chronos 10% KernelSynth; TiRex about 1/3; Toto-2 57.5%);
   - GRAIN 2612.05032 ("pretraining as empirical Bayes-risk minimisation under a corpus-induced task prior"; "price of generality" = excess risk vs a target-domain rule);
   - Fit2Mix 2612.04974.
   The PFN literature already validates PFNs against exact or MCMC GP posteriors (Müller et al. 2022; theory in 2605.26713).
8. **Calibration and synthetic controls that a reviewer will cite:**
   - 2510.16060: TSFMs on IID noise and AR(1) with α = 0.9, scored for calibration only;
   - 2501.00889: noisy periodic series vs FFT and AR;
   - 2611.03592 and 2609.25788: TSFM calibration;
   - FinStressTS 2606.03184: CRPS under known DGPs, but without TSFMs;
   - JointFM 2603.20266: recovering oracle joint distributions from unseen synthetic SDEs, for its own model.

### Closest papers
| Paper | Does | Does not (the remaining gap for S4) |
|---|---|---|
| 2609.22820 oracle stress tests | frozen TSFMs vs an analytic oracle conditional mean on known DGPs | oracle knows the parameters (not a Bayes posterior); MSE only; not the models' own priors; no context-length curve |
| 2609.09586 SDD | closed-form conditional distributions for KernelSynth/TempoPFN generators | used for training, not to evaluate production TSFMs; known-kernel conditional, not a posterior over the prior |
| Chronos §5.7 | Chronos vs the ground-truth AR model (MSE) | qualitative; a handful of AR series; no posterior or prior; no KernelSynth |
| 2610.31869 causal audit | production TSFMs vs a Bayes-optimal closed-form reference | interventional queries, not the posterior predictive |
| 2606.01999 GPI | Bayesian-averaging view of context length; toy GRUs | no exact-posterior evaluation of production TSFMs |

### What precisely remains
Take fresh draws from the generators the models were actually pretrained on: KernelSynth (Chronos, Chronos-Bolt), TiRex's extended KernelSynth, TimesFM's ARMA/trend/seasonal generator, and TempoPFN generators (Toto-2, TempoPFN).
- Compute the exact or near-exact Bayes posterior predictive by marginalizing over the generator's discrete kernel compositions and hyperparameters (finite kernel bank → mixture weighted by marginal likelihood; conjugate ARMA/ETS).
- Report a distributional gap (KL / CRPS excess / quantile-coverage gap) against context length, decomposed into "kernel or process identification" error and "conditional" error.
- No paper found does this.

### How a reviewer would attack
- (a) **Prior misspecification.** A production model's prior is the full training mixture (90% real data for Chronos). The posterior under the KernelSynth sub-prior alone is therefore not its Bayes target, especially at short context, so any "Bayes gap" is confounded.
  - Remedy: include models whose prior is fully synthetic and known: Chronos-T5-Synth (trained only on KernelSynth, per the Chronos appendix), TempoPFN, and Timestral's synthetic-only stage. Or compute the posterior under the mixture prior, treating real data as an extra component.
- (b) "This is the standard PFN-vs-exact-GP sanity check (Müller 2022) applied to production checkpoints, with 2609.09586 already providing the formulas": an incremental-novelty attack.
- (c) "2609.22820 and Chronos §5.7 already measure TSFM distance to the true DGP's forecast."
- (d) Tokenization and scaling (mean scaling, quantization) make exact KL ill-defined; CRPS or quantile gaps are needed.

The defensible pitch is "the Bayes gap decomposed by context length and by process-identification vs conditional error, on the models' own priors". It needs remedy (a).

### Query log (S4)
- WebSearch (extended): "are time series foundation models Bayes optimal? Chronos TimesFM forecasts compared to exact Gaussian process posterior predictive on synthetic GP data"
- WebSearch (extended): "time series foundation model in-context learning approximates Bayesian posterior predictive, evaluation against oracle forecaster with known data-generating process"
- WebSearch (extended): "Chronos KernelSynth synthetic Gaussian process data evaluate forecast versus true GP posterior"
- WebSearch: "TSFM synthetic benchmark known ground truth predictive distribution Bayes-optimal reference CRPS gap Chronos TimesFM Moirai ARMA"
- WebSearch: "\"posterior predictive\" \"Chronos\" OR \"TimesFM\" OR \"Moirai\" \"Gaussian process\" regression comparison in-context uncertainty calibration synthetic"
- WebSearch: "do time series foundation models perform Bayesian model averaging? evaluation on autoregressive processes with known parameters, comparison to Kalman filter optimal forecast"
- WebSearch: "\"Chronos\" \"Gaussian process\" posterior mean variance comparison \"context length\" lengthscale in-context regression foundation model evaluation 2026"
- WebSearch: "time series foundation models \"exact posterior\" OR \"Bayes posterior\" OR \"Bayes risk\" synthetic prior evaluation excess risk TiRex TimesFM"
- WebSearch: "how close are pretrained forecasting foundation models to the optimal forecaster? excess CRPS relative to true conditional distribution simulated series"
- WebSearch: "prior-fitted network approximation of exact Gaussian process posterior predictive comparison hyperparameter marginalization time series PFN evaluation"
- WebSearch: "pretrained time series foundation model zero-shot on Gaussian process sample paths vs GP regression with true kernel benchmark Chronos Moirai TimesFM Lag-Llama"
- WebSearch: "\"amortized Bayesian inference\" time series foundation models deviation from posterior predictive context length sample efficiency synthetic GP ARMA study"
- WebSearch: "evaluating Chronos and TimesFM on in-distribution synthetic data from their own pretraining generators (KernelSynth, ARMA) versus optimal predictor"
- arXiv API, relevance-sorted (several returned 0 results):
  - "foundation model" + "time series" + "Gaussian process" + posterior (0)
  - Chronos + "Gaussian process" + posterior (0)
  - "time series foundation" + Bayes + optimal
  - "time series foundation" + oracle
  - "time series foundation" + "known data-generating" (0)
  - "time series foundation" + ARIMA + synthetic + true (0)
  - "in-context" + "time series" + "Bayesian inference" + transformer (0)
  - KernelSynth
  - TiRex + synthetic
  - "prior-data fitted" + "time series" + "Gaussian process"
  - Chronos + Kalman
  - "foundation model" + forecast + "Bayes-optimal"
  - "time series" + "foundation model" + "Gaussian process" + kernel
  - "in-context" + "Gaussian process" + "posterior predictive" + transformer
  - amortized + "time series" + foundation + Bayesian
  - TimesFM + synthetic + "ground truth"
  - Chronos + synthetic + ARMA (0)
  - "time series foundation" + prior + posterior (0)
- arXiv API, date-sorted (newest): "time series foundation" + (Bayesian OR posterior); "time series foundation" + synthetic + oracle
- OpenAlex: citers of Chronos (W4392781393, 2123 citers) filtered to 2025–2026 with keyword searches: posterior predictive, Bayes-optimal, Bayes optimal, Gaussian process posterior, oracle forecast, KernelSynth, Bayesian inference, known data-generating. Titles were deduplicated and screened. This surfaced 2609.22820, 2606.27711 (Simulacrum: decision-theoretic pretraining; its own estimators vs MLE/AICc) and 2612.05032.
- Semantic Scholar citers: TempoPFN 2510.25502 (23; surfaced 2609.09586 and 2603.20266); 2602.01605 (7); 2609.34316 (0); 2610.31869 (0).
- Full texts scanned: Chronos 2403.07815; Chronos-2 2510.15821 and 2610.41956; TiRex 2505.23719; TimesFM 2310.10688; Moirai 2402.02592; Toto 2505.14766; TempoPFN 2510.25502; Timestral 2610.37585; 2610.31869; 2609.34316; 2609.22820; 2609.09586; 2606.01999; 2510.16060 (synthetic-control section)
