# Small models can still settle big questions

The open ML problems that a strong solo researcher with one GPU, a CPU or a modest API budget can realistically publish in 2027 share one shape. Each is a big question that well-resourced groups have answered only at scale or only on average, and that a small, controlled study with ground truth, or with a careful look at the tail cases, can settle. Five problems lead the ranking. **First**, test the newer probabilistic AI weather models on record-breaking extremes. The authors who showed that numerical models beat GraphCast-era AI on records left this question open themselves. **Second** is your favourite project, reframed: do small LMs trained continually on a real monthly stream *overwrite*, *go stale on*, *blend* or correctly *date* facts that change? **Third**, does RL with verifiable rewards create skills or only elicit them? Test it on synthetic tasks where the skill is provably absent from the base model. **Fourth**, stress-test causal foundation models (Do-PFN, CausalPFN, CausalFM) outside their training priors; no head-to-head benchmark of the three was found. **Fifth**, check whether trained transformers length-generalize near the computable bound proved at ICML 2026 for the positive C-RASP fragment. The realistic deadlines between December 2026 and September 2027 are:

| Venue | Deadline | Status |
|---|---|---|
| ICLR 2027 workshops | about Feb 1, 2027 | suggested date; each workshop sets its own |
| UAI 2027 | about Feb 12, 2027 | third-party projection |
| COLM 2027 | about Mar 31, 2027 | third-party estimate |
| NeurIPS 2027 main track and Evaluations & Datasets track | about May 2027 | inferred from past cycles |
| TMLR | rolling | judges evidence, not novelty |

ICML 2027 (full paper Jan 22) is realistic only for work that is already mostly finished. For your favourite project, the honest novelty audit is this. Evaluating on month *t* before training on it already exists in implicit form (TiC-LM's loss matrix, "Mind the Gap"). EvolvingQA already shows that changed facts are harder than new ones. Date prefixes date back to TempLAMA. The publishable gap is narrower and sharper. It has three parts: a per-fact outcome taxonomy for changed facts; tying update failure to how often the *old* value appeared in Pythia's public pretraining data; and testing whether a date-conditioned fast/slow memory turns overwrites into dated knowledge. Pilot it at an ICLR 2027 workshop and submit the full paper to COLM 2027. One caveat applies throughout. The researchers could not reach arxiv.org, aclanthology.org or several venue sites, so most 2026 claims rest on search snippets. arXiv IDs of the form 26xx.xxxxx are unverified, and several deadlines are projections. A verification list closes the report.

An earlier report in this conversation ranked 28 measurement-centred problems, with a temporal-leakage mutation benchmark first. Its framing around fit to the StatsNuke codebase has been dropped. This report covers different ground (continual LMs, reasoning, causal ML and decision-focused learning, small-scale LM science, science domains) and points to the earlier ranks only where they overlap.

## Twenty-six problems ranked by novelty, size, tractability and odds

Each problem gets a score from 1 to 5 on four axes, and the four scores are multiplied (maximum 625):

| Axis | What a 5 means | What a 2 or 3 means |
|---|---|---|
| **Novelty (N)** | No found work addresses the precise gap | 3: the gap is real but adjacent work is dense; 2: a replication or ablation of known results |
| **Bigness (B)** | Many researchers would change what they believe if it resolved | |
| **Solo tractability (T)** | A minimum viable result in two to three weeks on one GPU or CPU, a paper in about three months | 3: needs several GPU-weeks or difficult engineering |
| **Publication likelihood (P)** | A venue that fits the paper, a reviewer community that values this kind of result, and low risk of being scooped | |

Ties are broken by bigness, as you asked: favour big questions. The scores are judgment calls built on the evidence below. Ranks 1–5 form a stable tier; ranks 6–17 are a second tier whose order could shift by a few places.

| Rank | Problem | Area | N·B·T·P | Score | Compute | Best-fit venue (deadline) |
|---|---|---|---|---|---|---|
| 1 | Probabilistic AI weather models on record-breaking extremes, plus tail recalibration | Science | 4·5·4·4 | 320 | CPU + storage; 1 GPU if forecasts must be generated | ICLR 2027 workshop (~Feb 1) → NeurIPS 2027 E&D (~May) or GRL (rolling) |
| 2 | Overwrite, stale, blend or date: changed facts in a monthly-streamed Pythia (your favourite) | Continual LMs | 4·5·4·4 | 320 | 1 GPU, ~300–500 A100-h | ICLR 2027 workshop pilot → COLM 2027 (~Mar 31, est.) |
| 3 | Does RLVR create or only elicit? Synthetic tasks with provably absent compositions | Reasoning / RL | 4·5·4·4 | 320 | 1 GPU, 1–3 weeks | NeurIPS 2027 main (~May) |
| 4 | Out-of-prior stress test and debiasing of causal PFNs | Causal ML | 4·4·5·4 | 320 | Inference on 1 GPU + CPU | UAI 2027 (~Feb 12, projected) or NeurIPS 2027 E&D |
| 5 | Empirical length-generalization onset vs the positive-C-RASP bound | Reasoning theory | 5·4·5·3 | 300 | ≤10M-param models, hours per sweep | NeurIPS 2027 (~May); COLT open problem (~late May) |
| 6 | Leave-subset-out ground-truth benchmark for pretraining data attribution at ≤60M | Small-LM science | 4·4·4·4 | 256 | Hundreds of tiny retrains, 1 GPU | NeurIPS 2027 E&D (~May) |
| 7 | Faithfulness of research-level formal statements (Erdős/OEIS) plus a cheap loophole finder | AI for math | 4·4·4·4 | 256 | $200–1,000 API + 1 GPU | NeurIPS 2027 E&D (~May); MATH-AI workshop (~Aug) |
| 8 | Predicting when decision-focused learning beats two-stage training | DFL | 4·3·5·4 | 240 | CPU + MILP solver | TMLR (rolling); UAI 2027 (~Feb 12) |
| 9 | Run-to-run reliability and minimum repeats for agent leaderboards | Agents | 3·4·5·4 | 240 | CPU on public traces + small API | TMLR; NeurIPS 2027 E&D |
| 10 | Turning-point recalibration of FluSight ensembles | Science | 3·4·5·4 | 240 | Laptop | Int. J. Forecasting / PLOS Comp Bio (rolling) |
| 11 | Leakage audit of time-series foundation models on real-time macro vintages | Science | 3·4·5·4 | 240 | CPU / 1 GPU inference | IJF (rolling); NeurIPS 2027 TS workshop (~Aug) |
| 12 | Compute-matched BPE vs BLT vs H-Net, and how the optimal compression ratio scales | Small-LM science | 4·4·3·4 | 192 | 1 GPU, several weeks | COLM 2027 (~Mar 31) or NeurIPS 2027 |
| 13 | Plasticity loss on a temporal (not multilingual) stream | Continual LMs | 4·4·4·3 | 192 | 1 GPU | CoLLAs 2027 (date unknown); TMLR |
| 14 | Decisive factorial test of the spurious-reward debate | RL | 3·4·4·4 | 192 | 1 GPU, days per sweep | COLM 2027; TMLR / MLRC 2027 |
| 15 | Validity audits of the 2026 "still-open" agent benchmarks | Agents | 3·4·4·4 | 192 | $200–2,000 API | NeurIPS 2027 E&D |
| 16 | Likelihood debiasing to undo inverse scaling of protein LMs | Science | 4·4·4·3 | 192 | 1 GPU | MLSB/GEM workshops; Bioinformatics |
| 17 | Calibrated novelty claims: retrieval agents on the Erdős prior-art record | AI for math | 4·4·4·3 | 192 | API | NeurIPS 2027 E&D; ACL/EMNLP |
| 18 | Accumulate vs strong collapse in one small-LM testbed | Small-LM science | 3·5·4·3 | 180 | 1–2 GPU-weeks | NeurIPS 2027; TMLR |
| 19 | Prequential code length as the continual-LM metric (stand-alone) | Continual LMs | 3·4·5·3 | 180 | 1 GPU | Best merged into rank 2 |
| 20 | When can *any* selector beat a constant treatment effect? | Causal ML | 4·3·5·3 | 180 | CPU | UAI 2027; TMLR |
| 21 | Data ordering under BabyLM's new epoch cap | Small-LM science | 2·3·5·5 | 150 | 1 GPU, GPU-hours per run | BabyLM 2027 (~summer, inferred) |
| 22 | Reconciling "Muon speedup shrinks" with "speedup persists under correct transfer" | Small-LM science | 3·4·3·4 | 144 | 1–3 GPU-weeks | NeurIPS 2027; TMLR |
| 23 | Procedural / agentic memory benchmark | Agents | 4·4·3·3 | 144 | 1 GPU + small API | NeurIPS 2027 E&D |
| 24 | Ablating the self-written emulator in ARC-AGI-3 agents | Reasoning | 4·4·3·3 | 144 | 1 large GPU or API | ARC Prize 2027 paper track (Q4 2027, inferred) |
| 25 | Geospatial FM vs UNet protocol-sensitivity study | Science | 3·3·4·4 | 144 | 1 GPU, weeks | CVPR EarthVision; NeurIPS E&D |
| 26 | Block diffusion vs autoregression under data repetition at ≤350M | Small-LM science | 3·5·3·3 | 135 | ~1 A100-week | NeurIPS 2027 |

Several popular directions are deliberately absent. ARC-AGI-2 is effectively solved in the compute-limited Kaggle track. A secondary source reports **about 91% for the Grand Prize winner and four teams above 85%** ([DEV Community, secondary](https://dev.to/paullovelace/arc-prize-2026-four-teams-just-cleared-85-on-arc-agi-2-and-the-grand-prize-is-finally-won-4eff)). Open-prover state-of-the-art claims are out of reach: Goedel-Architect reports **99.2% pass@1 on miniF2F-test and 88.8% on PutnamBench with natural-language guidance** ([arXiv 2606.06468](https://arxiv.org/html/2606.06468), snippet). Single-cell foundation-model critiques are crowding fast after Nature Methods and Genome Biology papers showed simple baselines winning ([Nature Methods 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12328236/)). The headline question "does continual updating match retraining?" is now owned at scale by TiC-LM and DatedGPT.

## Continual learning measures forgetting but never asks whether models date facts

Three large pieces of infrastructure exist, and none of them asks how individual facts change:

- **TiC-LM** (ACL 2025) releases 114 monthly Common Crawl steps from May 2013 to July 2024. It shows that autoregressive meta-schedules plus fixed-ratio replay match retraining from scratch with **2.6× less compute** ([arXiv 2504.02107](https://arxiv.org/html/2504.02107v2)).
- **DatedGPT** (NeurIPS 2026) trains **twelve 1.3B models from scratch with strict annual cutoffs** from 2013 to 2024 ([arXiv 2603.11838](https://arxiv.org/abs/2603.11838)).
- **Sparse memory finetuning** (Meta, Oct 2025) updates only the memory-layer slots that a batch activates most. On a TriviaQA fact stream it cut NaturalQuestions forgetting from **89% under full finetuning and 71% under LoRA to 11%** ([arXiv 2510.15103](https://arxiv.org/abs/2510.15103v1)).

Your favourite project (rank 2) sits where these meet. It gets the full treatment in its own section below. Two related problems are worth knowing because they can serve as fallbacks or second papers.

### Rank 13 — Plasticity loss on a temporal stream

**Why it matters and what's missing.** A June 2026 study found that GPT-style models from **5M to 314M non-embedding parameters lose plasticity**. The onset follows a sublinear scaling law in model size, so scale delays the problem without solving it. The symptoms were dormant MLP units, collapsed attention heads and growing weight norms ([arXiv 2606.24752](https://arxiv.org/abs/2606.24752)). The setup was a multilingual stream measured by a Vietnamese probe, and commentary notes it does not establish which mitigations work ([AI Weekly](https://aiweekly.co/alerts/plasticity-loss-in-llms-scales-sublinearly-paper-finds)). Natural temporal drift is gentler and more realistic than a language switch. Nobody has asked whether it triggers the same pathology.

**Build.** Stream 60 months of dated text through Pythia 70M–410M. Track dormant units, attention entropy and weight norms. Test shrink-and-perturb and partial resets, and measure plasticity as each month's loss before training on it.

**Compute.** One GPU.

**Metric.** When plasticity loss begins, as a function of model size, and how much each reset method recovers.

**Kill-risk.** The 2606.24752 authors extending their own work. A null result (no plasticity loss under mild drift) is still publishable at TMLR.

**Venue.** CoLLAs 2027, whose 2026 edition had an Apr 15 deadline and invited work "from simple models to LLMs" ([CoLLAs 2026 CFP](https://groups.google.com/g/continualai/c/uOOz1D9uE6c)); the 2027 dates were not found. This problem also folds naturally into rank 2 as a diagnostic.

### Rank 19 — Prequential code length as the continual-LM metric

**Why it matters and what's missing.** A prequential code scores a learner by its total loss when it predicts each item from the data before it. Deep nets compress far better under this code than under variational codes ([Blier & Ollivier, arXiv 1802.07044](https://arxiv.org/pdf/1802.07044)). Yogatama et al. proposed online code length to measure how fast LMs adapt ([arXiv 1901.11373](https://arxiv.org/pdf/1901.11373)). No paper was found that reports the cumulative prequential code length as the headline metric for continual LM pretraining on a real dated stream. The closest is a NeurIPS 2026 paper, "A Latent-Timescale Perspective on Continual Learning in Language Models". It analyses continual learning under the prequential objective, models latent factors that change at different timescales, and finds that **disrupting long-range structure in training text shortens learned memory timescales** ([NeurIPS 2026](https://neurips.cc/virtual/2026/164421); abstract only, no arXiv version found).

**Assessment.** On its own this is a reframing rather than a discovery, so publication odds are modest. As the evaluation spine of rank 2 it costs nothing extra and gives reviewers one scalar that combines plasticity, forward transfer and fit.

## Reasoning and AI for math: theory closed the worst case and benchmarks saturated, so the open questions now concern meaning

### Rank 3 — Does RL with verifiable rewards create skills, or only sharpen ones the model already has?

**Why it is big and open.** This may be the central scientific question about reasoning models, and the 2025–26 evidence points both ways:

- **Against creation.** Yue et al. (NeurIPS 2025) found that RLVR models beat base models at small k, but **base models reach higher pass@k at large k** ([arXiv 2504.13837](https://arxiv.org/pdf/2504.13837v2)). "New Skills or Sharper Primitives?" argues that apparent new skills are optimised existing primitives ([arXiv 2602.08281](https://arxiv.org/pdf/2602.08281), snippet).
- **For creation.** A 2026 analysis reports that dense but accurate rewards can teach new behaviours ([arXiv 2608.24949](https://arxiv.org/html/2608.24949v1), snippet).
- **Confounded evidence.** The natural-language evidence is contaminated. Qwen2.5-Math-7B completes the last 40% of MATH-500 problems from the first 60% with **54.6% exact match** ([arXiv 2507.10532](https://arxiv.org/html/2507.10532v2)).

**The precise gap.** No controlled test was found in which the target skill is provably absent from the base model's support.

**Build.** Pretrain 10–100M transformers on a synthetic distribution of primitives, such as the state-tracking and arithmetic tasks from the length-generalization literature, and hold out specific compositions. Measure the base model's probability mass on held-out compositions by exact enumeration, then apply GRPO with outcome rewards. Add a dense per-step reward arm to test the 2608.24949 claim directly.

**A design trap to avoid.** If the base model assigns exactly zero probability to the correct answer, outcome-only RL gets no gradient, and "RL cannot create" holds by construction. The interesting regime is compositions whose probability is tiny but non-zero, or compositions reachable through primitives the model already has.

**Compute.** One GPU for 1–3 weeks.

**Metric.** Exact pass@k curves as k grows without bound, and the fraction of held-out compositions that enter the support.

**Kill-risk.** High. Many RL-for-reasoning groups work here, and the unread 2602.08281 and 2608.24949 papers may already use synthetic setups. Read both before starting.

**Venue.** NeurIPS 2027 main track (about May, inferred), with an ICLR 2027 workshop pilot (about Feb 1).

### Rank 5 — How far is real length generalization from the computable bound?

**Why it is big and open.** Yang, Bergsträßer, Zetzsche, Chiang and Lin (ICML 2026) proved that **no computable length-generalization bound exists for C-RASP with two layers, and therefore none for transformers**. They also gave a computable bound for the positive fragment of C-RASP and showed that fragment is equivalent to fixed-precision transformers ([arXiv 2603.02238](https://arxiv.org/abs/2603.02238); [PMLR](https://proceedings.mlr.press/v306/yang26c.html)). The result builds on the definition by Chen, Ma and Li: a computable upper bound on the minimum training length that guarantees length generalization ([PMLR v267](https://proceedings.mlr.press/v267/chen25ar.html)). The worst-case question is closed. Whether trained models reach generalization near the bound, or far above it, is untested.

**Build.** Choose 10–20 counting and majority tasks inside the positive fragment and a matched set outside it. Sweep the maximum training length to find the smallest N that gives at least 99% accuracy on longer inputs, then compare with the computed bound. Contrast this with the RASP-L conjecture: Zhou et al. propose that transformers length-generalize when the task has a short RASP-L program ([arXiv 2310.16028](https://arxiv.org/abs/2310.16028), background, not re-checked). Measure which property predicts generalization better: program length or fragment membership.

**Natural second paper.** Looped transformers. A 2026 survey separates generalization to more reasoning steps from generalization to unseen recurrence depth ([arXiv 2611.35712](https://arxiv.org/pdf/2611.35712), snippet). PAR reports that step-wise final-answer supervision hurts compositional generalization ([arXiv 2610.27628](https://arxiv.org/pdf/2610.27628), snippet). No shared benchmark crosses training length, loop count and positional encoding.

**Compute.** Models of 10M parameters or fewer, hours per sweep.

**Metric.** The ratio of empirical to theoretical onset length, and the AUROC of each predictor.

**Kill-risk.** The Chiang/Lin group is the obvious scooper. A practical risk is that the bound is computable in principle but astronomically loose. Even then, "the bound is vacuous by a factor of X" is a publishable finding.

**Venue.** NeurIPS 2027 (about May). ICML 2027 (Jan 22) only if sweeps finish within six weeks. A four-page COLT "Open Problem:" paper (about late May, inferred) fits if a sharp gap emerges.

### Rank 7 — Does the formal statement mean what the mathematician meant?

**Why it is big and open.** AI systems now claim results on open Erdős problems:

- **Aletheia** reports 13 correct solutions out of about 700 problems marked open, of which **4 are genuinely new** ([Feng et al.](https://math.berkeley.edu/~fengt/Aletheia.pdf)).
- **AlphaProof Nexus** reportedly Lean-verified **9 of 353 Erdős problems and 44 of 492 OEIS conjectures** ([36kr, secondary](https://eu.36kr.com/en/p/4028160975999625)).

The community wiki shows how fragile such claims are. Many "solutions" address variant problems (for example 52, 75, 125, 477 and 949). Some problems were misstated by Erdős or by the site (for example 370 and 516). Literature reviews are thin ([teorth/erdosproblems wiki](https://github.com/teorth/erdosproblems/wiki/AI-contributions-to-Erd%C5%91s-problems)). "Beyond Compilation" measured a gap between compiling and faithful formalizations of **1.3 to 29.5 points** across 8 systems. One agent compiled 87.2% of statements but was faithful on only 57.7% ([arXiv 2606.31002](https://arxiv.org/abs/2606.31002)). Now that provers have saturated the standard benchmarks, the bottleneck is meaning rather than proof search.

**The precise gap.** No benchmark found targets *research-level* statements that carry known historical misstatements and adversarial near-misses.

**Build.** Assemble 200–500 Erdős and OEIS statements with gold Lean formalizations. For each, add near-miss variants: swapped quantifiers, off-by-one ranges, and vacuous-case loopholes. Evaluate LLM judges, bidirectional equivalence checking and back-translation on them. Add a "loophole finder" that runs an 8B open prover such as Goedel-Prover-V2-8B ([arXiv 2508.03613](https://arxiv.org/pdf/2508.03613)) on negations and trivial instances as an automatic red flag.

**Compute.** About $200–1,000 of API, plus one GPU.

**Metric.** Detection AUROC for unfaithful statements, and agreement with expert labels.

**Kill-risk.** High crowding. FaithAlign ([arXiv 2610.18498](https://arxiv.org/html/2610.18498)), SemantEq, LeanReviewBench and AutoformBench all appeared between September and November 2026, and none was read in full.

**Venue.** NeurIPS 2027 E&D (about May), or the NeurIPS 2027 MATH-AI workshop (about late August, inferred).

### Rank 17 and rank 24 — Prior-art recall, and ARC-AGI-3

**Rank 17: calibrated novelty claims.** The Erdős wiki records, with dates, cases where "new" AI results were later found in the literature. That gives free ground truth for asking whether retrieval agents can find prior art before a novelty claim is made ([teorth wiki](https://github.com/teorth/erdosproblems/wiki/AI-contributions-to-Erd%C5%91s-problems)).

**Rank 24: what makes ARC-AGI-3 agents work.** The 2026 ARC-AGI-3 top-score prize went to Tufa Labs at **72.56%**, with an agent that wrote its own emulator and tested plans before spending moves ([ARC Prize results analysis, snippet](https://arcprize.org/blog/arc-prize-2026-results-analysis)). A Kaggle snapshot of unknown date shows a lower top score of 56.02, so check the figure. No public ablation separates emulator fidelity, exploration policy and the model backbone. The second-place paper award went to a **76M-parameter looped model trained from scratch** (Looped mdlARC). This keeps small models relevant, but the natural venue, an ARC Prize 2027 paper track, would fall in Q4 2027 if it repeats.

### Where AI-scientist evaluation stands

LLM-judge panels disagree. GPT-5.4 agrees less with the other reviewers in a four-framework comparison ([arXiv 2607.28631](https://arxiv.org/abs/2607.28631)), and SciSlopBench now pairs 390 AI-generated papers with human papers ([arXiv 2610.00531](https://arxiv.org/html/2610.00531)). Injecting controlled flaws into papers to measure judge sensitivity remains open. It ranked just below the cut-off (about 144) because the area is filling quickly.

## Small-scale LM science: below 100M parameters, ground truth is affordable

The most valuable property of tiny models is that you can retrain them hundreds of times. Large labs cannot. Questions that need counterfactual retraining therefore favour solo work.

### Rank 6 — Ground truth for pretraining data attribution

**Why it is big and open.** Knowing which training data caused which behaviour underpins data curation, copyright arguments and safety audits. Existing benchmarks use models of 1B parameters or more, or fine-tuned models:

- **DATE-LM** uses a FineWeb pool ([arXiv 2507.09424](https://arxiv.org/pdf/2507.09424)).
- **CATT** finds a "dilution" effect on Qwen3.5-4B ([arXiv 2610.40655](https://arxiv.org/pdf/2610.40655), snippet).
- **CitePretrainBench** (ICLR 2026) tests attribution to documents seen during continual pretraining ([arXiv 2506.17585](https://arxiv.org/html/2506.17585v3)).

A November 2026 position paper, "Data Attribution Should Steer Pretraining", argues that near-chance benchmark accuracy limits the field. It proposes a protocol with 160M proxy models and multiple seeds ([arXiv 2611.19698](https://arxiv.org/html/2611.19698), snippet).

**The precise gap.** No standardized sub-1B *pretraining* attribution benchmark with exact leave-subset-out ground truth was found. Confidence in that absence is moderate.

**Build.** Retrain 10–60M models hundreds of times with chosen subsets removed. Score EK-FAC influence, TRAK, gradient similarity and proxy-model methods at matched cost, then test whether the rankings transfer to 160M.

**Compute.** One to three GPU-weeks (estimate).

**Metric.** Linear datamodeling score and the effect of removing the top-k attributed examples.

**Kill-risk.** The position paper's authors are the natural group to build exactly this. Move fast.

**Venue.** NeurIPS 2027 E&D (about May).

### Rank 12 — Tokenizer-free models at matched compute

H-Net's authors flag that end-to-end discrete chunking may need stability study at scale ([arXiv 2507.07955](https://arxiv.org/html/2507.07955v2)). A 2026 paper states that a fully compute-matched comparison of H-Net with subword baselines is still missing ([arXiv 2608.27658](https://arxiv.org/pdf/2608.27658), snippet). A secondhand report claims a May 2026 Meta study found **the optimal compression rate falls as compute grows** ([Bret Kerr, secondary](https://bretkerr.substack.com/p/the-last-hand-built-layer)). The primary paper was not located.

**Build.** At 50–400M parameters, match training and inference FLOPs across BPE, BLT and H-Net on three or more languages. Then fit optimal chunk size against FLOPs across four to five scales.

**Why it ranks here.** It is one of the few tokenization questions that is both quantitative and cheap. Its weakness is engineering, because H-Net kernels are immature.

**Venue.** COLM 2027 (about Mar 31, estimated) or ACL/EMNLP.

### Rank 18 — Settle accumulate-versus-collapse

Two lines of work disagree:

- **Accumulation is safe.** Accumulating synthetic data alongside real data avoids collapse across all tested settings ([Gerstgrasser et al., arXiv 2404.01413](https://arxiv.org/pdf/2404.01413v2)).
- **Any synthetic fraction hurts.** "Strong Model Collapse" (ICLR 2025) argues collapse persists unless the synthetic fraction vanishes, using GPT-2-small experiments ([arXiv 2410.04840](https://arxiv.org/pdf/2410.04840)).
- **Theory is unsettled.** Constructed counterexamples show accumulation is not universally safe ([arXiv 2505.19046](https://arxiv.org/html/2505.19046v3)).

**Build.** One 30–350M testbed crossing {replace, accumulate, accumulate plus verification, fixed real fraction} × model size × sampling temperature. This settles a question that matters for every synthetic-data pipeline.

**Why the odds are only modest.** Reviewers will ask whether 350M results speak to frontier practice.

### Ranks 21, 22 and 26 — BabyLM, optimizers and diffusion

**Rank 21: BabyLM ordering.** BabyLM's 2026 edition added a **training-epoch limit** and detoxified corpora ([CfP, arXiv 2602.20092](https://arxiv.org/pdf/2602.20092), snippet). Across editions, the most reliable gains came from new objectives and architectures rather than curricula ([2025 Findings](https://aclanthology.org/2025.babylm-main.28)). A pre-registered, multi-seed ordering study under the epoch cap is low-novelty, but every competitor must submit a paper, so publication is near-certain.

**Rank 22: Muon speedups.** "Fantastic Pretraining Optimizers" (ICLR 2026) reports Muon's speedup over AdamW **falling from about 1.3× at 0.1B to about 1.1× at 1.2B** ([ICLR 2026 PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/ea4f0a6ad7088c9b93f22d74c0c9e8c2-Paper-Conference.pdf)). A December 2025 paper reports **about 1.4× from 190M to 1.4B under correct hyperparameter scaling** ([arXiv 2512.05620](https://arxiv.org/html/2512.05620), snippet). The best optimizer can also flip with batch size ([arXiv 2610.08975](https://arxiv.org/pdf/2610.08975), snippet). A factorial study that identifies which transfer rule fails is valuable. It is also the closest successor to the earlier report's speedrun-transfer audit (its rank 11).

**Rank 26: block diffusion.** Block diffusion has many 2026 tweaks but no compute-matched comparison against autoregression under data repetition. Its bigness is high, but it needs about an A100-week and the area is crowded.

## Causal ML, decisions and agents: amortized estimators and agent scores go unvalidated

### Rank 4 — Causal foundation models outside their priors

**Why it is big and open.** Amortized causal inference promises a "TabPFN for treatment effects":

- **Do-PFN** predicts interventional distributions from observational data. It is proven optimal *with respect to its training prior* ([arXiv 2506.06039](https://arxiv.org/html/2506.06039v3)).
- **CausalPFN** (NeurIPS 2025) claims out-of-the-box estimation with calibrated uncertainty ([arXiv 2506.07918](https://arxiv.org/html/2506.07918v2)).
- **CausalFM** adds front-door and IV settings ([arXiv 2506.10914](https://arxiv.org/html/2506.10914v2)).

A 2026 paper reports that PFN-based ATE estimators can suffer **"prior-induced confounding bias"** ([arXiv 2603.12037](https://arxiv.org/pdf/2603.12037), snippet). Separately, CATE estimators evaluated on real outcomes often **fail to beat a constant-effect baseline** ([arXiv 2410.07021](https://arxiv.org/html/2410.07021v2)). If causal PFNs fail silently outside their priors, practitioners get confident wrong answers.

**The precise gap.** No head-to-head comparison of the three models was found.

**Build.** Evaluate all three, alongside double machine learning (DML) and causal forests, on three kinds of data:

- RCT-subsampled real data, using the 2410.07021 protocol.
- Out-of-prior data-generating processes: heavy tails, positivity violations, high dimension, discrete treatments.
- Interval-coverage checks.

Then add a fix: either a DML-style orthogonal correction applied to the PFN outputs, or fine-tuning on a mixture of priors. The fix turns an audit into a method paper.

**Compute.** Inference on one GPU, with baselines on CPU.

**Metric.** ATE bias, PEHE and interval coverage, before and after debiasing.

**Kill-risk.** The PFN authors publishing their own comparison, or the 2603.12037 group extending its result.

**Venue.** UAI 2027 (about Feb 12, projected by a third party; tight but feasible because the work is inference-only), otherwise NeurIPS 2027 E&D or TMLR. CLeaR also fits, but its deadline was not researched.

### Rank 8 — When does decision-focused learning beat two-stage training?

**Why it is open.** The field's own benchmarks find "no silver bullet":

- A survey benchmarking 11 methods on 7 problems found no consistent winner, and both it and "There is No Silver Bullet" conclude the choice must be made case by case ([JAIR](https://jair.org/index.php/jair/article/view/15320); [arXiv 2311.07633](https://arxiv.org/html/2311.07633v3)).
- A 2026 INFORMS tutorial makes "when and why" the central question ([arXiv 2606.21773](https://arxiv.org/abs/2606.21773)).
- PyEPO, the standard library, showed no risk-averse (CVaR) module in the searches ([arXiv 2206.14234](https://arxiv.org/html/2206.14234v3)).

**Build.** Define cheap diagnostics that can be computed before training: solution-mapping sensitivity, misspecification, degeneracy or ties in the optimum, heteroscedasticity, and data size. Show whether they predict the regret gap between decision-focused and two-stage training across the PyEPO and PredOpt problems. Positive and negative answers are both publishable.

**Compute.** CPU with HiGHS or academic Gurobi.

**Venue.** TMLR, UAI 2027, or OR/CP venues (CPAIOR, IJCAI, AAAI; their deadlines were not researched).

### Rank 9 and rank 15 — Agent evaluations need error bars and validity checks

**The evidence that agent scores are unreliable.** The Agentic Benchmark Checklist found:

- agents pass **5.2% of SWE-bench Verified tasks without correct patches**;
- a **trivial agent passes 38% of τ-bench airline tasks**;
- flaws can misestimate performance **by up to 100% relative** ([arXiv 2507.02825](https://arxiv.org/html/2507.02825v5)).

An audit of SWE-bench Pro found that scores dropped substantially once leaked gold solutions were removed ([arXiv 2609.08149](https://arxiv.org/pdf/2609.08149), snippet). Saturation figures for GAIA, OSWorld and τ²-bench come only from conflicting third-party blogs.

**Rank 9: reliability.** Measure run-to-run variance, scaffold sensitivity, and the minimum number of repeats needed for stable rankings. Use the public trajectories from HAL ([arXiv 2510.11977](https://arxiv.org/pdf/2510.11977)) and MAST-Data, which holds **1,642 annotated traces** ([arXiv 2503.13657](https://arxiv.org/html/2503.13657v3)). This is mostly CPU work and extends the earlier report's eval-error-bar coverage problem (its rank 7) to agents.

**Rank 15: validity audits.** Apply the checklist, null agents and exploit agents to SWE-bench Pro, OSWorld 2.0 and Terminal-Bench.

**Kill-risk for both.** The HAL and ABC teams.

**Venues.** TMLR and NeurIPS 2027 E&D. The 2026 E&D call explicitly welcomes "work that analyzes the strengths, limitations, or failure modes of existing benchmarks" ([NeurIPS 2026 ED CFP](https://neurips.cc/Conferences/2026/CallForEvaluationsDatasets)).

### Ranks 14, 20 and 23 — Three smaller wedges

**Rank 14: the spurious-reward debate.** Random rewards raised Qwen2.5-Math-7B's MATH-500 score by about 21.4 points, but the gain does not transfer to Llama or OLMo ([arXiv 2506.10947](https://arxiv.org/abs/2506.10947?context=cs); published in [PMLR v306](https://proceedings.mlr.press/v306/shao26d.html)). Three explanations compete: contamination ([arXiv 2507.10532](https://arxiv.org/html/2507.10532v2)), clipping bias ([arXiv 2512.16912](https://www.arxiv.org/pdf/2512.16912)), and the model's pretrained "code reasoning" prior. A factorial study crossing reward type, clipping and model family on clean data could settle it. Because the paper appeared at ICML 2026, a replication also qualifies for MLRC if the 2027 rules repeat.

**Rank 20: detecting heterogeneity at all.** Ask when any CATE selector can beat a constant effect, framed as a detectability threshold. This builds on Curth and van der Schaar's finding that no single selection criterion dominates ([arXiv 2302.02923](https://ar5iv.labs.arxiv.org/html/2302.02923)).

**Rank 23: procedural memory.** Build a procedural, action-heavy memory benchmark. Reviewers of MemoryAgentBench (ICLR 2026) flagged exactly that scope as missing ([arXiv 2507.05257](https://arxiv.org/html/2507.05257v3)).

## ML for science: foundation models fail in the tails, where few have checked

### Rank 1 — Probabilistic AI weather models on record-breaking extremes

**Why it is big and open.** Zhang, Fischer, Zscheischler and Engelke showed that ECMWF HRES beat GraphCast, Pangu-Weather and FuXi on **hot, cold and wind-speed records at almost all lead times** ([arXiv 2508.15724](https://arxiv.org/abs/2508.15724)). The further a record exceeded the training range, the more the AI models underestimated it. Yet the same AI models beat HRES on 10-m wind in general ([Carbon Brief](https://carbonbrief.org/traditional-models-still-outperform-ai-for-extreme-weather-forecasts)). The authors note the tested models were an older deterministic generation, and that newer probabilistic models "still need evaluation". KIT reports the work appeared in Science Advances ([KIT press release](https://www.kit.edu/kit/english/pi_2026_040_physics-based-weather-models-more-reliable-than-ai-for-extreme-events.php)). Record-breaking events are the forecasts that matter most, so this is the most consequential gap in the report that a solo researcher can close.

**The precise gap.** No 2026 source was found that assesses AI ensemble calibration on extremes.

**Build.** Rerun the record-event protocol on GenCast-class ensembles and the newer open models. Then add a cheap fix to make it a method paper: extreme-value (GPD) tail correction, or quantile mapping conditioned on the climatological record.

**Compute.** CPU and storage, if archived ensemble forecasts exist for the record events (not verified). Otherwise one large GPU to generate ensembles for a few hundred initializations (estimate).

**Metric.** Record-exceedance bias and hit rate against HRES, threshold-weighted CRPS, and spread–skill on tail events. The fix succeeds only if it closes the record gap without degrading overall CRPS.

**Kill-risk.** The original authors, ECMWF or Google DeepMind publishing the probabilistic follow-up. A 2026 paper may already have done it, which was not confirmed. If probabilistic models simply match HRES on records, the result is still publishable but smaller.

**Venue.** An ICLR 2027 workshop pilot (about Feb 1; the climate-workshop list is not yet public), then NeurIPS 2027 E&D (about May) or GRL (rolling).

### Ranks 10 and 11 — Revisions, delays and vintages

**Rank 10: FluSight turning points.**

**Why it is open.** The FluSight ensemble ranked **7th of 39** in 2025–26. Its 50% and 95% intervals **missed the late-December rise and the mid-January decline** ([CDC 2025–26](https://www.cdc.gov/flu-forecasting/evaluation/2025-2026-report.html)). In 2024–25, **only 6% of 2-week-horizon intervals at the first peak contained the observed value** ([CDC 2024–25](https://www.cdc.gov/flu-forecasting/evaluation/2024-2025-report.html)).

**Build.** All component forecasts are public on GitHub ([FluSight hub](https://github.com/cdcepi/FluSight-forecast-hub)), so a regime-aware conformal or quantile-recalibration wrapper can run on a laptop. The 2026–27 season under way now offers a prospective test, if the hub still accepts new teams (verify).

**Venue.** International Journal of Forecasting or PLOS Computational Biology (both rolling).

**Rank 11: macro vintages.**

**Why it is open.** MACROCAST claims existing time-series foundation models leak in two ways: through pretraining that includes the target series, and through training on revised rather than real-time data ([arXiv 2606.28670](https://arxiv.org/pdf/2606.28670), unverified). An IMF study found traditional bridge and DFM models best in most of six countries ([IMF WP 2025/252](https://www.imf.org/-/media/files/publications/wp/2025/english/wpiea2025252-source-pdf.pdf.md)).

**Build.** Run Chronos-2, TimesFM and Moirai on ALFRED vintages. Score against the first release and the latest vintage separately, and test memorization on series released after each model's cutoff.

**Overlap.** This replicates MACROCAST independently and overlaps the earlier report's ranks 3 and 16.

### Ranks 16 and 25 — Inverse scaling and protocol sensitivity

**Rank 16: protein LMs.**

**Why it is open.** ProteinGym fitness prediction **declines beyond a certain size**. ESM2-650M and 3B beat 15B, and ProGen3-1B and 3B beat 10B and 46B. The authors blame likelihoods shaped by factors unrelated to fitness ([Hou et al., PMC12330683](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12330683/)).

**Build.** Test whether simple likelihood debiasing, such as normalizing by length or family depth, lets 35M–650M models match the best large ones. It runs on one GPU.

**Kill-risk.** "Reverse Distillation" (ICLR 2026) already restores consistent scaling by a different route ([ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/a6856f0d57f95e78911d7eb6580d174a-Abstract-Conference.html)), so check overlap.

**Rank 25: Earth observation.**

**Why it is open.** The evidence conflicts. PANGAEA found that geospatial foundation models **do not consistently beat a UNet** ([arXiv 2412.04204](https://arxiv.org/html/2412.04204v2)). TerraMind claims it does, with caveats about the protocol ([arXiv 2504.11171](https://arxiv.org/pdf/2504.11171)). Cryo-Bench finds a UNet best with frozen encoders (66.38 vs 64.02 mIoU) but foundation models better in few-shot settings ([arXiv 2603.01576](https://arxiv.org/html/2603.01576v1)).

**Build.** A protocol-sensitivity study that varies label fraction, head type, freezing and the baseline's tuning budget would resolve the disagreement.

**Related.** An equal-cost re-evaluation of PDE surrogates on The Well, following McGreivy and Hakim's finding that **79% of fluid-PDE papers used weak baselines** ([arXiv 2407.07218](https://arxiv.org/pdf/2407.07218)), scores similarly (about 144).

## Venues reward evidence over novelty, and Q1 2027 is crowded

**What has already closed.** Three cycles that would have suited this work have passed: AISTATS 2027 (paper deadline about Oct 6, 2026), the ICLR 2027 main track (decisions Dec 16, 2026) and the ICLR 2027 blog-post track (Dec 1, 2026) ([ICLR 2027 blog CFP](https://iclr.cc/Conferences/2027/CallForBlogPosts)).

**ICML 2027.** The next major deadlines fall in January. ICML 2027 takes abstracts on **Jan 14 and full papers on Jan 22, 2027**. Some trackers list Jan 16 for abstracts; the official page says Jan 14. The limit is 8 pages plus an unlimited appendix, with a new cap of **20 submissions per author**, and the conference is in Rio de Janeiro from Jul 31 to Aug 6 ([ICML 2027 dates](https://icml.cc/Conferences/2027/Dates)). Position papers go through the main track as a "Position Paper" contribution type and are judged on whether they present "a compelling position that warrants greater exposure" ([ICML 2027 position call](https://icml.cc/Conferences/2027/CallForPositionPapers)). For a solo researcher, a position paper is the only no-compute ICML option, and it must advocate a position rather than report results.

**COLT 2027.** The deadline is **Jan 29, 2027** ([COLT 2027](https://learningtheory.org/colt2027/index.html)). COLT's four-page "Open Problem:" papers, published in PMLR, are the cleanest open-problem pipeline in ML. The 2026 call closed May 25 ([COLT 2026 open problems](https://learningtheory.org/colt2026/openproblems.html)).

**ICLR 2027 workshops.** Workshop papers have a suggested deadline of **about Feb 1, 2027**, with notification on Feb 26. Each workshop runs its own tiny or short-paper track meant for "less-than-full-conference papers", but the list of workshops is not yet public ([ICLR 2027 workshop guidelines](https://iclr.cc/Conferences/2027/WorkshopGuidelines)).

**TMLR.** TMLR is the structural ally of solo work. It accepts papers whose claims are "supported by accurate, convincing, and clear evidence" and that interest some audience. It explicitly avoids requiring significance or novelty, and asks reviewers to accept papers "even when their contribution is modest" ([TMLR acceptance criteria](https://www.jmlr.org/tmlr/acceptance-criteria.html)). An unofficial source puts the 2025 acceptance rate at **70.6% excluding desk rejects** ([CASRAI](https://casrai.org/guides/tmlr-acceptance-rate)). For comparison, ICML 2026's rate was 26.6% by a third-party count ([Bohrium](https://www.bohrium.com/en/blog/icml-2026-accepted-papers/)).

**MLRC.** TMLR also feeds the ML Reproducibility Challenge. MLRC is now an official NeurIPS track for TMLR-accepted reproductions of papers from top venues published from 2025 on. The 2026 submission window closed Sep 30, 2026 ([NeurIPS 2026 reproducibility call](https://neurips.cc/Conferences/2026/CallForReproducibility)). Two natural 2027 MLRC targets fit this report: no independent replication of sparse memory finetuning's headline numbers was found, and Spurious Rewards appeared at ICML 2026. Check whether SMF has a qualifying venue.

**Competitions with paper tracks.**

**BabyLM.** BabyLM requires a paper from every competitor and also runs a non-competition paper track; the 2026 edition was held with EMNLP in Budapest ([BabyLM guidelines](https://babylm.github.io/guidelines.html)).

**ARC Prize.** The ARC Prize Paper Prize rewards "conceptual progress". The 2026 papers were due Nov 8, and the prize amounts conflict between pages ([ARC Prize 2026 paper prize](https://arcprize.org/competitions/2026/paper)).

**ICBINB.** ICBINB continues as a negative-results workshop series; the NeurIPS 2026 edition focuses on failure modes of AI in biology ([NeurIPS 2026 workshops](https://blog.neurips.cc/2026/08/10/announcing-the-neurips-2026-workshops/)).

**Open-problem and funder lists.** "Open Problems in Mechanistic Interpretability" is the most concrete list from a lab-adjacent group ([arXiv 2501.16496](https://arxiv.org/abs/2501.16496)). Coefficient Giving's technical AI safety research-areas guide gives an opinionated overview of open problems ([Coefficient Giving](https://coefficientgiving.org/tais-rfp-research-areas/)). No RFP open in the December 2026 to September 2027 window was confirmed.

## Five bets worth a quarter of your year

**1. Probabilistic AI weather on record extremes (rank 1).** This is the biggest question per dollar in the report. The original authors flagged the gap explicitly, the work is evaluation-led and can run on a CPU, and a tail-recalibration fix lifts it above a pure audit. Its main risk is speed: the original group may publish the follow-up first. Pilot it at an ICLR 2027 workshop (about Feb 1) and submit to NeurIPS 2027 E&D (about May).

**2. Dated, overwritten or stale facts in a monthly-streamed Pythia (rank 2, your favourite).** This is a big question: how should LMs keep up with a changing world? The project has a defensible niche, measurable mechanisms and a cheap stack. Its risk is crowding from TiC-LM, the latent-timescale paper and SMF follow-ups. The plan is below.

**3. RLVR create-versus-elicit on synthetic tasks (rank 3).** This is the most important scientific question on the list, and the riskiest to be scooped. Avoid the zero-probability trap. Target NeurIPS 2027.

**4. Causal PFNs out of prior (rank 4).** This is the most tractable of the five: inference only, three public models, a documented failure mode and an obvious debiasing fix. It is the only one that can realistically hit a February deadline (UAI 2027, about Feb 12, projected).

**5. Length-generalization onset versus a proven bound (rank 5).** This is the cleanest theory–practice bridge, it is the cheapest of the five to run, and it fits a COLT open-problem paper as a spin-off. Target NeurIPS 2027.

Problems 1, 4 and 5 can run in parallel with the favourite, because each needs mostly CPU or very small models. A realistic solo portfolio is the favourite plus one of ranks 1, 4 or 5.

## The favourite: stop scoring forgetting and start scoring dating

Your design is to stream a small LM (Pythia-160M/410M) month by month over dated Wikipedia, Wikidata and news text. Each month is evaluated before the model trains on it. Probes cover new, changed and stable facts, and the model has a fast/slow memory with date tokens. Every component of this design has precedent. The combination, plus one reframing, does not.

### What prior work already covers

| Prior work | Real dated stream | Month evaluated before training | New/changed/stable fact split | Old vs new value tracked per fact | Memory or sparse updates | Date conditioning | Small model with public pretraining data |
|---|---|---|---|---|---|---|---|
| TiC-LM, ACL 2025 ([arXiv 2504.02107](https://arxiv.org/abs/2504.02107v3)) | Yes, 114 monthly CC steps | Probably, via the train-month × eval-month loss matrix (verify) | TiC-Wiki eval; possibly a changed/unchanged split (background, verify) | Not reported (verify) | No (replay, LR schedules) | No | No (~3B from memory, verify) |
| DatedGPT, NeurIPS 2026 ([arXiv 2603.11838](https://arxiv.org/abs/2603.11838)) | Yearly snapshots, trained from scratch | Perplexity by year | No | No | No | Cutoff by construction | 1.3B on its own data; release unverified |
| Mind the Gap, NeurIPS 2021 ([arXiv 2102.01951](https://arxiv.org/abs/2102.01951)) | Yes | Yes, perplexity on future periods | No | No | Dynamic evaluation | No | No |
| TemporalWiki ([arXiv 2204.14211](https://arxiv.org/pdf/2204.14211)) / CKL ([arXiv 2110.03215](https://arxiv.org/abs/2110.03215)) | Short Wikipedia diffs | Partly | Yes; this is the canonical framing | Partly | No | No | No |
| EvolvingQA ([arXiv 2311.08106](https://arxiv.org/html/2311.08106v2)) | Synthetic QA stream | No | Yes | Yes: CPT fails to drop old values and fails to learn new ones | No | No | No |
| TempLAMA ([arXiv 2106.15110](https://arxiv.org/abs/2106.15110)) | Yearly, static | No | Time-scoped facts | Yes, under date prefixes | No | Yes, date prefixes | No |
| Time vectors ([arXiv 2312.13401](https://arxiv.org/abs/2312.13401)) / TARDIS ([arXiv 2503.18693](https://arxiv.org/html/2503.18693v1)) | News/Twitter by period | No | No | No | LoRA / steering vectors | Weight- or activation-space time offsets | T5 |
| Sparse memory finetuning ([arXiv 2510.15103](https://arxiv.org/abs/2510.15103v1)) + open retrofit ([arXiv 2604.05248](https://arxiv.org/pdf/2604.05248)) | No; TriviaQA facts, MedMCQA | No | No | No | Yes | No | Qwen-2.5-0.5B retrofit |
| Latent-timescale paper, NeurIPS 2026 ([page](https://neurips.cc/virtual/2026/164421)) | Unknown (abstract only) | Prequential objective | Unknown | Unknown | Multi-timescale latent model | Unknown | Unknown |
| Chang et al. 2024 ([arXiv 2406.11813](https://arxiv.org/abs/2406.11813)) | Injected facts | No | No | Per-fact forgetting follows a power law | No | No | OLMo checkpoints |
| WikiBigEdit ([arXiv 2503.05683](https://arxiv.org/html/2503.05683v2)) / Illusion of Erasure ([NeurIPS 2026](https://neurips.cc/virtual/2026/poster/149220)) | Real Wikidata edits, Feb–Jul 2024 | No | Changed facts | Editing leaves old values recoverable | Editing, RAG, merging | No | No |

Several pieces are already done. Evaluating month *t* before training on it exists implicitly. That changed facts are harder than new ones, and that models fail to drop outdated values, is EvolvingQA's result. The new/changed/stable taxonomy belongs to CKL and TemporalWiki. Date prefixes belong to TempLAMA. Memory-layer sparse updates belong to SMF. A multi-timescale prequential account may belong to the NeurIPS 2026 latent-timescale paper.

The most dangerous unknown is TiC-Wiki's exact construction. From background knowledge it is built TemporalWiki-style and may already split changed from unchanged facts at monthly granularity. If so, the measurement of changed versus stable facts is not new. Read it in week one.

### The gap that remains, and the sharpest framing

Four things remain open:

1. Existing benchmarks score keeping an outdated value as an error. A model that remembers "X was CEO until 2023" is behaving correctly, so the right test asks whether the model **dates** the change. A changed fact can end in one of four ways:

   | Outcome | What the model does when asked about the fact at different dates |
   |---|---|
   | **Overwrite** | The new value wins regardless of the date |
   | **Stale** | The old value wins |
   | **Blend** | Both values keep probability mass |
   | **Dated** | The old value wins for dates before the change and the new value wins after |

   No surveyed work measures this distribution on a real stream.
2. No work explains *which* changed facts fail by how strongly the old value was stored. Only Pythia makes that measurable for a small open model, because the deduplicated Pile is public and its pretraining order is fixed ([Pythia, arXiv 2304.01373](https://arxiv.org/abs/2304.01373)). Old-value frequency can be counted with n-gram indices over the Pile, such as infini-gram ([arXiv 2401.17377](https://arxiv.org/abs/2401.17377)) or WIMBD ([arXiv 2310.20707](https://arxiv.org/abs/2310.20707)). Both come from background knowledge and were not checked here; verify that a Pile index exists.
3. SMF and memory layers have never been tested on time-ordered natural text, and never with date-keyed routing.
4. Prequential code length can be split exactly into surprise (loss on month *t* before training), fit (loss after training) and forgetting (later drift on month *t−k*). This gives one accounting identity in place of TiC-LM's matrix.

**The framing.** Working title: *"Updating is not overwriting: do small language models date, overwrite or blend changed facts?"* Three hypotheses carry it:

- **H1.** Under plain continual pretraining, a changed fact's outcome is predicted more by the old value's Pile frequency than by how often the new value appears in the stream. This is the continual-pretraining analogue of the "illusion of erasure" in knowledge editing.
- **H2.** Date conditioning combined with a fast/slow memory raises the share of dated outcomes without hurting stable-fact retention or prequential code length. Here the fast memory is a sparse memory layer or adapter keyed by month, and the slow memory is the base weights with periodic consolidation.
- **H3.** The outcome distribution shifts predictably from 160M to 410M. This answers the scale question reviewers will raise, given that forgetting and merging effects are known to depend on scale ([arXiv 2510.17776](https://arxiv.org/html/2510.17776v1)).

The framing turns a crowded "benchmark plus method" paper into a mechanism paper with a new outcome metric. It also connects three literatures (temporal LMs, knowledge editing, memory layers) that currently cite each other only loosely.

### Paper plan

| Weeks (from Dec 7, 2026) | Work | Gate or output |
|---|---|---|
| 1 | **Novelty check.** Read in full: TiC-LM (TiC-Wiki construction, model sizes, whether the matrix includes the before-training month), the latent-timescale paper, the SMF paper and its 2604.05248 code, EvolvingQA, TemporalWiki, and "When Thoughts Become Memory" ([arXiv 2610.29419](https://arxiv.org/pdf/2610.29419)). Run a Semantic Scholar search on "prequential" + "language model" + "temporal" and on ChroKnowledge. | Go/no-go memo. If TiC-Wiki already tracks old vs new values per fact at small scale, drop claim 1 and lead with H1 and H2. |
| 2–3 | **Data.** Take Wikidata facts with start/end qualifiers that changed between Jan 2021 and Dec 2025, following DyKnow's qualifier approach ([arXiv 2404.08700](https://arxiv.org/html/2404.08700v3)). Use clean single-valued properties such as officeholder, employer, chair and headquarters, and label each fact new, changed or stable by month. Write date-prefixed templated probes for each. Build the stream from monthly Wikipedia revision diffs for linked articles plus background diffs, capped at about 20M tokens per month. Count new-value mentions per month in the stream and old-value counts in the Pile. Wikidata structured data is CC0 ([Wikidata licensing](https://www.wikidata.org/wiki/Wikidata:Licensing)); Wikipedia text is CC BY-SA. | Fact table plus exposure counts. **Kill check:** if most new values appear fewer than a handful of times, enrich with fact-dense paragraphs or a CC-News slice before training. |
| 4–5 | **MVP.** Pythia-160M over 24 months, with three arms: full FT, full FT plus replay (TiC-LM-style fixed ratio), and full FT plus date prefixes. Produce the four-outcome distribution, the H1 regression, and the prequential decomposition. | Go/no-go: is the outcome distribution non-trivial, and does Pile frequency predict it? |
| 6–8 | Write the workshop version. | ICLR 2027 workshop submission (about Feb 1) if a continual-learning or knowledge workshop with a short-paper track is accepted |
| 7–12 | **Full study.** 60 months, 160M and 410M, 3 seeds. Arms: LoRA; a memory layer with sparse updates, porting the 2604.05248 retrofit from Qwen to GPT-NeoX; date-keyed fast memory with monthly consolidation (the fast/slow design); a RAG upper bound; and cumulative retraining from the Pythia checkpoint at a few months as an oracle. Add plasticity diagnostics from 2606.24752. | Main results |
| 13–14 | **External validity.** Test on WikiBigEdit's Feb–Jul 2024 edits. Optionally, score Daily Oracle true/false questions by log-likelihood to ask whether lower prequential surprise predicts forecasting accuracy, which nobody has connected ([arXiv 2411.08324](https://arxiv.org/abs/2411.08324)). | Robustness section |
| 15–16 | Write up; release code, the fact table and the stream builder. | COLM 2027 submission (about Mar 31, estimated; COLM has an earlier abstract deadline) |

**Compute and cost.** These are my estimates, not sourced. A 60-month stream at about 20M tokens per month is roughly 1.2B tokens per run. Pythia-410M at that size costs about 3×10¹⁸ FLOPs per run, or about 8 A100-hours, and about twice that with replay. Pythia-160M costs about a third as much. Eight arms × two sizes × three seeds comes to roughly **300–500 A100-hours**, under about $1,000 at typical cloud rates; check current prices. A single 24GB consumer GPU can run 410M full finetuning in bf16 at two to three times the wall-clock time.

**Success metrics.**

- The share of changed facts that end dated rather than overwritten or stale, per arm.
- The H1 effect size: old-value Pile frequency against update success, with confidence intervals across facts and seeds.
- Cumulative prequential code length.
- Stable-fact retention and general perplexity.

**Kill-risk.**

- **Who could scoop it.** Apple's TiC-LM team adding fact-level analysis; Meta FAIR or the Michigan SMF follow-up group applying memory layers to natural streams; the latent-timescale authors; the TemporalWiki/CKL/EvolvingQA groups.
- **What would make it unpublishable at a main venue:**
  1. TiC-Wiki already tracks old versus new values per fact at Pythia scale.
  2. The stream gives too few exposures, so 160M and 410M learn almost no new values and everything stays stale.
  3. Every arm behaves the same once replay is added.

  Case 3 still leaves a solid TMLR measurement paper. Case 2 is the main technical risk, and the week 2–3 exposure count tests for it before any GPU time is spent.

**Venue.** The primary target is **COLM 2027** (about Mar 31, a third-party estimate; confirm when the CFP appears). It is LM-centric, and the timing fits a 16-week plan. Precedents in the same literature went to ACL (TiC-LM), ICML (Daily Oracle, WikiBigEdit) and NeurIPS (DatedGPT). The fallbacks are:

- **CoLLAs 2027**, the best topical fit, if it repeats 2026's mid-April deadline (unconfirmed).
- **NeurIPS 2027 main**, about May, with more scale.
- **TMLR**, if the result is mainly measurement.

Do not split effort into an ICML 2027 position paper. Its Jan 22 deadline falls in the middle of the MVP.

## Publication calendar, December 2026 to September 2027

| Date (AoE) | Event | Confidence | Best use from this report |
|---|---|---|---|
| Dec 11–12, 2026 | NeurIPS 2026 workshops, Sydney | Official blog; another note says Dec 12–13 | Read the continual-learning workshop papers for scoops |
| Dec 16, 2026 | ICLR 2027 main decisions | Official | Scan accepted papers for overlap with ranks 1–6 |
| Jan 8, 2027 | ICML 2027 OpenReview registration suggested | Official | — |
| Jan 14 / Jan 22, 2027 | ICML 2027 abstract / full paper (and position papers) | Official; some trackers say Jan 16 for abstracts | Only near-finished work (rank 5 at the earliest) |
| Jan 29, 2027 | COLT 2027 submission | Official | Theory spin-offs of ranks 5 and 20 |
| ~Feb 1, 2027 | ICLR 2027 workshop contributions (suggested; varies by workshop); notification Feb 26 | Official guidance; workshop list not yet public | Pilots of ranks 1, 2, 3 and 5 |
| ~Feb 12, 2027 | UAI 2027 | Third-party projection | Ranks 4, 8 and 20 |
| Feb 23, 2027 | ICML first-stage rejections | Official | — |
| ~Mar 31, 2027 | COLM 2027 (abstract earlier) | Third-party estimate | Ranks 2, 12, 14 and 9 |
| ~Mid-Apr 2027 | CoLLAs 2027, if it mirrors Apr 10/15, 2026 | Inference | Ranks 2 and 13 |
| Apr 29–30, 2027 | ICLR 2027 workshops (page says 2026, likely a typo) | Official page with typo | Present pilots |
| May 3, 2027 | ICML final decisions; COLT notification; AISTATS (Montreal, May 3–6) | Official | — |
| ~May 2027 | NeurIPS 2027 main and Evaluations & Datasets | Inferred; not announced | Ranks 1, 3, 4, 5, 6, 7, 15 and 23 |
| ~Late May 2027 | COLT 2027 open-problems call | Inferred from May 25, 2026 | A four-page "Open Problem:" spun off rank 5 |
| ~Summer 2027 | BabyLM 2027 | Inferred from the 2024–26 pattern | Rank 21 |
| Jun 28–Jul 2, 2027 | COLT, Tokyo | Official | — |
| Jul 31–Aug 6, 2027 | ICML, Rio de Janeiro | Official | — |
| ~Late Aug 2027 | NeurIPS 2027 workshop deadlines | Inferred from Aug 29, 2026 | MATH-AI (rank 7), time-series (rank 11), continual learning (ranks 2 and 13) |
| ~Sep 30, 2027 | MLRC 2027 TMLR window closes | Inferred from 2026 | SMF replication; spurious-rewards replication (rank 14) |
| Rolling | TMLR, DMLR, IJF, GRL, PLOS Comp Bio | Official (journals) | Fallback for everything |
| ~Q4 2027 | ARC Prize 2027 paper track | Inferred; outside the window | Rank 24 |

Sources for the official dates are the [ICML 2027 dates](https://icml.cc/Conferences/2027/Dates), [COLT 2027](https://learningtheory.org/colt2027/cfp.html), [ICLR 2027 workshops](https://iclr.cc/Conferences/2027/CallForWorkshops), [AISTATS 2027 FAQ](https://virtual.aistats.org/Conferences/2027/SubmissionFAQ) and the [NeurIPS 2026 workshops blog](https://blog.neurips.cc/2026/08/10/announcing-the-neurips-2026-workshops/). The projections come from [OpenCurious UAI 2027](https://www.opencurious.com/ai-conference-deadlines/uai-2027) and [mldeadlines COLM](https://mldeadlines.com/conference/colm/). The following deadlines were **not researched** and must be checked independently: ACL Rolling Review and EMNLP 2027, CLeaR 2027, ICML 2027 workshops, IJCAI 2027, CPAIOR 2027, Interspeech 2027 and ML4H 2027.

## What to verify before committing

**Favourite project.**

- **TiC-LM.** Read the full text. Does TiC-Wiki separate changed from unchanged facts and track old versus new values? Does the loss matrix include each month before training? Confirm model sizes.
- **Latent-timescale paper** ([NeurIPS 2026](https://neurips.cc/virtual/2026/164421)). Only an abstract was found. Check whether it already runs fast/slow memory on a dated stream.
- **DatedGPT.** Check whether checkpoints and data have been released.
- **SMF retrofit.** Check whether the code ([arXiv 2604.05248](https://arxiv.org/pdf/2604.05248)) ports to GPT-NeoX, and whether SMF's headline numbers have an independent replication.
- **Pythia data.** Confirm the ~2020 data cutoff and that a Pile n-gram index exists.
- **Dumps.** Check the Wikipedia revision-history and Wikidata dump sizes on dumps.wikimedia.org.

**Shortlist.**

- **Rank 1.** Check whether archived GenCast-class forecasts exist for record events, and whether a 2026 paper already evaluates them on records.
- **Ranks 3 and 7.** Read 2602.08281 and 2608.24949 in full for rank 3, and FaithAlign, SemantEq and LeanReviewBench for rank 7.
- **Rank 4.** Check the scope of 2603.12037 and the release status of all three causal-PFN checkpoints.

**Numbers taken from snippets or secondary sources.**

- ARC Prize 2026 results: 91%, 72.56% and the paper awards.
- AlphaProof Nexus: 9/353 and its venue.
- Goedel-Architect: 99.2% and 88.8%.
- METR's roughly 110-day doubling time.
- Saturation levels for SWE-bench Verified, GAIA and OSWorld.
- MACROCAST's claims.
- The Hou et al. venue.

**Every arXiv ID of the form 26xx.xxxxx**, in this report and the notes, was seen only in search results. Open each one before citing it.

**Projected and inferred dates.** UAI, COLM, CoLLAs, NeurIPS 2027, BabyLM 2027, MLRC 2027 and the COLT 2027 open-problems call are all projections or inferences. Plan around them only once the official calls appear. Run a targeted arXiv and OpenReview search for each top-five problem in the week before you start, because the field moves monthly.

## Conclusion

Late 2026 changed where solo researchers can contribute. The flagship benchmarks saturated together:

- ARC-AGI-2 was solved in the compute-limited Kaggle track.
- miniF2F reached about 99% pass@1.
- SWE-bench Verified was reportedly abandoned as contaminated.

What remains open is whether a result means what it claims: a formal statement that matches the mathematician's intent, an agent score that survives re-runs, an RL gain that reflects new skill, a causal estimate that holds outside its prior, a weather forecast that holds in the tail. Each of these questions needs ground truth or counterfactuals more than scale. Small models and careful protocols supply ground truth cheaply, which leaves this ground open to solo work.

The second lesson is that **Pythia's public pretraining data is an underused scientific instrument**. DatedGPT and TiC-LM can ask whether models keep up with time. Only an open-data model can ask *why* a particular fact fails to update, by counting how often its old value was seen in training. That one property, not the date tokens or the memory layer, makes your favourite project defensible against far better-resourced groups. The same move works elsewhere. Wherever a big question turns on what a model saw in training (attribution, collapse, contamination, elicitation versus creation), choosing a model whose training data you can inspect turns a correlational audit into a causal experiment.
