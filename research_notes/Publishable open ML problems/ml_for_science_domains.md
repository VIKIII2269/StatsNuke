# Publishable Open ML Problems in Under-Served Science and Application Domains (as of Dec 2026)

Scope note: this research used 15 web searches and no full-page fetches. Most findings come from search-result summaries of primary sources (arXiv, Nature-family journals, CDC, NeurIPS proceedings). Items marked **[UNVERIFIED]** are 2026 preprints or arXiv IDs that I saw only in search snippets. Check them before relying on them. Wherever a claim rests on a secondary summary, I say so. The "solo project" ideas in each Inferences section are my own synthesis, not sourced claims.

---

## Q1. Weather and climate ML: extremes, calibration, subseasonal, downscaling

### Takeaway
Medium-range deterministic skill is largely settled in favor of AI models. Four areas are still open and suit a solo researcher: (a) record-breaking extremes, where physics models still win; (b) subseasonal-to-seasonal (S2S) forecasting, where weather-scale ML loses to climatology; (c) downscaling extremes and the climate-change signal under distribution shift; (d) evaluating the newer probabilistic models (GenCast-class) on extremes, which the authors of the record-extremes study explicitly left open.

### Cited Findings
- **Record extremes.** Zhang, Fischer, Zscheischler and Engelke, "Numerical models outperform AI weather forecasts of record-breaking extremes" (arXiv 2508.15724, Aug 2025). ECMWF HRES consistently beat GraphCast, Pangu-Weather and FuXi on hot and cold temperature records and wind-speed records at almost all lead times. The AI models underpredicted how often and how strongly records were broken. The larger a record's exceedance beyond the training data, the larger the underestimation. — [arXiv abs](https://arxiv.org/abs/2508.15724); [HTML](https://arxiv.org/html/2508.15724v1)
- The same study found AI models beat HRES on 10-m wind speed in general across nearly all lead times. The failure is specific to records, not to overall skill. — [Carbon Brief](https://carbonbrief.org/traditional-models-still-outperform-ai-for-extreme-weather-forecasts)
- The authors note that the tested models are an older, deterministic generation. Newer probabilistic models that claim to capture extremes better "still need evaluation." A KIT press release (2026) says the work appeared in Science Advances under a revised title. — [KIT press release 040/2026](https://www.kit.edu/kit/english/pi_2026_040_physics-based-weather-models-more-reliable-than-ai-for-extreme-events.php); [EGU26 abstract](https://meetingorganizer.copernicus.org/EGU26/EGU26-4301.html?pdf)
- **S2S.** ChaosBench (NeurIPS 2024 Datasets and Benchmarks, oral) has more than 460K frames, 60 variable channels, up to 45 years of data and 44-day leads (WeatherBench covers 15). Its headline result is that methods built for weather-scale forecasting fail at S2S and do worse than long-term climatological averages. It adds physics-based metrics. — [arXiv 2402.00712](https://arxiv.org/html/2402.00712v5); [NeurIPS proceedings PDF](https://proceedings.nips.cc/paper_files/paper/2024/file/4d3684dd7926754b48bc6cd99a840232-Paper-Datasets_and_Benchmarks_Track.pdf)
- **SubseasonalClimateUSA** (Microsoft Research) benchmarks operational dynamical models, classical baselines and ten ML methods for US subseasonal forecasting. — [Microsoft project page](https://www.microsoft.com/en-us/research/project/subseasonal-climate-forecasting/); [arXiv 2109.10399](https://arxiv.org/pdf/2109.10399v4.pdf)
- **Downscaling benchmarks.** CORDEX-ML-Bench (arXiv 2606.29172, June 2026) **[UNVERIFIED preprint]** evaluates 40 ML downscaling configurations over the European Alps, New Zealand and Southern Africa. Generative models consistently beat deterministic ones for precipitation. — [arXiv 2606.29172](https://arxiv.org/abs/2606.29172)
- RainShift (arXiv 2507.04930, 2025; per the search summary, later in Scientific Reports 2026) evaluates downscaling under geographic distribution shift. Spatial generalization varies substantially across models and regions. — [arXiv 2507.04930](https://arxiv.org/pdf/2507.04930v1.pdf)
- An intercomparison of generative precipitation downscaling (arXiv 2512.13987) found that diffusion models produce realistic fields but **underestimate the climate-change signal in extreme precipitation**. cGANs matched their skill, better predicted the climate-change response of extremes, and cost less to run. — [arXiv 2512.13987](https://arxiv.org/html/2512.13987v1)
- A GMD 2026 intercomparison of U-Net, WGAN and diffusion found all three preserve large-scale organization. They differ mainly at fine scales, in extremes and in spatial dependence. Diffusion has higher inference cost and is sensitive to its settings. — [GMD 19, 7545, 2026](https://gmd.copernicus.org/articles/19/7545/2026/)
- An RCM-emulation study (arXiv 2606.14570, June 2026) **[UNVERIFIED]** says diffusion reproduces the tails of the climatological distribution, but "progress is still required" for high-impact extremes. — [arXiv 2606.14570](https://arxiv.org/abs/2606.14570)

### Inferences (solo project cards)
- **P1. Probabilistic AI models on record-breaking extremes.** Rerun the Zhang et al. protocol on GenCast-class ensemble models and on the newer open models that the authors excluded. Data: WeatherBench 2 / ERA5, plus the published forecast archives where they exist. Metrics: hit rate and exceedance bias on records, CRPS restricted to tail events, threshold-weighted CRPS. Compute: evaluation only, so CPU plus storage. This is an explicitly flagged gap. Venues: GRL, AIES, Science Advances follow-ups, Climate Change AI and NeurIPS workshops.
- **P2. Simple post-hoc tail calibration of AI forecasts.** Examples: EVT/GPD-based tail correction, or quantile mapping conditioned on the climatological record. Test whether it closes the record-exceedance gap. Compute: one GPU or less. Success means a measurable reduction in record underestimation without degrading overall CRPS.
- **P3. S2S "beat climatology" study on ChaosBench.** Combine a climatology-plus-anomaly baseline with a small learned residual and ensemble calibration, and ask whether any ML model beats climatology plus damped persistence at weeks 3–6. Compute: one GPU at coarse resolution (1.5°). Venues: NeurIPS D&B follow-up, ICLR workshop, JAMES.
- **P4. Downscaling climate-change-signal fidelity.** Using CORDEX-ML-Bench or RainShift, test whether cheap conditioning tricks (warming-aware inputs, physics-informed loss on Clausius–Clapeyron scaling) close the gap where diffusion underestimates the extreme-precipitation change signal. Compute: one GPU for weeks, at regional scale.

### Gaps
- I did not retrieve 2025–2026 primary-source details for GraphCast, GenCast, Aurora, NeuralGCM or the WeatherBench 2 leaderboard in this session. Their status and URLs need separate verification. Known canonical locations (from background knowledge, not fetched): sites.research.google/weatherbench, and the GenCast and NeuralGCM Nature papers of 2024.
- I found no source assessing calibration (spread–skill) of AI ensembles specifically on extremes in 2026.
- Whether any 2026 paper has already evaluated GenCast-class models on record extremes is unconfirmed. Check before starting P1.

---

## Q2. Epidemiological and economic nowcasting with revised or delayed data

### Takeaway
Both fields have public, vintage-stamped data and well-established strong simple baselines: the FluSight median ensemble, and DFM/bridge models for GDP. In both, ML and foundation-model gains are contested. The frontier problem is **revision-aware, leakage-free forecasting**. In economics, papers from 2026 have only just begun to formalize it for time-series foundation models (TSFMs).

### Cited Findings
- **FluSight 2025–26.** The ensemble ranked 7th of 39 models and was one of 12 that consistently beat the baseline. Its 50% and 95% intervals **missed the late-December rise and the mid-January decline**. Models are grouped as STAT, MECH and AI/ML. — [CDC FluSight 2025–2026 Evaluation](https://www.cdc.gov/flu-forecasting/evaluation/2025-2026-report.html)
- **FluSight 2024–25.** The ensemble was among the most robust, but performance dropped during rapid change. At the first peak, only 6% of 2-week-horizon prediction intervals contained the observed values. — [CDC FluSight 2024–2025 Evaluation](https://www.cdc.gov/flu-forecasting/evaluation/2024-2025-report.html)
- From October 2025 the hub also accepts quantile nowcasts and forecasts of the share of ED visits attributed to influenza. This is a new target with little prior modeling. — [CDC 2025–26 report](https://www.cdc.gov/flu-forecasting/evaluation/2025-2026-report.html); [FluSight GitHub hub](https://github.com/cdcepi/FluSight-forecast-hub)
- Earlier seasons: the ensemble ranked 2nd by WIS in 2021–22 and 5th in 2022–23. Skill and 95% coverage degrade with horizon. — [PMC11282251](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11282251/)
- A German SARI study handled reporting-delay nowcasting with one central model because managing multiple data versions was a significant overhead for teams. — [arXiv 2407.19054](https://arxiv.org/html/2407.19054v1)
- **MACROCAST** (arXiv 2606.28670, June 2026) **[UNVERIFIED; self-reported]** argues that existing TSFMs leak in two ways: (1) the target series appear in their pretraining data; (2) they are trained on fully revised data rather than real-time vintages. On real-time FRED-MD it reports beating AR(1) on about 80% of series-horizon pairs, matching or beating Chronos-2, and beating BVAR and DFM. — [arXiv 2606.28670](https://arxiv.org/pdf/2606.28670); [HF papers](https://huggingface.co/papers/2606.28670)
- "Time-Series Foundation Models That Understand Data Revisions" (arXiv 2609.28576) **[UNVERIFIED]** frames how a pretrained model should use revision history and forecast named vintages. — [arXiv 2609.28576](https://arxiv.org/pdf/2609.28576)
- An IMF working paper (2025) ran six-country pseudo-real-time nowcasts. In most countries, traditional bridge and DFM models performed best, and complex nonlinear models overfit short GDP series. — [IMF WP 2025/252](https://www.imf.org/-/media/files/publications/wp/2025/english/wpiea2025252-source-pdf.pdf.md). By contrast, Babii, Ghysels and Striaukas report ML nowcasts of US GDP that beat or match the NY Fed nowcast. — [arXiv 2308.10993 (survey)](https://arxiv.org/pdf/2308.10993)
- Review: explainable ML for macro and financial nowcasting, with emphasis on uncertainty quantification. — [arXiv 2512.00399](https://arxiv.org/html/2512.00399v1)

### Inferences (solo project cards)
- **P5. Leakage audit of TSFMs on real-time vintages.** Compare Chronos-2, TimesFM and Moirai against AR, DFM and BVAR on ALFRED or Philadelphia Fed real-time vintages. Score against first release and against latest vintage separately. Test memorization by scoring on series released after each model's pretraining cutoff. Compute: inference only on CPU or one GPU. This is a natural replication of MACROCAST-type claims. Venues: International Journal of Forecasting, the NeurIPS time-series workshop, Journal of Applied Econometrics replication section.
- **P6. Turning-point calibration for FluSight.** Both 2024–25 and 2025–26 evaluations show interval coverage collapsing at peaks and turns. Ideas: a regime-aware conformal or quantile-recalibration wrapper over the public hub submissions, or post-hoc ensemble weighting. All component-model forecasts and the target data are public on GitHub. Compute: a laptop. Metrics: WIS and coverage at turning points. Venues: PLOS Comp Bio, Epidemics, the International Journal of Forecasting, the epiDAMIK workshop.
- **P7. Revision-aware nowcasting of the new ED-visit-fraction target.** Reporting-delay correction ("backfill") is the open ML problem. There is a natural link to the delay-aware nowcasting literature.

### Gaps
- I did not verify how the FluSight hub archives target-data vintages (as-of snapshots). Check the hub README before P6 and P7.
- I found no head-to-head published evaluation of TSFMs on FluSight. This is either an open opportunity or a gap in my search.

---

## Q3. Scientific ML: PDE surrogates, materials and chemistry, proteins, single-cell

### Takeaway
This is the richest area for "careful evaluation" papers. PDE-surrogate claims are documented as over-optimistic: 79% of papers used weak baselines. Single-cell foundation models fail to beat linear, "no change" and HVG baselines in several Nature-family papers. Protein language-model fitness prediction gets worse beyond mid-size. Materials and chemistry have very large new open datasets (OMol25), and the community leaderboards (Matbench Discovery) point to metric pitfalls.

### Cited Findings
**PDE surrogates**
- McGreivy and Hakim (Nature Machine Intelligence, 2024): 79% (60/76) of ML-for-fluid-PDE papers that claim to beat a numerical method compare against a weak baseline. Outcome-reporting and publication biases are widespread. Their proposed rules: compare at equal accuracy or equal runtime, and against an efficient numerical method. — [arXiv 2407.07218](https://arxiv.org/pdf/2407.07218); [OSTI](https://www.osti.gov/pages/biblio/2475825-weak-baselines-reporting-biases-lead-overoptimism-machine-learning-fluid-related-partial-differential-equations)
- A 2026 turbulence review cites roughly 80% weak-baseline usage in the studies it reviewed. — [arXiv 2610.35123](https://arxiv.org/pdf/2610.35123) **[UNVERIFIED]**
- **The Well** (PolymathicAI, NeurIPS 2024 D&B) is a 15 TB collection of 16 datasets: biology, fluids, acoustics, MHD, supernovae and more. It comes with a unified PyTorch API, baseline models and pretrained checkpoints such as an FNO for active_matter on Hugging Face. — [arXiv 2412.00568](https://arxiv.org/html/2412.00568v2); [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2024/hash/4f9a5acd91ac76569f2fe291b1f4772b-Abstract.html); [PyPI the-well](https://pypi.org/project/the-well/)

**Materials and chemistry**
- **Matbench Discovery** (Riebesell et al., Nature Machine Intelligence 2025) is a task-based benchmark of stable-crystal pre-screening with an online leaderboard. Universal interatomic potentials (UIPs) beat all other methods. Key caveat: accurate regressors can still give high false-positive rates when predictions sit near the 0 eV/atom hull boundary, so regression metrics mislead. — [arXiv 2308.14920](https://arxiv.org/html/2308.14920v3); [NMI PDF](https://perssongroup.lbl.gov/papers/Riebesell_et_al-2025-Nature_Machine_Intelligence.pdf)
- **OMol25** (Meta FAIR, May 2025) has more than 100M DFT calculations at ωB97M-V/def2-TZVPD covering about 83M unique systems: small molecules, biomolecules, metal complexes and electrolytes. Reported cost is about 6B CPU-hours. The **UMA** model is trained on more than 30B atoms across Meta's OC20–22, ODAC23, OMat24 and OMol25 datasets. — [arXiv 2505.08762](https://arxiv.org/abs/2505.08762); [Meta blog](https://ai.meta.com/blog/meta-fair-science-new-open-source-releases/); [LBL news](https://newscenter.lbl.gov/2025/05/14/computational-chemistry-unlocked-a-record-breaking-dataset-to-train-ai-models-has-launched/)
- A FAIR slide deck reports UMA-s-1 at a WTMAD-2 of 6.1 kcal/mol versus 9.3 for g-xTB. This is a slide-level figure, not peer-reviewed. — [Google Slides deck](https://docs.google.com/presentation/d/1em5nb9VjSFegCcgOa0VgKbbaWKEYOsR4/htmlpresent)

**Proteins (small-model niche)**
- Hou et al. (bioRxiv 2025; per the search summary, Nature Computational Science 2026): ProteinGym fitness prediction **declines beyond a certain size**. ESM2-650M and 3B beat 15B, xTrimoPGLM-3B beats 10B and 100B, and ProGen3-1B and 3B beat 10B and 46B. The authors attribute this to likelihoods shaped by factors unrelated to fitness. — [PMC12330683](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12330683/); [bioRxiv](https://www.biorxiv.org/content/10.1101/2025.04.25.650688.full.pdf)
- ProGen2: zero-shot fitness peaks at 764M parameters. — [arXiv 2206.13517](https://arxiv.org/pdf/2206.13517)
- "Reverse Distillation" (ICLR 2026) makes larger PLMs scale consistently on ProteinGym. — [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/a6856f0d57f95e78911d7eb6580d174a-Abstract-Conference.html)
- Proust (arXiv 2602.01845) is a causal PLM competitive with MLMs that need 50–200× its compute. It reports state of the art on ProteinGym indels against models up to 20× larger. — [arXiv 2602.01845](https://arxiv.org/pdf/2602.01845v1)
- Data-saturation scaling study: [arXiv 2507.22210](https://arxiv.org/html/2507.22210v1)

**Single-cell foundation models**
- Ahlmann-Eltze, Huber and Anders, Nature Methods 22:1657–1661 (Aug 2025): five foundation models and two other DL models do **not beat a "no change" baseline** on single perturbations. On double perturbations, all are worse than an additive baseline. A simple linear (gene × perturbation embedding) model is competitive. — [PMC12328236](https://pmc.ncbi.nlm.nih.gov/articles/PMC12328236/)
- Kedzierska et al., Genome Biology 26:101 (2025): zero-shot scGPT and Geneformer underperform HVG selection, Harmony and scVI on cell-type clustering and batch integration. — [Genome Biology](https://link.springer.com/article/10.1186/s13059-025-03574-x)
- PertEval-scFM (NeurIPS 2024 / bioRxiv): most models fail to beat simple baselines, especially on strong or atypical perturbations. — [bioRxiv](https://www.biorxiv.org/content/10.1101/2024.10.02.616248.full.pdf); [NeurIPS](https://neurips.cc/virtual/2024/102821)
- Late-2026 follow-ups **[UNVERIFIED]**: "How Far Can Linear Go? BiPert" (arXiv 2611.31227) and "Can We Trust In-Distribution Success? Locked Evaluation ... CRISPRi Perturbation Prediction" (arXiv 2608.00152), which reports transfer failure and sampling-depth entanglement. — [arXiv 2611.31227](https://arxiv.org/pdf/2611.31227); [arXiv 2608.00152](https://arxiv.org/pdf/2608.00152)

### Inferences (solo project cards)
- **P8. Equal-cost baselines on The Well.** Apply the McGreivy–Hakim rules (equal accuracy or equal runtime, and an efficient solver) to 3–5 datasets in The Well. Report the accuracy–runtime Pareto front of FNO, U-Net and the baselines against a coarse-grid classical solver. Compute: one GPU for weeks; The Well is streamable. Venues: NeurIPS D&B, ML4PS workshop, JCP.
- **P9. Matbench Discovery decision-boundary analysis.** Check whether leaderboard rank changes under cost-weighted or hull-proximity-aware metrics, and whether cheap UIP fine-tuning or uncertainty-gated screening reduces false positives near 0 eV/atom. Compute: inference with pretrained UIPs on one GPU. Venues: npj Computational Materials, Digital Discovery, AI4Mat workshop.
- **P10. Small PLMs plus cheap correction on ProteinGym.** Ask whether simple likelihood debiasing (length or family-depth normalization, MSA-free calibration) lets 35M–650M models match the best large ones. Hou et al. imply that likelihood confounds drive the inverse scaling. Compute: one GPU. Venues: MLSB and GEM workshops, Bioinformatics, PLOS Comp Bio.
- **P11. Single-cell "settle the debate" study.** The debate is active but already well populated: Nature Methods, Genome Biology, PertEval, and late-2026 follow-ups. A new contribution must be sharper, for example (a) a locked, pre-registered split protocol across Replogle, Norman and other public Perturb-seq sets, or (b) a test of whether newer scFMs (2025–26 releases) close the gap. **Risk: this area is getting crowded.**

### Gaps
- I did not retrieve The Well's baseline numbers or any 2025–26 papers that critique The Well's baselines specifically.
- I did not cover PDEBench status or a 2026 Matbench Discovery leaderboard snapshot.
- I could not verify the claim that the Hou et al. paper is in Nature Computational Science; it comes from a search summary.

---

## Q4. Low-resource languages, speech, and Earth observation

### Takeaway
Speech now has very broad public benchmarks (ML-SUPERB 2.0 with 149 languages and 93 varieties, FLEURS with 102 languages) and a big open model release (Omnilingual ASR with 1,600+ languages). Open problems sit in dialects and varieties, in independent verification of unseen-language claims, and in speech-LM robustness. In Earth observation (EO), the PANGAEA benchmark shows geospatial foundation models (GFMs) do not reliably beat a UNet with full labels. The debate is live and protocol-dependent, which makes it a good setting for a careful solo evaluation.

### Cited Findings
- **ML-SUPERB 2.0 challenge (Interspeech 2025):** 149 languages and 93 varieties. It adds fairness and dialect variation, with no fixed data or model restrictions. — [Interspeech 2025 paper](https://www.isca-archive.org/interspeech_2025/chen25h_interspeech.pdf); [arXiv 2509.07139](https://arxiv.org/html/2509.07139v1)
- **Omnilingual ASR (Meta, Nov 2025):** covers more than 1,600 languages, releases a corpus for 350 under-served languages, ships models from 300M to 7B, and claims to generalize to unseen languages from a few samples. These claims are self-reported. — [Meta AI blog](https://ai.meta.com/blog/omnilingual-asr-advancing-automatic-speech-recognition/)
- FLEURS: 102 languages, about 12 h of supervision per language. — [arXiv 2205.12446](https://arxiv.org/pdf/2205.12446). XEUS covers 4,057 languages, far beyond FLEURS and ML-SUPERB (102–143). — [arXiv 2407.00837](https://arxiv.org/pdf/2407.00837)
- LoASR-Bench (March 2026) **[UNVERIFIED]**: 25 languages in 9 families. Current SpeechLMs show limits on real-world low-resource speech. — [arXiv 2603.20042](https://arxiv.org/html/2603.20042v1)
- **PANGAEA** (arXiv 2412.04204, revised 2025): GFMs "do not consistently outperform supervised baselines," and UNet is especially strong with full labels. With 10% of labels, CROMA does best. — [arXiv 2412.04204](https://arxiv.org/html/2412.04204v2); [code](https://github.com/VMarsocci/pangaea-bench)
- **TerraMind (2025)** claims it is the first GFM to beat task-specific UNet and ViT on PANGAEA, by +1 pp mIoU unimodal and +4 pp multimodal. Caveats: the baselines were trained from scratch while the GFMs used a frozen encoder with an UperNet head, and results could not be reproduced on 2 of the 11 datasets. — [arXiv 2504.11171](https://arxiv.org/pdf/2504.11171)
- **Cryo-Bench (March 2026)** uses the PANGAEA protocol with 14 GFMs. A UNet gets the highest frozen-encoder average mIoU (66.38) against TerraMind (64.02). In few-shot settings, DOFA and TerraMind beat the UNet. — [arXiv 2603.01576](https://arxiv.org/html/2603.01576v1)

### Inferences (solo project cards)
- **P12. GFM vs UNet "protocol sensitivity" study.** Vary label fraction, head type (UperNet vs linear), frozen vs fine-tuned encoder, and tuning budget for the baselines across PANGAEA datasets. Report where the GFM advantage appears and disappears. This would directly address the PANGAEA/TerraMind/Cryo-Bench disagreement. Compute: one GPU for weeks (PANGAEA datasets are modest). Venues: CVPR EarthVision workshop, IGARSS, NeurIPS D&B, Remote Sensing of Environment.
- **P13. Independent unseen-language evaluation of Omnilingual ASR and XEUS.** Use dialect splits in ML-SUPERB 2.0 and community corpora such as Common Voice, and stratify by language family and script. Compute: inference plus small fine-tunes of the 300M models on one GPU. Venues: Interspeech, ACL/EMNLP Findings, the AfricaNLP and LoResMT workshops.

### Gaps
- I did not search satellite foundation-model benchmarks beyond PANGAEA (for example GEO-Bench, Copernicus-Bench) or 2026 leaderboard updates.
- I did not cover text-side low-resource NLP benchmarks (FLORES+, AfriBench and similar).

---

## Q5. Healthcare and EHR temporal ML (MIMIC-IV, eICU): leakage and temporal shift

### Takeaway
MIMIC-IV's anchor-year groups make temporal evaluation feasible. Evidence since 2022 shows that domain-generalization and adaptation methods do not beat ERM under temporal shift, and that random splits can pick the wrong model. A 2026 strand on prediction-time leakage, especially by LLM "clinical modeling agents," is new and still small.

### Cited Findings
- A Scientific Reports (2022) study using MIMIC-IV year groups found temporal shift largest for sepsis (maximum AUROC drop 0.090). DG and UDA methods did not produce models more robust than ERM. — [Sci Rep 2022](https://www.nature.com/articles/s41598-022-06484-1); [PMC8854561](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8854561/)
- Wild-Time includes a MIMIC-IV task in 3-year blocks with later-period OOD test sets. — [arXiv 2211.14238](https://arxiv.org/pdf/2211.14238)
- JMIR (Dec 2025): unsupervised temporal-shift measures on MIMIC-IV 2008–2019 used as early indicators of performance change. — [PMC12712564](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12712564/)
- A NeurIPS 2026 entry **[UNVERIFIED; details from search snippet]** compares ten algorithms for in-hospital mortality on MIMIC-IV v3.1 (n = 32,315). It argues random splits can choose the wrong model versus temporal validation. — [NeurIPS 2026 virtual](https://neurips.cc/virtual/2026/157905)
- LeakBench (arXiv 2610.26088) **[UNVERIFIED]** audits prediction-time leakage by clinical modeling agents on MIMIC-IV v2.2. MIMIC lacks a present-on-admission (POA) flag, so timing defines validity: early labs are valid, while whole-stay labs and length of stay leak. — [arXiv 2610.26088](https://arxiv.org/pdf/2610.26088)
- Related: [arXiv 2411.16346 "Towards Foundation Models" (EHR)](https://arxiv.org/html/2411.16346v1); [arXiv 2401.15290](https://arxiv.org/pdf/2401.15290v1.pdf)

### Inferences (solo project cards)
- **P14. Model-selection reversal under temporal vs random splits.** Run a systematic study across several MIMIC-IV and eICU tasks (mortality, AKI, sepsis, LOS) and a range of models, including EHR foundation models where weights are public. Quantify how often rankings flip. Compute: one GPU, mostly tabular or sequence models. Venues: ML4H, CHIL, JAMIA, npj Digital Medicine.
- **P15. Leakage linting for EHR pipelines.** Build an automated timestamp-validity checker and re-audit popular public MIMIC benchmark pipelines and LLM-agent-generated pipelines for prediction-time leakage. Credentialed PhysioNet access is required but free.

### Gaps
- I did not retrieve eICU-specific 2025–26 temporal-shift papers or the current state of EHR foundation models versus GBDT baselines (for example on EHRSHOT). Needs a follow-up.

---

## Q6. Which domains have active "foundation models fail vs simple baselines" debates a solo evaluation could settle?

### Takeaway
Ranked by how winnable the debate is for a solo researcher (my judgment):
1. Earth-observation GFMs vs UNet: live, protocol-dependent, cheap.
2. TSFMs vs econometric baselines on real-time vintages: new and under-evaluated.
3. Protein LM inverse scaling: mechanism still unclear.
4. PDE surrogates vs efficient solvers: a well-known critique, but few equal-cost replications on The Well.
5. AI weather vs NWP on extremes, for the probabilistic generation.
6. Single-cell perturbation and zero-shot: the strongest evidence, but increasingly crowded.

### Cited Findings
- Single-cell: deep perturbation models do not beat "no change" or additive baselines ([Nature Methods 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12328236/)); zero-shot scFMs lose to HVG, scVI and Harmony ([Genome Biology 2025](https://link.springer.com/article/10.1186/s13059-025-03574-x)).
- EO: PANGAEA says GFMs are not consistently better than a UNet ([arXiv 2412.04204](https://arxiv.org/html/2412.04204v2)). TerraMind claims the reverse, with protocol caveats ([arXiv 2504.11171](https://arxiv.org/pdf/2504.11171)). Cryo-Bench finds a UNet best with frozen encoders and GFMs better in few-shot ([arXiv 2603.01576](https://arxiv.org/html/2603.01576v1)).
- Macro: bridge and DFM models top most countries in the IMF's pseudo-real-time study ([IMF WP](https://www.imf.org/-/media/files/publications/wp/2025/english/wpiea2025252-source-pdf.pdf.md)). TSFMs face leakage from pretraining and from revised data ([MACROCAST, UNVERIFIED](https://arxiv.org/pdf/2606.28670)).
- PDE: 79% of papers use weak baselines ([NMI 2024](https://arxiv.org/pdf/2407.07218)).
- Proteins: mid-size PLMs beat 10–100B models on fitness ([Hou et al.](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12330683/)).
- Weather: NWP beats AI on record extremes, but probabilistic AI models are untested there ([arXiv 2508.15724](https://arxiv.org/abs/2508.15724)).
- S2S: weather-scale ML loses to climatology ([ChaosBench](https://arxiv.org/html/2402.00712v5)).

### Inferences
- Cross-cutting recipe for a solo paper: (1) a public benchmark; (2) a strong, tuned simple baseline (linear, climatology, UNet, DFM, coarse solver); (3) equal-cost or locked, pre-registered protocols; (4) stratification by regime (extremes, turning points, unseen languages, hull-proximal crystals, strong perturbations). In each domain above, the failure concentrates in the tail or under shift, not in the average metric.
- Lowest-compute, highest-clarity picks: P5 (TSFM vintage audit), P6 (FluSight turning-point recalibration), P12 (GFM protocol sensitivity) and P1 (probabilistic AI on record extremes). All are mostly evaluation work on public data.

### Gaps
- Competition intensity, meaning how many groups already work on each card, cannot be measured from search snippets. Run a targeted arXiv/OpenReview check before committing to any project, especially P1, P11 and P12.
- Several key 2026 items (MACROCAST, BiPert, LeakBench, CORDEX-ML-Bench, LoASR-Bench, the turbulence review, the NeurIPS 2026 MIMIC entry) were seen only in search results and not fetched. Their claims and even their arXiv IDs should be verified.
