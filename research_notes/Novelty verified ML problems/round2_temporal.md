# Round 2: adversarial prior-art review of S1 (RevisionPFN) and S2 (frequency vs recency of superseded facts in Pythia)

Reviewer: independent second pass, 2026-12-06. Round 1 is in `continual_temporal_novelty.md` (T4 and NEW CANDIDATE). The goal here was to kill both ideas.

## Summary

| Idea | Round-1 verdict | Round-2 verdict | Confidence that no prior work does what remains |
|---|---|---|---|
| S1 RevisionPFN | ALIVE (narrow) | **NARROWED, heavily.** The epidemic reporting-triangle arm is effectively pre-empted. Macro vintages and claims triangles remain open. | Epidemic arm: **low** (it is taken). Macro-vintage / cross-domain revision-prior PFN: **medium**. |
| S2 Frequency vs recency (Pythia) | ALIVE (narrow) | **ALIVE (narrow), not killed.** Many adjacent results establish frequency effects and recency effects separately. None disentangles them per fact for superseded facts. | **medium** |

---

## S1: RevisionPFN

### The new near-kill: Abbott et al., "Fine-tuning a time series foundation model on synthetic infectious disease surveillance data" (Nov to Dec 2026)

- Source: a public GitHub working paper at https://github.com/seabbs/bdbv-hub-modelling. The text is in `paper/main.qmd`; its project page is samabbott.co.uk/bdbv-hub-modelling/foundation/ (the host is blocked in this sandbox). The Zenodo software DOI is 10.5281/zenodo.23942616. The commits on `paper/main.qmd` run from 2026-11-30 to 2026-12-05. No arXiv or medRxiv version was found yet. The abstract still has placeholder results ("[outperformed / matched]"), so a preprint is likely imminent.
- **Full text read** (`main.qmd`, about 94 KB).
- What it does:
  - It LoRA fine-tunes Chronos-2 on simulated surveillance data from a Python/PyRenew port of the **epinowcast** generative model.
  - The model gets **the reporting triangle as one series per place × reporting delay**, plus learned attention biases.
  - It nowcasts and forecasts **the final count** (target = the count as reported T days after the reference date).
- The simulation prior is layered:
  - renewal infections;
  - ascertainment;
  - time-varying reporting delays;
  - "report days, weekday effects, backlogs, outages, **revisions that can take a release above the final count, over-reporting that is later withdrawn** … and how often data are released";
  - hierarchy across places and age groups.
- It also trains on blocks where releases start late (backfill), and on blocks with no delay information.
- Training and comparisons:
  - Training explicitly cites PFN and ForecastPFN as motivation (Müller 2022, Hollmann 2025, Dooley 2023).
  - Baselines are zero-shot Chronos-2 (with and without a baselinenowcast input) and baselinenowcast extended to forecast.
  - Evaluation covers held-out simulations, the German COVID-19 hospitalisation nowcast hub (where epinowcast-style models competed) and the real-time Ebola (BDBV) hub.
- Its discussion says Mantis has "no releases or revisions", so it claims the revision-aware simulator as its own contribution.
- **Consequence for S1:** "an amortized model meta-trained on a synthetic reporting-delay/revision prior that nowcasts mature values from the triangle in-context, evaluated against epinowcast-type models on reporting triangles" is now essentially done for epidemic data. The remaining difference (a PFN trained from scratch vs. a TSFM fine-tuned on the prior with a proper scoring rule) is an architecture and engineering choice. Reviewers will not accept it as the novelty.

### Other new evidence found this round

- **Mantis 2** (arXiv 2611.16935, Nov 2026; and Mantis, PNAS 2026 / 2508.12260). *Grep-read.* A foundation model trained on about 20k simulated outbreaks whose observation process includes "underreporting, reporting delays". It forecasts only and **does not take triangles or vintages as input**. Not a kill.
- **IFoA ADSWP "tabpfn-reserving"** (GitHub, Sept 2026, Prior Labs TabPFN-3.5 hackathon). *README and the 83 KB prior-art FINDINGS read.*
  - It runs **off-the-shelf TabPFN-3.5 zero-shot on CAS loss triangles**, using hand-built development-factor features and comparing against Chain Ladder, Mack and the ODP bootstrap.
  - Result: **it loses.** Median APE is 162.6% vs 121.3%, 90% coverage is 78%, and there is a +3.2% per-step extrapolation bias.
  - Its own systematic prior-art search finds "**no evaluation of a foundation model on loss triangles at all**" before it.
  - For S1 this is helpful twice over:
    - it is the "trivial baseline" (round-1 risk (d)), and it fails;
    - it shows that **no one has trained a triangle-prior PFN for reserving**.
  - It must be cited.
- **Delphi-RF** (Tang, Rumack, Wilder, Rosenfeld, PLoS Comp Bio 2025; doi 10.1371/journal.pcbi.1013709). A nonparametric quantile-regression revision forecaster that outputs distributions of finalized values from the revision history. Required baseline; not amortized.
- **Back2Future** (Kamarthi et al., NeurIPS 2021, arXiv 2106.04420). A neural backfill-refinement model trained on real revision histories. Required neural baseline.
- **Wilsens, Antonio, Claeskens** (arXiv 2512.07335). ML or neural networks inside EM for nowcasting. Already in round 1.
- **NowcastPNN** (Koemen et al. 2025, medRxiv 10.1101/2025.05.05.25326971). An attention-based probabilistic neural network for dengue nowcasting, trained per dataset. Not amortized.
- **Extended Deep Triangle** (arXiv 2402.10421, NAAJ 2025). Pre-trains an RNN on observed triangles and fine-tunes on GAN-synthetic triangles. It is the closest "synthetic triangle" neural reserving work, but it is per-portfolio, not an in-context prior.
- **"Retrospective Evaluation of Backfill Estimation Models" (NHSN, 2026)** and the **LSE Release-Augmented DFM**. Classical baselines.
- **Forecasting in the Fog** (arXiv 2608.09033). ML on ALFRED vintages for inflation forecasting. It does not nowcast revisions.
- **Survival PFNs** (SurvPFN 2606.04564, SurvivalPFN 2605.15488, Survival In-Context 2603.29475). PFNs for right-censored data exist. A reviewer may cite them as "PFNs for incomplete-observation targets already exist". They are a different object from triangles.
- **VINTAGE-TS** (2609.28576) and **MACROCAST** (2606.28670). Re-confirmed: 0 and 2 citers, respectively. MACROCAST's citers are 2611 "Reading or Remembering? Temporal contamination" and "Beyond Average Accuracy …", both irrelevant.

### What remains of S1 (precise)

1. **Macroeconomic real-time vintages.** This means a model meta-trained on a synthetic prior over statistical-agency revision processes:
   - news vs noise revisions (Jacobs–van Norden);
   - Kishor–Koenig dynamics;
   - scheduled annual and benchmark revisions, including definitional level shifts;
   - publication lags and mixed-frequency releases.

   Given an ALFRED vintage triangle in context, it outputs the predictive distribution of mature or final values of already-published quarters. Baselines are JvN/KK (`reviser`), 2607.05882, Delphi-RF, MACROCAST and VINTAGE-TS. No amortized or synthetic-prior model does this yet. VINTAGE-TS explicitly leaves it open, and MACROCAST treats revisions only as noise.
2. **Claims reserving / IBNR.** A triangle-prior PFN where off-the-shelf TabPFN demonstrably fails (IFoA 2026), evaluated on the CAS Loss Reserve Database against Mack, ODP and chain ladder.
3. **One revision prior across domains**: a single model for macro, epidemic and insurance triangles, with a transfer study. This is the only way to keep an epidemic component. It must cite Abbott et al. and treat them as the epidemic-domain prior art and baseline.

### How a reviewer would attack it

- "This is Abbott et al. (fine-tuned TSFM on simulated revision triangles) plus MACROCAST (PFN-style macro TSFM), applied to ALFRED. Incremental."
- "A PFN vs a TSFM fine-tuned on the simulator is a design choice, not a contribution."
- "The macro prior is misspecified: benchmark revisions are structural and rare, there are only about 60 ALFRED series with long vintage histories, and evaluation is tiny." The power concern is real.
- "Gains over KK/JvN on GDP revisions are small because revisions are hard to predict (the news component is unforecastable by construction)." Expect near-ties.
- **Scoop risk.** The Abbott group explicitly lists future work on proportions and on emulating slow packages. The MACROCAST and VINTAGE-TS authors are one step from the macro version.

**Verdict S1: NARROWED.** Drop the epidemic-only framing entirely. A paper is viable only as (1) and/or (2), with Abbott et al. and IFoA tabpfn-reserving cited prominently. Confidence that no prior work does the macro-vintage revision-prior PFN: **medium**. For the epidemic arm the confidence is **low**, because it is taken.

### S1 query log (round 2)

- **WebSearch (extended):**
  - "neural network claims reserving transformer pretrained on synthetic loss triangles in-context learning"
  - "amortized Bayesian inference nowcasting reporting delays neural posterior estimation BayesFlow epidemic"
  - "foundation model pretrained synthetic reporting triangles nowcasting right-truncated counts zero-shot" (this one surfaced the seabbs repo)
  - "\"Fine-tuning a time series foundation model on synthetic infectious disease surveillance data\""
  - "TabPFN actuarial claims reserving chain-ladder in-context learning tabular foundation model insurance 2026" (this one surfaced IFoA tabpfn-reserving)
- **WebSearch (standard):**
  - "Chronos-2 fine-tuned nowcasting reporting triangle Ebola baselinenowcast foundation model"
  - "deep learning nowcasting reporting delays neural network trained on simulated reporting triangles COVID hospitalizations"
  - "TabPFN nowcasting backfill revisions surveillance data final value prediction"
  - "neural posterior estimation nowcasting reporting delays simulation-based inference right truncation 2026"
  - "machine learning predict revisions to GDP or payrolls final estimate from first release central bank working paper"
  - "revision vintage transformer OR foundation model OR in-context macroeconomic data revisions predict mature value arXiv 2026"
  - "deep learning model of data revisions news noise Jacobs van Norden neural network real-time vintages final release nowcast"
  - "synthetic loss triangles pretraining foundation model loss reserving IBNR simulation-trained neural network zero-shot"
- **arXiv API:**
  - `au:Dudley AND abs:Mantis`
  - `abs:Mantis AND abs:"foundation model"`
  - `abs:nowcast* AND abs:"reporting triangle"` (0)
  - `abs:nowcast* AND abs:"foundation model"`
  - `abs:"reporting delay" AND abs:"foundation model"`
  - `abs:"data revisions" AND abs:"machine learning"` (0)
  - `abs:"data revisions" AND abs:neural` (0)
  - `abs:"real-time data" AND abs:revisions AND abs:forecast*`
  - `abs:vintage* AND abs:revision*` (0)
  - `abs:"loss reserving" AND abs:transformer`
  - `abs:reserving AND abs:"in-context"` (0)
  - `abs:"loss triangle*"`
  - `abs:revision* AND abs:"first release"` (0)
  - `abs:"claims reserving" AND (transformer|foundation|attention)`
  - `abs:IBNR AND (neural|transformer|deep learning)`
  - `all:nowcasting AND all:"reporting delays" AND all:neural` (0)
  - `all:nowcasting AND all:"meta-learning"`
  - `all:backfill AND all:revision AND all:forecasting` (Back2Future)
  - `all:"prior-data fitted" AND all:survival`
  - `all:"prior-fitted" AND all:censor*`
  - `all:"in-context" AND all:"chain ladder"`
  - `all:"amortized" AND all:"reporting delay"` (0)
  - `all:nowcast* AND all:"in-context"`
  - `all:nowcast* AND all:PFN` (0)
  - `all:"reporting triangle"`
  - `all:"right-truncat*" AND all:transformer` (0)
  - `all:"synthetic prior" AND all:"measurement error"` (0)
- **OpenAlex:**
  - "machine learning prediction of GDP data revisions final release"
  - "neural network forecasting data revisions real-time vintages" (this one surfaced Delphi-RF and VINTAGE-TS)
  - "transformer loss reserving claims development triangle"
  - "synthetic triangles pretrained neural network reserving"
  - "Baseline nowcasting methods for handling delays …"
- **Semantic Scholar:** rate-limited (HTTP 429 on 3 of 4 queries).
- **Citation chase (OpenAlex `cites:`):**
  - Delphi-RF W4416430132: 7 citers, none neural or amortized.
  - MACROCAST W7166715826: 2 citers, irrelevant.
  - VINTAGE-TS W7214296758: 0 citers.
  - baselinenowcast W4415926979: 8 citers. These include "Integrating nowcasts into an ensemble … SARI Germany" and "Leakage-Free Spatiotemporal Count Forecasting"; none is amortized on a revision prior.
- **Full or near-full texts read:**
  - Abbott et al. `main.qmd` (full);
  - IFoA tabpfn-reserving README and `results/prior-art/FINDINGS.md` (head);
  - Mantis 2 2611.16935 (grep).
- **Unreachable hosts:** r-bloggers.com, samabbott.co.uk, casrai.org, bis.org, allenai.org.

---

## S2: Frequency vs recency of superseded facts in Pythia

### Closest work found this round (beyond round 1)

1. **Kairos / Fabre et al., "Understanding Data Temporality Impact on LLM Pre-training"** (arXiv 2605.22769, ICML 2026). *Full text grep-read.* It trains 6B models on chronologically ordered vs shuffled CommonCrawl and gets a "recency peak" from ordering. It *attributes* the shuffled model's preference for older data to "increased factual repetition" and says "fully disentangling the specific impact of each factor remains a subject for future work." This is an **intervention on order, not a per-fact frequency-vs-recency decomposition.** It is the strongest adjacent paper, and it supports the gap.
2. **Palimpsestic memorization** (Kuditipudi et al., arXiv 2510.19796). *Full text grep-read.* It shows, using Pythia and OLMo, that "models are more likely to memorize data seen later in training". That is a **recency effect from training order**, but for verbatim sequences and with no conflicting values.
3. **Lesci et al., "Causal Estimation of Memorisation Profiles"** (ACL 2024, arXiv 2406.04327). A difference-in-differences design that uses Pythia's random data order to estimate memorisation as a function of time since exposure. This is the **methodological precedent** for using Pythia's order as a natural experiment. A reviewer will cite it, together with palimpsest, as "recency in Pythia is known".
4. **Hubble** (arXiv 2510.19811, ICLR 2026). *Grep-read.* A controlled insertion study: frequency relative to corpus size drives memorization, and "timing runs" show that data without continued exposure is forgotten. It covers **frequency and timing, but for inserted sensitive text**, with no competing old/new values.
5. **Dated Data** (Cheng et al., COLM 2024, arXiv 2403.12958). *Grep-read.* It includes Pythia. Effective cutoffs lag because **old document versions are over-represented** (CommonCrawl temporal bias, dedup failures), counted by matching Pile documents to Wikipedia versions. This is a **frequency-of-old-versions explanation at document level**, with no recency or training-order analysis.
6. Further adjacent work found this round:
   - **Fresh in memory** (2509.14223): training-order recency is linearly decodable, using synthetic sequential fine-tuning.
   - **When Context Changes** (2609.38866): in-context stale binding, including Pythia.
   - **Detecting Outdated Knowledge** (2605.09195): probes.
   - **Point-in-Time TVS** (AACL 2026).
   - **Where Knowledge Collides** (2601.09445): mechanistic intra-memory conflict.
   - **How Training Data Shapes Parametric vs In-Context** (2510.02370): intra-document inconsistency.
   - **Facts Fade Fast** (EMNLP Findings 2025): outdated medical knowledge.
   - **Specialists Learn Faster** (2610.13835): this was in round 1.

   None runs a per-fact regression of old-vs-new preference on pretraining counts and last-exposure step.

### Verdict S2: ALIVE (narrow)

What survives: on **naturally occurring** facts that changed within the Pile's span, a **per-fact** decomposition. The outcome is old vs new preference at final and intermediate checkpoints. The predictors are:

- the counts of the (subject, old value) and (subject, new value) co-occurrences;
- the **training step of the last exposure** (and the exposure profile) for each value, taken from Pythia's public batch order.

It needs no training.

Additional design leverage, worth claiming:

- **PolyPythias** (different data-order seeds, 14M–410M) give *exogenous* variation in recency at fixed frequency. This is a clean causal handle that observational Pythia alone lacks.
- **Standard vs deduped Pythia** varies frequency at a near-fixed order.

How a reviewer would attack it:

- **Collinearity.** In shuffled single-epoch training, any value mentioned more than about 50 times has its last exposure within the final few percent of steps. Recency then only varies for rare values, so "recency" is identifiable mainly in the low-count tail. This is where the PolyPythia seed variation is essential.
  - PolyPythia models (≤410M) may not know office holders at all, so there may be little signal.
- **Deduped Pythia trains for about 1.5 epochs**, which complicates last exposure.
- **Lesci 2024 + palimpsest + Hubble already show recency, and Chang 2024 + LMEnt + Dated Data already show frequency.** The combination could be called incremental unless the *competition between two values* yields a non-obvious result, such as a crossover or recency dominating only above a count threshold.
- **Co-occurrence counts are a noisy proxy** for "assertion of value as current". "Former president X" is a mention of X but an assertion of the new state. This needs assertion-level tagging (e.g., by an LLM classifier on retrieved Pile snippets).
- **Small fact set.** The number of facts that changed between about 2015 and 2020 and that Pythia-6.9B/12B knows may be in the low hundreds, so statistical power is a concern.
- **Scoop risk.** The PTC authors (2606.20959) explicitly defer exactly this. The Kairos authors defer disentangling. The LMEnt authors have the infrastructure (entity-annotated corpus plus checkpoints).

Confidence that no prior work does it: **medium**.

### S2 query log (round 2)

- **WebSearch (extended):**
  - "Pythia training data order recency vs frequency outdated facts knowledge conflict pretraining checkpoints"
  - "language model prefers old or new value of changed fact depends on pretraining frequency and recency of exposure, temporal knowledge conflict within pretraining corpus"
  - "last exposure training step predicts fact recall forgetting Pythia OLMo batch order real facts counterfactual data order analysis"
- **WebSearch (standard):**
  - "infini-gram counts old vs new answer pretraining corpus predicts outdated answer language model head of state changed"
  - "OLMo checkpoints temporal facts outdated answers training dynamics Dolma data order stale knowledge recency effect pretraining"
  - "\"recency bias\" pretraining data order language models later documents dominate factual recall conflicting facts"
  - "Pythia Pile outdated office holder answers co-occurrence counts previous president prime minister training data order analysis 2026"
  - "\"Causal Estimation of Memorisation Profiles\" Pythia training order difference-in-differences follow-up factual knowledge recency"
- **arXiv API:**
  - `abs:Pythia AND abs:"outdated"`
  - `abs:Pythia AND abs:temporal AND abs:knowledge` (0)
  - `abs:"training order" AND abs:knowledge AND abs:"language model"`
  - `abs:"data order" AND abs:factual`
  - `abs:recency AND abs:pretraining AND abs:fact*`
  - `abs:"knowledge acquisition" AND abs:pretraining AND abs:checkpoints`
  - `ti:"Dated Data"`
  - `ti:Hubble AND abs:memorization`
  - `abs:"effective cutoff"`
  - `abs:infini-gram AND abs:temporal` (0)
  - `abs:"pretraining data" AND abs:"outdated" AND abs:frequency` (0)
  - `abs:"superseded" AND abs:"language model"`
  - `abs:PolyPythia* AND abs:fact*` (0)
  - `abs:recency AND abs:memorization AND abs:Pythia` (0)
  - `abs:"temporal knowledge" AND abs:"pretraining data" AND abs:frequency` (0)
  - `abs:"intra-memory conflict"`
  - `abs:"knowledge conflict" AND abs:Pythia`
  - `abs:forgetting AND abs:pretraining AND abs:"factual knowledge" AND abs:checkpoints` (0)
- **OpenAlex:**
  - "frequency recency pretraining exposure outdated facts language model"
  - "Pythia checkpoints temporal knowledge changing facts training dynamics"
  - "pretraining corpus counts old new answer temporal knowledge conflict language model"
- **Citation chase (OpenAlex `cites:`):**
  - PTC W7165639647: 6 citers, none relevant (ViAdminShift is a benchmark only).
  - LMEnt W4417414093: 6 citers, including "Pretraining Data Statistics Shape the Phases of Learning Entity Comparison" (2611.16882) and Hubble.
  - Kairos W7204383257: 3 citers, including "Specialists Learn Faster".
  - Palimpsest W4416248756: 17 citers, including "Fresh in memory" and "Why Larger Models Learn More"; none is about superseded facts.
  - 2601.03858 W7119472079: 3 citers, irrelevant.
  - Chang et al. 2024 W4415797451: 157 citers scanned by title. The temporal or forgetting hits were Point-in-Time TVS, Facts Fade Fast, Exploring Forgetting in Pre-Training, Time Course MechInterp and DYNAMICQA. None is a kill.
  - Dated Data W4393027756: 156 citers scanned. Hits were Detecting Outdated Knowledge, Time-Incremental CPT, CHEW, TiC-LM and HindsightBench. None is a kill.
- **Full or near-full texts read:** Kairos 2605.22769, Hubble 2510.19811, Palimpsest 2510.19796 and Dated Data 2403.12958 (all grep-read).

---

## Completion pass (after the rate-limit interruption, 2026-12-06)

### S1: extra checks requested by the coordinator

- **Does Abbott et al. cover macro or insurance?** No. I read the full `paper/main.qmd` and grepped `paper/si.qmd` (120 KB) for econom, GDP, ALFRED, vintage, insurance, actuar, reserv, claims and macro. The only hits were:
  - a generic sentence in the Discussion: "a case study for adding domain knowledge to foundation models in other fields where a well-tested generative model of the data exists";
  - one citation each to ForecastPFN and Müller 2022.

  The scope is strictly infectious-disease counts. Its stated future work is proportions, other TSFMs, Mantis, emulating epinowcast, and training on the not-yet-reported remainder.
- **IFoA tabpfn-reserving `results/prior-art/FINDINGS.md`, scanned in full by section headers and grep:**
  - It lists **"Fine-tuning on actuarial triangles"** under §5b "Out of scope". It also rejects "Sampling-based tail stress tests (synthetic triangles)" and "Adopting Drift-Resilient TabPFN".
  - Its search (about 30 arXiv/Crossref/OpenAlex queries) found **no evaluation of a foundation model on loss triangles** apart from its own zero-shot one.
  - The only TabPFN-in-insurance paper it found is Deprez, Verbeke and Verdonck 2026 (arXiv 2605.22892, pricing, negative), which "names reserving as future work".
  - The nearest in-context insurance work is the In-Context Learning Enhanced Credibility Transformer (Padayachy, Richman, Scognamiglio, Wüthrich, arXiv 2509.08122). That is a pricing model trained on insurance data, not a triangle prior.
  - So **no synthetic-triangle-prior PFN or fine-tuned TSFM for reserving exists** as of Sept to Dec 2026.
- **Extra arXiv checks:**
  - `all:reserving AND all:Chronos`: 0 relevant hits.
  - `all:reserving AND all:"foundation model"`: only 2609.14576, "Towards foundation models for insurance risk modelling". It is a review and proposal paper covering language, vision, time-series and tabular models, and it builds no triangle model.
  - `all:ALFRED AND all:"foundation model"`: only VINTAGE-TS and MACROCAST.
  - `all:ALFRED AND all:revisions`: VINTAGE-TS, Forecasting in the Fog and MACROCAST.
  - `all:TabPFN AND all:insurance`: Deprez 2026 and 2611.29789 (weighted regression).

  No 2026 paper covers macro-vintage revision priors or claims triangles with a PFN or a fine-tuned TSFM.
- **S1 verdict unchanged: NARROWED.** The epidemic arm is pre-empted by Abbott et al. (low confidence of novelty). The macro-vintage arm and the claims-reserving arm remain open. Confidence is **medium** for macro and **medium-high** for reserving: there is a documented negative zero-shot TabPFN result and an explicit "out of scope" note from the only group that tried.

### S2: citation chase on the three closest papers (OpenAlex `cites:`)

- **PTC 2606.20959 (W7165639647).** 6 citers: Lost in Delegation, ViAdminShift, New Evidence Same Choice, BEFORE THE FLIP, Reachability Is Not Realization, PA3. None is a frequency-vs-recency analysis.
- **Kairos 2605.22769 (W7204383257).** 3 citers:
  - LLM Evaluation is a Forecasting Problem;
  - Specialists Learn Faster (2610.13835): synthetic overwrite updates, already in round 1;
  - Synthetic Persona Pretraining.

  None is about superseded facts with per-fact disentangling.
- **Lesci et al. 2406.04327 (W4402671154).** 46 citers scanned. The relevant ones are:
  - **"A Retraining-Free Framework for Analyzing Training Order Effects in LLMs"** (EMNLP Findings 2026). Taylor-approximated Adam lets it estimate parameters under arbitrary sample orders, and it studies how sample *position* affects memorization and generalization. It is a potential *tool* for S2's counterfactual-order analysis, not a superseded-fact study. **Cite it, and consider it as a method.**
  - Palimpsest (2510.19796), Hubble (2510.19811) and PolyPythias (W4415098724). All are already noted.
  - "Beyond frequency: The role of redundancy in LLM memorization" (Applied Soft Computing 2026). Frequency vs redundancy in memorization; no abstract in OpenAlex; not temporal facts.
  - "From Training Exposure to Membership Evidence" (2610.41732). An OLMo 2 insertion study.
  - Lesci's PhD thesis (Cambridge 2025, doi 10.17863/cam.131697). It covers memorisation, tokenisation bias and the effect of when examples are seen; its chapters build on the DiD work. No superseded-fact analysis is described.
  - "Why Larger Models Learn More" (2605.29548).

  None does a per-fact old-vs-new frequency-vs-recency decomposition.
- **S2 query count:**
  - WebSearch: 3 extended and 5 standard (8 total);
  - arXiv API: 18;
  - OpenAlex: 3 searches plus citation chases on 8 papers (PTC, LMEnt, Kairos, Palimpsest, 2601.03858, Chang 2024, Dated Data and Lesci 2024).

  That is at least 29 distinct queries.
- **S1 query count:** 13 WebSearch, about 32 arXiv API, 5 OpenAlex and 4 citation chases, so at least 50.
- **S2 verdict unchanged: ALIVE (narrow), medium confidence.** One addition to the attack list: a reviewer may point to the retraining-free order-effects framework (EMNLP Findings 2026) and Lesci's DiD as existing ways to estimate position effects. The S2 paper should *use* them (for example, DiD on PolyPythia seeds) rather than claim the method as new.
