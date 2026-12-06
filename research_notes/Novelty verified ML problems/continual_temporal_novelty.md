# Adversarial prior-art review: continual/temporal ideas T1–T4 (December 2026)

Reviewer stance: try to kill each idea. Only full-text-checked claims are stated as facts. Search date: 2026-12-06.

Access notes: WebFetch could not resolve arxiv.org in this session, so all arXiv searches went through the arXiv export API (`export.arxiv.org/api/query`, field-restricted `abs:`/`ti:` queries; equivalent to the arXiv search page) using curl. Full texts came from `arxiv.org/html/<id>`, also fetched with curl. OpenAlex (`api.openalex.org/works?search=`) and the Semantic Scholar citations endpoint worked. S2 citation lists for very new papers are incomplete (for example, TiC-LM shows only 23 citers).

## Summary of verdicts

| Idea | Verdict | Main killers / narrowers |
|---|---|---|
| T1 Updating is not overwriting | **NARROWED (strongly)** | 2601.03858 (CPT on revised Wikipedia docs; *pretraining entity frequency is the strongest predictor of update acquisition/retention*), LMEnt 2509.03405 (orig-answer co-occurrence frequency → rigidity to editing), PTC 2606.20959 (stale-but-recoverable class on Wikidata position-holder transitions), Future of Facts 2605.27564 ("multi-verse" = blend), EvolvingQA, Specialists 2610.13835 |
| T2 Date-keyed fast/slow memory | **NARROWED (combination untested, strong negative priors)** | 2609.03900 (fast/slow LoRA hierarchy with periodic consolidation on a 24-month Wikidata changed-fact stream), Engram Injection 2610.15882 (dated facts in parametric memory + clock conditioning, 0/62 version selection), TiMoE 2508.08827, SMF 2510.15103 |
| T3 Conformal under label revisions | **NARROWED (chargeback case KILLED)** | Adaptive Conformal Risk Control for Payment Fraud under Delayed Feedback (AJFA, Nov 2026; IPCW over label ages, guarantee on matured loss), Sesia et al. JRSSB 2024 + 2501.18060 (estimated noise model → clean-label coverage), Cohen et al. 2509.15120 (regression deconvolution), NR-OCP 2501.18363, 2607.05882 (later-release predictive intervals from revision histories) |
| T4 RevisionPFN | **ALIVE but narrow (NARROWED by MACROCAST and VINTAGE-TS)** | MACROCAST 2606.28670 (PFN-style TSFM, synthetic pretraining + vintage-specific sims; revisions only as noise augmentation), VINTAGE-TS 2609.28576 (says mature-value nowcasting is open; no real experiments run) |
| NEW: frequency vs recency of exposure as the cause of stale answers | **ALIVE (narrow)** | PTC 2606.20959 explicitly defers this. LMEnt, 2601.03858 and Kairos 2605.22769 are adjacent but differ. |

---

## IDEA T1: "Updating is not overwriting"

### Verdict: NARROWED (strongly; the headline novelty claim as stated is false)

The claim "no paper links update failure in continual pretraining to pretraining frequency" is **false**. What remains is the specific *per-fact 4-way outcome taxonomy* (overwrite / stale / blend / correctly-dated) on a *month-by-month natural stream*, linked to the frequency of the **old value** (not the entity) counted exactly in the Pile.

### Evidence (full text read where marked)

1. **arXiv 2601.03858, "What Does Loss Optimization Actually Teach, If Anything? Knowledge Dynamics in Continual Pre-training of LLMs"** (Jan 2026). *Full text read.* https://arxiv.org/html/2601.03858
   - Builds 10k **up-to-date Wikipedia revisions of documents drawn from Dolma** (OLMo's pretraining corpus) and replaces the pretraining documents with their latest revisions. This is CPT on *changed* facts in an open-data model.
   - RQ3, "How does pre-training frequency shape the learnability of knowledge?": "Entity frequency is the strongest predictor of whether updated knowledge is ever acquired or retained." Entities are split into high/low Dolma frequency groups by NER document counts. High-frequency entities show acquisition–forgetting cycles; low-frequency entities show almost no learning.
   - Probes are scored by ROUGE-1 recall. There is **no per-fact old-vs-new outcome classification**, **no old-value frequency** (frequency is per *entity*, by document count), and **no month-by-month stream** (a single revised corpus trained for 10 epochs). Models are OLMo-7B-Instruct and LLaMA 1B/8B, not Pythia.
   - This is the main threat. Your frequency link must be framed as *old-value / old-triple* frequency versus *entity* frequency, and as an outcome taxonomy rather than aggregate recall.
2. **arXiv 2509.03405, LMEnt (TACL 2026)**. *Full text grep-read.* https://arxiv.org/html/2509.03405
   - Section 6.3: in-context editing success falls when the (subject, original answer) co-occurrence frequency in pretraining is high. "As LMs form stronger associations between entities, their facts are harder to edit in-context." It also tracks which training steps mention each entity (frequency and location in training).
   - The study uses counterfactual edits (not real temporal changes) and in-context editing (not CPT). It still establishes the "old-value frequency → resistance to update" link in a closely related setting.
3. **arXiv 2606.20959, "Right Knowledge, Wrong Answer: Characterizing Parametric Temporal Conflict"** (June 2026). *Full text read.* https://arxiv.org/html/2606.20959
   - Uses 8,746 **Wikidata position-holder transitions**. It defines PTC: the newer fact is recoverable (a date prefix recovers it in 61–81% of PTC cases), but the default answer is the outdated one. This is your "stale, but the knowledge is present" class, on static models (no CPT).
   - Section 2 states a **"Frequency-recency hypothesis. Older facts may form stronger attractors through greater cumulative pre-training exposure … we test this only indirectly … and defer within-model checkpoint analysis to future work."** This is the open hook T1 (and the NEW CANDIDATE) can use.
   - Its free-generation categories (new / old / other / definitional / empty) are an outcome taxonomy, but for static models.
4. **arXiv 2311.08106, Carpe Diem / EvolvingQA**. Abstract and citers checked. Continual-learning baselines "suffer from updating and removing outdated knowledge" and fail to rectify knowledge "due to small weight gradients". It measures outdated vs updated answers under continual training on evolving Wikipedia.
5. **arXiv 2610.13835, "Specialists Learn Faster"** (Oct 2026). *Full text grep-read.* Tracks p(old value) vs p(new value) during **overwrite updates**, plus update cost as a function of pretraining order. It uses synthetic time-stamped biographies (plus a Gemma-2-9B CPT demo). Year tokens are "treated as an ordinary token and do not contribute much to the prediction".
6. **arXiv 2605.27564, "The Future of Facts"** (May 2026). Abstract only. Factual updates leave models in a **"multi-verse" state, verifying both old and new answers as correct**, which corresponds to your "blend" class (measured on the verification side).
7. **DyKnow 2404.08700** and **evolveQA 2510.19172**: correct / outdated / irrelevant taxonomies on Wikidata for static LLMs.
8. **TiC-LM 2504.02107 (ACL 2025)**. *Full text grep-read.* TiC-Wiki-Diff vs TiC-Wiki-Unchanged gives aggregate perplexity on proper nouns of changed vs unchanged facts over a decade of dumps. There is no per-fact outcome classification and no frequency link.
9. Popularity/frequency vs editability: **2509.17482 Knowledge Spectrum** (popularity as a proxy for pretraining exposure predicts editing success), **2402.05827** (popular knowledge is harder to edit robustly), **2609.08067** (popular facts propagate more errors during updates), **2406.06032** (Curse of Popularity).
10. **arXiv 2605.22769, Kairos** (temporally ordered vs shuffled pretraining at 6B): "shuffled pre-training peaks on older data, possibly due to increased factual repetition". The frequency explanation is hypothesized, not tested per fact.
11. **arXiv 2609.03900**: a 24-month Wikidata stream of changed facts (≤200 per month, 2024-01 to 2025-12) with an unchanged-fact control, on Qwen2.5-1.5B and Llama-3.2-1B. It compares methods only, with no per-fact taxonomy and no frequency analysis. This stream design overlaps the T1 data pipeline.
12. **arXiv 2609.38866, "When Context Changes"**: "stale binding" (old value chosen) with mechanistic analysis in Pythia-160M, but **in-context** updates, not CPT.

### Closest papers table

| Paper | Changed real facts? | CPT / stream? | Per-fact outcome taxonomy? | Pretraining-frequency link? | Open-data model + exact counts? |
|---|---|---|---|---|---|
| 2601.03858 Knowledge Dynamics in CPT | yes (Wikipedia revisions) | CPT, single corpus, 10 epochs | no (ROUGE recall; acquired/forgotten per entity) | **yes, entity doc frequency in Dolma** | OLMo/Dolma, entity-level |
| 2509.03405 LMEnt | no (counterfactual) | pretraining checkpoints; in-context edit | no | **yes, orig-answer co-occurrence** | yes (own models) |
| 2606.20959 PTC | yes (Wikidata position holders) | no (static) | partly (PTC; new/old/other) | **deferred to future work** | no |
| 2311.08106 EvolvingQA | yes | yes (monthly Wikipedia) | outdated vs updated | no | no |
| 2610.13835 Specialists | synthetic | yes | p(old) vs p(new) | order, not frequency | synthetic |
| 2504.02107 TiC-LM | yes (Diff vs Unchanged) | yes (114 CC months) | no (aggregate ppl) | no | DCLM models |

### Remaining gap (what is still publishable)

- A **per-fact, per-month outcome taxonomy** (overwrite / stale / blend / correctly-dated, plus "forgot both") for real Wikidata changes in a **monthly natural stream**.
- **Old-value and new-value counts** (and subject–object co-occurrence) taken **exactly from the Pile via infini-gram**, so the analysis separates *old-value entrenchment* from *entity popularity*. 2601.03858 used entity frequency only.
- A test of PTC's deferred frequency-recency hypothesis inside a CPT stream.

Why it is still publishable: it is a careful empirical analysis (ACL/EMNLP Findings or a TMLR-style paper) with a novel decomposition, provided the "first to link frequency" claim is dropped.

Risks:
- **(a)** Pythia-160M/410M know very few office holders, so the set of facts where the *old* value is known before the update will be tiny. Use Pythia-1.4B/2.8B/6.9B and likelihood-based (candidate-scoring) outcomes, not free generation.
- **(b)** The Pile ends around 2020, so all "new" values are unseen. This is good for cleanliness, but every update is an injection on top of an entrenched value; say so.
- **(c)** Reviewers will cite 2601.03858 and LMEnt as making the result "expected". The contribution must be the taxonomy plus the old-value-vs-entity disentanglement.

### Citation chase

- TiC-LM citers (S2, 23 listed): 2026 entries include 2605.22769 Kairos, 2609.23916 Time-Incremental CPT, 2610.13835 Specialists, 2608.17530 Spaced Repetition CPT, 2609.40089 Replay on Demand. None does a per-fact taxonomy with frequency.
- EvolvingQA citers (27): 2606.20959 PTC, 2603.07392 OAKS, 2610.18126, 2611.03171 ViAdminShift, 2502.14258 Temporal Heads. Only PTC overlaps, as above.
- TemporalWiki citers (171): 2604.05096 RAG-or-Learning, 2609.03900, 2609.00184 Parallel Universes, 2608.15507, 2610.30631 ChronoEvo, 2611.19752 StaleBench. None combines a taxonomy with pretraining frequency.

### Query log T1

- WebSearch (extended): "continual pretraining changed facts overwrite stale old value pretraining frequency Pythia"; "language model knowledge update failure entrenchment pretraining frequency of old fact continual learning temporal"; "temporal knowledge update LLM outdated vs updated answer taxonomy "stale" "blend" changed facts Wikidata".
- WebSearch (standard): ""infini-gram" OR "WIMBD" pretraining data frequency knowledge editing success outdated fact Pythia Pile"; "streaming language model monthly Wikipedia revisions changed facts stale recall continual pretraining analysis 2026"; "popular facts harder to edit knowledge editing pretraining frequency entity popularity edit success"; ""Specialists Learn Faster" knowledge organization pre-training update efficiency"; "OLMo Dolma pretraining frequency counterfactual knowledge update continued pretraining old fact persists"; "knowledge conflict parametric vs context pretraining frequency of parametric answer Pile counts OLMo stubborn"; "ChroKnowledge chronological knowledge categorization known partial outdated language models temporal"; "continual pretraining fact update outcome analysis "old answer" "new answer" "mixture" fine-grained error analysis language model news stream 2026"; "Pythia checkpoints temporal facts office holder Pile frequency outdated answer "Pythia" "Wikidata" knowledge time"; ""Facts Fade Fast" outdated medical knowledge memorization pretraining data"; ""A Latent-Timescale Perspective on Continual Learning in Language Models"".
- arXiv API: `all:"stale" AND all:"knowledge" AND all:"pretraining"`; `abs:"continual pretraining" AND abs:outdated AND abs:knowledge`; `abs:"knowledge update" AND abs:"pretraining frequency"`; `abs:entrenchment AND abs:"language model"`; `abs:"outdated knowledge" AND abs:"continued pretraining"`; `abs:"temporal" AND abs:"continual pretraining" AND abs:facts AND abs:changed`; `abs:"stale" AND abs:"language model" AND abs:facts`; `abs:Pythia AND abs:"knowledge" AND abs:"frequency" AND abs:update`; `abs:"knowledge conflict" AND abs:"pretraining" AND abs:frequency`; `abs:"outdated" AND abs:"fine-tuning" AND abs:"facts" AND abs:"new knowledge"`; `abs:"temporal knowledge" AND abs:"continual" AND abs:"language model"`; `abs:"knowledge editing" AND abs:"frequency" AND abs:"pretraining data"`; `abs:"overwrite" AND abs:"knowledge" AND abs:"language model" AND abs:"updated facts"`; `abs:"updated facts" AND abs:"language model"`; `abs:"time-continual" OR abs:"temporally continual"`; `abs:"knowledge overshadowing"`; `abs:"ChroKnow"`; `abs:"outdated" AND abs:"Pythia"`; `abs:"TemporalWiki" OR abs:"EvolvingQA" OR abs:"TiC-Wiki"`; `abs:"entrenched" AND abs:"knowledge" AND abs:"language model"`; `abs:"Wikidata" AND abs:"continual pretraining"`; `abs:"monthly" AND abs:"language model" AND abs:"knowledge" AND abs:"continual"`; `abs:"pretraining frequency" AND abs:"update"`; `abs:"term frequency" AND abs:"pretraining" AND abs:"factual" AND abs:"forgetting"`; `abs:"outdated" AND abs:"updated" AND abs:"coexist"`; `ti:"latent-timescale" OR ti:"latent timescale"`.
- OpenAlex: "outdated facts continual pretraining language model pretraining frequency"; "knowledge update changed facts language model stale answers Wikidata continual learning"; "updating factual knowledge language models old value persists pretraining data counts"; "temporal misalignment language model continual pretraining Wikipedia revisions".
- S2 citations: arXiv:2504.02107, arXiv:2311.08106, arXiv:2601.03858, arXiv:2204.14211.
- Full texts read: 2601.03858, 2606.20959, 2610.13835, 2504.02107, 2609.38866, 2609.03900, 2509.03405.

Note on "A Latent-Timescale Perspective on Continual Learning in Language Models": a NeurIPS 2026 poster page exists (https://neurips.cc/virtual/2026/164421). It models text as latent factors at different timescales and trains LMs on text with varied long-range structure. No arXiv version was found. It does not address per-fact updates. "When Thoughts Become Memory" (2610.29419) concerns context-vs-weights information value and does not overlap T1 or T2.

---

## IDEA T2: "Date-keyed fast/slow memory"

### Verdict: NARROWED (the exact combination is untested, but every component exists and two closely matching attempts gave negative or neutral results)

### Evidence

1. **arXiv 2609.03900, "Beyond Endpoint Scores: Time- and Capacity-Conditioned Evaluation of Continual Knowledge Updating"** (Sep 2026). *Full text read.* https://arxiv.org/html/2609.03900
   - Uses **24 monthly snapshots (2024-01 to 2025-12) of Wikidata attribute changes** (4,739 changed facts plus an unchanged control).
   - Compares a **"periodic hierarchy": r64 *slow* LoRA + r8 *fast* LoRA with periodic consolidation** against cumulative replay. This produces a "consolidation sawtooth".
   - The result is that the hierarchy is "a lower-update-cost operating point, not a quality winner". Replay at sufficient rank beats it.
   - So **monthly fast memory + periodic consolidation into slow weights on a natural dated stream has already been done** (with LoRA instead of memory layers, and without date tokens), and the result was negative on quality.
2. **arXiv 2610.15882, "Engram Injection: A Study of Temporal Validity in Parametric Language-Model Memory"** (Oct 2026). *Full text grep-read.* https://arxiv.org/html/2610.15882
   - Stores **dated facts in LoRA memory** and supplies the clock through **FiLM conditioning** (via ChronoState 2608.09124), with removable memory units. This is time-indexed parametric memory ("as of" version selection).
   - On 62 before/after pairs, both adapter methods score **0/62**, against 59/62 for full-history prompting and 62/62 for retrieval: "Combining fact selection with time-based version selection remains unsuccessful."
   - It uses synthetic PersonaFacts plus CounterFact, not natural streams, and not memory layers.
3. **arXiv 2510.15103, Sparse Memory Finetuning (Meta, Oct 2025)**. *Full text read.* Memory-layer (product-key) LM with TF-IDF slot selection, evaluated on a TriviaQA fact stream and SimpleQA/Wikipedia document chunks. It has **no dates, no changed facts and no consolidation**. Follow-ups 2604.05248 and 2605.03229 also have no temporal component.
4. **arXiv 2508.08827, TiMoE**. *Full text grep-read.* Time-sliced GPT-2 experts with a **timestamp-masked router**. This gives time-indexed knowledge via modular parameters and supports adding a new expert for each new period. Its TSQA benchmark labels answers as past / future / irrelevant.
5. Date conditioning is long established: **Dhingra et al. 2022, TempLAMA** (timestamp prefixes; "quickly refreshed with additional dated corpora"), TempoBERT, and Specialists 2610.13835 (year tokens contribute little).
6. Temporal knowledge editing that keeps history ("as of" plus "since"): **History Matters / AToKE + METO (AAAI 2024, 2312.05497)**, and MTKE/SPIKE (finer granularity).
7. Other parametric-memory work: EngramEdit 2610.10533 (n-gram conditional-memory editing), Delta N-gram 2610.31125 (forward-only writes into native n-gram memory, tested on news events), Representation Drift LoRA vs N-gram memory 2610.14921, Fast-weight PKM 2601.00671 (in-context TTT, not cross-document continual), the CLS-style LoRA hippocampus preprint (bioRxiv 2026.08.24.746712), CLAM 2611.20759, Nested Learning / Hope (multi-frequency continuum memory, 2512.24695).

### Closest papers table

| Paper | Memory layer (PKM)? | Date conditioning? | Fast→slow consolidation? | Natural dated stream? | Outcome |
|---|---|---|---|---|---|
| 2609.03900 | no (LoRA) | no | **yes (r8 fast, r64 slow, periodic)** | **yes (24-month Wikidata)** | cheaper, not better |
| 2610.15882 Engram Injection | no (LoRA units) | **yes (FiLM clock)** | no | no (synthetic) | version selection fails |
| 2510.15103 SMF | **yes** | no | no | no | low forgetting |
| 2508.08827 TiMoE | no (experts) | **yes (masked routing)** | no | CC crawl slices | works modestly |
| 2312.05497 METO | no (editing) | yes (time objective) | no | AToKE (Wikidata) | keeps history |

### Remaining gap

- Product-key / sparse memory layers, with **slots or keys conditioned on date tokens**, written monthly from a **natural dated stream** (Wikipedia/Wikidata revisions, news) and periodically consolidated into dense weights.
- Evaluation on "as of t" queries for facts with several versions, against TiMoE-style experts, the LoRA fast/slow hierarchy (2609.03900), and dated retrieval.
- The scientific question worth asking: *does sparse slot addressing make version selection possible where LoRA plus a clock failed (Engram Injection)?*

Risks:
- **(a)** Strong negative priors (Engram Injection 0/62; 2609.03900 "not a quality winner"; Specialists "year tokens ignored"). The burden is to show memory layers fix version selection.
- **(b)** Memory-layer checkpoints at Pythia scale are not public, so pretraining a memory LM from scratch is costly. SMF used 1.3B models. Retrofitting (2604.05248) is possible but weaker.
- **(c)** Reviewers will call it a combination paper. It needs a clear mechanism result (slot-level dating) or a big win over the dated-RAG ceiling, which Engram Injection shows is near-perfect.

### Citation chase

- SMF citers (35): 2604.05248, 2605.03229, 2610.10533 EngramEdit, 2610.31125 Delta N-gram, 2610.14921, 2603.01761, 2605.29075. None is temporal or dated.
- Memory Layers at Scale 2412.09764 citers (64): 2601.00671 FwPKM, 2601.07372 Engram, 2606.20737, 2607.25614 MemSFT, 2611.37471 Scaling Laws for Memory Sparsity. None is temporal.
- TiMoE citers: only 2605.22769.

### Query log T2

- WebSearch (extended): "memory layer language model date tokens time-indexed knowledge continual pretraining fast slow consolidation"; "sparse memory finetuning temporal knowledge updates time-aware memory slots product key memory dated stream"; "complementary learning systems hippocampus neocortex language model fast weights memory consolidation continual knowledge update 2026".
- WebSearch (standard): "temporal mixture of experts language model time-specific experts continual pretraining date conditioning "as of" queries"; "memory layers sparse memory finetuning follow-up 2026 temporal knowledge streams Wikipedia news continual learning evaluation"; "temporal knowledge editing retain historical knowledge AToKE "History Matters" METO time-indexed edits"; "nested learning continuum memory system multi-frequency updates continual knowledge temporal stream evaluation Hope Titans 2026 knowledge updates".
- arXiv API: `abs:"memory layer" AND abs:"continual"`; `abs:"memory layers" AND abs:"temporal"`; `abs:"product key memory" AND (abs:continual OR abs:temporal OR abs:time)`; `abs:"sparse memory" AND abs:"knowledge" AND abs:"update"`; `abs:"date" AND abs:"memory" AND abs:"language model" AND abs:"time-aware"`; `abs:"time-aware" AND abs:"language model" AND abs:"continual"`; `abs:"temporal" AND abs:"consolidation" AND abs:"language model" AND abs:"knowledge"`; `abs:"fast" AND abs:"slow" AND abs:"memory" AND abs:"continual pretraining"`; `ti:"sparse memory finetuning"`; `abs:ChronoState`; `abs:"temporal validity" AND abs:"language model"`; `abs:"as of" AND abs:"knowledge" AND abs:"parametric" AND abs:"time"`; `abs:"time-conditioned" AND abs:"language model" AND abs:knowledge`.
- OpenAlex: "date conditioned memory layer language model temporal knowledge" (this query surfaced Engram Injection); "time-stamped parametric memory language model continual knowledge update consolidation"; "product key memory continual learning temporal drift language model".
- S2 citations: arXiv:2510.15103, arXiv:2412.09764, arXiv:2508.08827.
- Full texts read: 2510.15103, 2508.08827, 2610.15882, 2609.03900.

---

## IDEA T3: Conformal prediction under label revisions

### Verdict: NARROWED. The **chargeback / label-maturity instantiation is KILLED**, and the general mechanism (coverage on true labels from corrupted calibration labels via an estimated corruption model) is established.

### Evidence

1. **"Adaptive Conformal Risk Control for Payment Fraud Detection under Concept Drift and Delayed Feedback"**, Academic Journal of Finance and Accounting, published 2026-11-06 (Arora, Powell, Arora). https://doi.org/10.54691/kzrea147. Abstract read via OpenAlex; full text not available.
   - Chargebacks "arrive weeks after the decision, so a transaction without a chargeback is not yet known to be legitimate". This is exactly provisional vs final labels.
   - Uses "inverse-probability-of-censoring-weighted increments at **several label ages**, which telescope to its true monetary loss when the dispute window closes". This yields a "distribution-free certificate on the long-run released fraud value that holds under arbitrary drift and **under a misspecified delay distribution**."
   - This kills T3 for chargebacks (online risk control, final-label guarantee, label-age model). The venue is low-tier, but it is prior art.
2. **Sesia, Wang, Tong, "Adaptive conformal classification with noisy labels"** (JRSSB 2024, arXiv 2309.05092), and **Bortolotti et al. 2501.18060** (marginal coverage with a known or estimated contamination matrix). Calibration uses contaminated labels, and the methods correct coverage on *clean* labels with a model of the contamination process. In T3 terms, provisional = noisy and final = clean, with the revision model as the contamination model.
3. **arXiv 2509.15120, Cohen, Goldberger & Tirer**: **regression** CP with a noisy-label calibration set. It estimates the **noise-free threshold by 1-D deconvolution with the noise kernel**. This is the continuous-label version of "coverage on final values given provisional labels plus a revision (noise) model".
4. **arXiv 2209.14295, Einbinder et al., Label Noise Robustness of CP** (JMLR): conservative coverage under dispersive noise, plus corrections for bounded noise.
5. **arXiv 2501.18363, NR-OCP**: *online* CP with noisy labels, using a robust pinball loss that is unbiased for the clean loss given a known noise rate. **arXiv 2605.20515**: OCP with corrupted feedback. **arXiv 2505.04733**: CP with corrupted or missing labels via uncertain imputation, privileged-information reweighting and triple robustness.
6. **arXiv 2607.05882, "Predictive Uncertainty with Revised Economic Data"** (Jul 2026). *Full text grep-read.* Turns a first-release point forecast into a **predictive distribution for a later release** using a fitted *conditional revision distribution* plus release histories. It gives identification results, dependence-robust intervals and sharp bounds. It compares against "direct calibration … a residual-based approach related to conformal prediction". It is not distribution-free CP, but it covers the GDP/inflation use case with a learned revision process.
7. Delayed-feedback CP: **2609.07251** (ACI with τ-delayed feedback; coverage bounds), **2611.17059** (capacity-constrained delayed-feedback OCRC with IPW), **2410.13115** (multi-step online CP).
8. **arXiv 2609.29096**: online forecast combination under "delayed and revised outcomes". It reports that learning from the provisional outcome vs the settled outcome matters. It does not use CP.
9. Censoring analogue: conformalized survival analysis (Candès–Lei–Ren), and 2501.04615 / 2605.06581 on right-censored outcomes. Binary label maturity is right-censoring.

### Closest papers table

| Paper | Provisional → final structure? | Revision/noise model? | Coverage target = final/clean? | Continuous values? | Time/age-indexed? |
|---|---|---|---|---|---|
| Fraud ACRC (AJFA 2026) | **yes (chargebacks)** | **delay distribution, IPCW over label ages** | **yes (long-run risk)** | monetary loss | **yes** |
| Sesia et al. 2309.05092 / 2501.18060 | noisy vs clean | **contamination model (estimated/known)** | **yes** | no (classification) | no |
| Cohen et al. 2509.15120 | noisy vs clean | **noise kernel, deconvolution** | **yes** | **yes** | no |
| NR-OCP 2501.18363 | noisy vs clean | known noise rate | yes (online) | no | online |
| 2607.05882 | **first vs later release** | **conditional revision CDF** | later release (not distribution-free) | **yes** | release-lag-indexed |

### Remaining gap

Still open after this search:
- Split or online CP for **continuous, value-revised targets** (not censoring) where calibration points have **heterogeneous maturity**. Recent points are provisional; old points are final; the revision kernel depends on age and is estimated from the vintage triangle itself.
- Finite-sample coverage on the **final** value, with an explicit penalty for revision-model estimation error, or doubly-robust validity (valid if *either* the revision model is right *or* only mature points are used, in the spirit of 2505.04733's robustness).
- Applications: ALFRED GDP/inflation vintages, epidemic reporting triangles.

Why it is publishable: stats/ML venues (AISTATS, JASA T&M, Bernoulli-style) accept the mixed-maturity / triangle structure plus guarantee as a real extension.

Risks:
- **(a)** Reviewers will say "Cohen et al. deconvolution + weighted CP + estimated kernel".
- **(b)** The econometrics framing is pre-empted by 2607.05882. You must show what distribution-free validity adds over its identification-based intervals.
- **(c)** Do not claim chargebacks or label maturity; that case is done.

### Citation chase

- Sesia 2309.05092 citers (35): 2505.04733, 2509.15120, 2501.18363, 2607.20736 (clipped outcomes), 2512.14221 (mask-conditional). None is about revisions or vintages.
- Einbinder 2209.14295 citers (36): 2605.20515 (corrupted feedback), "Risk-Controlling Predictive Sets for Time-Series Events Under Selective Observation" (2026), 2608.03607. None is about revisions.
- 2609.07251 citers (4): **the Fraud ACRC paper**, 2611.17059, 2606.15953, 2610.23917.

### Query log T3

- WebSearch (extended): "conformal prediction provisional labels revised later data vintages coverage final labels revision model"; "conformal prediction delayed labels label revisions nowcasting uncertainty GDP revisions coverage guarantee"; "conformal prediction "preliminary" or "provisional" outcomes "revised" outcomes reporting delay epidemic nowcasting conformal intervals right-truncation".
- WebSearch (standard): "adaptive conformal classification with noisy labels contamination model correct coverage clean labels Sesia"; "conformal prediction surrogate outcomes proxy labels calibration coverage for true outcome prediction-powered conformal semi-supervised"; "conformal prediction regression noisy response measurement error calibration coverage on noise-free target deconvolution".
- arXiv API: `abs:conformal AND abs:revision AND abs:label`; `abs:conformal AND abs:revisions`; `abs:conformal AND abs:"real-time" AND abs:vintage`; `abs:conformal AND abs:nowcast*`; `abs:conformal AND abs:"provisional"`; `abs:conformal AND abs:"delayed feedback"`; `abs:conformal AND abs:"reporting delay"`; `abs:conformal AND abs:"noisy labels" AND abs:"calibration"`; `abs:conformal AND abs:"label delay"`; `abs:conformal AND abs:"verification latency"`; `abs:conformal AND abs:"immature"`; `abs:conformal AND abs:"final" AND abs:"preliminary"`; `abs:conformal AND abs:"data revisions"`; `abs:conformal AND abs:"macroeconomic"`; `abs:conformal AND abs:"label noise" AND abs:"time series"`; `abs:conformal AND abs:"weak labels"`; `abs:conformal AND abs:"surrogate" AND abs:"outcome"`; `abs:conformal AND abs:censor* AND abs:"time-to-event"`; `abs:"revised outcomes"`; `abs:"outcome revisions"`; `abs:"revised labels" AND abs:"coverage"`; `abs:"delayed and revised"`.
- OpenAlex: "conformal prediction data revisions provisional labels final values"; "conformal prediction delayed labels fraud chargeback label maturity" (this query surfaced the Fraud ACRC paper); "conformal prediction nowcasting revised data real-time vintages"; "conformal prediction noisy calibration labels estimated noise model coverage clean labels regression"; "conformal revision provisional final label vintage coverage" (filtered to 2025-06 onward).
- S2 citations: arXiv:2309.05092, arXiv:2209.14295, arXiv:2609.07251.
- Full texts read: 2607.05882 (grep-read), plus abstracts of 2609.07251, 2509.15120, 2501.18060, 2505.04733, 2501.18363, 2605.20515, 2611.17059, 2608.17079.

---

## IDEA T4: RevisionPFN

### Verdict: ALIVE but narrow (NARROWED). No PFN or foundation model is trained on a *revision / reporting-delay prior*. However, MACROCAST is a PFN-style, vintage-consistent macro TSFM, and VINTAGE-TS names this exact gap. Both are one step away.

### Evidence

1. **arXiv 2609.28576, VINTAGE-TS** (Sep 2026). *Full text read.* https://arxiv.org/html/2609.28576
   - A frozen Chronos-2 adapter produces joint first-release and **mature-vintage** (fixed-lag) forecasts.
   - Section 4.3: release-time embeddings are a *proposed* extension.
   - Limitations: "**Mature-value nowcasting of already-published observations** is illustrated only by the lag diagnostic and remains a model-training extension." Also: "Real ALFRED and Chronos-2 experiments have not been executed." The premise as you stated it is confirmed.
2. **arXiv 2606.28670, MACROCAST** (Jun 2026). *Full text grep-read.* https://arxiv.org/html/2606.28670
   - Built on **TempoPFN**, so it is a PFN-style synthetic-pretrained linear-RNN TSFM. It is pretrained on synthetic series, then fine-tuned on synthetic series simulated from BVAR/DFM/AR models estimated on **vintage-specific ALFRED** data.
   - Revisions enter only as small noise augmentation ("mimics the small measurement errors and data revisions present in real releases"). Evaluation is against 6-month-delayed actuals.
   - It does **not** model the revision process, take the vintage triangle as input, or nowcast mature values of published observations. It is still the closest "PFN + vintages" paper, and its authors are the most likely to scoop the idea.
3. **arXiv 2607.05882**: classical conditional-revision predictive distribution (later release from first-release forecast). It is the strongest non-neural baseline.
4. **reviser R package** (rOpenSci, Apr 2026: https://ropensci.org/blog/2026/04/13/reviser/): Jacobs–van Norden news/noise and Kishor–Koenig revision nowcasting. These are required baselines.
5. PFNs / TSFMs with no revision prior: TabPFN-TS (2501.02945; 81 citers scanned, none about revisions), ForecastPFN, TimePFN, ApolloPFN 2603.15802, TempoPFN, Missingness-aware PFN 2611.01851, Do-PFN / causal PFNs.
6. Epidemic nowcasting: NobBS, epinowcast, ML-in-EM nowcasting **2512.07335** (full text grep-read: NN/XGBoost inside EM, fitted per dataset, no amortization), and TabPFN-TS for epidemic *forecasting* (medRxiv 2025.02.24.25322795). No amortized in-context nowcaster of reporting triangles was found.
7. Insurance reserving: DeepTriangle, mixture-density reserving 2108.07924, credibility transformer with ICL 2509.08122. None uses a PFN on triangles.

### Closest papers table

| Paper | PFN / synthetic-prior amortized? | Uses vintages / revision history as input? | Target = mature/final value of published obs? | Real-data results? |
|---|---|---|---|---|
| MACROCAST 2606.28670 | **yes (TempoPFN-based)** | vintage-consistent training only | no (future values, 6-month actuals) | yes |
| VINTAGE-TS 2609.28576 | no (frozen Chronos-2 adapter) | **yes** | fixed-lag mature target for *next* period; published-obs nowcasting left open | **no (synthetic only)** |
| 2607.05882 | no (econometric) | **yes (release histories)** | **later release** | yes (CPI/PCE) |
| reviser (JvN, KK) | no (state space) | **yes** | **yes** | yes |
| ApolloPFN / TabPFN-TS | **yes** | no | no | yes |

### Remaining gap

- A PFN whose prior samples *revision processes*: news vs noise revisions, benchmark/seasonal revisions, reporting-delay distributions with drift, and right-truncated triangles.
- Given an in-context vintage triangle, it outputs the posterior predictive for **final (or mature-lag) values of already-published periods**, plus first-release forecasts.
- Evaluate on ALFRED (vs JvN/KK/2607.05882), epidemic reporting triangles (vs epinowcast/NobBS), and claims triangles (vs chain-ladder).

Why it is publishable: no prior PFN uses a revision prior. The amortization argument is strongest where there are many short triangles (epidemic regions/age groups, insurance lines).

Risks:
- **(a)** On macro, classical state-space revision models are strong, and the data is tiny. MACROCAST's gains are modest.
- **(b)** Scoop risk from the MACROCAST and VINTAGE-TS authors.
- **(c)** Prior misspecification for real revision regimes (benchmark revisions are structural).
- **(d)** A trivial baseline (TabPFN on vintage features) may get most of the gain. Run it.

### Citation chase

- MACROCAST citers (1): 2611.21554 (LM temporal contamination). Not relevant.
- VINTAGE-TS citers: 0.
- TabPFN-TS 2501.02945 citers (81 scanned): no revision, vintage or nowcast-delay papers. The only nowcasting hit is 2612.02711 (wind-gust nowcasting with TabPFN), which has nothing to do with revisions.

### Query log T4

- WebSearch (extended): "prior-data fitted network nowcasting data revisions vintages in-context learning synthetic prior"; "TabPFN time series nowcasting reporting delays epidemic nowcasting foundation model amortized inference reporting triangle"; "VINTAGE-TS release-time embeddings time series foundation model vintages arXiv 2609.28576".
- WebSearch (standard): "loss reserving foundation model in-context learning claims development triangle transformer pretrained synthetic triangles"; "neural network nowcasting reporting triangle epidemic delays simulation-based inference amortized pretrained 2026"; "TabPFN nowcasting GDP revisions real-time data vintages tabular foundation model macroeconomic"; "pretrained transformer zero-shot nowcasting right-truncated case counts synthetic delay distributions in-context epidemiology"; ""PFN" OR "prior-fitted network" "measurement error" OR "revisions" OR "reporting delay" synthetic prior in-context regression 2026".
- arXiv API: `abs:PFN AND abs:nowcast*` (0 results); `abs:"prior-data fitted" AND abs:"time series"`; `abs:"prior-data fitted" AND (abs:revision OR abs:vintage OR abs:delay)` (0); `abs:nowcast* AND abs:"in-context"`; `abs:nowcast* AND abs:"foundation model"`; `abs:"data revisions" AND abs:"foundation model"` (0); `abs:"amortized" AND abs:nowcast*` (0); `abs:"reporting delay" AND abs:"neural"`; `abs:"synthetic prior" AND abs:"time series" AND abs:"in-context"`; `abs:"reviser" AND abs:revision`.
- OpenAlex: "prior-data fitted network revisions nowcasting"; "in-context learning nowcasting reporting delays transformer pretrained synthetic"; "foundation model data revisions vintages macroeconomic real-time"; "amortized nowcasting reporting delay neural".
- S2 citations: arXiv:2606.28670, arXiv:2609.28576, arXiv:2501.02945.
- Full texts read: 2609.28576, 2606.28670, 2512.07335 (grep).

---

## NEW CANDIDATE: Frequency or recency of exposure? What makes a model answer with the outdated value

**Question.** For facts that changed *within* the Pile's time span (old and new value both present, e.g., office holders who changed between 2010 and 2020), what predicts whether Pythia outputs the old value, the new value, or a blend?

The candidate predictors are:
- **(i)** Pile counts of old vs new value (infini-gram, subject-conditioned co-occurrence);
- **(ii)** **recency of last exposure in Pythia's public, deterministic training order** (batch index of the last document mentioning each value);
- **(iii)** model size and checkpoint.

No training is needed. Pythia's 154 checkpoints per size give within-model trajectories, which is exactly the "within-model checkpoint analysis" PTC (2606.20959) defers.

**Verification so far.**
- PTC 2606.20959 explicitly leaves the frequency-recency hypothesis untested (full text read).
- Set the Clock (2402.16797) shows models default to older years but does not run a per-fact count analysis.
- Kairos 2605.22769 only hypothesizes "increased factual repetition".
- LMEnt 2509.03405 links co-occurrence frequency and training location to learning, forgetting and editability, but not for temporally changed facts.
- 2601.03858 uses entity frequency under CPT.
- Pythia's own paper found training order has little effect on *memorization of sequences*, not facts.

arXiv queries `abs:"recency" AND abs:"frequency" AND abs:"language model" AND abs:"facts"`, `abs:"infini-gram" AND abs:"knowledge"`, `abs:Pythia AND abs:"data order" AND abs:fact*`, `abs:"last seen" AND abs:"pretraining" AND abs:"language model"` and `abs:"position holder" OR abs:"office holder"`, plus WebSearches "which outdated fact does a language model prefer frequency of old vs new value in pretraining corpus co-occurrence counts temporal facts OLMo Dolma Pythia", "Pythia deterministic training data order last exposure recency fact recall forgetting real facts batch index analysis" and ""Set the Clock" temporal alignment … frequency of years", found nothing doing this.

**Verdict: ALIVE (narrow).**

Risks:
- Pile documents are mostly undated, so "old vs new" must come from Wikidata validity intervals.
- Small Pythia models know few such facts; use 2.8B–12B.
- LMEnt-style reviewers may call it "frequency predicts recall again". The contribution has to be the **frequency-vs-recency disentanglement for superseded facts**, enabled by Pythia's known data order.

This candidate is cheaper and sharper than T1 and could serve as T1's first section.

---

## Overall recommendation

- **T4** (RevisionPFN) is the most open and the most distinct. Move fast because of scoop risk.
- **The NEW CANDIDATE** is the cheapest clean empirical paper, and it can anchor T1.
- **T1** remains publishable only as a taxonomy plus old-value-vs-entity-frequency paper. Drop any "first frequency link" claim, and position against 2601.03858, LMEnt and PTC.
- **T3** must avoid chargebacks and claim continuous, age-indexed, mixed-maturity revisions with a doubly-robust guarantee. Position against Sesia, Cohen et al. and 2607.05882.
- **T2** is the highest risk. Two near-identical attempts (Engram Injection; the fast/slow LoRA hierarchy in 2609.03900) were negative or neutral.
