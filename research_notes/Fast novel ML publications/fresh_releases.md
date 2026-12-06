# Fresh releases (Sep–Dec 2026) that open novel, 4-week solo ML papers — with adversarial novelty checks

Searched 2026-12-06. Verdicts: **ALIVE** = no prior work found doing it. **NARROWED** = prior work covers part of it, and the exact gap that remains is stated. **KILLED** = a paper already does it.

Excluded topics (per brief) were not re-proposed: temporal leakage benchmark, agent leakage audit, tiny-scale data attribution, ordinal calibration, leaderboard rank CIs, RLVR create-vs-elicit, TSFM algorithm identification, continual-learning fact updating, RevisionPFN.

## Key Question 1: What was released Sep–Dec 2026 that has properties enabling new science?

### Takeaway
The most useful release by far is **K2-Horizon** (IFM/MBZUAI, arXiv 2611.21003, 16 Nov 2026). It includes six models with 380 public intermediate checkpoints, 21.6 TB of released pre-training data (about 10T tokens of it synthetic and labelled by source), and a natural experiment no earlier suite offers:
- a **dense 3.7B model and a 36B-A4B MoE that saw identical data batches at every step**, with about the same active parameters, the same 21.92T tokens, the same LR and the same batch size;
- a **7B/32B dense pair that also saw identical batches**.

Two other releases have research-relevant properties. **OPEN-1B** (15 Sep 2026) is a bitwise-replayable int8-trained 1B model with checkpoints every 100 steps. **SwaFlow** (27 Nov 2026) is a suite of flow language models with autoregressive twins trained in the same data order. Neither has a published follow-up analysis of the kind proposed below.

### Cited Findings
**K2-Horizon (released 16 Nov 2026)**
- It is a "fleet of six fully open language models, from a 0.9B dense model to a 375B-A23B MoE". The release covers "intermediate checkpoints from every training stage, pre-training data, training logs, and all training, evaluation, and infrastructure code", including the RL360 RL stack. About 10T synthetic pre-training tokens were produced. All artifacts are at https://ifm.ai/k2/ — [arXiv 2611.21003](https://arxiv.org/abs/2611.21003)
- Artifact table: 6 models, 380 checkpoints, 23 quantized builds, 21.6 TB of training data, 58 training runs, 17 code repositories. Checkpoint tags per model: 375B 68, 36B-A4B 69, 32B 69, 7B 70, 3.7B 68, 0.9B 36. Each tick is one checkpoint in training order, loadable with `revision="<tag>"`. Released training data: TxT360-v2 (web/QA, 5.29 TB), Math-Reasoning (4.46 TB), Code-Reasoning (3.28 TB), SFT-Reasoning (159 GB), Pretrain-Behaviors (8.37 TB). Licence is Apache 2.0, except TxT360-v2, which is CC BY 4.0 — [K2-Horizon HTML](https://arxiv.org/html/2611.21003)
- "Four of the models (3.7B, 7B, 32B, and 36B-A4B) were pre-trained on the same 22T-token corpus with the same recipe, including two pairs trained on identical data batches." Specifically, "the 3.7B and 36B saw the same batches at every step, as did the 7B and 32B" — [K2-Horizon HTML §1, §3.3.2](https://arxiv.org/html/2611.21003)
- Table 2 shows the 3.7B and 36B-A4B with the same pre-training recipe: batch 19,922,944 tokens, 1,100,000 steps, 21.92T tokens, peak LR 4e-4, 3,000 warmup steps, weight decay 0.06. Table 1 gives active backbone parameters per token of 3.775B for the 3.7B and 4.665B for the 36B-A4B (36.162B total backbone). Both use a 250,624-token vocabulary. The 36B-A4B also differs in architecture: it adds MoVA (4 of 64 value experts) and a softplus attention gate, and its first 3 layers are dense — [K2-Horizon HTML Tables 1–2](https://arxiv.org/html/2611.21003)
- Benchmark decontamination used AllenAI's decon tool with 8-token n-grams for questions. The authors state: "A benchmark item that was paraphrased or translated will not be found." They removed 197,149 matches in 88,625 documents, and every removed line is logged — [K2-Horizon HTML §4.8](https://arxiv.org/html/2611.21003)
- Section 4 of the report has a subsection titled "No verification in synthetic pre-training data". Synthetic math draws on about 250M unique problems from OpenThoughts-studied sources, using training splits only — [K2-Horizon HTML §4, §4.2](https://arxiv.org/html/2611.21003)
- Data were shuffled with a two-pass distributed shuffle under fixed seeds, "reproducible for a fixed input and execution configuration". The report does not say that a per-step batch→document index is released — [K2-Horizon HTML §4.1.1](https://arxiv.org/html/2611.21003)
- The paper compares the 36B-A4B mainly with the 32B dense model (MMLU 86.9 vs 88.1, per a secondary summary). I found no memorization or knowledge comparison between the 3.7B and 36B-A4B in the report or its coverage — [K2-Horizon HTML](https://arxiv.org/html/2611.21003); [HF model card](https://huggingface.co/IFM/K2-Horizon-MoVA-36B-A4B)
- OpenAlex lists 0 citing works for K2-Horizon (W7235145952) as of 2026-12-06 — [OpenAlex](https://api.openalex.org/works?filter=cites:W7235145952)

**OPEN-1B (released 15 Sep 2026)**
- The paper presents a "fully auditable" run in which every step can be replayed bitwise on heterogeneous commodity hardware. It releases "its full pretraining dataset, every intermediate checkpoint, the training codebase, and the audit harness" — [arXiv 2609.17380](https://arxiv.org/abs/2609.17380)
- Checkpoints are saved every 100 steps. Steps can be replayed on x86 and ARM CPUs, Apple Silicon and consumer NVIDIA GPUs. The data mix is about 450B tokens (DCLM-Baseline 66.7%, FineWeb-Edu 13.3%, Stack v2 12.0%, Proof-Pile-2 8.0%) at 4,718,592 tokens per step. The model was trained with int8 GEMMs, including the gradient GEMMs, using a Walsh–Hadamard rotation — [OPEN-1B HTML](https://arxiv.org/html/2609.17380)
- OpenAlex lists 6 citing works. All are about systems or security (CertiSum, Unimatch, ReplayAudit, "Can Open Be Too Open?", Project Greenhouse, and an embedding-table paper) — [OpenAlex cites:W7213397271](https://api.openalex.org/works?filter=cites:W7213397271)

**SwaFlow (released 27 Nov 2026)**
- A suite of hyperspherical flow LMs from 150M to 3B parameters, trained on 2T tokens of Dolma 3 Mix, "with autoregressive twins on the same data". One data order is shared and can be regenerated down to the documents, and 386 training states are released (one every 40B tokens). The authors report that "multiple-choice accuracy stays at chance" under the standard schedule — [arXiv 2611.38244](https://arxiv.org/abs/2611.38244)

**Other Sep–Dec 2026 releases (lower leverage for this brief)**
- Instella-MoE (AMD): fully open, 16B total / 2.8B active, 1 Sep 2026 — [arXiv 2609.00791](https://arxiv.org/abs/2609.00791)
- Apertus 1.5: fully open multimodal continuation of the 8B and 70B models, 11 Oct 2026 — [arXiv 2610.15542](https://arxiv.org/abs/2610.15542)
- ZGCM-1: fully open 7B, 11 Sep 2026 — [arXiv 2609.13356](https://arxiv.org/abs/2609.13356)
- Jais 3, 6 Nov 2026 — [arXiv 2611.10224](https://arxiv.org/abs/2611.10224)
- SWE-Bench Pro V2: 480 of 731 tasks repaired or retired, 16 Oct 2026 — [arXiv 2610.24206](https://arxiv.org/abs/2610.24206)
- Puzzling-Bench: 23,777 human-written puzzles, 25 Nov 2026 — [arXiv 2611.34331](https://arxiv.org/abs/2611.34331)
- Ai2 released Olmo-core 3, a training stack rather than a model, on 1 Oct 2026. Secondary coverage found no new Olmo model in the window — [Ai2 blog](https://allenai.org/blog/olmocore3)
- NVIDIA Nemotron 3.5 Lightning came with open pre-training and post-training data, but its listed date is 11 Aug 2026, outside the window — [NVIDIA model card](https://build.nvidia.com/nvidia/nemotron-3.5-lightning-30b-a3b/modelcard)
- I found no new EleutherAI suite in 2026 — [EleutherAI](https://eleuther.ai/)

### Inferences
- K2-Horizon is unusual in combining three things: an **active-parameter-matched dense/MoE pair trained on identical batches**, **production scale (22T tokens)**, and **source-labelled synthetic data**. Earlier dense-vs-MoE evidence comes either from small models that the authors trained themselves (Mixture of Parrots: 65B tokens; Data Scarcity: ≤1B active) or from cross-family comparisons with different data (OLMoE vs OLMo).
- K2 is three weeks old and has zero citations, so the chance of being scooped within 4 weeks is real but modest. The release is large and complex, which deters casual follow-ups.

### Gaps
- I could not reach the Hugging Face API from this environment, so I did not verify the checkpoint tags directly; the counts above come from the paper's artifact table. Before committing, confirm that the intermediate tags for both the 3.7B and the 36B-A4B are public and downloadable. The 36B checkpoints are about 75 GB each.
- I could not confirm that a per-step batch→document mapping is released for K2. Anything that depends on exactly when a document was seen needs this.
- I could not reach dealroom.co (blocked host), so the claim about Marin "Mochi" 535B (57 checkpoints) is unverified, including its date.

## Key Question 2: Which obvious-but-unasked questions survive an adversarial novelty check?

### Takeaway
Two candidates are **ALIVE** and two are **NARROWED** with a defensible gap. Both ALIVE candidates use K2-Horizon:
- **C1:** Does sparsity buy verbatim memorization? This uses the active-matched, batch-identical 3.7B-dense vs 36B-A4B-MoE pair.
- **C2:** Is synthetic pre-training text memorized differently from web text at production scale?

The two NARROWED candidates are:
- **C6:** paraphrase contamination in a 10T-token synthetic corpus, together with its measured effect across checkpoints;
- **C4:** what MoVA value experts specialise in.

**C5** (memorization in SwaFlow flow LMs vs their AR twins) is only weakly NARROWED. **C3** (chaos/sensitivity in pretraining using OPEN-1B) is **KILLED**.

### Cited Findings
#### Closest prior work found (full text or abstract read)
- **Mixture of Parrots** (ICLR 2025): with active parameters fixed, adding experts improves memorization and knowledge tasks but not reasoning. The evidence comes from synthetic tasks plus own-trained MoEs and dense models on 65B tokens, evaluated on TriviaQA/NQ and math benchmarks. The full-text grep found **no verbatim or extractable-memorization measurement of training data** — [arXiv 2410.19034](https://arxiv.org/abs/2410.19034)
- **Optimal Sparsity of MoE for Reasoning** (ICLR 2026): own-trained MoE families. "Memorization" there means benchmark tasks (TriviaQA, HellaSwag), not extraction of training data, and the full text contains no "verbatim" or "extract" — [arXiv 2508.18672](https://arxiv.org/abs/2508.18672)
- **Data Scarcity and Model Sparsity** (10 Sep 2026): at 80M–1B active (8.5B total), MoEs "degrade more rapidly under data repetition", an effect "dictated by total rather than active parameters". The measure is loss and overfitting, not verbatim extraction (0 hits for "verbatim"), and it does not cover production models — [arXiv 2609.11917](https://arxiv.org/abs/2609.11917)
- **Deconstructing Pre-training: knowledge attribution in MoE vs dense** (Jan 2026): compares OLMoE (5T tokens) with a dense model (2.5T). Data and budgets differ, and it measures neuron attribution, not memorization — [arXiv 2601.08383](https://arxiv.org/abs/2601.08383)
- **Incompressible Knowledge Probes** (Apr 2026): across vendors, "for MoE models, total parameters predict knowledge (R²=0.67) better than active parameters (R²=0.41)". This is observational, across different training data — [arXiv 2604.24827](https://arxiv.org/abs/2604.24827)
- **Router telemetry MIA** (Oct 2026): membership leakage through MoE routing in *fine-tuned* models, not pre-training memorization — [arXiv 2610.10616](https://arxiv.org/abs/2610.10616)
- **Not All Synthetic Data Is Yours to Learn From** (May 2026): prompt-free self-training on Pythia cut held-out extraction by more than 95%. This concerns fine-tuning on a model's own samples, not memorization of synthetic pre-training documents — [arXiv 2605.31126](https://arxiv.org/abs/2605.31126)
- **SYNTH / "It's All Training"** (Sep 2026): a fully synthetic Wikipedia-derived corpus used to train small models. The abstract contains no memorization comparison — [arXiv 2609.37891](https://arxiv.org/abs/2609.37891)
- **Rethinking Benchmark and Contamination with Rephrased Samples** (2023): rephrased test items evade n-gram decontamination. CodeAlpaca (synthetic) contains 12.8% rephrased HumanEval, and RedPajama/StarCoder-Data have 8–18% HumanEval overlap — [arXiv 2311.04850](https://arxiv.org/abs/2311.04850)
- **Hierarchical contamination detection for synthetic training data** (Nov 2025): a method paper on the same theme — [arXiv 2511.17602](https://arxiv.org/abs/2511.17602)
- **SwitchHead** (2023): MoE applied to value and output projections, with a small-scale analysis of expert selection — [arXiv 2312.07987](https://arxiv.org/abs/2312.07987)
- **KILLER for C3 — Hidden Sensitivity in LLM Pre-training** (21 Nov 2026): a 10⁻⁵ weight perturbation followed by replaying the same batches gives 35.7% top-1 disagreement after 200 steps; Adam-moment perturbations have similar effects, also shown in OLMo-1B — [arXiv 2611.28830](https://arxiv.org/abs/2611.28830)
- **KILLER for C3 — MoE Pretraining: Parallelism Layout Changes the Model, Not Quality** (11 Nov 2026): a one-bit change or a different layout changes predictions by about 80% of a seed change, and late switching barely matters — [OpenAlex record / arXiv 2611.15271](https://doi.org/10.48550/arxiv.2611.15271)
- Further C3 prior work: [Summers & Dinneen 2021, arXiv 2103.04514](https://arxiv.org/abs/2103.04514); [Butterfly Effect 2025, arXiv 2506.13234](https://arxiv.org/abs/2506.13234)
- Prior work for C5: DLM memorization and extraction are characterised, including aligned prefix-conditioned comparison with AR — [arXiv 2603.02333](https://arxiv.org/abs/2603.02333). Infilling extraction on LLaDA and Dream — [arXiv 2605.24173](https://arxiv.org/abs/2605.24173). The SwaFlow full text has 0 hits for "memoriz", "extract" and "privacy" — [SwaFlow HTML](https://arxiv.org/html/2611.38244)
- Adjacent methodology worth citing: a controlled membership study on OLMo 2 that re-runs mid-training with inserted documents — [arXiv 2610.41732](https://arxiv.org/abs/2610.41732)

#### Query log (all run 2026-12-06)
Tools: WebSearch (WS; "ext" = extended mode); arXiv API (AX: `export.arxiv.org/api/query`); OpenAlex (OA); Semantic Scholar (S2, one call, returned nothing parseable).

- **Discovery:**
  - WS-ext "open-weight model release intermediate checkpoints training data November 2026"
  - WS-ext "Ai2 OLMo new release 2026"
  - WS-ext "new LLM benchmark released October 2026 dataset Hugging Face"
  - WS-ext "EleutherAI release 2026 model suite checkpoints dataset"
  - WS "NVIDIA Nemotron open pretraining dataset release October November 2026"
  - WS "Hugging Face SmolLM Marin fully open model release fall 2026 checkpoints"
  - AX, each restricted to submittedDate 2026-09-01..12-07: "fully open"+"language model"; "open-source"+"pretraining corpus"+release; "trillion tokens"+dataset+release; checkpoints+"training dynamics"+suite; "we release"+"reasoning model"+RL+base; benchmark+"we release"+agents; Pythia+checkpoints; OLMo
  - AX (no date filter): "we release"+checkpoints+"language model"; "open-source"+"training data"+"intermediate checkpoints"; "model suite"+pretraining; RL+"base model"+"we release"+reasoning; benchmark+"we release"+LLM+contamination; "K2-Horizon"; "OPEN-1B"
- **C1 (MoE vs dense memorization), 22 queries:**
  - WS-ext "do mixture-of-experts models memorize more training data than dense models at same active parameters"
  - WS-ext "K2-Horizon 36B-A4B 3.7B identical data batches dense versus MoE comparison analysis"
  - WS-ext "sparse MoE verbatim memorization extraction pretraining data study OLMoE"
  - WS-ext "\"same data order\" dense MoE pair memorization knowledge acquisition checkpoints 2026"
  - AX: "mixture of experts"+memorization+dense; "mixture-of-experts"+"verbatim memorization" (0); MoE+"extractable memorization" (0); sparse+memorization+"active parameters"; MoE+knowledge+reasoning+dense+"same data"; MoE+dense+"controlled comparison"+pretraining (0); "K2-Horizon"; "mixture of experts"+"training data extraction" (0); expert+memorization+routing+LM; sparsity+"factual knowledge"+capacity+mixture (0); "memorization capacity"+"mixture of experts" (0); "bits per parameter"+experts; "total parameters"+"active parameters"+memoriz (0); dense+MoE+"identical data"
  - OA: "mixture of experts memorization dense"; "MoE memorize training data"; "sparse experts verbatim memorization language models"
  - Citation chase: OA cites:W7235145952 (K2-Horizon), 0 results
- **C2 (synthetic vs web memorization), 15 queries:**
  - WS-ext "are language models more likely to memorize synthetic rephrased pretraining data than web text"
  - WS-ext "memorization of LLM-generated synthetic data during pretraining regurgitation teacher outputs study"
  - WS-ext "extractable memorization by data source synthetic math dialogues vs web documents fully open LLM training data"
  - WS-ext "K2-Horizon synthetic pretraining data memorization OR contamination independent analysis"
  - AX: "synthetic data"+memorization+pretraining; synthetic+verbatim+pretraining; rephrased+memorization; "synthetic pretraining"+extraction; "synthetic data"+regurgitat (0); distillation+"verbatim memorization"+teacher (0); synthetic+memorization+LM+web; "model-generated text"+memorization+pretraining (0)
  - OA: "synthetic data memorization pretraining language model extraction"; "memorization of synthetic training text versus human text"; "rephrased web data memorized verbatim"
- **C3 (chaos with OPEN-1B), 15 queries:**
  - WS-ext "LLM pretraining sensitivity one-bit perturbation divergence late training reproducible replay 1B model"
  - AX: nondeterminism+training+LM; bitwise+reproducib+training (0); "butterfly effect"+NN+training; floating-point+nondeterminism+variance (0); Lyapunov+"training dynamics"+LM; "run-to-run variance"+pretraining; chaotic+"training trajectories"+perturbation; instability+"single bit"+training; "parallelism layout"+nondetermin (0); "numerical noise"+pretraining+divergence; ti:CertiSum
  - OA: three queries on nondeterminism, butterfly effect and GPU-nondeterminism variance
  - Citation chase: OA cites:W7213397271 (OPEN-1B), 6 results
- **C4 (MoVA value experts):**
  - WS-ext "Mixture-of-Value Attention MoVA value experts routing analysis specialization"
  - WS-ext "SwitchHead attention experts value projection interpretability what do attention value experts learn"
  - AX: SwitchHead; "mixture of attention heads"+expert+specializ (0); "value projection"+MoE+attention; "Mixture-of-Value"
  - Grep of K2 full text for specializ, load balanc, expert usage and value-expert: no MoVA routing analysis found
  - (About 10 total, counting the K2-text checks.)
- **C5 (SwaFlow memorization):**
  - AX: "diffusion language model"+memorization; "diffusion language models"+"training data extraction"; "masked diffusion"+memorization+autoregressive; "flow language model"+memoriz (0); diffusion+LM+privacy+AR+membership
  - Grep of SwaFlow full text
  - OA cites:W7242009006, 0 results
  - Only about 7 queries, so this candidate is below the 10-query bar and is reported as low-confidence.
- **C6 (synthetic-corpus contamination):**
  - WS-ext "paraphrased benchmark contamination in synthetic pretraining data evades n-gram decontamination audit"
  - The K2 WS-ext query listed under C2 also covered contamination
  - AX: synthetic+contamination+paraphrase+pretraining (0); "rephrased samples"+contamination; decontamination+n-gram+semantic+"synthetic data" (0); contamination+"synthetic pretraining data" (0); "benchmark contamination"+rewritten+"training corpus" (0)
  - About 8 queries in total, so this is still below the 10-query bar; run 3–4 more before committing.
- **OPEN-1B int8-outlier lead (unvetted):** AX "int8 training"+outlier; "low-precision pretraining"+"outlier features" (0); "quantized training"+"massive activations" (0); FP8+outlier+training+trillion; "OPEN-1B".

### Inferences

#### C1 — ALIVE (confidence: medium-high). "Does sparsity buy memorization? Verbatim memorization, knowledge and reasoning in an active-parameter-matched, batch-identical dense vs MoE pair at 22T tokens"
- **Release:** K2-Horizon, 16 Nov 2026. Uses K2-Horizon-3.7B (dense, 3.775B active) and K2-Horizon-MoVA-36B-A4B (4.665B active, 36.2B total). Both saw identical batches, with the same LR, weight decay, tokens and tokenizer, and about 68–69 checkpoint tags each — [arXiv 2611.21003](https://arxiv.org/abs/2611.21003)
- **Question:** With active compute and the data stream held fixed, does roughly 8× more total (sparse) capacity increase:
  - (a) verbatim or extractable memorization of actual training documents;
  - (b) recall of facts as a function of how often they appear in the corpus;
  - (c) reasoning?
  It also asks how each gap evolves over training, and whether it depends on data source and on natural duplication counts.
- **Why it matters:** MoE is now the default frontier architecture. Privacy, copyright and the "MoEs are parrots" debate all hinge on whether memorization scales with total or active parameters. The existing evidence is either small-scale and self-trained (2410.19034, 2508.18672, 2609.11917) or cross-vendor and observational (2604.24827). This would be the first production-scale test with data held constant, a confound no earlier work could remove.
- **4-week plan:**
  - **Week 1.** Download about 8 matched checkpoint tags per model, log-spaced, plus the final ones: about 600 GB for the 36B and 80 GB for the 3.7B. Sample about 50k training documents, stratified across TxT360-v2 web, Math-Reasoning, Code-Reasoning, SFT-Reasoning and Pretrain-Behaviors. Estimate each document's within-sample duplicate count with MinHash. Score compressibility with zlib and with an independent reference LM not trained on K2 data, so that "easy text" can be separated from memorization.
  - **Week 2.** Discoverable or extractable memorization using a 32/64-token prefix, greedy 32/64-token suffix, exact match and normalised edit distance. Also measure per-token loss on the suffix, for both models at every checkpoint. Add a membership-style contrast using the documents removed and logged by decontamination, which form a same-distribution non-member pool, plus post-cutoff web text.
  - **Week 3.** Knowledge: a PopQA-style or entity-frequency probe, with frequency estimated by sampling counts in the released corpus. Reasoning: GSM8K and MATH subsets and ARC, run on the same checkpoints. Fit mixed models of memorization ~ architecture × log(dup count) × source × training progress.
  - **Week 4.** Robustness: an 8-bit vs bf16 check on the final 36B checkpoint, and a sensitivity analysis over prefix lengths. Optionally run the 7B/32B batch-identical pair as a dense-scale contrast. Then write up.
- **Compute:** one 80 GB GPU (A100/H100). The 36B-A4B in bf16 is about 75 GB, or it can be loaded in 8-bit. Generation at 4.7B active is cheap: about 800k short generations is roughly 1e18 FLOPs, a few GPU-hours at peak, or 1–3 GPU-days with naive HF MoE inference. The main bottlenecks are storage of about 1 TB and download time.
- **Any outcome is publishable:**
  - MoE memorizes more at matched active compute: this confirms the Parrots/IKP claims at production scale and has privacy implications.
  - Equal memorization but more knowledge: capacity goes to generalizable facts rather than strings.
  - Less memorization: this contradicts the small-scale results, possibly because duplication was low after dedup.
  - The source-by-architecture interaction is a second axis of results in every case.
- **Venue:** NeurIPS 2027 main or ICLR 2027 workshop (deadline-dependent). TMLR is a safe fallback. Also suitable for COLM 2027.
- **Threats and caveats to report:**
  - The MoE also carries MoVA and a softplus gate, so the result is an "MoE+MoVA package vs dense" comparison, not pure sparsity.
  - The training curriculum mixes instruction data into pre-training.
  - The exact step at which each document was seen may not be recoverable, so recency analyses depend on the order being reconstructable.
  - Scoop risk: K2's own authors could publish a follow-up.

#### C2 — ALIVE (confidence: medium). "Is LLM-generated pre-training text memorized differently from web text? Source-resolved memorization in a 10T-synthetic-token production corpus"
- **Release:** K2-Horizon's labelled data subsets and the released synthetic-generation pipelines — [K2-Horizon HTML](https://arxiv.org/html/2611.21003)
- **Question:** Per exposure, is synthetic text (math solutions, Socratic dialogues, reasoning rewrites, behaviour texts, SFT-style text) more or less extractable and memorized than web text, once its lower entropy is controlled for? Does that hold across the four same-corpus models (3.7B, 7B, 32B, 36B-A4B), giving a scale-by-source interaction?
- **Why it matters:**
  - Synthetic data is now a major share of frontier pre-training mixes, and K2 alone has about 10T synthetic tokens.
  - If synthetic text is memorized verbatim, teacher outputs (and anything the teachers memorized) propagate. This matters for licensing and contamination.
  - If it is memorized less, that supports synthetic rephrasing as a privacy-friendly mitigation.
  - The closest work is self-training fine-tuning on Pythia (2605.31126), which is a different setting.
- **Plan:** shares the C1 infrastructure.
  - Weeks 1–2: stratified samples of 20k documents per source, with entropy-matched strata using reference-LM perplexity bins. Measure extraction and "memorization beyond predictability", for example target-model vs reference-model loss ratios.
  - Week 3: non-member controls produced by **regenerating fresh synthetic documents with the released pipelines**, giving the same distribution without membership. This needs the teacher models; I did not verify which teachers were used, and API costs are likely small.
  - Week 4: analysis of the scale (3.7B→32B) by source interaction, then write-up.
- **Compute:** as for C1, plus a small API budget for regeneration.
- **Outcomes:** any sign of the effect is informative, and the entropy-controlled null is itself a result.
- **Venue:** ACL/EMNLP 2027 (main or Findings), or SaTML.
- **Risk:** it can be merged with C1 into one 2×5 factorial paper (architecture × source). If both are pursued separately, they may compete for the same reviewers.

#### C6 — NARROWED (confidence: medium; fewer than 10 queries, so finish the checks). "Paraphrase contamination introduced by synthetic-data pipelines at 10T scale, and its measurable effect across checkpoints"
- **What prior work covers:** the phenomenon and the methods. Rephrased samples evade n-gram decontamination (2311.04850), and there are LLM-based and hierarchical detectors for synthetic data (2511.17602).
- **Exact remaining gap:** no independent audit of a released production-scale synthetic pre-training corpus exists. K2 itself states that paraphrases "will not be found". Nobody has used a model's **own intermediate checkpoints** to estimate the causal performance uplift on flagged vs clean items, separately by synthetic pipeline (Math-Reasoning, Pretrain-Behaviors and others).
- **Plan:**
  - Sample about 200k documents per synthetic subset and embed them.
  - Retrieve k nearest neighbours against benchmark items (GSM8K, MATH-500, AIME, MMLU, GPQA, HumanEval).
  - Have an LLM judge label paraphrases, with a human-checked subsample.
  - Estimate corpus-level rates with CIs.
  - Compare checkpoint accuracy on flagged vs matched clean items, and on perturbed variants of the flagged items.
- **Compute:** CPU or one GPU for embedding, plus about $100–300 of judge API calls.
- **Venue:** EMNLP Findings, a data-centric workshop, or the NeurIPS D&B track if the audit tool is released.
- **Significance:** moderate. It is an audit contribution rather than a new phenomenon.

#### C4 — NARROWED (confidence: medium-low on significance, medium on novelty). "What do Mixture-of-Value-Attention experts specialise in, and when does value routing lock in?"
- **Release:** the MoVA architecture is new in K2-Horizon (4 of 64 nonlinear value experts per token, mixed before the KV cache). The paper contains no routing or specialisation analysis (grep, and WS-ext confirmed) — [K2-Horizon HTML §2.2](https://arxiv.org/html/2611.21003)
- **Prior coverage:** SwitchHead analysed value/output expert selection at small scale (2312.07987). FFN-expert routing reportedly "stabilizes early" (2609.11917, 2601.08383).
- **Remaining gap:**
  - value-expert specialisation in a production 36B model across about 10 checkpoints;
  - coupling between value-router and FFN-router decisions;
  - causal expert ablations by domain and language (Arabic, Hindi and French are in the mix).
- **Compute:** one 80 GB GPU. **Venue:** BlackboxNLP 2027 or an ICLR workshop.
- **Weakness:** the audience is limited to the MoE and interpretability community, so it is "sizable" only for them.

#### C5 — NARROWED-weak (confidence: low; fewer than 10 queries). Flow-LM vs AR-twin memorization in SwaFlow
- **Prior coverage:** discrete DLM memorization is characterised (2603.02333, 2605.24173).
- **Remaining gap:** continuous Riemannian flow LMs with **same-data, same-order AR twins** and 386 states.
- **Problem:** SwaFlow's flow models condition poorly on clean context ("multiple-choice accuracy stays at chance"). That confounds prefix extraction, so only ELBO or likelihood-based membership signals, or the clean-prefix-stage 3B model, give fair comparisons.
- **Recommendation:** deprioritise.

#### KILLED
- **C3 — "Butterfly-effect / numerical chaos in LLM pretraining using OPEN-1B bitwise replay"** was killed by [arXiv 2611.28830](https://arxiv.org/abs/2611.28830) (21 Nov 2026), which perturbs weights and Adam moments and replays identical batches, including OLMo-1B. Small-scale layout and one-bit effects are already covered by [arXiv 2611.15271](https://doi.org/10.48550/arxiv.2611.15271) and [arXiv 2103.04514](https://arxiv.org/abs/2103.04514).
- Using OPEN-1B for exact single-document counterfactuals was **not proposed**, because it collapses into the excluded "tiny-scale data attribution" topic.

#### Ranking for a 4-week solo paper
1. C1, optionally merged with C2 into one factorial paper, which is the strongest option.
2. C2 as a standalone paper.
3. C6.
4. C4.
5. C5.

### Gaps
- The novelty bar of 10 or more queries was met for C1 (22 queries), C2 (15) and C3 (15). It was **not fully met for C4 (about 10, counting the text greps), C6 (about 8) or C5 (about 7)**. Run about 4 more WS and OA queries for C6 and C5 before committing.
- Full-text reading was done for 2410.19034, 2508.18672 and 2609.11917 (keyword-level full-text greps) and for the K2, OPEN-1B and SwaFlow reports. Other papers were read at abstract level only.
- Not verified:
  - whether K2's per-step data order is reconstructable;
  - which teacher models generated K2's synthetic data (this affects C2 non-member regeneration);
  - real-world MoE inference throughput for the 36B-A4B in HF or vLLM.
- **Unvetted lead:** OPEN-1B is, to my knowledge, the first public int8-trained LLM (int8 GEMMs including the gradient GEMMs, with a Hadamard rotation) that has 100-step checkpoints. Whether native int8 pretraining suppresses outlier features or massive activations, and so improves robustness to post-training W4A4 quantization, was only lightly checked: 5 arXiv queries with no direct hit. Closest prior work is FP8 outlier amplification ([arXiv 2409.12517](https://arxiv.org/abs/2409.12517)) and INT8 fallback training ([arXiv 2503.08040](https://arxiv.org/abs/2503.08040)). It needs a full novelty pass before being proposed.
- I could not reach Hugging Face (API) or dealroom.co from this environment. Social-media discussion (X/Twitter) of K2-Horizon was searched only through web summaries, and none was found.
