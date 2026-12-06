# Continual Learning, Time-Aware LMs, and Knowledge Updating: Open, Solo-Tractable Problems (as of Dec 2026)

Method note: arxiv.org, alphaxiv.org and neurips.cc could not be fetched from this session (DNS blocked), so all 2025–2026 claims below come from search-engine snippets of abstracts/HTML pages, not full-text reads. Items marked [BK] are well-known papers cited from background knowledge with canonical URLs that were NOT re-fetched this session; verify before citing. Nothing here was checked against a paper's limitations section verbatim.

## Q1. Closest prior work: exact scope, limits, and what it leaves open

### Takeaway
Time-continual pretraining has a large-scale benchmark (TiC-LM, ~2.9T tokens, 114 monthly CC steps) and time-sliced from-scratch models (DatedGPT, 12×1.3B, yearly cutoffs). Fact-level temporal benchmarks (TemporalWiki, StreamingQA, TempLAMA, DyKnow, EvoWiki, WikiBigEdit) exist but are small or snapshot-based. Memory-layer and sparse-update methods (Meta 2025) are tested on QA fact streams, not on dated natural corpora. Nobody has combined all three pieces at small scale: a long, real, monthly dated stream; fact probes that separate new, changed and retained facts; and a fast/slow or memory architecture with date conditioning.

### Cited Findings
**Time-continual pretraining**
- TiC-LM (Apple; Li et al., ACL 2025): TiC-CommonCrawl has 114 monthly steps (May 2013–Jul 2024) revealed one at a time, with 2.9T possible training tokens. It adds dynamic domain evals (TiC-Wiki, TiC-StackExchange, TiC-CodeDocs). Its authors call it "orders of magnitude larger" than earlier continual LM benchmarks. Code: github.com/apple/ml-tic-lm — [arXiv 2504.02107](https://arxiv.org/abs/2504.02107v3); [ACL Anthology](https://aclanthology.org/2025.acl-long.1551)
- TiC-LM key finding: autoregressive meta-schedules plus fixed-ratio replay of older data match the held-out loss of re-training from scratch with 2.6× less compute. Replay is crucial for generic web data but less so for specific domains — [arXiv 2504.02107](https://arxiv.org/html/2504.02107v2)
- (Gap: I could not read TiC-LM's model sizes, its exact "ID/backward/forward" evaluation matrix, or its limitations section because arxiv was blocked. From memory, TiC-LM trains ~3B-parameter models, uses a loss matrix over train-month × eval-month, and is about forgetting/replay/LR schedules rather than fact-level or architectural memory. Treat this as unverified.)
- Lifelong Pretraining (Jin et al., 2021/22) evaluates retention of earlier corpora, adaptation to the newest data, and temporal generalization across time steps. It reports that lifelong pretraining improves temporal generalization — [arXiv 2110.08534](https://arxiv.org/html/2110.08534)
- A 2024 survey says research "lacks a widely recognized benchmark for evaluating continual pre-training LLMs under temporal shifts" (written before TiC-LM) — [Continual Learning of LLMs survey, arXiv 2404.16789](https://arxiv.org/html/2404.16789v2)
- Forward transfer has been measured as checkpoint perplexity on not-yet-seen domains. Longer continual pretraining improves forward transfer — [Investigating Continual Pretraining in LLMs, arXiv 2402.17400](https://ar5iv.labs.arxiv.org/html/2402.17400)

**Time-sliced / dated models**
- DatedGPT (Yan, Tang, Gao, Jiang, Lu; arXiv Mar 2026; NeurIPS 2026 listing): twelve 1.3B models, each trained from scratch on ~100B tokens with strict annual cutoffs from 2013 to 2024, then instruction-tuned on time-respecting data. Perplexity probing shows knowledge bounded by cutoff year. Finance result: Sharpe 3.20 on 61,290 firm-day headlines, and an estimated "lookahead premium" of 26.4 bp per SD. v1 says checkpoints and data will be released on acceptance (release unverified) — [arXiv 2603.11838](https://arxiv.org/abs/2603.11838); [NeurIPS 2026 page](https://neurips.cc/virtual/2026/175082)
- Implication: DatedGPT is a set of independent from-scratch snapshots at yearly granularity, not a continually updated single model. That leaves monthly streaming and the update-vs-retrain comparison open, and DatedGPT checkpoints could serve as an "oracle retrain" baseline if they are released.
- Time vectors (Nylund, Gururangan, Smith; ACL 2024): finetuning on one year or month and subtracting the base weights gives "time vectors". Closer periods give closer vectors, vector similarity correlates with temporal degradation, and interpolation helps intervening periods. Experiments use T5 with LoRA on news and Twitter — [ACL 2024](https://aclanthology.org/2024.acl-long.141); [arXiv 2312.13401](https://arxiv.org/abs/2312.13401)
- TARDIS (2025): training-free steering vectors from unlabeled data to realign a model to a target time period — [arXiv 2503.18693](https://arxiv.org/html/2503.18693v1)
- TempLAMA [BK] (Dhingra et al., TACL 2022, "Time-Aware Language Models as Temporal Knowledge Bases") introduced date-prefix conditioning ("year: 2018 text: …") and a Wikidata time-scoped fact probe — [arXiv 2106.15110](https://arxiv.org/abs/2106.15110). A follow-up notes TempLAMA is static and yearly, and provides code to pull facts at finer granularity from Wikidata — [Dynamic Benchmarking of MLMs, arXiv 2302.12297](https://ar5iv.labs.arxiv.org/html/2302.12297)
- TimeLMs [BK] (Loureiro et al., ACL demo 2022): RoBERTa models continually trained on Twitter in quarterly snapshots. These are masked LMs on social media with no fact probes — [arXiv 2202.03829](https://arxiv.org/abs/2202.03829)
- "Mind the Gap" [BK] (Lazaridou et al., NeurIPS 2021): Transformer-XL perplexity degrades on future time periods, and dynamic evaluation partly helps. This is the canonical "evaluate on the future" precedent — [arXiv 2102.01951](https://arxiv.org/abs/2102.01951)

**Fact-level temporal/knowledge benchmarks**
- TemporalWiki: consecutive Wikipedia diffs used for training, with Wikidata snapshot facts used for evaluation. A later paper describes it as small (~7K items, 2021) — [TemporalWiki, arXiv 2204.14211](https://arxiv.org/pdf/2204.14211); [size critique, arXiv 2407.12470](https://arxiv.org/pdf/2407.12470)
- StreamingQA covers news from 2007–2020. One critique says many of its questions are not actually time-sensitive — [arXiv 2407.12470](https://arxiv.org/pdf/2407.12470); original [BK] [arXiv 2205.11388](https://arxiv.org/abs/2205.11388)
- CKL [BK] (Jang et al., ICLR 2022) splits world knowledge into time-invariant (retain), outdated (update) and new (acquire). This is the canonical framing for new vs. changed vs. retained probes — framing quoted via [Bring Your Own Knowledge survey, arXiv 2502.12598](https://arxiv.org/html/2502.12598v1); original [arXiv 2110.03215](https://arxiv.org/abs/2110.03215)
- EvolvingQA: continual-pretraining baselines (1) forget catastrophically, (2) fail to drop outdated facts and (3) fail to incorporate updated facts. Numerical and temporal facts are the hardest to update — [arXiv 2311.08106](https://arxiv.org/html/2311.08106v2)
- DyKnow builds time-sensitive questions from Wikidata's current values at evaluation time, using Wikidata start/end qualifiers. It evaluated 24 LLMs and 4 editing methods — [arXiv 2404.08700](https://arxiv.org/html/2404.08700v3)
- EvoWiki: an auto-updated, contamination-free benchmark on evolving knowledge — [arXiv 2412.13582](https://arxiv.org/html/2412.13582v1)
- WikiBigEdit (ICML 2025): real Wikidata edits from Feb–Jul 2024. Editing methods scale poorly to lifelong updates, and RAG or continual finetuning plus model merging can do better. All LLMs do worse on post-cutoff facts — [arXiv 2503.05683](https://arxiv.org/html/2503.05683v2)
- Online Continual Knowledge Learning argues for real-time evaluation metrics in the continual pretraining of LMs and proposes its own metrics, not a prequential code — [arXiv 2311.09632](https://arxiv.org/pdf/2311.09632)

**Forecasting with LMs**
- Daily Oracle (Dai, Teehan, Ren; ICML 2025) auto-generates T/F and MC forecasting questions from daily news. Over Jan 2020–Dec 2024 accuracy degrades over time (≈22% drop on T/F, ≈11% on MC per the lay summary), and the decline steepens around knowledge cutoffs. RAG/open-book access does not stop the decline. Data: agenticlearning.ai/daily-oracle — [arXiv 2411.08324](https://arxiv.org/abs/2411.08324); [PMLR](https://proceedings.mlr.press/v267/dai25l.html)
- ForecastBench (ICLR 2025) uses only questions unresolved at submission time (1,000 auto-updated questions from Manifold, Metaculus, Polymarket and RAND, plus dataset questions from ACLED, FRED and Yahoo Finance) to avoid leakage — [ICLR 2025 proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/ea74e45a229dac70b5b63b28d8934db6-Abstract-Conference.html); [Epoch AI tracker](https://epoch.ai/benchmarks/forecastbench)
- A Jan 2026 paper uses web-research agents to generate 1,499 forecasting questions and resolve them months later — [arXiv 2601.22444](https://arxiv.org/html/2601.22444)
- WorldReasoner (2026) treats Daily Oracle as a live forecasting benchmark and cites a temporal-degradation and "nostalgia bias" study (Zhu et al., 2025) — [arXiv 2606.11816](https://arxiv.org/pdf/2606.11816)

**Memory layers / sparse updates / TTT**
- Sparse Memory Finetuning (Lin et al., FAIR Meta + UC Berkeley, Oct 2025): only the memory-layer slots most activated on a batch relative to a background corpus (TF-IDF-style) are updated. On a stream of TriviaQA facts, NaturalQuestions accuracy drops 89% with full finetuning, 71% with LoRA and 11% with sparse memory finetuning — [arXiv 2510.15103](https://arxiv.org/abs/2510.15103v1)
- Follow-ups: "Improving Sparse Memory Finetuning" (U. Michigan, Apr 2026) retrofits Qwen-2.5-0.5B with memory modules, releases open-source code, and compares TF-IDF with KL-based slot scoring — [arXiv 2604.05248](https://arxiv.org/pdf/2604.05248). A May 2026 study on MedMCQA finds that KL-selected SMF gains less than LoRA or full FT but forgets much less — [arXiv 2605.03229](https://arxiv.org/html/2605.03229). No independent replication of Meta's headline numbers was found.
- Test-time training: In-Place TTT (ICLR 2026) repurposes the MLP output projection as fast weights updated at inference and frames this as a step toward continual learning — [arXiv 2604.06169](https://arxiv.org/pdf/2604.06169). End-to-End TTT for long context (Dec 2025) meta-learns an initialization for post-TTT loss and explicitly relates this to dynamic evaluation — [arXiv 2512.23675](https://arxiv.org/html/2512.23675v1). TLM (May 2025) adapts with unlabeled test data and up-weights high-perplexity samples — [arXiv 2505.20633](https://arxiv.org/html/2505.20633v1). The search found no standard streaming-knowledge TTT benchmark; these are evaluated on long-context and perplexity tasks.

**Model merging for CL**
- ICLR 2026 study (~30 model pairs): merging does not reliably mitigate forgetting. Domain continual pretraining causes moderate forgetting, which decreases slightly with scale — [arXiv 2510.17776](https://arxiv.org/html/2510.17776v1)
- Temporal merging (multimodal): offline merging methods do not transfer to the temporal setting, and sophisticated merging gives at best marginal gains over weighted averaging. Larger models and compute benefit more — [arXiv 2412.06712](https://arxiv.org/pdf/2412.06712). TiC-CLIP's recursive merging also showed limited gains (per a survey) — [arXiv 2607.09785](https://arxiv.org/pdf/2607.09785)

**Knowledge editing ≠ learning**
- "The Mirage of Model Editing" (ACL 2025): current methods "fail drastically with only 1000 edits" in simulated sequential deployment — [ACL 2025](https://aclanthology.org/2025.acl-long.745); [arXiv 2502.11177](https://arxiv.org/abs/2502.11177)
- "Superficial editing": edits look successful on standard metrics, but crafted prompts make models revert to the original knowledge — [arXiv 2505.12636](https://arxiv.org/html/2505.12636v1)
- "Is Model Editing Built on Sand?" (Oct 2025): the editing objective encourages shortcut-based behaviors rather than semantic learning — [arXiv 2510.00625](https://arxiv.org/html/2510.00625v1)
- "Exposing the Illusion of Erasure in Knowledge Editing" (NeurIPS 2026 poster) asks whether editing truly erases old facts — [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/149220)
- A 2026 paper (alphaxiv overview only, secondary) reports that repeated edits accumulate internal conflict and reduce plasticity — [alphaxiv 2604.05995](https://www.alphaxiv.org/overview/2604.05995)
- ROME [BK] [arXiv 2202.05262](https://arxiv.org/abs/2202.05262) and MEMIT [BK] [arXiv 2210.07229](https://arxiv.org/abs/2210.07229) are the canonical locate-and-edit methods.

### Inferences
- **Most defensible niche:** the gap is the intersection of (a) a monthly real-date stream (Wikipedia revisions or news, months to years long), (b) fact probes split into new, changed and retained facts and auto-derived from Wikidata qualifiers, (c) evaluation before training on each month, and (d) comparing full-FT/replay with memory-layer sparse updates and date conditioning, all at Pythia scale. TiC-LM covers (a) and partly (c) at the loss level, but not (b) or (d). TemporalWiki/CKL cover (b) but only over short, small streams. SMF covers (d) only on QA fact streams.
- DatedGPT and TiC-LM make "is continual updating as good as retraining?" a crowded headline question at large scale. A solo project should not try to compete there. It should go after mechanisms and measurement: why updated facts are harder than new ones, what forgetting means per fact, and what a memory layer buys.
- Pythia's public checkpoints and deduplicated Pile have a known ~2020 data cutoff [BK]. That makes a clean "pretrained once, then stream 2020→2025 monthly" setup plausible, which DatedGPT's from-scratch design does not provide.

### Gaps
- Could not read the full text or limitations of TiC-LM, DatedGPT, SMF or Daily Oracle (arxiv blocked), so "explicitly stated future work" is not quoted. Verify before claiming a gap is unaddressed.
- Did not verify whether DatedGPT checkpoints or data have been released.
- Did not search for a ChroKnowledge paper; the search engine did not surface it.

## Q2. Is "predict month t before training on it" (prequential evaluation) done? Is prequential MDL used as a continual-LM metric?

### Takeaway
"Evaluate on the next period before updating" exists implicitly: "Mind the Gap" (2021), forward-transfer and temporal-generalization metrics, TiC-LM's loss matrix, and Daily Oracle's live evaluation all do some version of it. I found no paper that reports the cumulative prequential code length (sum of each month's loss before training on it) as the headline metric for continual LM pretraining on a real dated stream. A NeurIPS 2026 paper frames continual learning in LMs under a prequential objective, but it appears to be theoretical and timescale-focused. Verify that it does not already run this benchmark.

### Cited Findings
- Prequential (online) codes: the total description length is the sum of the cost of predicting each item from preceding data. Blier & Ollivier (2018) found deep nets compress far better under prequential codes than variational ones — [arXiv 1802.07044](https://arxiv.org/pdf/1802.07044)
- Bornschein et al. (2022), "Sequential learning of neural networks for prequential MDL", is image classification. It found that online learning with rehearsal compares favorably to block-wise estimation — [arXiv 2210.07931](https://arxiv.org/abs/2210.07931v1)
- "Continual Learning from the Perspective of Compression" (2020) explicitly connects CL to MDL and compression — [arXiv 2006.15078](https://arxiv.org/pdf/2006.15078)
- Yogatama et al. (2019), "Learning and Evaluating General Linguistic Intelligence", proposed online code length as an evaluation of how quickly language models adapt — [arXiv 1901.11373](https://arxiv.org/pdf/1901.11373)
- Voita & Titov (2020) used MDL (online code) for probing, not for continual pretraining — [arXiv 2003.12298](https://arxiv.org/pdf/2003.12298)
- **Closest 2026 work:** "A Latent-Timescale Perspective on Continual Learning in Language Models" (NeurIPS 2026). It analyzes continual learning under the prequential objective (predicting successive observations given prior history), models latent factors that change at different timescales, and puts pre-training, ICL and continual adaptation in one prediction problem. Experiments show that disrupting long-range structure in training text shortens learned memory timescales. Only the abstract was found; no arXiv version surfaced — [NeurIPS 2026 page](https://neurips.cc/virtual/2026/164421)
- "When Thoughts Become Memory: Unifying In-Context Learning and Fine-Tuning" (Oct 2026) surfaced in a prequential search; content not verified — [arXiv 2610.29419](https://arxiv.org/pdf/2610.29419)
- Lifelong Pretraining measures adaptation to the newest data and temporal generalization — [arXiv 2110.08534](https://arxiv.org/html/2110.08534); forward transfer is also called "temporal generalization" in some literature — [survey, arXiv 2404.16789](https://arxiv.org/html/2404.16789v2)
- Daily Oracle is effectively prequential for forecasting: questions about tomorrow's news are evaluated as time passes — [arXiv 2411.08324](https://arxiv.org/abs/2411.08324)
- Dynamic evaluation (fine-tune on the test stream as it arrives) is the classic precursor, and E2E-TTT explicitly relates to it — [arXiv 2512.23675](https://arxiv.org/html/2512.23675)

### Inferences
- **Publishable framing:** "prequential code length on a real dated stream" as the single scalar for continual LM pretraining. It subsumes plasticity and forward transfer, and pairs with a separate retention or backward-transfer term. Decompose it into (i) loss on month t before the update ("surprise"), (ii) loss after the update (fit), and (iii) the drift of month t-k afterwards (forgetting). The novelty claim must be checked against TiC-LM's matrix and the NeurIPS 2026 latent-timescale paper. If TiC-LM's matrix already contains the t-before-training entries, the contribution is the reframing, MDL interpretation, cheap small-scale protocol and fact-level breakdown, not the measurement itself.
- A clean empirical question: does lower prequential surprise correlate with better downstream forecasting accuracy (Daily Oracle-style) for small models? Nobody seems to connect LM-loss surprise on news to forecasting-QA accuracy over time.
- Date tokens make a testable prediction. A model conditioned on "date: 2023-07" should get lower prequential loss on month t if it learned drift structure. Comparing that with time-vector extrapolation (Nylund et al.) is cheap.

### Gaps
- Could not confirm whether any 2025–2026 paper uses prequential MDL with Pythia or other open small LMs on Wikipedia or news streams. The search found none, but this is not exhaustive. Do a targeted Semantic Scholar search ("prequential" + "language model" + "temporal") before claiming novelty.

## Q3. Open problems: updated vs. new facts, forgetting measurement, stability–plasticity at small scale, transfer from small scale

### Takeaway
Evidence consistently says updated (changed) facts are harder than new facts, and models often fail to drop outdated values. Forgetting follows power laws in steps. Plasticity loss appears even at 5M–314M parameters, with onset scaling sublinearly with size. Merging and editing fixes are unreliable. Missing pieces: a mechanistic account of why changed facts are hard (interference between old and new values, frequency, recency), per-fact forgetting curves on real streams, and evidence on whether small-scale rankings of CL methods hold at larger scale.

### Cited Findings
- EvolvingQA: CPT fails both to forget outdated facts and to incorporate updated ones. Numerical and temporal facts are hardest — [arXiv 2311.08106](https://arxiv.org/html/2311.08106v2)
- "Memorization vs. Reasoning: Updating LLMs with New Knowledge" (2025): memorizing an updated fact through CPT does not guarantee reasoning with it — [arXiv 2504.12523](https://arxiv.org/html/2504.12523v1)
- Chang et al. (NeurIPS 2024, OLMo 1B/7B checkpoints): forgetting of acquired facts follows a power law in training steps. Deduplication and larger batches help acquisition. Acquisition effectivity improves with model size but not with more tokens — [arXiv 2406.11813](https://arxiv.org/abs/2406.11813)
- Gekhman et al. [BK] (EMNLP 2024), "Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?": unknown facts are learned slowly during fine-tuning, and once learned they increase hallucination — [arXiv 2405.05904](https://arxiv.org/abs/2405.05904) (not verified this session)
- Plasticity loss (Hernandez-Garcia, Figliolia, Millidge; Jun 2026): GPT-style models from 5M to 314M non-embedding parameters lose plasticity in a multilingual CL setup, measured by a held-out Vietnamese probe. Onset follows a sublinear scaling law in size, so scale delays the problem but does not solve it. Plasticity loss also appears under stationary training. Symptoms: low-activity MLP units, lazy or collapsed attention heads, larger weight norms — [arXiv 2606.24752](https://arxiv.org/abs/2606.24752). Commentary says it does not establish which mitigations work at scale — [AI Weekly summary](https://aiweekly.co/alerts/plasticity-loss-in-llms-scales-sublinearly-paper-finds)
- Post-training forgetting at scale (ICLR 2026): forgetting decreases slightly with scale, and merging is unreliable — [arXiv 2510.17776](https://arxiv.org/html/2510.17776v1)
- Temporal merging gains grow with scale (multimodal), which suggests small models benefit less — [arXiv 2412.06712](https://arxiv.org/pdf/2412.06712)
- Lifelong editing collapses at about 1,000 sequential edits — [ACL 2025 Mirage](https://aclanthology.org/2025.acl-long.745). Editing can be superficial, with old knowledge recoverable by crafted prompts — [arXiv 2505.12636](https://arxiv.org/html/2505.12636v1)
- Other 2025–2026 CL-for-LM papers surfaced only by title (content unverified): "Revisiting Continual Learning in Language Models: A Three-Interface Diagnosis of Stability and Plasticity" — [arXiv 2611.30151](https://arxiv.org/pdf/2611.30151); "TFGN: Task-Free, Replay-Free Continual Pre-Training Without Catastrophic Forgetting at LLM Scale" — [arXiv 2605.15053](https://arxiv.org/pdf/2605.15053); "CurLL: A Developmental Framework to Evaluate Continual Learning in LMs" — [arXiv 2510.13008](https://arxiv.org/pdf/2510.13008); "Revisiting Replay and Gradient Alignment for Continual Pre-Training of LLMs" — [arXiv 2508.01908](https://arxiv.org/pdf/2508.01908); "Scalable Strategies for Continual Learning with Replay" — [arXiv 2505.12512](https://arxiv.org/html/2505.12512v1)

### Inferences (candidate solo projects, ordered by tractability)
1. **Changed-vs-new fact asymmetry on a real stream.** Use Wikidata qualifiers (start/end time) to label each probe fact as new (first appears in month t), changed (value replaced in month t) or stable. Track per-fact log-prob of the old vs. new value month by month with Pythia-160M/410M under full FT, replay, LoRA and SMF/memory layers. The open question is whether "failure to forget the old value" is the real bottleneck, and which architecture separates the two. Cheap, novel at this granularity, and connects to the editing-≠-learning literature.
2. **Prequential code length as the continual-LM metric**, with a surprise/fit/forgetting decomposition and validation against fact probes and forecasting accuracy (see Q2).
3. **Memory layers + date tokens.** Does routing month-specific content to sparse memory slots, keyed or conditioned by date, reduce interference for changed facts? SMF has been tested only on QA fact streams and MedMCQA, not on natural dated text. The open-source retrofit (arXiv 2604.05248, Qwen-0.5B) lowers the engineering cost.
4. **Plasticity-loss diagnostics on a temporal stream** (dead units, attention collapse, weight norm) at 160M–1B. This extends 2606.24752 from a multilingual to a temporal stream, and tests resets or shrink-and-perturb.
5. **Small-to-large transfer of method rankings** (Pythia 70M→1.4B on the same stream). Reviewers will ask about it, and few papers report ranking stability across scale.
- **Scale risk:** merging and forgetting results show scale-dependent effects in both directions, so small-scale conclusions need at least two or three sizes to be credible. Pythia's suite (70M–12B with identical data order) is the natural tool [BK] ([arXiv 2304.01373](https://arxiv.org/abs/2304.01373)).

### Gaps
- No source found that directly measures, per fact, how "update" difficulty depends on how strongly the old value was stored (frequency/recency). This looks open but is unverified.
- No study found of SMF or memory layers on time-ordered natural corpora.

## Q4. Venues and reviewer expectations

### Takeaway
Dedicated venues: CoLLAs (archival plus a non-archival track) and several NeurIPS 2026 continual-learning workshops; an ICML 2026 "Continual Adaptation at Scale" workshop also ran. The 2026 deadlines have passed, so target CoLLAs 2027, ICLR/ICML 2027 workshops, TMLR (rolling), or ACL/EMNLP for benchmark and fact-update work (TiC-LM was ACL 2025).

### Cited Findings
- CoLLAs 2026 (5th Conference on Lifelong Learning Agents): abstract deadline Apr 10, submission Apr 15, conference Sep 14–18, 2026, in person at POLITEHNICA Bucharest. The CFP invites work "from simple models to LLMs" — [CFP on ContinualAI list](https://groups.google.com/g/continualai/c/uOOz1D9uE6c). Non-archival track (journal or sister-conference papers, work in progress) closed Jul 1, 2026 — [CFP](https://groups.google.com/g/rl-list/c/jpZctlzIBxI)
- NeurIPS 2026 workshops: "Continual Learning in the Era of Foundation Models and Embodied Agents" (Sydney location), "Towards Test-Time Continual Learning Agents" (Paris), "Continual Learning for Enterprise AI Agents" (Atlanta/Paris). Workshops run Dec 12–13, 2026 — [NeurIPS 2026 workshops blog](https://blog.neurips.cc/2026/08/10/announcing-the-neurips-2026-workshops/); [workshop page](https://neurips.cc/virtual/2026/workshop/137501)
- ICML 2026 Workshop on Continual Adaptation at Scale (CFP) — [ContinualAI list](https://groups.google.com/g/continualai/c/T-Evv1W7E1k)
- A precedent workshop: NeurIPS 2024 "Scalable Continual Learning for Lifelong Foundation Models" — [NeurIPS 2024](https://neurips.cc/virtual/2024/workshop/84716)
- Venue precedents: TiC-LM at ACL 2025 — [ACL Anthology](https://aclanthology.org/2025.acl-long.1551); Daily Oracle at ICML 2025 — [PMLR](https://proceedings.mlr.press/v267/dai25l.html); ForecastBench at ICLR 2025 — [ICLR](https://proceedings.iclr.cc/paper_files/paper/2025/hash/ea74e45a229dac70b5b63b28d8934db6-Abstract-Conference.html); DatedGPT at NeurIPS 2026 — [NeurIPS](https://neurips.cc/virtual/2026/175082); WikiBigEdit at ICML 2025 — [arXiv 2503.05683](https://arxiv.org/html/2503.05683v2); Mirage of Model Editing at ACL 2025 — [ACL](https://aclanthology.org/2025.acl-long.745)

### Inferences (reviewer expectations; my synthesis, not sourced)
- Expected baselines: replay (fixed-ratio, as in TiC-LM), LR re-warming/meta-schedules, LoRA, full FT, an oracle retrain-from-scratch or cumulative-data baseline, and RAG for fact probes. For editing comparisons, include MEMIT/AlphaEdit and WikiBigEdit-style RAG/merging baselines.
- Expected rigor: multiple seeds, at least two or three model sizes to address "does it transfer", leakage controls (Pythia's pretraining cutoff vs. stream start), dedup between stream and probes, and released code and data. Small-scale papers do better as "mechanism/measurement" contributions (TMLR, CoLLAs, workshops) than as "SOTA method" claims at main conferences.

### Gaps
- No reviewer guidelines specific to CoLLAs or TMLR were retrieved; the expectations above are inference.
- CoLLAs 2027 dates were not found.

## Q5. Datasets and tools: availability, licensing, practicality

### Takeaway
Wikidata's structured data is CC0 and carries start/end-time qualifiers, which is ideal for auto-labeled new/changed/stable fact probes. Wikipedia text is CC BY-SA. GDELT is free for any use, though BigQuery access is billed. Forecasting-question archives exist (Halawi et al.'s 50K questions on HF; ForecastBench; Daily Oracle). I could not verify the Metaculus API license, the CC-News license or the Wikidata history-dump size.

### Cited Findings
- Wikidata licensing: structured data in the main, property and lexeme namespaces is CC0; text in other namespaces is CC BY-SA 4.0 — [Wikidata:Licensing](https://www.wikidata.org/wiki/Wikidata:Licensing)
- Wikidata keeps earlier values with start/end dates marking validity intervals, which DyKnow exploits to build time-sensitive questions — [DyKnow, arXiv 2404.08700](https://arxiv.org/html/2404.08700v3)
- TemporalWiki pairs Wikipedia snapshot diffs (training) with Wikidata snapshot diffs (probes), a ready template — [arXiv 2204.14211](https://arxiv.org/pdf/2204.14211)
- WikiBigEdit builds its updates from Wikidata snapshots (Feb–Jul 2024) and is reusable as a changed-fact probe set — [arXiv 2503.05683](https://arxiv.org/pdf/2503.05683)
- GDELT: quoted terms say datasets are "available for unlimited and unrestricted use for any academic, commercial, or governmental use of any kind without fee" (secondary quote; GDELT's own terms page was not fetched). BigQuery access falls under Google's billing and terms — [GDELT about page](https://www.gdeltproject.org/about.html); [secondary blog](https://jwatte.com/blog/gdelt-open-data-kalev-leetaru/). GDELT provides event and metadata URLs, not article full text [BK], so text must be scraped, with copyright caveats.
- Halawi et al. forecasting dataset on HF: 50,343 questions from Metaculus, Good Judgment Open, INFER, Polymarket and Manifold, spanning 2015–2024 — [HF dataset README](https://huggingface.co/datasets/YuehHanChen/forecasting_raw/blob/main/README.md)
- ForecastBench: a live, auto-updated question set (Manifold, Metaculus, Polymarket, RAND, ACLED, FRED, Yahoo Finance) — [ForecastBench](https://iclr.cc/virtual/2025/poster/28507)
- Daily Oracle data and code: agenticlearning.ai/daily-oracle — [arXiv 2411.08324](https://arxiv.org/abs/2411.08324)
- TiC-LM code and data pipeline: github.com/apple/ml-tic-lm (monthly CC splits plus TiC-Wiki, TiC-StackE and TiC-CodeDocs evals) — [arXiv 2504.02107](https://arxiv.org/abs/2504.02107v3)
- Open SMF retrofit pipeline for Qwen-2.5-0.5B — [arXiv 2604.05248](https://arxiv.org/pdf/2604.05248)

### Inferences
- **Most practical stream for one GPU:** monthly Wikipedia revision diffs (the changed text only) for 2020→2025 after Pythia's ~2020 cutoff, plus Wikidata-qualifier-derived probes. A few to tens of millions of tokens per month keeps each month's update to minutes or hours on 160M–410M models. Reuse TiC-LM's TiC-Wiki construction code where possible. Cross-check against TemporalWiki's design.
- For news, CC-News (from Common Crawl) or TiC-LM's monthly CC splits avoid scraping. GDELT is best used as a date-indexed URL and event index rather than a text source.
- For forecasting evaluation of small models, Daily Oracle-style T/F questions scored by log-likelihood are more feasible than Metaculus questions, which need reasoning beyond 410M models.

### Gaps
- Not verified: the Metaculus API/data terms (Metaculus has historically restricted bulk reuse, [BK] unverified), Polymarket data terms, the CC-News license and access status, the Wikidata full-history dump size (multi-TB compressed [BK], unverified), and Wikipedia "pages-meta-history" dump sizes. Check dumps.wikimedia.org and each platform's terms directly.
- DatedGPT data/checkpoint release status is unverified. If released, it is a strong time-sliced baseline at 1.3B.
