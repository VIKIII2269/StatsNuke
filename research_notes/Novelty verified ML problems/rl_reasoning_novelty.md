# RL reasoning "creates vs elicits": adversarial prior-art check (Dec 2026)

Reviewer stance: try to kill each idea. Full texts were read via arXiv HTML (fetched with curl, because WebFetch could not resolve arxiv.org in this session). The papers read in full or in their relevant sections are: 2509.25123, 2512.07783, 2607.07646, 2611.11260, 2602.08281, 2608.24949, 2609.15064, 2609.01274 (in part), 2611.33232 (related work and cost sections), and 2607.16097 (in part). Abstracts were checked for every other paper cited below. The citation chase used Semantic Scholar citation lists for 2509.25123 (57 citers), 2512.07783 (79), 2504.13837 (first 1000 of its citers, filtered by keyword), 2505.11711 (60) and 2607.07646 (1).

Overall verdicts:

| Idea | Verdict | One-line reason |
|---|---|---|
| R1 RL vs search at matched samples | **NARROWED** | The parts are taken: "RL as amortized best-of-N" (theory, 2412.01951), a sample "exchange rate" with break-even training cost (2611.33232, but for images), a base-to-RL budget rule (2609.01274, but at inference only), and exact base probability vs RL success (2608.24949, 2607.16097). What remains is the specific ratio ρ = total RL rollouts / summed 1/p_base on held-out compositions in from-scratch models, plotted as a phase diagram. |
| R2 Corpus-verified absence | **NARROWED (weak)** | No paper found that runs infini-gram/WIMBD absence checks on RLVR targets. But Olmo 3 RL-Zero decontaminated its RL data against the pretraining corpus, Echo Chamber trains from scratch on open mixtures, and "Where RL Breaks" already queries OLMo corpora with infini-gram during RL. The bigger problem is that a missing n-gram does not show a missing capability. |
| R3 Mechanistic signature of creation | **NARROWED** | Mechanistic RL studies on natural LLMs are now numerous. Some ask exactly "can RL create novel features?" (2609.15064) or find the features where RL succeeds and the base fails (2604.25011). None does it in from-scratch synthetic models where creation is established by an exact p_base, comparing a creation regime against a sharpening regime. |
| NEW: capacity-of-update test | **ALIVE in narrow form** | Steering-vector, TinyLoRA and rank-1 studies show small updates recover RL gains on LLM math. None ties the minimum update capacity to an exactly measured p_base, or to whether creation happened. |

---

## IDEA R1 — RL vs best-of-N search at matched samples (ρ = S/R, S = 1/p_base)

### Verdict: NARROWED

### Evidence (what is already done)
1. **The theory framing "RL/sharpening = amortized best-of-N", with cost set by coverage (≈1/p), is already published.** Huang et al., *Self-Improvement in LMs: The Sharpening Mechanism* (2412.01951, ICLR 2025) formalize post-training as amortizing best-of-N inference. They give sample complexity in terms of coverage and include "inference-time and amortization experiments". Chen et al., *The Coverage Principle* (2510.15020) prove coverage is "necessary and sufficient for post-training and test-time scaling methods such as Best-of-N". Foster, Mhammedi & Rohatgi (2503.07453, COLT 2025) show coverage lower-bounds the runtime of any RL exploration algorithm. Together these predict that on a single prompt, S and R are both Θ(1/p) up to constants. An empirical ρ only goes beyond that through cross-prompt generalization. https://arxiv.org/abs/2412.01951 · https://arxiv.org/abs/2510.15020 · https://arxiv.org/abs/2503.07453
2. **"How many base samples is one RL sample worth?" with training cost included has been measured, but only for text-to-image.** Bhatnagar, *How Many Samples Is RL Worth? Best-of-N vs RL Post-Training for T2I* (2611.33232) defines an "exchange rate" (best-of-16 with a VLM picker roughly matches one RL image on most prompts). It computes a break-even number of served prompts that includes Flow-GRPO training cost (Table S10) and counts prompts that RL solves and base@128 misses. Wang & Ying (2611.02366) are concurrent. https://arxiv.org/abs/2611.33232
3. **LLM version at inference-matched budgets.** Sun et al., *From Base Rollouts to RL Reasoning: A Budgeted Search Perspective* (2609.01274, EMNLP Findings 2026) fit N_Base ≈ α N_RL^β across 10 models (the BOPTR rule) and read the result as "internalized search". The paper says explicitly: "RL training cost itself is also excluded." https://arxiv.org/abs/2609.01274
4. **Exact base probability vs RL success, with reward density varied.** Clay et al., *Demystifying RL Post-Training* (2608.24949, one of the papers listed in the brief) use SFT+/SFT− to set the exact probability of a target string or an AIME answer. Sparse RL succeeds at a 3.5% prior after a 40-step plateau, fails at 0.5%, and dense Levenshtein or PRM rewards rescue the 0.5% case. This is a two-axis (p_base × reward density) result already, in pretrained LLMs on a single target with no held-out compositions. https://arxiv.org/abs/2608.24949
5. **From-scratch synthetic, held-out problems, RL vs base at large budgets.** Abdulsalam, Patel & Saxe (2607.07646): a 12-layer, 512-dim transformer pretrained on rewrite chains reaches 0% base pass@1024 on Buckets 4–5, while RL solves them at pass@16 (Table 1). They compare against RFT but never convert RL training rollouts into a sample cost. https://arxiv.org/abs/2607.07646
6. **From-scratch models with exact enumerable policy probabilities.** Shen, …, Telgarsky (2607.16097, chess, 5M–1B models trained from scratch). Move probabilities are computed exactly over legal moves. On easy puzzles RL amplifies moves SFT already preferred; on hard puzzles it promotes correct moves from below 5% probability into the top-k ("tail discovery"). They fit a joint pretraining–RL compute law but do not compare against best-of-N. https://arxiv.org/abs/2607.16097
7. **Base probability or exploration budget as the controlling variable.** Qu (2611.11260) defines "effective full-solution support", meaning recoverable "under a feasible sampling and exploration budget". They note that a solution sampled 1 in 10⁵ and one sampled 1 in 5 "present very different exploration problems", and that a Gemma checkpoint learned despite held-out pass@64 = 0 because the training prompts had rare successes. Wachi et al. (2602.01523) give a relative-budget theory in which RL sample complexity "explodes" when informative trajectories are rare. Wang et al. (2602.08281) estimate instance-level solvability and show composite success tracks the joint probability of the atomic steps. Zhang et al. (2512.07783) frame the same idea as the "edge of competence". https://arxiv.org/abs/2611.11260 · https://arxiv.org/abs/2602.01523 · https://arxiv.org/abs/2602.08281 · https://arxiv.org/abs/2512.07783
8. **Rare-event estimation of LM output probabilities via importance sampling** is an established method in small transformers (Wu & Hilton, 2410.13211), so the "exact or importance-sampled p_base with CIs" part is a methods borrow, not a contribution. https://arxiv.org/abs/2410.13211
9. **Domain-specific claims that RL beats search in cost.** 2605.18374 reports that a GRPO policy is 91× cheaper than cumulative best-of-64 in execution and search cost on a combinatorial-optimization solver task. 2509.05208 (SVG generation) estimates that about a million samples would be needed to match RL. https://arxiv.org/abs/2605.18374 · https://arxiv.org/abs/2509.05208

### Closest papers table
| Paper | Does | Does NOT do (gap for R1) |
|---|---|---|
| 2611.33232 exchange rate (T2I) | base-samples-per-RL-sample, break-even including RL training cost | language/reasoning, held-out compositions, exact p_base, from-scratch models |
| 2609.01274 BOPTR | N_Base ≈ αN_RL^β mapping across 10 LLMs | excludes RL training rollouts; natural benchmarks; no exact probabilities |
| 2608.24949 Demystifying RL | exact target probability × sparse/dense reward → RL success | single target per prompt; no held-out generalization; no S/R accounting |
| 2607.07646 rewrite grammar | from-scratch; base pass@1024 vs RL pass@16 on held-out problems | no rollout-cost accounting; no p_base below the 1/1024 floor; no phase diagram |
| 2412.01951 / 2510.15020 / 2503.07453 | theory: post-training amortizes best-of-N; coverage governs both | no from-scratch empirical ρ; no cross-prompt generalization term |
| 2611.11260 Primitives & Paths | budget-relative support axis × primitive coverage | pass@64 only; small pretrained LMs; no cost ratio |
| 2607.16097 chess | from-scratch models, exact move probabilities, tail discovery, RL compute laws | no best-of-N comparison |

### Remaining gap (publishable?)
What still looks undone is an empirical estimate of **ρ = (Σ over held-out instances of 1/p_base(x)) / (total RL training rollouts until held-out pass@1 ≥ 0.5)**, with p_base estimated exactly or by importance sampling well below the pass@k floor (for example 10⁻⁶–10⁻¹²). It would be mapped against pretraining exposure and reward density in from-scratch models. The interpretable claim: ρ ≫ 1 means RL's held-out gain cannot be explained as "search the base model could have done on that instance", which is a quantitative, budget-free version of "creates".

Risks:
- (a) Reviewers will say theory already predicts ρ ≈ O(1) per prompt, so any ρ ≫ 1 is just generalization across prompts, already shown qualitatively by 2509.25123 and 2607.07646.
- (b) The matching must be fair: count search cost per held-out instance and RL cost once.
- (c) 2611.33232 and 2609.01274 will be cited as "already did matched-sample comparisons". The contribution has to be pitched as the exact-probability, training-cost-inclusive, from-scratch version plus the phase diagram, which is moderate novelty.

### Query log (R1)
- WebSearch (extended): "RLVR sample cost versus best-of-N search matched samples base model probability correct answer 'creates or elicits' synthetic transformer"
- WebSearch (extended): "RL post-training as amortized search: number of RL rollouts needed versus 1/p pass@k base model, small transformer from scratch"
- WebSearch (extended): "reinforcement learning language models speedup over best-of-N sampling sample complexity coverage base model empirical phase diagram"
- WebSearch: "'best-of-N' versus RL training compute tradeoff reasoning 'number of rollouts' amortize inference-time search language model 2026"
- WebSearch: "Foster 'computational role of the base model in exploration' coverage RL language models sample complexity"
- WebSearch: "exact likelihood base model correct answer held-out composition before RL importance sampling estimate rare event pass@k synthetic"
- WebSearch: "RL training rollouts required scales inversely with base model success probability empirical study transformer synthetic task 'pass rate' exploration bottleneck 2026"
- WebSearch: "'generalization' RL held-out problems base model zero success 'cross-problem' transfer outperforms best-of-N sampling compute synthetic composition small transformer"
- arXiv search: "best-of-N reinforcement learning sample efficiency base model probability"; "RL search matched samples reasoning"; "amortized search reinforcement learning language model reasoning"; "RLVR exploration cost pass rate rare correct"; "RL best-of-N base model"; "RL versus best-of-N"; "reinforcement learning sharpening best-of-N"; "creates or elicits reinforcement learning"; "RLVR new capabilities synthetic pretraining from scratch"; "RL compositional generalization transformer from scratch"; "pass@k base model RL boundary"; "exchange rate RL samples"; "training compute inference compute tradeoff reinforcement learning reasoning"; "repeated sampling versus reinforcement learning"; "coverage best-of-N reinforcement learning"; "RL sharpening amortize inference"; "RL grokking"
- OpenAlex: "reinforcement learning best-of-N sampling language model reasoning base model"; "RLVR new capability composition synthetic"; "reinforcement learning verifiable rewards pass@k base model reasoning boundary" (all filtered to 2025 onward)
- Semantic Scholar citations: 2509.25123, 2512.07783, 2504.13837 (keyword-filtered)

---

## IDEA R2 — Corpus-verified absence (OLMo + infini-gram/WIMBD)

### Verdict: NARROWED (weak; high risk)

### Evidence
1. **Olmo 3 RL-Zero** (2512.13961): Ai2 decontaminated the RL-Zero data against pretraining and midtraining data so that RLVR effects could be studied without leakage, and found that random rewards stopped helping once the evaluation data was clean. This is corpus-verified absence of evaluation items, though not of capabilities. https://arxiv.org/abs/2512.13961
2. **Echo Chamber** (Zhao et al., 2504.07912, COLM 2025): models trained from scratch on fully open mixtures, with RL outputs traced back to formats present in pretraining data ("RL amplifies behaviors learned in pretraining"). This gives corpus control by construction. https://arxiv.org/abs/2504.07912
3. **Where RL Breaks** (Wang & Chen, 2610.25836): uses infini-gram exact-match lookup over OLMo's Dolmino and OLMoE-mix corpora on n-grams from RL failures, then continues pretraining on the matched documents. The pipeline (OLMo2 + infini-gram + RLVR) already exists, but the question it asks is different. https://arxiv.org/abs/2610.25836
4. **Studies that chose OLMo because its data is open:** RLVR Sharpens the Pencil, Not the Mind (2611.02574; OLMo-2-1B over 13 RLVR checkpoints, coverage 94.5→96.9%, sharpening verdict); Scalpel vs Hammer (2507.10616; OLMo-2 chosen so acquisition can be traced to pretraining); Base Models Can Reason By Taking a Cue From Training Data (2610.06851; Olmo-3 cue tokens traced to training data with causal data interventions); Capability Provenance (2606.19625; TrackStar attribution over Dolma3 for OLMo3-7B); OLMo-3 RLVR checkpoint trajectories (2610.31624).
5. **Absence by construction instead of by corpus search:** RandomCalculation (2507.10532: leakage-free generated arithmetic, where only correct rewards push past the base boundary); Irreducible Supervision (2611.38365: a typed DSL where the base model has zero capability, and RL keeps but does not extend composition); MATH-Perturb (2612.03956: modified answers "no model can have seen in pretraining"); unseen-language translation with RL (2606.06428).
6. **Infrastructure:** OLMoTrace (2504.07096) already maps OLMo outputs, including RLVR-stage models, to verbatim training spans with infini-gram. https://arxiv.org/abs/2504.07096

### Closest papers table
| Paper | Overlap | Gap |
|---|---|---|
| Olmo 3 RL-Zero (2512.13961) | RL data decontaminated against the actual pretraining and midtraining corpus | checks evaluation-item leakage, not absence of target capabilities; no create/elicit test |
| Echo Chamber (2504.07912) | full control of the pretraining corpus (from scratch, open mixtures) | small models only; tests amplification of present formats, not acquisition of absent ones |
| Where RL Breaks (2610.25836) | OLMo2 + infini-gram over pretraining corpora + RLVR | used for data repair, not absence verification |
| RLVR Sharpens the Pencil (2611.02574) | OLMo-2 RLVR create/elicit question | no corpus lookup; pass@256 and probes |
| RandomCalculation (2507.10532) / 2611.38365 | target capability guaranteed absent | guaranteed by construction, which is a stronger guarantee than corpus search |

### Remaining gap and risk
No paper found uses infini-gram/WIMBD counts of zero on the target compositions or strings as the inclusion criterion for an RLVR create-vs-elicit study on OLMo. The literal claim survives.

Two risks:
1. **Conceptual (likely fatal at a top venue):** a zero exact-match count does not mean the capability is absent. Paraphrases, the component skills, and analogous procedures will be in a 4–6T-token corpus. Absence by construction (synthetic, from scratch) is already the accepted stronger control.
2. **Novelty:** reviewers will see it as Olmo 3 decontamination plus OLMoTrace plus a standard RLVR run.

A publishable variant would need a graded exposure variable rather than a binary one: corpus frequency of the composition and of its components (0, 1–10, …) as a covariate for RL gain on matched tasks, paired with an exact p_base. Even then, "pretraining frequency predicts RL headroom" is partly anticipated by 2512.07783 (≥1% exposure is needed for contextual transfer) and 2607.16097 (pretraining tokens predict the RL slope). Recommend deprioritizing.

### Query log (R2)
- WebSearch (extended): "RLVR OLMo pretraining corpus infini-gram verify capability absent from pretraining data reinforcement learning new knowledge"
- WebSearch (extended): "reinforcement learning post-training gains predicted by pretraining data frequency n-gram counts open pretraining data OLMo Pythia"
- WebSearch (extended): "'OLMo' 'RL-Zero' fully open pretraining data contamination study RLVR elicits versus learns"
- WebSearch: "does RL teach skills not in pretraining data? verified via pretraining corpus search zero occurrences OLMo GRPO experiment"
- WebSearch: "RLVR 'pretraining data' attribution OLMo 'elicit' new reasoning traced to training documents OLMoTrace reinforcement learning outputs novelty"
- WebSearch: "RL post-training 'never appears' in pretraining corpus OLMo Dolma n-gram check new skill acquisition 2026 arXiv"
- arXiv search: "infini-gram reinforcement learning" (0 results); "OLMo reinforcement learning pretraining data"; "pretraining data frequency reinforcement learning verifiable rewards" (0); "RLVR pretraining corpus"; "reinforcement learning absent pretraining data"; "Pythia reinforcement learning pretraining data"; "Dolma reinforcement learning" (0); "pretraining exposure reinforcement learning capability OLMo" (0); "RL unseen during pretraining capability language model"
- OpenAlex: "reinforcement learning language model pretraining corpus n-gram absent capability"; "RLVR open pretraining data OLMo contamination"; "infini-gram post-training"

---

## IDEA R3 — Mechanistic signature of creation vs sharpening

### Verdict: NARROWED

### Evidence (mechanistic RL work that already exists)
1. **Fixed-SAE Track** (Du et al., 2609.15064) asks almost word for word "can RL create genuinely novel features, and which existing features does it enhance or suppress?" One shared SAE over base and RL checkpoints shows RL drift is small, late-layer, and dominated by formatting features. Steering those features into the base model recovers about 80% of the RL gain. A reasoning feature set R is causally necessary yet cannot be injected as a static vector. The abstract says it also designs "a synthetic benchmark with features known by construction" to test whether RL can instill novel features. That benchmark is pretrained-LLM based (Qwen2.5-Math), not from scratch. https://arxiv.org/abs/2609.15064
2. **Why Does RL Generalize? A Feature-Level Mechanistic Study** (Shi et al., 2604.25011, ACL 2026): "focusing on samples where RL succeeds but the base model fails", they find a compact, task-agnostic feature set that causally mediates generalization. This is the "RL-created" case analyzed mechanistically, in natural LLMs and without exact p_base. https://arxiv.org/abs/2604.25011
3. **Reasoning or Pattern Exploitation?** (2610.39182): a small LLM RL-trained on Tic-Tac-Toe, analyzed with SAEs. RL "neither adds nor removes concept information but reorganizes which features dominate". https://arxiv.org/abs/2610.39182
4. **Circuit- and head-level work:** Thinking Sparks (2509.25758: GRPO activates and prunes emergent heads); RL Fine-Tuning Enhances Activation Intensity and Diversity (2509.21044, EAP); Control-Diverse RFT (2608.08224: activation ≠ control); Why RL Preserves Circuits Better than SFT (2605.28860); Many Biases, One Circuit (2610.22937: RL tunes a pretrained cue-routing circuit); Spurious Rewards Paradox (2601.11061: path patching finds an anchor-adapter circuit); Mechanistically Interpreting Sample Difficulty (2605.28388: T-SAE features for easy vs hard problems).
5. **Weight-space evidence:** Mukherjee et al. (2505.11711) and Balashov (2507.17107) find RL updates are 5–30% sparse but full-rank. The Path Not Taken (2511.08567) shows RLVR updates go off the principal directions. Scalpel vs Hammer (2507.10616) finds Q/K weights change most.
6. **Low-capacity / steering recovery (elicitation evidence):** bias-only steering matches full RL (2505.18706); trainable steering vectors show "capacity … very small but not infinitely compressible" (2609.34344); TinyLoRA reaches 90% of the gain with 13 parameters (2602.04118); RL in diffusion transformers ≈ activation steering (2611.26627); rank-1 LoRAs (2511.06739); sparse policy selection at 1–3% of tokens (2605.06241); a few decisions the base would not make (2610.24663).
7. **From scratch, behavior or theory only:** 2607.07646 does trajectory-level "macro" analysis (behavioral, not internal). Theory: single-layer linear transformer under outcome RL learns a vertex-by-vertex traversal algorithm (2601.15158, NeurIPS 2026); RL vs SFT on sparse Boolean functions (2511.17852); implicit curriculum in RLVR via Fourier analysis (2602.14872). An RL-trained small sorting transformer develops a world model (2510.18315), but without a pretrain-then-RL split.

### Closest papers table
| Paper | Overlap | Gap |
|---|---|---|
| 2609.15064 Fixed-SAE Track | asks whether RL creates novel features; steering recovers 80% | pretrained LLM math, so creation is not verified; no creation vs sharpening contrast in controlled models |
| 2604.25011 Why RL generalizes | mechanism on RL-success / base-fail samples | natural LLMs; "base fails" judged by sampling, not exact p_base |
| 2607.07646 rewrite grammar | from-scratch, creation shown (base@1024 = 0) | only trace-level macros; no internal circuits, weight diffs or patching |
| 2610.39182 Tic-Tac-Toe SAE | small model, finite domain, SAE over RL | not from scratch; no creation regime |
| 2601.15158 outcome RL theory | proves RL builds an interpretable algorithm | linear 1-layer theory; no pretraining substrate; no sharpening contrast |
| 2509.25758 Thinking Sparks | emergent heads under GRPO | large LLMs; no ground truth on creation |

### Remaining gap
Use from-scratch synthetic models (as in 2607.07646 or 2509.25123-style function composition) where creation vs sharpening is decided by exact p_base on held-out compositions. Within one model, choose task families that fall in each regime. Then compare: (i) weight-diff sparsity and rank, (ii) patching or attribution for whether the held-out composition reuses primitive circuits or forms a new composition pathway (for example a new head that routes an intermediate result), (iii) steering-vector recovery. This contrast has not been done.

Risks:
- "New circuit" is hard to operationalize. Small models often contain weak precursors, so the answer may come out as "reweighting with low-magnitude precursors" for every regime, an unpublishable null unless framed well.
- 2609.15064 and 2604.25011 will be cited as having done the mechanistic question. The novelty sits entirely in ground-truth regime labels and the from-scratch substrate.

### Query log (R3)
- WebSearch (extended): "'Dissecting Reinforcement Learning: Mechanisms Behind Compositional Reasoning in LLMs'" (turned out to be a CMU MS thesis, CMU-CS-26-107, on data and loss ablations where negative samples drive the gains; not mechanistic-interpretability)
- WebSearch (extended): "mechanistic interpretability RL fine-tuning new circuits versus reweighting existing circuits activation patching GRPO synthetic compositional task"
- WebSearch (extended): "does reinforcement learning create new circuits or amplify existing ones transformer interpretability RLVR weight diff sparse subnetwork"
- WebSearch: "small transformer trained from scratch then RL fine-tuned mechanistic analysis attention heads before and after RL synthetic task new mechanism emerges"
- WebSearch: "'outcome-based reinforcement learning' transformers provably learn chain-of-thought mechanism theory parity graph traversal 2025"
- WebSearch: "steering vector or rank-1 LoRA recovers RL gains elicitation versus new capability test synthetic held-out composition base model probability"
- WebSearch: "'The Path Not Taken' RLVR off-principal parameter updates; 'LoRA without regret' rank-1 RL information per episode"
- arXiv search: "mechanistic reinforcement learning transformer circuits"; "reinforcement learning new circuits"; "RL fine-tuning mechanistic interpretability reasoning"; "circuit reinforcement learning verifiable rewards"; "sparse autoencoder reinforcement learning features reasoning"; "activation patching reinforcement learning fine-tuning"; "RL post-training internal mechanisms composition" (0)
- OpenAlex: "mechanistic interpretability reinforcement learning fine-tuning language model circuits"; "reinforcement learning creates new features or amplifies existing features language model"
- Semantic Scholar citations: 2505.11711 (Mukherjee; 60 citers, keyword-filtered); 2607.07646 (1 citer)

---

## NEW CANDIDATE — "Capacity-of-update" test of creation, conditioned on exact p_base

**Question:** in from-scratch synthetic models, what is the smallest update that reproduces RL's held-out gain (one steering vector per layer, then TinyLoRA with k parameters, then rank-r LoRA, then full fine-tuning), as a function of exactly measured p_base on held-out compositions and of pretraining exposure? Hypothesis: there is a sharp transition. In the sharpening regime (p_base above about 1/N_rollouts) an input-independent steering vector suffices. In the creation regime (p_base ≪ 1/total rollouts) input-dependent capacity is required. This gives a cheap, falsifiable, quantitative "signature of creation" and connects R1 and R3.

**Prior art checked:** 2505.18706 (bias-only steering matches RL on math, with much weaker gains on Llama, an elicitation reading); 2609.34344 ("capacity … very small but not infinitely compressible", varies with depth); 2602.04118 TinyLoRA (13 parameters); 2611.26627 (diffusion RL ≈ steering; no claim of necessity); 2609.15064 (steering recovers 80%); 2511.06739 rank-1 LoRA; the Thinking Machines "LoRA Without Regret" argument that RL carries O(1) bits per episode. **None conditions the needed capacity on base-model probability, or on ground-truth creation versus sharpening, or uses from-scratch controlled models.** One web search explicitly targeting "adapter rank vs base pass rate" found nothing; the summary noted only an informal pattern in 2505.18706 (smaller steering gains on Llama).

**Verdict: ALIVE in narrow form** (5 web or arXiv queries plus OpenAlex; see the queries below).

**Risk:** in tiny from-scratch models even a full update may be "small", so the capacity gradient could be confounded with model size. It needs matched-difficulty controls and the R1 ρ measurement.

Queries:
- WebSearch: "steering vector or rank-1 LoRA recovers RL gains …"
- WebSearch: "minimal adapter rank or steering vector needed to reproduce RL gains depends on base model pass rate hard problems acquisition vs elicitation"
- arXiv search: "steering vector reinforcement learning"; "trainable steering vectors RLVR"; "rank-1 LoRA reinforcement learning reasoning"; "low-rank reinforcement learning capability"; "bias-only reinforcement learning"
- OpenAlex: "steering vector recovers reinforcement learning gains"

---

## Other relevant papers found in the citation chase (for positioning)
- 2512.01970 Atomic Skills are the Prerequisite (RL synthesizes only after atomic SFT)
- 2512.01775 Countdown skill composition (Park, Kaur, Arora)
- 2609.19465 Compositional reasoning under RL (decomposed-to-composed asymmetry)
- 2606.18089 From Reasoning Traces to Reusable Modules (ICML 2026; SFT supplies modules, RL recombines them)
- 2602.07992 When is compositional reasoning learnable from verifiable rewards (task-advantage ratio theory)
- 2611.38365 Irreducible Supervision (RL maintains but does not extend composition; Qwen3-8B DSL)
- 2606.04272 RL Excursions during Pre-Training (RL applied directly to pretraining checkpoints expands pass@k)
- 2610.39295 No free lunch in RLVR (a theorem on the pass@1 vs pass@k price)
- 2610.34894 What Outcome RL Buys (reach ≤ 2.1 pp)
- 2507.14843 Invisible Leash
- 2505.24864 ProRL
- 2506.10947 Spurious Rewards
- 2509.21128 RL Squeezes, SFT Expands
- 2605.06241 Sparse policy selection
- 2610.24663 A few decisions the base model would not make
- 2605.16787 Unlearnability phenomenon
- 2610.04978 Per-problem RL gains are shared across runs (base pass rate and likelihood explain only about 30% of the explainable variance; relevant to R1 as evidence that p_base alone is a weak predictor)
