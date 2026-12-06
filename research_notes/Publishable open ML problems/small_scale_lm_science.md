# Open, Publishable Problems in Small-Scale LM Training & Architecture Science (≤1B params, 1 GPU), as of Dec 2026

Method note: arxiv.org, aclanthology.org and alphaxiv.org did not resolve from this research session's network, so most 2026 claims come from search-engine snippets of those pages rather than full-text reads. Only the modded-nanoGPT GitHub README was fetched directly. Claims marked **[snippet]** were seen only in search summaries. Claims marked **[prior knowledge]** come from the researcher's background knowledge (cutoff mid-2026), with canonical arXiv URLs that were not re-checked in this session. Several 2026 arXiv IDs below (e.g. 2610.xxxxx, 2611.xxxxx) appeared only in search results; treat the titles and IDs as unverified until someone opens the papers.

Each problem card in the Inferences sections uses this format: **Why open / SOTA / Solo contribution / Compute / Success metric / Venue.** Compute and venue are the researcher's own estimates, not sourced facts.

---

## 1. Sample-efficient pretraining (BabyLM 2026, curricula, data ordering, synthetic data for small-data regimes)

### Takeaway
BabyLM is now in its 4th edition (2026): it has a multilingual track, detoxified corpora and an epoch limit, and the official Findings paper is out. Across editions, the most reliable gains have come from new objectives and architectures (e.g. hybrid causal/masked GPT-BERT), not from curricula. Curriculum and data-ordering effects remain weak or inconsistent. That makes rigorous negative or positive results on ordering, tokenization and multilingual exposure order publishable.

### Cited Findings
- The 2026 edition, "BabyLM Turns 4 and Goes Multilingual," held its call for papers in Feb 2026. Changes: detoxified versions of all datasets (toxic content had been found in the original corpus) and a new **training-epoch limit** for fairer comparisons — [CfP, arXiv 2602.20092](https://arxiv.org/pdf/2602.20092) [snippet]
- The official results paper is "Findings of the Fourth BabyLM Challenge & Workshop: Going Beyond English" (Choshen et al.), in the Proceedings of the 2nd BabyLM Workshop — [ACL Anthology 2026.babylm-main.37](https://aclanthology.org/2026.babylm-main.37/); event page [ACL Anthology BabyLM 2026](https://aclanthology.org/events/babylm-2026/) [snippet; full text not retrieved, so the 2026 winners and track rankings are unknown here]
- The 2026 STRICT / STRICT-SMALL evaluation suite has three parts: zero-shot tasks (BLiMP, EWoK, COMPS, plus a hidden task announced shortly before the deadline), fine-tuning tasks (BoolQ, MNLI, etc.) and human-likeness measures — [search summary of 2026 workshop papers via ACL Anthology event page](https://aclanthology.org/events/babylm-2026/) [snippet]
- 2026 workshop results reported in snippets:
  - Learnable subword tokenization ("Subword Segmental BabyLMs") improves sample efficiency — [arXiv 2609.01151](https://arxiv.org/pdf/2609.01151) [snippet]
  - Multilingual BabyLM performance depends on both the amount and the **order** of language exposure, and Dutch-primary configurations were best overall — [ACL Anthology BabyLM 2026](https://aclanthology.org/events/babylm-2026/) [snippet; paper not individually identified]
  - MLM-only is strongest on grammatical minimal pairs, while auxiliary objectives help entity-state tracking and reading-time prediction — [ACL Anthology BabyLM 2026](https://aclanthology.org/events/babylm-2026/) [snippet]
- 2025 (3rd) BabyLM Findings (Charpentier et al.):
  - The baseline for Strict and Strict-Small was the previous year's winner, **GPT-BERT**.
  - New training objectives and architectures produced the best results, and interaction with teacher models (Interaction track) can yield high-quality LMs.
  - Strict-Small was capped at 10M words, and total exposure including repeated epochs was capped at 100M words.
  - Source: [ACL Anthology 2025.babylm-main.28](https://aclanthology.org/2025.babylm-main.28)
- 1st BabyLM (2023) winners were ELC-BERT and Boot-BERT, both LTG-BERT derivatives — [Findings of the BabyLM Challenge, arXiv 2504.08165](https://arxiv.org/html/2504.08165v1)
- 2nd BabyLM Findings (2024) — [arXiv 2412.05149](https://arxiv.org/pdf/2412.05149) (not read in detail this session)
- "Implicit Curriculum" (Apr 2026) proposes that skills emerge in a consistent order across models, while loss curves don't directly reflect downstream performance — [arXiv 2604.08510](https://arxiv.org/html/2604.08510) [snippet; title inferred from search summary]

### Inferences
**Problem 1.1 — Does data ordering or curriculum help under an epoch-limited budget?**
- *Why open:* Past BabyLM editions found curricula weak. The 2026 epoch cap changes the trade-off between repetition and diversity, so earlier null results may not carry over.
- *SOTA:* GPT-BERT-style hybrids as baselines; 2026 multilingual exposure-order effects.
- *Solo contribution:* A pre-registered, multi-seed (≥5 seeds) ablation of ordering strategies (child-directed speech first, difficulty-sorted, random) with a GPT-BERT baseline. Report variance across seeds; prior curriculum claims are often within seed noise.
- *Compute:* 10M words with ~100M-param models takes roughly GPU-hours per run on one consumer or A100 GPU, so a full grid of ≤100 runs is feasible.
- *Metric:* BLiMP/EWoK/hidden-task deltas with confidence intervals over seeds.
- *Venue:* BabyLM workshop (co-located with EMNLP/CoNLL), CoNLL, or ACL Findings.

**Problem 1.2 — Multilingual exposure order and cross-lingual transfer in small-data regimes**
- *Why open:* The 2026 snippet shows that order and amount matter, but there is no mechanistic account of why. A dose-response curve for L2 onset ("critical-period"-like effects in LMs) is open.
- *Solo contribution:* Vary L2 onset time and L1:L2 ratio. Probe for interference and transfer with per-language BLiMP-style minimal pairs (e.g. MultiBLiMP, if available).
- *Metric:* Per-language minimal-pair accuracy as a function of onset time.
- *Venue:* BabyLM, CoNLL, or TACL (cognitive angle).

**Problem 1.3 — Synthetic or teacher-generated data for the Interaction track**
- *Why open:* Teacher interaction helps, but it is unclear which part of the signal (rewritten simplified text, corrective feedback, or distillation logits) does the work.
- *Solo contribution:* Factorial ablation of the teacher-signal types with a small open teacher (≤8B, run in inference only).
- *Compute:* One GPU, with teacher inference as the bottleneck.

**Problem 1.4 — Tokenization as a sample-efficiency lever**
- 2026 evidence suggests learnable segmentation helps (arXiv 2609.01151). Comparing BPE, Unigram, learned segmentation and byte-level at 10M words is cheap and directly relevant. See also §4.

**Problem 1.5 — Evaluation reliability**
- *Why open:* BabyLM's suite mixes minimal-pair, fine-tuning and human-likeness metrics. A study of seed variance and rank stability across tasks (how many seeds are needed to separate submissions) would be a valued meta-contribution.

### Gaps
- Official BabyLM 2026 winners, scores, the identity of the hidden task, and the multilingual track's language set and budgets were not retrievable (aclanthology.org and arXiv blocked). Exact Strict (100M) and Strict-Small (10M) budgets for 2026 are assumed from earlier editions, not confirmed.
- No 2026 source found that quantifies curriculum effect sizes under the new epoch limit.

---

## 2. Architectures: diffusion LMs, SSM/hybrids, memory layers, small MoE, looped/recurrent-depth, TTT layers

### Takeaway
Every architecture family has active 2026 work, and most papers run their ablations at 100M–1.5B scale, which keeps many follow-up questions solo-tractable:
- **Diffusion LMs:** block-diffusion design choices (block size, generation order, cross-block revision) and AR-vs-diffusion data efficiency.
- **Linear-RNN / SSM:** state tracking, erase/write decoupling, stability, and hybrid ratios.
- **Looped transformers:** loop-count schedules, fixed-point convergence, and train/test depth mismatch.
- **Small MoE:** granularity and shared experts below 1B.
- **Memory and TTT layers:** parallelization and fair comparisons.

### Cited Findings
**Diffusion LMs**
- Block diffusion is now called the dominant paradigm for scaling discrete diffusion LMs. LLaDA2.0 is a 100B-class model combining AR-to-diffusion conversion, block diffusion and MoE — [Aman's AI primer on dLLMs](https://aman.ai/primers/ai/diffusion-LLMs/); [Multi-Block Diffusion LMs, arXiv 2606.29215](https://arxiv.org/pdf/2606.29215) [snippet]
- Open: block diffusion lacks cross-block context. A 2026 paper revises committed tokens using later-block context (training-free, plus a Multi-Block Edit SFT variant) — [Beyond Block Boundaries, arXiv 2607.22663](https://arxiv.org/pdf/2607.22663) [snippet]
- Other 2026 block-diffusion design papers:
  - [Rethinking the Generation Order of Block Diffusion LMs, arXiv 2607.24306](https://arxiv.org/pdf/2607.24306)
  - [Adaptive Block Diffusion: training–inference mismatch, arXiv 2606.29275](https://arxiv.org/pdf/2606.29275)
  - [Overlapping Block Denoising, arXiv 2611.14387](https://arxiv.org/pdf/2611.14387)
  - [One Block Ahead: sampler state, arXiv 2610.19510](https://arxiv.org/pdf/2610.19510)
  - [How To Build A Modern Diffusion Language Model, arXiv 2610.33391](https://arxiv.org/pdf/2610.33391)
  - [DSL-LLaDA, continuous denoising at 8B, arXiv 2606.01024](https://arxiv.org/pdf/2606.01024)
  - All [snippet]
- Which corruption process to prefer depends on task, scale and serving regime, and is described as a major open question. Diffusion scaling laws and closing the gap to AR are active areas — [Aman's AI primer](https://aman.ai/primers/ai/diffusion-LLMs/) [snippet; secondary source]
- LLaDA-MoE with 1.4B active parameters surpasses prior 8B diffusion LMs, and its authors say their study is constrained by model size — [arXiv 2509.24389](https://arxiv.org/pdf/2509.24389) [snippet]
- Foundational papers [prior knowledge]:
  - LLaDA — [arXiv 2502.09992](https://arxiv.org/abs/2502.09992)
  - BD3-LM "Block Diffusion" (Arriola et al., ICLR 2025) — [arXiv 2503.09573](https://arxiv.org/abs/2503.09573)
  - Mercury (Inception Labs) — [arXiv 2506.17298](https://arxiv.org/abs/2506.17298)

**SSMs / linear attention / hybrids**
- Mamba-3 (ICLR 2026) reports LM results at 180M, 440M, 880M and 1.5B, claims gains over Mamba-2 and Gated DeltaNet, and frames linear attention and TTT as associative memory — [OpenReview](https://openreview.net/pdf?id=HwCvaJOiCj); [arXiv 2603.15569](https://arxiv.org/html/2603.15569v1); [Princeton PLI blog](https://pli.dais.princeton.edu/blog/2026/mamba-3-improved-sequence-modeling-using-state-space-principles)
- Gated DeltaNet-2 decouples erase and write. Its authors say it is unclear whether the benefit holds at larger budgets or once full global-attention layers are present (their hybrid runs are 31.6B total params on 300B tokens). Widening the gate range from [0,1] to [0,2] (negative eigenvalues) raises permutation-composition accuracy from 18.3 to 74.2 at the shortest length — [arXiv 2605.22791](https://arxiv.org/html/2605.22791) [snippet]
- Stability: KDA+ addresses recurrent-state instability in Kimi Delta Attention — [arXiv 2611.34051](https://arxiv.org/pdf/2611.34051) [snippet]
- Short-window attention, used stochastically during training, helps Gated DeltaNet hybrids with long-term memorization — [SWAX, arXiv 2509.24552](https://arxiv.org/pdf/2509.24552) [snippet]
- Further variants, mostly small-scale:
  - Preconditioned DeltaNet — [arXiv 2604.21100](https://arxiv.org/pdf/2604.21100)
  - MDN momentum DeltaNet (says whether Oja's rule scales is open) — [arXiv 2605.05838](https://arxiv.org/pdf/2605.05838)
  - Kalman Delta Networks — [arXiv 2609.07816](https://arxiv.org/pdf/2609.07816)
  - All [snippet]
- TurboMamba (Oct 2026) compares blockwise Mamba-3 + lexical memory against Jamba-, Zamba- and H-Net-style variants at ~3M params, reporting the best NLL and 2.6× throughput — [arXiv 2610.20682](https://arxiv.org/html/2610.20682) [snippet; tiny scale, single preprint]
- Distilling transformers into hybrids with KL-guided layer selection — [arXiv 2512.20569](https://arxiv.org/pdf/2512.20569) [snippet]
- Foundational papers [prior knowledge]:
  - Gated DeltaNet — [arXiv 2412.06464](https://arxiv.org/abs/2412.06464)
  - RWKV-7 "Goose" — [arXiv 2503.14456](https://arxiv.org/abs/2503.14456)
  - Negative eigenvalues unlock state tracking (Grazzi et al.) — [arXiv 2411.12537](https://arxiv.org/abs/2411.12537)

**Test-time-training (TTT) and memory layers**
- 2026 TTT preprints (content not retrieved): ParaTTT, on parallelizing TTT layers with deep memories — [arXiv 2610.38255](https://arxiv.org/pdf/2610.38255); Universal Test-Time Training — [arXiv 2610.05484](https://arxiv.org/pdf/2610.05484) [snippet]
- Foundational papers [prior knowledge]: TTT layers (Sun et al.) — [arXiv 2407.04620](https://arxiv.org/abs/2407.04620); Memory Layers at Scale (Meta) — [arXiv 2412.09764](https://arxiv.org/abs/2412.09764)

**Looped / recurrent-depth transformers**
- LOTUS trains looped transformers with parallel supervision on latent slots, decoupling workspace width from loop depth — [arXiv 2606.31779](https://arxiv.org/html/2606.31779v1) [snippet]
- Controlled small-scale 2026 studies:
  - Mechanistic study on permutation traversal — [arXiv 2610.24135](https://arxiv.org/pdf/2610.24135)
  - Loop-count schedules, an empirical study — [arXiv 2611.29704](https://arxiv.org/pdf/2611.29704)
  - Finite-step failure geometry ("right direction, wrong step") — [arXiv 2609.16665](https://arxiv.org/pdf/2609.16665)
  - Agreement vs. normalisation for depth reuse — [arXiv 2610.31943](https://arxiv.org/pdf/2610.31943)
  - Equilibrium Reasoners — [arXiv 2605.21488](https://arxiv.org/pdf/2605.21488)
  - Survey — [arXiv 2611.35712](https://arxiv.org/pdf/2611.35712)
  - All [snippet]
- Community index of 122 papers — [awesome_loop_transformer](https://github.com/asimfish/awesome_loop_transformer). It claims looping is "the technology behind GPT-6 Astra"; that claim is unverified and not credible as stated.
- Foundational paper [prior knowledge]: Geiping et al., recurrent-depth latent reasoning (Huginn-3.5B) — [arXiv 2502.05171](https://arxiv.org/abs/2502.05171)

**Small-scale MoE**
- Sigma-MoE-Tiny (Microsoft, Dec 2025): up to 96 experts per layer with one activated, 0.5B activated params — [arXiv 2512.16248](https://arxiv.org/pdf/2512.16248v1) [snippet]
- FineRMoE: gains stop beyond an optimal granularity in the intermediate dimension — [arXiv 2603.13364](https://arxiv.org/html/2603.13364v1) [snippet]
- OmniMoE pairs a shared dense MLP with a large pool of fine-grained routed experts — [arXiv 2602.05711](https://arxiv.org/pdf/2602.05711) [snippet]
- No search turned up a sub-1B study that systematically varies granularity × shared experts — [search result set incl. ACL 2026 Findings](https://aclanthology.org/2026.findings-acl.2140.pdf)
- µP for MoE with Muon: optimal LR transfers across width — [arXiv 2608.20061](https://arxiv.org/pdf/2608.20061) [snippet]

### Inferences
**Problem 2.1 — Block size, generation order and data efficiency in block-diffusion LMs at ≤350M**
- *Why open:* There is an explosion of 2026 block-diffusion tweaks (order, overlap, adaptive blocks, cross-block edits), but no controlled, compute-matched comparison at fixed data. Corruption-process choice is called "a major open question." Diffusion's purported advantage under data repetition (many epochs) is a natural small-scale question.
- *Solo contribution:* A unified codebase sweeping block size {1 (= AR), 4, 16, 64, full} × epochs {1, 4, 16, 64} on a fixed 1–5B-token corpus at 125M/350M. Measure perplexity bound, downstream accuracy and sampling NFEs.
- *Compute:* ~1 A100/H100-week total.
- *Metric:* Iso-FLOP and iso-data loss curves; crossover points against AR.
- *Venue:* ICLR/NeurIPS main track, or workshops (e.g. on diffusion or efficient LMs).

**Problem 2.2 — Is the Gated DeltaNet-2 erase/write decoupling still useful in hybrids?**
- *Why open:* The authors explicitly flag this question.
- *Solo contribution:* 125M–400M hybrids with attention ratios {0, 1:7, 1:3}, with and without decoupling. Evaluate on synthetic state tracking (S5 permutation composition), MQAR and LM loss.
- *Compute:* Days on one GPU, using flash-linear-attention kernels.
- *Venue:* NeurIPS/ICLR, or COLM.

**Problem 2.3 — Hybrid placement and ratio laws at small scale**
- *Why open:* Hybrid design (which layers are attention, sliding-window vs. global) is mostly heuristic. Evidence on KL-guided layer selection and stochastic short windows suggests structure worth mapping.
- *Solo contribution:* Systematic search plus a predictive rule ("place attention where X"), validated at 2–3 scales.

**Problem 2.4 — State-tracking vs. LM-loss trade-off**
- *Why open:* Negative eigenvalues help synthetic tasks a lot (18.3 → 74.2). Whether that translates into natural-language gains (code, entity tracking) is unclear.
- *Solo contribution:* Correlate synthetic state-tracking scores with entity-tracking and code-execution benchmarks across ~20 small models.

**Problem 2.5 — Looped transformers: train/test loop mismatch and adaptive halting**
- *Why open:* 2026 work documents finite-step failures and schedule sensitivity. There is no consensus on extrapolating loop count at test time or on halting criteria.
- *Solo contribution:* At 50–300M, compare loop-count schedules (fixed, random, curriculum) and halting rules. Measure accuracy-vs-loops curves on arithmetic, graph traversal and Sudoku, plus language-modeling loss.
- *Compute:* Single GPU, days.
- *Venue:* ICLR/NeurIPS, or a mechanistic-interpretability workshop for the mechanistic angle.

**Problem 2.6 — Fine-grained MoE below 1B**
- *Why open:* Granularity optima are reported (FineRMoE), but there is no sub-1B sweep of granularity × shared-expert × top-k with µP-transferred LRs. Small-scale MoE is also where routing collapse and load-balancing loss choices matter most.
- *Solo contribution:* A sweep at 50–200M active / up to 1B total parameters on 1 GPU (memory-bound; feasible on an 80GB card).
- *Metric:* Iso-active-FLOP loss; expert utilization entropy.
- *Venue:* TMLR, or ICML workshops.

**Problem 2.7 — Fair benchmark of memory and TTT layers vs. linear RNNs**
- *Why open:* Mamba-3 unifies these under associative memory, but few compute-matched head-to-heads at ≤400M exist.
- *Solo contribution:* A standardized small-scale suite: LM loss, MQAR, needle retrieval, and long-context extrapolation at matched FLOPs and wall-clock.
- *Venue:* NeurIPS Datasets & Benchmarks, or TMLR.

### Gaps
- No 2026 scaling-law paper for diffusion LMs was retrieved with numbers. The data-repetition advantage claimed in 2025 work was not verified this session.
- Mercury/Inception 2026 updates were not found.
- No full-text verification of any looped-transformer or TTT result.
- No direct evidence found about RWKV-7 follow-ups (RWKV-8?) in 2026.

---

## 3. Training dynamics & scaling-law science (power laws, emergence, loss spikes, Muon/SOAP transfer, WSD, µP)

### Takeaway
The 2025–2026 optimizer literature has become a scaling-law science question in its own right:
- Muon and other matrix optimizers give speedups that **shrink with scale and data ratio**.
- Hyperparameter-transfer rules (µP, depth transfer, batch-size rules) are fragile.
- Optimizer rankings can flip with batch size.

WSD schedules now have a river-valley theory and a functional-scaling-law optimality result. Loss-spike mechanisms are being decomposed (fast vs. "time-bomb" spikes). These questions are well-suited to careful ≤1B studies, and the community explicitly values rigorous small-scale sweeps.

### Cited Findings
**Optimizers and hyperparameter transfer**
- "Fantastic Pretraining Optimizers" (ICLR 2026): Muon's speedup over AdamW falls from ~1.3× at 0.1B to ~1.1× at 1.2B in the 8× Chinchilla regime. Muon is not best at high data-to-model ratios, and the authors project it could underperform AdamW at 7B / 1× Chinchilla — [ICLR 2026 proceedings PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/ea4f0a6ad7088c9b93f22d74c0c9e8c2-Paper-Conference.pdf) [snippet]
- "Hyperparameter Transfer Enables Consistent Gains of Matrix-Preconditioned Optimizers Across Scales" (Dec 2025): Muon, SOAP and Shampoo reach ~1.4× over AdamW from 190M to 1.4B when correctly scaled, and the speedup vanishes under incorrect scaling — [arXiv 2512.05620](https://arxiv.org/html/2512.05620) [snippet]. *This is in tension with the ICLR 2026 finding of shrinking speedups. The difference likely comes from the scaling rules and data regime used, and is itself an open question.*
- "The Best Optimizer Depends on Batch Size": no principled Muon batch-size scaling rule works consistently, and the best optimizer can change with batch size even after tuning — [arXiv 2610.08975](https://arxiv.org/pdf/2610.08975) [snippet]
- Depth transfer of neural optimizers via L-smoothness — [arXiv 2610.14344](https://arxiv.org/pdf/2610.14344) [snippet]
- Muon++ under µP: keep spectral conditions satisfied throughout training so transfer doesn't degrade on long runs — [arXiv 2601.01306](https://arxiv.org/abs/2601.01306) [snippet]
- MuonH (hypersphere) LR-transfer laws: LR ~1.4× smaller than Muon's, and weight decay removed as a hyperparameter — [arXiv 2603.28743](https://arxiv.org/pdf/2603.28743) [snippet]
- Convergence of practical Muon with finite Newton–Schulz iterations and Nesterov — [arXiv 2609.39595](https://arxiv.org/pdf/2609.39595) [snippet]
- Foundational papers [prior knowledge]: µP / Tensor Programs V — [arXiv 2203.03466](https://arxiv.org/abs/2203.03466); "Muon is Scalable for LLM Training" (Moonshot) — [arXiv 2502.16982](https://arxiv.org/abs/2502.16982)

**Learning-rate schedules**
- WSD river-valley theory (Wen et al., ICLR 2025): the stable phase oscillates across the valley while progressing along the "river," and decay suppresses the oscillations — [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/6a1fe80a9e2dcda0b3e5fd0fd87eb097-Abstract-Conference.html); [arXiv 2410.05192](https://arxiv.org/html/2410.05192v2)
- COLT 2026: under functional scaling laws, the optimal schedule becomes WSD-like in the hard-task regime (max LR for most of training, then a final decay) — [arXiv 2602.06797](https://arxiv.org/pdf/2602.06797) [snippet]
- Further 2026 river-valley and schedule-free work:
  - Momentum acceleration in river-valley landscapes, with an adjusted peak-LR scaling law — [arXiv 2609.30957](https://arxiv.org/html/2609.30957)
  - Muon through a river-valley lens — [arXiv 2606.21514](https://arxiv.org/pdf/2606.21514)
  - ScheduleFree+: schedule-free learning scaled to LLMs, argued to follow the river without WSD's bouncing — [arXiv 2605.19095](https://arxiv.org/pdf/2605.19095)
  - All [snippet]

**Loss spikes and divergence**
- 2026 preprint "The Role of Quantization in Loss Spikes" separates fast, token-sensitive spikes from slow "time-bomb" spikes caused by Adam-driven logit drift amplified by quantization error in the output head. Skipping spike-inducing batches only postpones failure — [arXiv 2610.38277](https://arxiv.org/pdf/2610.38277) [snippet]
- Oxford/Meta (Feb 2026) injected noise into clean data and studied divergence (not fast spikes) at 480M–5.2B — [arXiv 2602.02400](https://arxiv.org/pdf/2602.02400.pdf) [snippet; affiliation from search summary, unverified]

**Emergence and predictability**
- Emergence can be predicted from pre-emergence small models by finetuning, up to 4× more compute — [Predicting Emergent Capabilities by Finetuning, arXiv 2411.16035](https://arxiv.org/html/2411.16035v1)
- Emergence viewed through pretraining loss: same loss implies similar downstream performance — [arXiv 2403.15796](https://arxiv.org/pdf/2403.15796)
- "Scaling with Collapse" (Cerebras, revised Mar 2026): loss-curve collapse across model families allows early stopping in hyperparameter tuning — [arXiv 2509.25087](https://arxiv.org/html/2509.25087v2)
- [prior knowledge] "Are Emergent Abilities a Mirage?" — [arXiv 2304.15004](https://arxiv.org/abs/2304.15004)

**modded-nanoGPT speedrun as a public testbed**
- Track 1 world record: **0.665 min (~40 s), record #92, 08/30/26**, on 8×H100, target 3.28 FineWeb val loss. Its stack includes sampled softmax, full FP8 MLP, a hashed n-gram table, the "ANVIL" optimizer stack, depth reduction with mixed-width QK attention, and full CUDA-graph capture — [modded-nanogpt README](https://github.com/kellerjordan/modded-nanogpt)
- Earlier 2026 records added: a prefix-token-prediction auxiliary loss (#88), FP8 layers, reduced QK dim 96, MUDD gates (#85), an algebraic rewrite of exclusive self-attention (XSA, #86), and masking logits for infeasible continuations during validation (#91) — [modded-nanogpt README](https://github.com/kellerjordan/modded-nanogpt)
- Other tracks: GPT-2 Medium (350M, target 2.92) record 17.35 min (#18, 12/31/25), and an "Optimization" track that minimizes steps with fixed architecture, data and batch — [modded-nanogpt README](https://github.com/kellerjordan/modded-nanogpt)
- A late-Nov 2026 secondary report claims the record fell from 74 s to under 7 s — [AGI Hunt](https://agihunt.info/en/p/1a215f4f00d669ddb23b862e70a). *This conflicts with the repo README, which lists ~40 s (#92), and is unverified. Blog timings (e.g. "31.29 s, PR #393") also differ from the README, possibly due to different tracks or rule changes:* [amund.blog](https://amund.blog/modded-nanogpt-second-record-attempt/); [djdumpling WR #82 writeup](https://djdumpling.github.io/2026/05/27/modded-nanoGPT-WR.html)

### Inferences
**Problem 3.1 — Reconciling the "Muon speedup shrinks with scale" result with the "speedup persists with correct transfer" result**
- *Why open:* ICLR 2026 (shrinking 1.3× → 1.1×) and arXiv 2512.05620 (~1.4× across 190M–1.4B) disagree. A batch-size-dependent ranking paper adds a third axis.
- *Solo contribution:* A factorial study over {AdamW, Muon, SOAP, MuonH} × {3 widths 60–500M} × {data ratio 1×, 4×, 16× Chinchilla} × {2–3 batch sizes}, with each optimizer's own transfer rule and a per-cell LR sweep at the smallest scale. Report where the speedup comes from (which rule fails).
- *Compute:* Roughly 200–400 small runs; 1–3 GPU-weeks at ≤500M on FineWeb-Edu.
- *Metric:* Iso-loss token speedup and its extrapolation; LR-transfer error.
- *Venue:* ICLR/NeurIPS main track, or TMLR. Exactly the kind of careful small-scale study these communities value.

**Problem 3.2 — Spectral / µP conditions over long training**
- *Why open:* Muon++ suggests transfer degrades over long runs.
- *Solo contribution:* Measure alignment of weight-update spectral norms with µP targets over training at 3 widths, and test whether the LR optimum drifts with run length.

**Problem 3.3 — WSD decay-phase science**
- *Why open:* Theory (river valley, COLT 2026 functional scaling laws) predicts the optimal decay shape and length, but empirical tests that separate decay length, shape (linear / 1−√ / cosine) and data mixture during decay are scattered.
- *Solo contribution:* Fit a predictive loss-curve model that includes schedule, and test whether it forecasts final loss from the stable phase at 30–500M.
- *Venue:* COLT/ICML (theory + experiments), or TMLR.

**Problem 3.4 — Mechanisms of loss spikes at small scale**
- *Why open:* The "time-bomb" logit-drift mechanism is new and from a single preprint. Small models with low precision (FP8, as now used in speedruns) are the natural place to reproduce it.
- *Solo contribution:* Reproduce the mechanism at 50–300M under bf16/FP8. Test mitigations (z-loss, QK-norm, logit soft-capping, output-head precision) and measure spike frequency and time-to-divergence.
- *Venue:* ICML/NeurIPS; workshops on efficient training.

**Problem 3.5 — Why power laws, and whether small runs predict downstream emergence**
- *Solo contribution:* Use loss-curve collapse plus finetuning-based emergence prediction to test, within a 10M–1B model family, whether specific capabilities (e.g. multi-digit arithmetic, in-context retrieval) appear at predictable loss thresholds. A solo-friendly line is a "skill-order" replication of Implicit Curriculum on open checkpoints (Pythia, OLMo intermediate checkpoints) with no training at all.

**Problem 3.6 — Speedrun techniques as scientific objects**
- *Why open:* Many speedrun tricks are adopted without ablation at other scales or data, e.g. value embeddings, bigram/n-gram hash tables, prefix-token auxiliary loss, sampled softmax, and infeasible-continuation masking. Note that #91's validation-time logit masking arguably changes the benchmark itself.
- *Solo contribution:* A "which speedrun tricks transfer" paper: ablate each trick at 124M/350M and at a longer token budget (e.g. 10× tokens). Report which effects are wall-clock-only and which improve sample efficiency.
- *Compute:* 1 GPU is fine if run at reduced batch with gradient accumulation (timings differ from 8×H100).
- *Venue:* TMLR, ICLR blog track, or a workshop.

### Gaps
- Full text not verified for any of the 2026 optimizer papers. The ANVIL optimizer in record #92 is unexplained in the README snippet.
- No sourced 2026 theoretical account of *why* power laws arise was found in this session's searches; this remains a gap.

---

## 4. Tokenization (byte-level / tokenizer-free models, tokenizer effects on arithmetic and multilingual)

### Takeaway
End-to-end learned chunking (H-Net) and patch-based byte models (BLT) are the 2025–2026 frontier. Known open problems:
- Fair compute-matched comparisons
- Boundary learning versus imitation of heuristic boundaries
- How the optimal compression rate scales with compute
- Parallel byte decoding
- Training stability

Most of these can be studied with ≤1B models.

### Cited Findings
- H-Net (Dynamic Chunking): the authors saw no instabilities at their sizes but note that learning discrete selection end-to-end may need further stability study at scale — [arXiv 2507.07955](https://arxiv.org/html/2507.07955v2)
- Compute fairness unresolved: H-Net processes far more positions than subword baselines, though dynamic chunking shortens the backbone input ~18× (sic, per snippet). A fully compute-matched comparison is still missing — [When Tokenizers Fail, arXiv 2608.27658](https://arxiv.org/pdf/2608.27658) [snippet]. The same paper reports byte modules help POS/NER in low-resource Indic languages.
- H-Net++ reports gains on Persian, including morphological boundaries and robustness to ZWNJ corruption — [arXiv 2508.05628](https://arxiv.org/pdf/2508.05628)
- SOMBRERO studies how to measure and steer boundary placement in end-to-end hierarchical models — [arXiv 2601.22805](https://arxiv.org/pdf/2601.22805) [snippet]
- ATDC proposes compression control for dynamic chunking and reports better bits-per-byte than baselines — [arXiv 2605.30080](https://arxiv.org/html/2605.30080v1) [snippet]
- "Boundary dependence finds the computed outputs that entropy patching misses" critiques BLT-style entropy patching — [arXiv 2610.11790](https://arxiv.org/pdf/2610.11790) [snippet]
- Secondary commentary (not primary sources):
  - Bolmo's boundary predictor imitates external targets and TFree-HAT uses fixed Unicode word splits, so neither learns boundaries for prediction — [Bret Kerr substack](https://bretkerr.substack.com/p/the-last-hand-built-layer)
  - A May 2026 Meta study reportedly found the optimal compression rate falls as compute grows (bigger budgets favor smaller chunks) — same source [secondhand, unverified]
  - H-Net reportedly trains up to ~2× slower than a standard Transformer — same source
- Training, kernels, batching and caching for H-Net remain immature. Fast-BLT and token-draft/byte-verify methods for parallel byte generation need broader validation — [Liang Shan blog, Jul 2026](https://twist-shan.github.io/posts/2026/07/tokenization/) [secondary]
- In BabyLM 2026, learnable subword segmentation improves sample efficiency — [arXiv 2609.01151](https://arxiv.org/pdf/2609.01151) [snippet]
- [prior knowledge] Byte Latent Transformer (Meta) — [arXiv 2412.09871](https://arxiv.org/abs/2412.09871); "Tokenization counts": right-to-left digit tokenization improves arithmetic — [arXiv 2402.14903](https://arxiv.org/abs/2402.14903)

### Inferences
**Problem 4.1 — Compute-matched benchmark of BPE vs. BLT vs. H-Net at 50–400M**
- *Why open:* Explicitly called unresolved.
- *Solo contribution:* Match training FLOPs and inference FLOPs, and report bits-per-byte, downstream accuracy, wall-clock, and robustness to noise and morphology on 3+ languages.
- *Venue:* ACL/EMNLP main track, COLM, or TMLR.

**Problem 4.2 — Do learned boundaries matter, or do heuristic boundaries suffice?**
- *Solo contribution:* Compare H-Net-learned boundaries, entropy patches, whitespace/Unicode splits and random-length chunks at matched compression ratios. Measure loss and linguistic alignment of the boundaries (morpheme F1).
- *Venue:* ACL/EMNLP.

**Problem 4.3 — How the optimal compression ratio scales**
- *Why open:* The secondhand report says the optimum falls with compute.
- *Solo contribution:* Map the optimal chunk size vs. FLOPs across 4–5 small scales and fit a law. Cheap, and quantitative enough to be publishable.

**Problem 4.4 — Arithmetic and number tokenization interacting with byte models**
- *Solo contribution:* Test whether dynamic chunking discovers digit-aligned chunks, and whether forcing per-digit chunks helps multi-digit addition and multiplication length generalization.
- *Compute:* Tiny (≤50M).

**Problem 4.5 — Tokenizer-free models for low-resource languages and BabyLM-scale data**
- *Solo contribution:* Combine with §1, e.g. a byte-level BabyLM multilingual submission.

### Gaps
- The primary "May 2026 Meta compression-rate scaling" paper was not located.
- Bolmo and TFree-HAT primary sources were not retrieved.
- No 2026 arithmetic-tokenization paper retrieved.

---

## 5. Model collapse / synthetic-data training; data attribution at small scale

### Takeaway
The collapse debate has not settled:
- "Accumulate rather than replace" avoids collapse in many settings (Gerstgrasser et al.).
- "Strong Model Collapse" argues any non-vanishing synthetic fraction hurts, using GPT-2-small (124M) experiments.
- Counterexamples show that accumulation is not universally safe.
- Verification or filtering of synthetic data is the leading 2025–2026 mitigation.

Data-attribution benchmarks (DATE-LM, CATT, CitePretrainBench) mostly use ≥1B or fine-tuned models. A 2026 position paper calls for attribution to steer pretraining, with a 160M-proxy protocol. That leaves room for small-scale pretraining-attribution work.

### Cited Findings
**Model collapse**
- Accumulating synthetic data with real data avoids collapse across all tested models and modalities — [Gerstgrasser et al., arXiv 2404.01413](https://arxiv.org/pdf/2404.01413v2)
- Contradicted by "Strong Model Collapse" (ICLR 2025): collapse persists even in real+synthetic mixtures unless the synthetic fraction vanishes. Its experiments train GPT-2-small (124M) on synthetic BabiStories, and over-parameterization mitigates collapse below ~10¹⁰ tokens — [arXiv 2410.04840](https://arxiv.org/pdf/2410.04840); [ICLR 2025 PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/284afdc2309f9667d2d4fb9290235b0c-Paper-Conference.pdf)
- Constructed cases where MLE is consistent on real data but still collapses when synthetic data is iteratively accumulated — [When Models Don't Collapse, arXiv 2505.19046](https://arxiv.org/html/2505.19046v3)
- Mitigation by verification: synthetic-data verification gives near-term improvements, with long-term convergence analyzed — [arXiv 2510.16657](https://arxiv.org/pdf/2510.16657)
- Iterative instruction tuning without collapse (2026) — [arXiv 2607.17043](https://arxiv.org/pdf/2607.17043) [snippet]
- Limited evidence of collapse in frontier production systems; most evidence is experimental or theoretical — [DEV Community post](https://dev.to/shweta_mishra_b3c97874de9/-model-collapse-is-real-so-is-synthetic-data-that-works-the-difference-is-one-decision-in-your-2mfn) [weak secondary source]
- A GitHub "AGS framework" survey claims a 0.618 real-data fraction threshold with no verifiable derivation, so it is **not reliable** — [collapse-survey-2026](https://github.com/haimianxing/collapse-survey-2026/blob/main/paper.md)

**Data attribution**
- "Data Attribution Should Steer Pretraining" (Nov 2026) calls for reusable attribution criteria benchmarked at matched total cost. It notes that near-chance benchmark accuracy limits attribution. Its protocol uses a 1B model, 160M proxy models, and multiple seeds per arm — [arXiv 2611.19698](https://arxiv.org/html/2611.19698) [snippet]
- CATT (Controlled Attribution Benchmark) builds ground truth by fine-tuning on synthetic facts absent from pretraining. It identifies a "dilution" effect, using Qwen3.5-4B — [arXiv 2610.40655](https://arxiv.org/pdf/2610.40655) [snippet]
- Representational vs. functional agreement between attribution methods — [arXiv 2611.19286](https://arxiv.org/pdf/2611.19286) [snippet]
- DATE-LM (2025) benchmarks attribution for pretraining data selection on a FineWeb pool with a 7-task suite — [arXiv 2507.09424](https://arxiv.org/pdf/2507.09424)
- CitePretrainBench (ICLR 2026) tests retrieval-free attribution to documents seen during continual pretraining — [Cite Pretrain, arXiv 2506.17585](https://arxiv.org/html/2506.17585v3); [ICLR 2026 PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/528f0a943a54903939e77509f874d8e8-Paper-Conference.pdf)

### Inferences
**Problem 5.1 — Resolving accumulate-vs-strong-collapse in a unified small-scale LM setting**
- *Why open:* The two lines disagree, and the theory has counterexamples.
- *Solo contribution:* At 30–350M (TinyStories or FineWeb subsets), run multi-generation loops over a grid of {replace, accumulate, accumulate+verify, fixed real fraction} × {model size} × {sampling temperature / top-p}. Track tail-token frequency, distinct-n, perplexity on held-out real data, and downstream accuracy.
- *Compute:* Generation dominates; ~1–2 GPU-weeks.
- *Metric:* Whether loss plateaus vs. drifts across generations, and the critical real fraction.
- *Venue:* ICLR/NeurIPS, or TMLR. Theory plus small-LM experiments is the style both prior papers used.

**Problem 5.2 — Synthetic data for small-data pretraining (bridges to §1)**
- *Solo contribution:* Ask whether teacher-rewritten child-directed data (BabyLM interaction setups) induces collapse-like tail loss over generations, and whether verification filters fix it.

**Problem 5.3 — Pretraining-time attribution at ≤160M**
- *Why open:* Benchmarks use ≥1B or fine-tuned models, and the 2026 position paper uses 160M proxies. Small models are where exact retraining (leave-k-out ground truth) is affordable.
- *Solo contribution:* A leave-subset-out ground-truth benchmark at 10–60M, evaluating influence functions (EK-FAC), TRAK, gradient similarity and proxy-model methods on matched cost.
- *Compute:* Hundreds of tiny retrains, feasible on one GPU.
- *Metric:* Linear datamodeling score (LDS), top-k removal effect.
- *Venue:* NeurIPS Datasets & Benchmarks, ICML, or attribution/data-centric workshops.

**Problem 5.4 — Does attribution-guided data selection at a 160M proxy transfer to 1B?**
- *Why open:* This is a direct test of the position paper's protocol.
- *Solo contribution:* Feasible with one 1B run on a single 80GB GPU at a modest token count (≤20B tokens is days to weeks).

### Gaps
- No 2026 primary-source paper with a definitive theory of collapse in LMs was retrieved.
- No standardized sub-1B pretraining attribution benchmark was found; this appears to be a real gap (an opportunity) rather than a search failure, but confidence is moderate.
- Full text of the 2026 attribution papers was not read.
