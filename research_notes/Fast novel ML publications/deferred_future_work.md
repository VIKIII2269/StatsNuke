# Deferred "future work" questions in recent high-profile ML papers (Oct–Dec 2026 + ICML/NeurIPS 2026): cheap follow-ups and novelty checks

Scope note: research run 2026-12-06. Hosts **openreview.net, neurips.cc, icml.cc, alphaxiv.org, blog.icml.cc, goodpapers.org and substack were blocked** in this session (proxy 403 / DNS), so oral/spotlight status comes from arXiv author comments (arXiv API `co:` field) and search snippets, not official program pages. Semantic Scholar returned HTTP 429 and was not used. Every novelty verdict below is based on the arXiv API, the OpenAlex API (keyword search and `cites:` citation chase), arXiv full text (HTML or PDF), and WebSearch. A verdict is only as good as these indexes as of 2026-12-06. Work posted in the last few days, or only on OpenReview, may be missing.

Summary of verdicts (detailed in Key Question 3):

| ID | Source paper (venue) | Deferred question | Verdict |
|---|---|---|---|
| R | Theoretical Limits of LM Alignment (NeurIPS 2026 spotlight, Apple) | Better estimators of the optimal reward–KL frontier at small β | **ALIVE** (medium-high confidence) |
| C | LMs Solve a Classic ToM Task Using Domain-General Mechanisms (NeurIPS 2026 spotlight) | Do the divergence-detection heads handle nested beliefs, repeated updates, and naturalistic (ExploreToM) stories? | **NARROWED** (medium) |
| D | Imitation Dominates Reinforcement: Direct ICRL ≈ ICL (NeurIPS 2026 spotlight, negative-results track) | Map where in-context rewards start to override pretrained priors | **NARROWED** (medium) |
| J | How Far Is Too Far? Object recognition vs semantic distance (NeurIPS 2026 spotlight) | Spatial "aggregation failure" diagnostic for CNNs | **ALIVE** (medium; small paper) |
| K | Are LLM Safety Judges Policy-Invariant? (NeurIPS 2026 spotlight) | Judge ensembles and rewrite-calibrated abstention against policy-rewording flips | **NARROWED** (low-medium; weakest) |
| A | Quantized Reasoning Models Think They Need to Think Longer (NeurIPS 2026 oral per aggregator; Meta) | Does pruning / KV eviction / low-rank compression amplify hesitation tokens the same way? | **KILLED** |
| B | Does LLM Pre-Training Typically Occur at the Edge of Stability? (arXiv Oct 2026) | EoS under Muon | **KILLED** |
| H, G, L | Workshop-level sources (thinking-VLM entropy collapse; LLM social-sim audits; PRH closer look) | various | **Deprioritized** (low-profile sources plus partial prior work; not fully verified) |

---

## Key Question 1: Which recent influential papers name concrete, cheap follow-ups in their limitations/future-work sections?

### Takeaway
Mining the full text of about 50 recent papers (NeurIPS 2026 orals/spotlights found via arXiv comments, ICML 2026 award and oral papers, and the most-cited arXiv cs papers of Sept–Dec 2026 per OpenAlex) turned up roughly a dozen explicit, concrete deferred questions. Most were either expensive (they need RL/pretraining) or already taken. The cheap, inference-only ones that survived come mainly from NeurIPS 2026 spotlights.

### Cited Findings
- **Sourcing method.** The arXiv API comment-field query `co:"NeurIPS 2026" AND co:oral` / `spotlight` and `co:"ICML 2026" AND co:oral` returned about 250 self-declared oral and spotlight papers. Some of the "orals" are workshop orals, so venue strings were checked one by one. [arXiv API](https://export.arxiv.org/api/query?search_query=co:%22NeurIPS%202026%22%20AND%20co:spotlight)
- **Most-cited recent arXiv works.** An OpenAlex query (arXiv source, 2026-09-15 to 2026-12-06, sorted by citations) shows the attention landscape is dominated by "Jev"/System-One typed decision models, weight-space programming, GPT-6 Astra robot agents and recursive self-improvement harnesses. All of these are already very crowded with follow-ups (for example, more than 15 Jev papers and more than 10 weight-space-programming papers in two months). [OpenAlex query](https://api.openalex.org/works?filter=from_publication_date:2026-09-15,to_publication_date:2026-12-06,primary_location.source.id:S4306400194&sort=cited_by_count:desc)
- **ICML 2026 awards.** Outstanding papers went to "The Flexibility Trap" (diffusion LMs) and "High-accuracy sampling for diffusion models and log-concave distributions". Honorable mentions include "To Grok Grokking" and "The Obfuscation Atlas". [Yale FDS](https://fds.yale.edu/newsroom/news/yales-sinho-chewi-shares-icml-2026-outstanding-paper-award/); [AIhub](https://aihub.org/2026/07/20/congratulations-to-the-icml2026-award-winners/)
- **NeurIPS 2026 best papers.** These had not been announced as of the conference start. NeurIPS 2026 starts 6 Dec in Sydney. [search summary of a preview article; host blocked](https://syncai.news/article/neurips-2026-preview-alphaxiv-s-top-100-papers-of-2026-8a4c2c)
- **Deferred sentences found, by paper** (quotes are verbatim from arXiv HTML or PDF):
  - **Theoretical Limits of LM Alignment** (NeurIPS 2026 Spotlight per arXiv comment; Apple): "Second, our proposed estimators converge slowly for smaller β (large KL); future work could focus on designing better estimators for this regime." It also defers "extending the analysis to alternative objectives (e.g., χ²-divergence regularization, win-rate maximization, per-token KL)". [arXiv 2605.07105](https://arxiv.org/abs/2605.07105)
  - **LMs Solve a Classic ToM Task Using Domain-General Mechanisms for Divergence Detection** (NeurIPS 2026 Spotlight): "Our results do not address whether the same head population mediates intention attribution, desire inference, or second-order belief reasoning." / "We have also not tested repeated belief updates as a character receives new observations or messages." / "Future mechanistic extensions of our study could test whether the same divergence-sensitive heads operate at different levels of nesting" / "We have not yet tested whether intervening on these same heads changes belief answers when stories contain the more varied event sequences generated by ExploreToM." The models used are Qwen2.5-14B-Instruct, with replication on Gemma-2-27B-it. [arXiv 2611.40194](https://arxiv.org/abs/2611.40194)
  - **Imitation Dominates Reinforcement: Direct In-Context RL Is Closer to ICL Than RL** (NeurIPS 2026 Spotlight, Negative Results Track): "Mapping out this boundary — across domains, task types, and reward scales — remains an important direction for future work on direct ICRL." Also: "very large (>100B) models remain untested", and "[we] do not fully characterize counterfactual reward regimes where reward semantics conflict with the model's prior preferences." [arXiv 2610.11152](https://arxiv.org/abs/2610.11152)
  - **How Far Is Too Far? Object Recognition Declines Monotonically with Semantic Distance** (NeurIPS 2026 Spotlight): "While the behavioral result spans all 35 models, the mechanistic evidence is restricted to the tested Vision Transformers. Generalization to CNNs remains an open question requiring an analogous spatial diagnostic." [arXiv 2611.19747](https://arxiv.org/abs/2611.19747)
  - **Are LLM Safety Judges Policy-Invariant?** (NeurIPS 2026 Spotlight): "This is the formal motivation for the ensemble extension we list as future work." / "Abstention can in principle absorb unreasonable flips, but only if the judge's confidence is calibrated against rewrite sensitivity" / "The two can be combined by stress-testing both jointly, but we leave that to future work." [arXiv 2605.06161](https://arxiv.org/abs/2605.06161)
  - **Quantized Reasoning Models Think They Need to Think Longer, but They Do Not** (Meta; listed as a NeurIPS 2026 oral by a third-party explorer): "any perturbation to a model's weights or activations, from pruning, distillation, or low-rank approximation, may similarly affect uncertain positions." / "Whether the same overthinking patterns arise in other reasoning and planning domains remains an open question." / Adapting the penalty λ "dynamically based on local entropy is a natural extension." [arXiv 2606.00206](https://arxiv.org/abs/2606.00206); oral tag per [search snippet](https://www.goodpapers.org/neurips)
  - **Does LLM Pre-Training Typically Occur at the Edge of Stability?** (Berkeley/Tsinghua/ByteDance, Oct 2026): "(i) Our experiments mainly focus on SGD and AdamW. It is interesting to see how EoS would behave when training with other optimizers like Muon." [arXiv 2610.36778](https://arxiv.org/abs/2610.36778)
  - **When Thinking Hurts: Epistemic Signals in the Reasoning Chains of VLMs** (oral at the EIML@ICML 2026 workshop, so not main track): "Whether the collapse patterns persist under stochastic sampling … is an open question … This is the single most actionable remaining experiment." [arXiv 2607.08059](https://arxiv.org/abs/2607.08059)
  - **Stop Drawing Scientific Claims from LLM Social Simulations Without Robustness Audits** (NeurIPS 2026 workshop oral): "whether the same perturbations matter for [opinion polarization driven by belief updating] is an important question for future work." [arXiv 2605.18890](https://arxiv.org/abs/2605.18890)
  - **Zero-Shot Coordination among LLM Agents** (NeurIPS 2026 poster): "more capable models or higher reasoning effort do not reliably yield better coordination, and understanding when they do is an important open question"; "extending it to Vision–Language Models … is a natural direction for future work." [arXiv 2611.06409](https://arxiv.org/abs/2611.06409)
  - **Generative Modeling via Drifting** (NeurIPS 2026 oral per arXiv comment list): "we report that we were unable to make our method work on ImageNet without a feature encoder … We leave further study of this limitation for future work." This was not novelty-checked. The paper has been public since Feb 2026, so follow-ups are likely. [arXiv 2602.04770](https://arxiv.org/abs/2602.04770)
  - **When and How SignSGD Outperforms SGD: A Functional Scaling Law Perspective** (NeurIPS 2026 spotlight): future work is "Extensions to RMSprop and Adam" and "From coordinate-wise sign to matrix sign … underlying Muon". This is theory-heavy and was not novelty-checked. [arXiv 2611.16560](https://arxiv.org/abs/2611.16560)
  - **Anytime-valid detection of LLM weight exfiltration** (NeurIPS 2026 oral): "Future work will explore an e-process built directly on the fixed-seed likelihood score". The authors say they will do this themselves, so there is a high scoop risk. [arXiv 2610.11843](https://arxiv.org/abs/2610.11843)
  - **The Obfuscation Atlas** (ICML 2026 honorable mention): its open questions (generalization to richer RLVR action spaces, stability on harder tasks) need RL training and are not cheap. [arXiv 2602.15515](https://arxiv.org/abs/2602.15515)

### Inferences
- The best cheap targets are NeurIPS 2026 spotlights posted to arXiv in Oct–Nov 2026: they are recent, have few or no citing works yet, and their limitations sections name precise experiments.
- The most-cited Oct–Dec 2026 topics (Jev, weight-space programming, robot-use agents, RSI harnesses) are poor targets for "nobody has done it". Their citation counts come from dozens of quick follow-ups posted within weeks.

### Gaps
- No official NeurIPS 2026 oral list or ICML 2026 oral list could be read (hosts blocked). The "oral" status of 2606.00206 comes only from a third-party search snippet.
- Major-lab technical reports (DeepSeek-V4.1-Flash, Nemotron 3.5) were mined, but their deferred items were vague ("We leave more detailed investigation as a future direction").

---

## Key Question 2: Which deferred follow-ups are feasible in 4 weeks with public models/data? (Survivor dossiers)

### Takeaway
Five follow-ups survive and are feasible on one GPU or a small API budget: R, C, D, J and K. R and C are the strongest in size and novelty. R is the best fit for a statistics-minded author, because it is an estimation problem (heavy-tailed self-normalized importance weights) that the source paper explicitly asked someone to solve.

### Cited Findings

#### R. Heavy-tail-robust estimation of the optimal alignment frontier at small β (ALIVE)
- **Source and quote.** "Theoretical Limits of Language Model Alignment" (Monteiro Paes, Mackraz, Theobald, Danieli; Apple; "Accepted at NeurIPS 2026 as Spotlight"). The quote: "our proposed estimators converge slowly for smaller β (large KL); future work could focus on designing better estimators for this regime." [arXiv 2605.07105](https://arxiv.org/abs/2605.07105)
- **What the source does.** It writes the optimal KL-regularized reward gain as a covariance under the base model. It estimates the gain and the KL with plain Monte Carlo over N base-model samples, using exponentiated reward weights and an empirical partition function. It proves consistency at a √N rate, and uses this to show that best-of-N is near the limit while PPO, GRPO and DPO are suboptimal. Its experiments use Pythia-1B on TL;DR (reproducing Huang et al.) and Zephyr-7B on BeaverTails. Code is at github.com/apple-aiml-research/ml-limits-of-alignment. [arXiv 2605.07105](https://arxiv.org/abs/2605.07105)
- **Where it fails.** The source itself reports that "small sample sizes … systematically underestimate the achievable reward and prematurely truncate in the high-KL regime" until N grows large. A search summary of the paper says approaching the limit at the high-KL end "required an N of almost 10,000" generations and reward calls per query. [arXiv 2605.07105 HTML](https://arxiv.org/html/2605.07105v1); [search summary](https://pith.science/paper/2605.07105)
- **Why it matters.** The frontier is the paper's main practical tool: deciding, without training, whether an alignment method still has headroom, and comparing proxy reward models. In the high-KL regime, which is where RLHF is usually operated, the tool is unreliable or costs about 10⁴ samples per prompt.
- **Statistical tools that exist but have not been applied to this estimand:**
  - Pareto-smoothed importance sampling with its k̂ diagnostic. [Vehtari, Simpson, Gelman, Yao, Gabry](https://sites.stat.columbia.edu/gelman/research/unpublished/psis4.pdf)
  - Large-deviation characterisation of the optimal KL-constrained policy's reward. [Asymptotics of LM Alignment, arXiv 2404.01730](https://arxiv.org/abs/2404.01730)
  - Hill-estimator tail indices of reward distributions, used for best-of-N selection. [Best-of-Tails, arXiv 2603.06797](https://arxiv.org/abs/2603.06797)
  - Importance sampling with "unsafe" proposal models for rare-output probabilities. [arXiv 2604.22167](https://arxiv.org/abs/2604.22167)
- **4-week plan:**
  - **Week 1.** Reproduce the Pythia-1B TL;DR frontier with the released code and public SFT and reward checkpoints. Generate 10⁴–10⁵ base samples on about 100–200 prompts for "ground truth" frontiers, and a 10⁶-sample run on about 10 prompts.
  - **Week 2.** Implement the candidate estimators:
    - PSIS-smoothed self-normalized weights;
    - generalized-Pareto (EVT) tail extrapolation of the reward distribution, with the partition function and tilted moments computed analytically from the fitted tail;
    - importance sampling from an aligned proposal (DPO/PPO/BoN-distilled policy). Proposal log-probs are available, so the weights are exact;
    - annealed or bridge sampling along a β-ladder;
    - control variates.
  - **Week 3.** Measure bias, RMSE and CI coverage against N and β. Add a k̂-based "frontier reliability" diagnostic that flags the β below which an N-sample estimate is untrustworthy. Replicate on a second task (Zephyr-7B or a smaller Qwen with an open safety reward model) and re-score the paper's PPO/GRPO/DPO-vs-limit comparison.
  - **Week 4.** Write up.
- **Compute (estimate).** One 24–80 GB GPU. Pythia-1B sampling at about 10⁶ short completions takes a day or less with vLLM, and reward scoring is similar. No training is needed apart from optional reuse of public aligned checkpoints as proposals.
- **Negative-result value.** Moderate-high. Showing that the high-KL frontier is fundamentally not estimable from feasible base-sample budgets (for example, a lower bound driven by the reward tail index) would itself qualify the source's headline "PPO/DPO are suboptimal" claims.
- **Venue.** ICML 2027 (deadline about late Jan 2027), UAI 2027, AISTATS 2028, or TMLR. A NeurIPS 2027 workshop on alignment or evaluation is a fallback.

#### C. Divergence-detection ToM heads beyond first-order, single-update stories (NARROWED)
- **Source and quotes.** Sahin, Webb, Frankland et al., NeurIPS 2026 Spotlight. Quotes as in KQ1: second-order beliefs, repeated updates, nesting levels, and ExploreToM stories are explicitly untested. [arXiv 2611.40194](https://arxiv.org/abs/2611.40194)
- **Narrowing evidence.** An independent preprint shows, in an appendix and on a single model (Qwen2.5-7B-Instruct, chat framing), that "Second-order belief reuses the first-order value slot, but the nested frame is selected by its own router … That order-indexed router family is the paper's most suggestive recursive mechanism; it is kept in the appendix because it is single-substrate." [Steele, arXiv 2607.11945](https://arxiv.org/abs/2607.11945) A companion preprint extends the slot/router account to counterfactual, fictional, temporal and nested depictive frames. [arXiv 2607.10248](https://arxiv.org/abs/2607.10248) First-order belief tracking via "lookbacks" is established. [Prakash et al., ICLR 2026, arXiv 2505.14685](https://arxiv.org/abs/2505.14685) Multimodal attention-head steering for first- and second-order belief exists. [GridToM, ICML 2025, arXiv 2506.14224](https://arxiv.org/abs/2506.14224)
- **What remains open:**
  1. Whether Sahin et al.'s divergence-detection heads (not the slot/router subspaces) mediate second-order beliefs.
  2. Successive or repeated belief updates (see-move, then told falsely), which no paper found here covers mechanistically.
  3. Transfer of the heads' causal effects to procedurally generated ExploreToM stories.
  4. A cross-architecture replication of the single-model order-indexed router finding, and a reconciliation of the "divergence heads" account with the "slot/router" account.
- **Why it matters.** It tests whether LLM ToM is a domain-general divergence computation or a set of brittle templates. This links to the brittleness on procedural stories reported by Sclar et al. (cited in the source).
- **4-week plan:**
  - **Week 1.** Reproduce head identification (causal-mediation prompt pairs) on Qwen2.5-7B/14B-Instruct and Gemma-2-9B/27B-it.
  - **Week 2.** Build three stimulus families: second-order false belief (de-confounded, three-value), multi-update stories, and an ExploreToM-generated set.
  - **Week 3.** Run mediation, head ablation and steering on each family. Run Steele-style DAS subspace transfer as the comparison.
  - **Week 4.** Write up.
- **Compute (estimate).** One 80 GB GPU (27B in bf16 for patching); otherwise 7B–14B on a 48 GB card.
- **Negative-result value.** High: "the heads do not generalize to nesting or updates" is directly informative to a spotlight paper.
- **Venue.** ICLR 2027 workshops (re-align or mech-interp), ACL/EMNLP 2027, CogSci 2027 or TMLR.

#### D. Where do in-context rewards begin to override pretrained priors in direct ICRL? (NARROWED)
- **Source and quote.** Kwon et al., NeurIPS 2026 Spotlight (Negative Results Track). Quote: "Mapping out this boundary — across domains, task types, and reward scales — remains an important direction for future work on direct ICRL." The source found that wrong, random or omitted rewards barely change ICRL curves across six 4B–9B open models plus mid-range API models. [arXiv 2610.11152](https://arxiv.org/abs/2610.11152)
- **Narrowing evidence:**
  - "Semantic Bandits" shows that semantic action labels override reward evidence in multi-armed bandits: misaligned labels severely degrade performance, and negative rewards trigger more exploration. [arXiv 2608.16707](https://arxiv.org/abs/2608.16707)
  - Wei et al. (2023) showed the ability to follow flipped in-context labels emerges with scale and is weakened by instruction tuning. [arXiv 2303.03846](https://arxiv.org/abs/2303.03846)
  - "Reward Is Enough" claims positive ICRL on Game-of-24, writing, ScienceWorld and AIME. [arXiv 2506.06303](https://arxiv.org/abs/2506.06303)
- **What remains open.** A quantitative "override boundary" for multi-step, coding or agentic direct ICRL (the source's setting), parameterised by:
  - the base-model log-probability gap between the prior-preferred and the reward-optimal behaviour;
  - reward magnitude and scale;
  - model scale, including more than 100B parameters.
- **4-week plan.** Construct task families with a tunable prior–target gap: arbitrary but learnable reward rules on coding outputs, and ScienceWorld-style actions where the reward is placed on low-prior actions. Measure the true-vs-shuffled-vs-inverted reward deltas against the gap for open models from 1B to 70B and two or three frontier APIs. Fit a logistic "override curve".
- **Compute (estimate).** One GPU for models up to about 32B (or 70B in 4-bit), plus roughly $100–300 of API calls (estimate).
- **Negative-result value.** High. If rewards never override priors even at frontier scale, that strengthens the source's claim. The source itself was published in a negative-results track.
- **Venue.** ICML 2027, TMLR, or the NeurIPS 2027 negative-results track.

#### J. A CNN analogue of ViT "aggregation failure" under object–background semantic distance (ALIVE, small)
- **Source and quote.** Bersch et al., NeurIPS 2026 Spotlight. Quote: "Generalization to CNNs remains an open question requiring an analogous spatial diagnostic." The dataset (ImageNet-OOC1k: 1,137 backgrounds, 12,321 object cut-outs, 918 classes) and code are public. [arXiv 2611.19747](https://arxiv.org/abs/2611.19747); [GitHub](https://github.com/ToastyDom/ImageNet-OOC1k); [NeurIPS poster page](https://neurips.cc/virtual/2026/loc/sydney/poster/148472)
- **4-week plan.** For global-average-pooled CNNs (ResNet-50, ConvNeXt, EfficientNet), the pre-pool class map (CAM) is an exact spatial decomposition of the logit. Use it to define "found-but-lost" (the correct class is top-1 on object locations but lost after pooling). Replicate the paper's re-ranking recovery probe and compare the CNN and ViT failure rates as a function of semantic distance. Optionally add a CNN–ViT hybrid.
- **Compute (estimate).** Inference only on one GPU, a few days.
- **Negative-result value.** Moderate: "CNNs do not show aggregation failure" is still a clean architectural contrast.
- **Venue.** CVPR/ICCV 2027 workshops, TMLR, or a NeurIPS 2027 workshop. It is likely too small for a main-track paper on its own.

#### K. Ensembles and rewrite-calibrated abstention for policy-invariant safety judges (NARROWED, weakest)
- **Source and quotes.** Weng et al., NeurIPS 2026 Spotlight. The authors list the ensemble extension as future work, and argue abstention helps only if calibrated against rewrite sensitivity. The source reports content-preserving rewrites flip up to 9.1% of verdicts above baseline jitter. [arXiv 2605.06161](https://arxiv.org/abs/2605.06161); [search summary](https://arxiv.org/abs/2605.06161v1)
- **Narrowing evidence:**
  - "Prompt Lottery" measures and mitigates paraphrastic-rephrasing sensitivity in general LLM-as-a-Judge prompts. [arXiv 2610.38076](https://arxiv.org/abs/2610.38076)
  - Judge-panel routing and ensembling, including safety audits. [arXiv 2608.19802](https://arxiv.org/abs/2608.19802)
  - Safety judges ignore changed safety definitions. [arXiv 2606.07874](https://arxiv.org/abs/2606.07874)
  - A PyRIT proposal plans a policy-invariance evaluator. [GitHub issue](https://github.com/microsoft/PyRIT/issues/2168)
- **What remains.** No measured ensemble or abstention result on the source's certified-equivalent policy rewrites was found. Prior mitigation work targets general judging, not safety-policy rewrites.
- **Plan and compute.** Use open guard models plus one API judge. Compare majority-vote panels with policy-paraphrase self-ensembling, and abstain on verdict instability across paraphrases. Report the unreasonable flip rate against coverage. One GPU plus about $100 API (estimate).
- **Venue.** A NeurIPS/ICLR evaluation workshop or TMLR.

### Inferences
- **Ranking for a 4-week single-author paper:** R (most novel, stats-native, clear yardstick) > C (high interest, needs care to differentiate from Steele) > D (needs clever task design) > J (clean but small) > K (incremental).
- R and J have the clearest negative-result stories. C's value depends on going beyond the second-order question to successive updates and ExploreToM, since second-order belief alone was partly covered by Steele's appendix.

### Gaps
- Compute and API costs are my estimates, not measured.
- I did not confirm that the Apple code release runs out of the box, or that the TL;DR SFT and reward checkpoints from Huang et al. are still hosted.
- For C, I did not check whether Sahin et al.'s code is released (the paper has a "Code and data availability" section, which was not read in full).

---

## Key Question 3: Has anyone already done it? Novelty evidence, verdicts and query logs

### Takeaway
Two of seven fully checked candidates were killed outright: A (compression-induced overthinking) and B (Muon EoS). C, D and K were narrowed by close prior work. R and J survived with no prior work found, and R also survived citation-chasing and full-text checks of its closest neighbours.

### Cited Findings

**KILLED**
- **A. Compression beyond quantization amplifies overthinking** (source arXiv 2606.00206). Killers:
  - "To Reason but Not to Stop: Understanding and Recovering Pruned Large Reasoning Models". Pruned LRMs "fail to terminate … often after the correct answer has appeared in their reasoning", which is exactly the pruning analogue. It adds a training-free steering fix. [arXiv 2610.19934](https://arxiv.org/abs/2610.19934)
  - KV-cache eviction "can produce longer reasoning traces". [Hold Onto That Thought, arXiv 2512.12008](https://arxiv.org/abs/2512.12008)
  - OBC-Prune notes that pruning yields "both lower accuracy and longer reasoning traces". [arXiv 2609.17890](https://arxiv.org/abs/2609.17890)
  - Quantization, distillation and pruning compared on LRMs with mechanistic analysis. [arXiv 2504.02010](https://arxiv.org/abs/2504.02010)
  - The OpenAlex citation chase of 2606.00206 (33 citing works) shows further overlap: KV-Rescue (2608.15797), "Lost in Rounding: bf16 Recurrent State Makes Hybrid Reasoning Models Think Longer", RATIO (2609.39801), and Long–Short Contrastive Pruning (2610.34336). [OpenAlex cites](https://api.openalex.org/works?filter=cites:W7163178833)
  - What is left, per-token KL localisation under eviction or pruning, is too incremental.
- **B. Edge of stability under Muon** (source arXiv 2610.36778). Killers:
  - "Muon Sublates the Edge of Stability in LLM Pretraining: What Persists and What Changes" (22M–1B LMs; generalized sharpness, loss balance, update alignment). [arXiv 2609.34915](https://arxiv.org/abs/2609.34915)
  - "Muon Operates Beyond the Edge of Stability". [arXiv 2610.24305](https://arxiv.org/abs/2610.24305)

**Deprioritized (source is low-profile or crowded; not fully verified)**
- **H.** The thinking-mode answer-entropy collapse comes from an ICML workshop oral. A text-LLM analogue appears in "Thinking Mode Induces Confidence Compression in Reasoning LLMs" (Zenodo, not verified). Trace-length uncertainty is also covered. [OpenAlex search](https://api.openalex.org/works?search=reasoning%20models%20answer%20confidence%20collapse%20uncertainty%20quantification%20thinking%20mode); [arXiv 2510.10409](https://arxiv.org/abs/2510.10409)
- **G.** Opinion-dynamics robustness audits: the same line of work already extends audits in "The Butterfly Effect in LLM Social Simulations". [arXiv 2610.28981](https://arxiv.org/abs/2610.28981) Opinion evolution in networked LLMs has been characterised. [OpenAlex](https://api.openalex.org/works?search=robustness%20audit%20LLM%20social%20simulation%20belief%20updating)
- **L.** Cross-modal Platonic alignment beyond vision–language: zero-pair alignment has been tested across four modalities, including audio. [arXiv 2611.20000](https://arxiv.org/abs/2611.20000)

**R — ALIVE (medium-high confidence)**
- **Citation chase.** OpenAlex lists 3 citing works, none on estimators:
  - "Steered Not Stirred" (surrogate reward tilting). [arXiv 2610.25502](https://arxiv.org/abs/2610.25502)
  - "Integral Probability Boundaries" (bounds tight at extremes; mentions alignment). [arXiv 2610.38036](https://arxiv.org/abs/2610.38036)
  - "The Impossibility of Universal Alignment" (position paper). [arXiv 2612.04420](https://arxiv.org/abs/2612.04420)
- **Closest work, full text checked:**
  - Best-of-Tails uses the Hill estimator to choose a selection rule, not to estimate the optimal-policy frontier. [arXiv 2603.06797](https://arxiv.org/abs/2603.06797)
  - Tail-risk importance sampling estimates harmful-output probabilities, not tilted moments or KL. [arXiv 2604.22167](https://arxiv.org/abs/2604.22167)
  - Adaptive multilevel twisted SMC targets rare-event probabilities. [arXiv 2608.21736](https://arxiv.org/abs/2608.21736)
- **Other related work:**
  - Tail competition explains best-of-N scaling via EVT; a different estimand. [arXiv 2610.19362](https://arxiv.org/abs/2610.19362)
  - Soft best-of-n can span the frontier but does not estimate it. [arXiv 2505.03156](https://arxiv.org/abs/2505.03156)
  - A WebSearch summary found "no alignment-specific application" of PSIS. [search result](https://arxiv.org/html/2505.03156)

**C — NARROWED (medium)**
- Prior coverage of second-order belief is a single-model appendix in Steele. [arXiv 2607.11945](https://arxiv.org/abs/2607.11945) Its PDF full text was read: App. A/B cover second-order belief, but nothing on successive updates or ExploreToM.
- OpenAlex citation chase: 0 citing works for 2611.40194.
- Other closest works: Lookbacks [2505.14685](https://arxiv.org/abs/2505.14685); RepBelief [2402.18496](https://arxiv.org/abs/2402.18496); GridToM [2506.14224](https://arxiv.org/abs/2506.14224); "One mechanism for many mental spaces" [2607.10248](https://arxiv.org/abs/2607.10248).

**D — NARROWED (medium)**
- OpenAlex citation chase: 0 citing works for 2610.11152.
- Closest works: Semantic Bandits [2608.16707](https://arxiv.org/abs/2608.16707) (full-text abstract and intro read); Wei et al. 2023 [2303.03846](https://arxiv.org/abs/2303.03846); Reward Is Enough [2506.06303](https://arxiv.org/abs/2506.06303); LLMs Are In-Context Bandit RL Learners [2410.05362](https://arxiv.org/abs/2410.05362).

**J — ALIVE (medium; the original authors could add CNN analysis in a camera-ready)**
- OpenAlex citation chase: 0 citing works.
- WebSearch found background-reliance comparisons between ViTs and CNNs. [arXiv 2212.06727](https://arxiv.org/abs/2212.06727) It also found CAM-level multi-object aggregation remarks. [arXiv 2606.14555](https://arxiv.org/html/2606.14555) Neither uses graded semantic distance or a found-but-lost analysis for CNNs.

**K — NARROWED (low-medium)**
- OpenAlex lists 12 citing works; titles reviewed, none measure ensembles or abstention on policy rewrites. [OpenAlex cites](https://api.openalex.org/works?filter=cites:W7160631968)
- Closest: Prompt Lottery [2610.38076](https://arxiv.org/abs/2610.38076); Stopping and Routing Judge Panels [2608.19802](https://arxiv.org/abs/2608.19802); PReMISE [2605.30803](https://arxiv.org/abs/2605.30803).

### Query logs (arXiv API = `ax`, OpenAlex search = `oa`, WebSearch = `ws-ext`/`ws-std`)

**R (18 queries + citation chase)**
- ax:
  - "KL-regularized" "optimal policy" "importance sampling" reward
  - "Pareto smoothed importance sampling" "language model"
  - "extreme value" "best-of-n"
  - "reward-KL" frontier estimat*
  - "partition function" "KL-regularized" "language model" estimat*
  - "tilted distribution" "language model" "heavy-tailed"
  - "optimal KL-regularized policy" "base model" samples
  - "best-of-n" KL estimator variance
  - "theoretical limits" alignment "reward gain"
  - "twisted sequential Monte Carlo" "language model"
  - "generalized Pareto" reward "language model"
- oa:
  - estimating optimal KL regularized alignment reward from base model samples importance sampling
  - Pareto smoothed importance sampling reward tilted language model
  - extreme value theory reward distribution best-of-n language models tail
- ws-ext:
  - estimating KL-regularized optimal policy reward from base model samples small beta heavy-tailed importance weights
  - Pareto smoothed importance sampling reward-KL Pareto frontier alignment best-of-n estimator
  - "Theoretical Limits of Language Model Alignment" covariance estimator follow-up
- ws-std:
  - large deviations asymptotics language model alignment tilted reward distribution tail estimation exponential tilting

**C (23 queries + citation chase)**
- ax:
  - "theory of mind" "attention heads" "second-order"
  - "theory of mind" mechanistic "higher-order"
  - "false belief" "causal mediation"
  - ExploreToM interpretability
  - "belief tracking" "activation patching"
  - "theory of mind" steering heads
  - "nested belief" "language models" representations
  - belief mechanistic "theory of mind" update
  - "theory of mind" "domain-general"
  - "false-belief" "internal representations" "language model"
  - "second-order" "theory of mind" internal
  - "theory of mind" probing belief "higher-order"
  - belief lookback
  - "theory of mind" "attention heads"
  - "false belief" interpretability "language model"
  - "theory of mind" circuit
- oa:
  - mechanistic interpretability second-order false belief language models attention heads
  - theory of mind circuits language models causal mediation belief tracking
  - nested belief second-order theory of mind language model internal mechanism
  - repeated belief updates language models mechanistic false belief tracking
- ws-ext:
  - mechanistic interpretability second-order theory of mind LLM attention heads nested beliefs
  - "second-order false belief" language model activation patching causal intervention
  - slot-and-router non-actual frames language models companion paper belief desire counterfactual

**D (18 queries + citation chase)**
- ax:
  - "in-context reinforcement learning" "language models" reward
  - in-context reward prior LLM exploration
  - "in-context reinforcement learning" counterfactual
  - "in-context reinforcement learning" imitation
  - reward in-context bandit LLM preference
  - "in-context RL" LLM
  - in-context reward LLM "pretrained priors"
  - "reward-insensitive" OR "reward insensitivity"
  - "in-context reinforcement learning" semantics
  - in-context bandit prior counterintuitive
  - "in-context learning" rewards flipped
- oa:
  - in-context reinforcement learning LLM reward signal ignored prior preferences
  - do LLMs learn from rewards in context
  - LLM in-context bandit reward conflicts with prior preferences
  - in-context reinforcement learning language model reward manipulation wrong rewards
- ws-ext:
  - in-context reinforcement learning LLM rewards conflict with pretrained prior preferences boundary
  - LLM in-context bandit counterintuitive rewards override prior semantic arm labels
  - do language models follow reward feedback against their priors in-context learning flipped rewards study

**J (12 queries + citation chase)**
- ax:
  - "object recognition" "semantic distance" background
  - "out-of-context" "object recognition" CNN "vision transformer"
  - "ImageNet-OOC"
  - background object "aggregation failure"
  - object background context semantic convolutional "vision transformers" composite
  - "found-but-lost"
  - "patch-level" evidence aggregation classification background
- oa:
  - object background semantic distance recognition convolutional networks out-of-context
  - CNN versus ViT object background context dependence spatial class evidence aggregation
- ws-ext:
  - CNN versus vision transformer object recognition out-of-context background semantic distance aggregation failure
  - ImageNet-OOC1k object background compositing semantic distance convolutional networks spatial evidence
- ws-std:
  - CNN class activation map correct class present but final prediction wrong background context "aggregation" ResNet out-of-context objects

**K (12 queries + citation chase)**
- ax:
  - policy rewrite "safety judge"
  - "LLM judge" rubric paraphrase sensitivity
  - guardrail policy wording invariance
  - "judge ensemble" robustness
  - "safety judge" abstention
  - safety judge policy ensemble
  - "LLM-as-a-judge" abstention calibration
  - guardrail policy paraphrase
- oa:
  - LLM safety judge policy rewording sensitivity ensemble abstention
  - rubric paraphrase sensitivity LLM-as-a-judge flip rate
  - LLM guardrail safety policy paraphrase invariance ensemble judges
- ws-ext:
  - LLM safety judge ensemble robustness to policy rubric rewording abstention flip rate
- Protocol shortfall: only one extended WebSearch was run.

**A (13 queries + citation chase of 2606.00206 and 2512.12008)**
- ax:
  - "KV cache" "reasoning models" longer
  - pruning "reasoning models" overthinking
  - "KV cache compression" reasoning length
  - sparsity "reasoning models" CoT pruning
  - "low-rank" "reasoning models" compression
  - compression "reasoning models" "output length"
  - "token-level" divergence compressed reasoning
  - "model compression" overthinking
  - eviction reasoning "generation length"
  - "compressed reasoning models"
- oa:
  - KV cache compression reasoning models longer outputs
  - pruning large reasoning models overthinking longer chains
  - compression hurts reasoning models generation length

**B (13 queries + citation chase)**
- ax:
  - Muon "edge of stability"
  - Muon sharpness
  - Muon Hessian
  - "spectral norm" "edge of stability" optimizer
  - Muon "stability threshold"
  - orthogonalized "edge of stability"
  - Muon curvature
  - Shampoo "edge of stability"
  - "preconditioned sharpness"
  - Muon "central flow"
- oa:
  - Muon optimizer edge of stability
  - Muon sharpness Hessian eigenvalue
  - edge of stability non-Euclidean steepest descent spectral norm

**H, G, L**
- H: 12 queries; G: 7 queries; L: 4 queries (listed in the run logs). None had the full extended-WebSearch protocol, so these are deprioritized rather than verified.

### Inferences
- Killed ideas share a pattern: the deferred sentence pointed at an obvious generalisation (another compression method, another optimizer) that dozens of groups reached within 1–4 months.
- Survivors are either stats-specific (R) or need bespoke stimuli or mechanistic tooling (C, J). That is a higher barrier, which is why they remain open.
- C should be framed around successive updates, ExploreToM transfer, and head-level vs subspace-level reconciliation, not second-order belief alone.

### Gaps
- OpenReview-only submissions (for example ICLR 2027 submissions not on arXiv) could not be searched. ICLR 2027 submissions became public in the autumn and could contain overlapping work, especially for C and D.
- Semantic Scholar was rate-limited and not used, so citation chasing relied on OpenAlex, which can lag arXiv by days or weeks. All five survivor sources were posted between May and Nov 2026, and three have zero OpenAlex citations, which may partly reflect indexing lag.
- Full text was read for the source papers and for the closest papers of A, B, C, D (abstract and intro) and R. For J and K, closest works were assessed from abstracts and search summaries only.
- Several candidates (drifting without a feature encoder, SignSGD→Adam/Muon scaling laws, ZSC with VLMs, weight-exfiltration e-process) were identified but not novelty-checked because of tool budget.
