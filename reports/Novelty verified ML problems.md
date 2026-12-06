# Novelty verified ML problems

*December 6, 2026. Candidate ML research problems for a solo researcher, each attacked by adversarial prior-art review. Only what survived two independent reviews is recommended.*

## How these were checked

Earlier reports in this conversation ("Open ML research problems" and "Publishable open ML problems") rated ideas as novel on the strength of one or two search snippets, because arXiv and the paper databases were blocked from the session. Several of those ratings were wrong. Both reports should be read as superseded on novelty.

This round worked differently:

- **Paper access.** arXiv, the arXiv API, OpenAlex and Semantic Scholar were added to the environment's allowed hosts, so reviewers could read full papers.
- **Round 1.** 15 candidate ideas were tested. Each reviewer ran at least 10 varied queries per idea across web search, arXiv and OpenAlex, read the 3 closest papers in full, scanned papers citing the 2 closest, and logged every query.
- **Round 2.** A second, independent reviewer tried to kill each survivor, with at least 15 queries per idea and searches in other fields' vocabularies (econometrics, epidemiology, actuarial science).

The full evidence, closest-paper tables and query logs are in `research_notes/Novelty verified ML problems/`.

## Results: 15 ideas tested, 4 killed, none novel as first stated

| Idea | Final verdict | What took it |
|---|---|---|
| Do data-science agents win benchmarks by leaking? | **Killed** | 2610.14115, "The Silent Failures in Agentic Data Science" (220 tasks); LeakBench; BAITBENCH; BenchJack |
| Ground-truth pretraining data attribution at tiny scale | **Killed** | dattri (NeurIPS 2024 Datasets & Benchmarks); GRASP (EMNLP 2026); STRIDE; MathaMAGICal |
| Ordinal calibration-error estimator | **Killed** | Gneiting & Resin threshold calibration; Arnold et al. 2311.14122; ordinal Hosmer–Lemeshow tests; CORDIAL and ORCU |
| Simultaneous rank confidence intervals and FDR control for leaderboards | **Killed** | 2607.16259, 2606.08679, 2603.03336, 2609.32211, RankCert 2612.04061 |
| Temporal-leakage mutation benchmark | Narrowed, heavily | AITT; Look-Ahead-Freedom 2607.04958 (53 planted leaky/clean pipelines, oracle, undecidability proof); leakprobe |
| RL rewards for pipelines under late-arriving data | Narrowed | ArrivalBench oracle; 2611.34363 (counterfactual-database GRPO, no in-domain gain) |
| RL cost vs search cost at matched samples | Narrowed | Amortised best-of-N theory; 2611.33232; 2609.01274; 2608.24949 |
| RL on compositions absent from OLMo's pretraining data | Narrowed, weak | Olmo 3 RL-Zero decontamination; 2610.25836 (OLMo, infini-gram and RLVR together) |
| Internal mechanism of capabilities RL creates | Narrowed | 2609.15064 (fixed-SAE steering recovers about 80% of RL's gain) |
| "Updating is not overwriting" (per-fact outcomes of changed facts) | Narrowed, strongly | 2601.03858 (entity frequency predicts update); PTC 2606.20959; EvolvingQA |
| Date-keyed fast/slow memory | Narrowed, evidence against | 2609.03900 (fast/slow LoRA on a Wikidata stream: no quality gain); Engram Injection (0/62 version selection) |
| Conformal prediction under label revisions | Narrowed | Chargeback version taken (Nov 2026); noise-corrected conformal (Sesia et al.; Cohen et al.) |
| Othello-GPT for real event streams | Narrowed | Hospital records (ICML 2026), life2vec, poker, blackjack, Atari |
| Which algorithm time-series foundation models run | Narrowed, high risk | 2602.01605 (ICML 2026 spotlight); 2609.34316; 2603.10071 |
| RevisionPFN (epidemic arm) | **Taken** | Abbott et al., Chronos-2 fine-tuned on simulated reporting triangles (GitHub working paper, Dec 2026) |

**The main lesson:** at solo scale, the bigger the question, the more crowded it is. Every broad framing had been taken by late 2026. What survives is narrow and specific.

## What survived both rounds

Confidence below means confidence that no prior work does the remaining version. None is certain. New preprints appear weekly, so re-run the search just before submitting.

### 1. Frequency vs recency of outdated facts in Pythia (medium)

- **Question.** When a fact changed during the period the Pile covers (an office holder, say), what decides whether the model gives the stale value: how often the old and new values appeared in pretraining, or how recently each was seen?
- **Why it survives.**
  - Recency effects are known in Pythia: Lesci et al. 2406.04327, Palimpsest 2510.19796, Hubble 2510.19811.
  - Frequency effects are known: Chang et al. 2024, LMEnt 2509.03405, Dated Data 2403.12958.
  - No paper decomposes them fact by fact when an old and a new value compete.
  - PTC 2606.20959 and Kairos 2605.22769 both explicitly defer this question.
- **Design.**
  - Pythia's training order is public and deterministic, so counts and last-exposure steps can be computed for each value.
  - PolyPythias (different data-order seeds) vary recency while holding frequency fixed.
  - Standard vs deduped Pythia vary frequency while holding order roughly fixed.
  - No training is needed; it is inference on public checkpoints plus corpus indexing.
- **Risks.**
  - Recency varies mostly for rarely seen values, since frequent values are last seen near the end of training.
  - PolyPythias stop at 410M parameters, which may not know enough office holders.
  - Counting co-occurrences is noisy, so passages need labelling for whether they assert the value as current.
  - The fact set is small, so statistical power is limited.
  - The PTC, Kairos and LMEnt groups could get there first.
- **Venue.** COLM 2027 (about Mar 31, estimated) or ACL Rolling Review.

### 2. A PFN trained on a synthetic prior of loss triangles, for insurance claims reserving (medium-high)

- **Question.** Can a model trained on a synthetic prior over claims-development processes predict outstanding claims better than chain ladder, Mack and ODP? (A prior-data fitted network, or PFN, is the TabPFN-style approach.)
- **Why it survives.** The IFoA working party (`IFoA-ADSWP/tabpfn-reserving`, Sept 2026) found that off-the-shelf TabPFN-3.5 *loses* to chain ladder on the CAS Loss Reserve Database: median error 162.6% vs 121.3%, with 78% coverage on 90% intervals. Its own prior-art search found no foundation model trained for loss triangles, and it lists training on actuarial triangles as out of scope.
- **Closest work.** Extended Deep Triangle 2402.10421 (an RNN fine-tuned on GAN-generated triangles); survival PFNs 2606.04564, 2605.15488 and 2603.29475; Abbott et al. (the epidemic analogue).
- **Risks.** It is a smaller ML question, though real for practitioners. Actuarial reviewers will demand calibrated reserve intervals and the standard benchmarks.
- **Venue.** ASTIN Bulletin, Insurance: Mathematics and Economics, or Variance, plus an ML workshop version.

### 3. RevisionPFN for economic data that gets revised (medium)

- **Question.** Train a model on a synthetic prior over how statistical agencies revise figures (news vs noise revisions, Kishor–Koenig dynamics, benchmark revisions, publication lags), then predict final values of already-published quarters from ALFRED vintage histories.
- **Why it survives.** VINTAGE-TS 2609.28576 leaves this explicitly open. MACROCAST 2606.28670 treats revisions only as noise. Abbott et al. covers epidemics only.
- **Risks.** GDP revisions are largely unpredictable by construction, so expect results close to Kishor–Koenig and Jacobs–van Norden. Few long vintage histories exist, so the evaluation will be small. The MACROCAST, VINTAGE-TS and Abbott groups could get there first.
- **Combination.** It could merge with #2 into one paper on a shared revision-triangle prior across domains, with Abbott et al. as the epidemic baseline.

### 4. The RL version of *Bits That Count* (medium)

- **Question.** In small transformers trained from scratch, what is the smallest update that reproduces RL's gain on held-out compositions (a steering vector, then a few-parameter adapter, then rank-r LoRA, then full fine-tuning), as a function of the base model's exact probability of the right answer?
- **Closest work.** Donoway et al., *Bits That Count* (ICML 2026), separates bringing out a skill from teaching one by update capacity, but only for supervised fine-tuning; it says extending to RL needs more work. 2609.34344 shows the same ordering against a different gap measure. 2611.26084 already characterises the creation boundary.
- **Risks.** Reviewers may call it a replication. Below the boundary RL may learn nothing, leaving no gain to reproduce. 2611.26627 is counter-evidence (steering recovers 97.7% of the gain).

### 5. Time-series foundation models vs exact Bayesian prediction on their own synthetic priors (medium)

- **Question.** On fresh draws from the models' own synthetic pretraining generators, how far are their predictive distributions from the exact posterior predictive, integrated over the prior, as context length grows?
- **Closest work.** Chronos §5.7 (2403.07815); 2609.22820 (scores against an analytic best forecast that knows the true parameters); 2609.09586 (exact distributions used as training targets); 2610.31869 (causal queries).
- **Risks.** Production models train mostly on real data (about 90% for Chronos), so this posterior is not their true target. Restrict to synthetic-only models or use the mixture prior.

## Recommendation

- **Fastest and cheapest clean paper: #1.** It needs no training, its design has a natural experiment built in, and two 2026 papers name it as their next step. Start with a feasibility check: how many changed facts do the Pythia models know, and does PolyPythia-410M know any?
- **Highest confidence of novelty: #2.** It is a smaller ML question, but the venue is less crowded, there's a documented negative result to motivate it, and it has real practical value.

## What could still be wrong

- Semantic Scholar was rate-limited, so citation chases used OpenAlex.
- Some hosts stayed blocked: neurips.cc, proceedings.mlr.press, samabbott.co.uk, bis.org, allenai.org and casrai.org. *Bits That Count* was judged from its abstract and its arXiv companion paper.
- Confidence is medium at best. Re-run the searches at the start of the project and again just before submission.
