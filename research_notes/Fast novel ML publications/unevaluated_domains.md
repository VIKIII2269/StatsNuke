# Under-evaluated domains for 2026 foundation models: novelty-verified "first rigorous evaluation" study candidates

Scope and method. As of 2026-12-06. Novelty checked adversarially per candidate with (a) arXiv API queries (export.arxiv.org, via curl), (b) OpenAlex title+abstract queries restricted to works from 2023 onward, (c) OpenAlex full-text queries for the survivors, (d) WebSearch (one "extended" query per candidate, then "standard" ones), and (e) OpenAlex citation-chasing of the seed dataset or model paper. The closest papers were read from arXiv HTML where reachable. medrxiv.org, neurips.cc, cambridge.org, census.gov, BMC/biomedcentral.com, plos.org, copernicus.org and manusights.com could not be reached from this session (network allowlist), so three close preprints (two medRxiv, one NeurIPS) are judged from their abstracts only. Those are flagged below. Candidates already ruled out by the user were not re-examined: EO-FM vs UNet, AI weather on record extremes, FluSight recalibration, single-cell FM critiques, TSFM leakage on macro vintages, RevisionPFN and claims-reserving PFN.

Labels: ALIVE = no prior FM evaluation found for the core question. NARROWED = adjacent prior work exists, so the claim must be scoped down. KILLED = a prior paper already answers the question.

## Key Question 1: Which public datasets (new or substantially updated 2025–2026, or under-used) have no foundation-model evaluation yet, and which "first rigorous evaluation" studies survive adversarial novelty checking?

### Takeaway
Three candidates survived as ALIVE and three as NARROWED; four more were weakened to NARROWED or KILLED.
- **ALIVE:** (1) time-series foundation models (TSFMs) as excess-mortality baselines on HMD-STMF / World Mortality Dataset weekly deaths; (2) TSFMs on CDC NWSS / WastewaterSCAN wastewater signals, for SARS-CoV-2, influenza A, RSV and measles; (3) TSFM forecast extension inside X-13ARIMA-SEATS, to cut seasonal-adjustment revisions in official statistics.
- **NARROWED, worth doing:** (4) tabular foundation models (TabPFN-2.5 class) as small-area-estimation (SAE) predictors, judged against Fay–Herriot/EBLUP with design-based MSE and coverage; (5) tabular foundation models on structured verbal-autopsy data (PHMRC) under cross-site shift; (6) TSFMs on WFP multi-country food-price series from fragile states.
- **Weak or dead:** transit ridership (NTD), sub-national public revenue, VLM climate-data rescue (Rainfall Rescue), Rubin DP1 with astronomy FMs, groundwater, multi-disease notifiable-disease TSFMs, and power-outage FMs.

### Cited Findings

#### SURVIVOR 1 (ALIVE, confidence medium-high): TSFMs as counterfactual baselines for weekly excess mortality
- **Data:**
  - HMD Short-Term Mortality Fluctuations (STMF), weekly all-cause deaths by sex and age, updated weekly: https://www.mortality.org/Data/STMF. Its availability table lists about 30 countries or areas, most with data running into 2026; the most recent weeks are preliminary — [mortality.org STMF](https://www.mortality.org/Data/STMF).
  - The Karlinsky–Kobak World Mortality Dataset covers 122 countries and territories for 2015–2024 (https://github.com/akarlinsky/world_mortality) — [OWID indicator notes](https://ourworldindata.org/grapher/excess-mortality-p-scores-average-baseline).
  - The STMF descriptor paper notes that the short historical series limit modelling, and that some countries have gaps — [Jdanov et al., Sci Data 2021](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8421508/).
- **Why stakeholders care:** the choice of baseline drives excess-death estimates.
  - The WHO's May 2022 estimate for Germany was controversial, and the error was traced to its spline baseline model. A synthetic-data comparison found WHO splines, Acosta–Irizarry, linear trend and mean baselines all parameter-sensitive. All are classical methods — [BMC Med Res Methodol 2023](https://doi.org/10.1186/s12874-023-02061-w).
  - The Australian Bureau of Statistics says the choice of method and baseline "can markedly affect" expected deaths. Including 2022 in the baseline produced unrealistically high expected mortality. The ABS currently uses a GAM — [ABS Excess mortality](https://www.abs.gov.au/statistics/health/causes-death/excess-mortality/latest-release).
  - OWID uses a linear 2015–19 extrapolation baseline — [OWID](https://ourworldindata.org/grapher/excess-mortality-p-scores-projected-baseline).
- **Closest prior work (read):**
  - (a) Zero-shot TimesFM and Chronos on **annual** HMD 1x1 life tables (50 populations, 111 ages, 5/10/20-year horizons). Chronos was competitive at short horizons, TimesFM underperformed, and a random forest was best. The paper has no weekly data, no STMF and no excess-mortality framing — [arXiv 2505.13521](https://arxiv.org/abs/2505.13521), full HTML read (Data section: "annual mortality data and 111 age groups").
  - (b) Empirical skew-normal prediction intervals for weekly expected and excess deaths on STMF (23 countries), against a negative-binomial GAM. Classical methods only. This paper supplies the evaluation protocol to reuse — [Population Health Metrics 2024](https://doi.org/10.1186/s12963-024-00355-9).
  - (c) SARIMA vs LSTM/Seq2Seq/Transformer trained from scratch for US overdose excess mortality. The full text has no Chronos or TimesFM; "foundation models" appears once, in the discussion — [arXiv 2512.21456](https://arxiv.org/abs/2512.21456), HTML scanned.
  - (d) A gradient-boosted multi-population model using high-frequency (STMF-type) data, not an FM — [arXiv 2507.09983](https://arxiv.org/abs/2507.09983) / [ASTIN Bull. 2026](https://doi.org/10.1017/asb.2026.10104).
- **Citation chase:** of the 53 works citing the STMF paper, 8 match "forecast", 6 "baseline", 1 "machine learning" and 1 "neural network". None uses a pretrained FM. The closest is a 2023 multi-output regression on STMF — [IJACSA 2023](https://doi.org/10.14569/ijacsa.2023.01405120). Source: OpenAlex `cites:W3196309215`.
- **Analogue (not in this domain):** TimesFM has been used as a counterfactual forecaster for causal impact in NYC transit — [arXiv 2606.17530](https://arxiv.org/abs/2606.17530).

#### SURVIVOR 2 (ALIVE, confidence medium; one unverified NeurIPS 2026 paper): TSFMs for wastewater-surveillance signals (NWSS, WastewaterSCAN)
- **Data:**
  - CDC NWSS shares wastewater data for influenza A, COVID-19, RSV, measles, H5 avian influenza and mpox, updated every Friday; recent values are preliminary — [CDC About](https://www.cdc.gov/wastewater/about/).
  - Weekly WVAL for SARS-CoV-2, influenza A and RSV: data.cdc.gov `atcp-73re` — [data.gov](https://catalog.data.gov/dataset/cdc-wastewater-viral-activity-level-for-sars-cov-2-influenza-a-and-rsv).
  - Measles wastewater, `akvg-8vrb` — [data.gov](https://catalog.data.gov/dataset/cdc-wastewater-data-for-measles).
  - RSV, `45cq-cw4i` — [data.gov](https://catalog.data.gov/dataset/cdc-wastewater-data-for-rsv).
  - WastewaterSCAN (Stanford/Emory/Verily) records appear in CDC datasets labelled "WastewaterSCAN" — [CDC About](https://www.cdc.gov/wastewater/about/).
- **Closest prior work:**
  - (a) Retrospective multi-model forecasting of NWSS WVAL, March 2022 to September 2024: 11 models (ARIMA, GAM, SLR, Prophet, n-sub-epidemic ensembles) scored with WIS and coverage. No TSFMs — [arXiv 2512.01074](https://arxiv.org/abs/2512.01074); HTML scanned for Chronos/TimesFM/foundation/Moirai, no model hits.
  - (b) An EWMA early-warning index for RSV and influenza A from WastewaterSCAN — [medRxiv 2026](https://doi.org/10.64898/2026.01.20.26344452). Abstract only; full text unreachable.
  - (c) NWSS site selection for hospitalization forecasts with ARIMA — [medRxiv 2026](https://doi.org/10.64898/2026.07.20.26358167).
  - (d) A pre-registered plan to test whether WVAL improves state ED-visit forecasts, using a baseline plus a log-WVAL regression — [OSF 2026](https://doi.org/10.17605/osf.io/3m6fe).
  - (e) A review proposing a *candidate* multimodal FM framework for sub-sewershed surveillance, with no evaluation — [Environments 2026](https://doi.org/10.3390/environments13070382).
  - (f) **Unverified risk:** a NeurIPS 2026 paper, "Before Cross-Site Transfer: Reliability of Tree and Recurrent Models with Limited Wastewater Surveillance Data". Its title names tree and recurrent models only. It was not found on arXiv or OpenAlex, and neurips.cc was unreachable — [NeurIPS 2026 listing](https://neurips.cc/virtual/2026/163823).
- **Adjacent TSFM epidemic work, case-count targets only (not wastewater):**
  - 4 TSFMs on 289 disease–country series across 6 national systems — [BMC Public Health 2026](https://doi.org/10.1186/s12889-026-29918-1).
  - Influenza ILI and hospitalisations — [arXiv 2606.19560](https://arxiv.org/abs/2606.19560).
  - Chronos among AI models for Canadian influenza A positivity — [medRxiv 2026](https://doi.org/10.64898/2026.11.14.26368122).
  - TimesFM and Moirai for HFMD — [Front Public Health 2025](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12507834/).
  - The Chronos-2 paper reports beating the ECDC hub ensemble at longer horizons for ARI incidence — [arXiv 2610.41956](https://arxiv.org/abs/2610.41956), via search snippet.
- **Analogue:** Chronos outperformed benchmarks for nitrogen forecasting at a treatment plant with under 60% of the training data, credited to its handling of gaps — [ScienceDirect 2025](https://www.sciencedirect.com/science/article/pii/S2589914725001677). This is process data, not epidemiology.

#### SURVIVOR 3 (ALIVE, confidence medium-high): TSFM forecasts as the forecast extension in X-13ARIMA-SEATS, to reduce seasonal-adjustment revisions
- **Background:** X-13 extends a series with regARIMA forecasts before X-11 filtering.
  - Census Bureau work found that even one year of ARIMA forecast extension "significantly" reduces concurrent-adjustment revisions, and that the specific model mattered little — [Bobbitt & Otto, Census RR90-09](https://www.census.gov/library/working-papers/1990/adrm/rr90-09.html).
  - Czaplicki (2015) asks whether forecast quality matters for revisions. The search summary describes forecast errors as "not used to determine how to treat data at the end of the series" — [Census WP 2015](https://www.census.gov/library/working-papers/2015/adrm/czaplicki-01.html) (page unreachable; snippet only).
- **Closest prior work:**
  - A Bayesian "probabilistic seasonality" method compared with X-13 on 8 US series during COVID. It has no TSFMs; the full text has no Chronos, TimesFM or "foundation" hits — [arXiv 2609.36280](https://arxiv.org/abs/2609.36280).
  - A TimesFM-3 vs ARIMA/ETS simulation found automatic ARIMA 21–24% more accurate on seasonal ARIMA data given four or more cycles. With only two cycles the classical methods fail and TimesFM-3 is robust. The authors stress that few benchmarks are absent from pretraining corpora — [arXiv 2610.00589](https://arxiv.org/abs/2610.00589).
  - A revision-aware TSFM concerns macro *data* revisions (vintages), not seasonal-adjustment revisions. No real experiments were executed — [arXiv 2609.28576](https://arxiv.org/abs/2609.28576). This sits next to the excluded "macro vintages" idea but is a different problem.
- **Search result:** WebSearch found no central-bank or statistics-office paper that replaces the ARIMA extension with ML forecasts and measures revisions.
- **Data (not verified this session):** Census Bureau not-seasonally-adjusted economic indicators (retail, M3, construction), BLS series and Eurostat series. Tools: the R `seasonal` package (X-13) and JDemetra+ / rjd3x13.

#### SURVIVOR 4 (NARROWED, confidence medium): tabular FMs as small-area-estimation predictors
- **Narrowing evidence:**
  - (a) TabPFN has already been used to fill admin-1 subnational sanitation estimates in 130 LMICs from survey estimates covering 1.8M households, with prediction intervals. This is SAE-like gap-filling, but not a design-based comparison with EBLUP — [Research Square 2026](https://doi.org/10.21203/rs.3.rs-11485081/v1).
  - (b) TabPFN on geospatial tabular regression degrades under strong local spatial dependence; the authors propose TabPFN-GSA — [IJGIS 2026](https://doi.org/10.1080/13658816.2026.2691066).
  - (c) "Small area learning" gives a learner-agnostic SAE framework with cross-fitting and asymptotic theory. Its learners include NERM, Fay–Herriot, MERF and M-quantile; TabPFN does not appear (HTML read). The real-data example is the Italian 2011 Census plus EU-SILC 2012 — [arXiv 2610.15953](https://arxiv.org/abs/2610.15953).
  - (d) "TabPFN for statisticians" covers semi-supervised estimation, covariate shift and treatment effects, not SAE or surveys (HTML scanned) — [arXiv 2505.20003](https://arxiv.org/abs/2505.20003).
  - (e) Generalized random forests for SAE of poverty in Mexico — [JRSS-A 2026](https://doi.org/10.1093/jrsssa/qnag092) / [arXiv 2406.03861](https://arxiv.org/abs/2406.03861).
  - (f) A machine-learning surrogate for CDC PLACES county SAE uses geographically weighted RF/GWR, not FMs — [arXiv 2607.28655](https://arxiv.org/abs/2607.28655).
- **Citation chase:** among works citing the TabPFN Nature paper (OpenAlex `cites:W4406170795`) matching "small area" (43 works), "poverty" (3), "census" (6) or "official statistics" (2), none is an SAE evaluation.
- **Licensing:** TabPFN-2.5 ships under its own "TABPFN-2.5 License v1.0", which matters for agency adoption — [arXiv 2511.08667](https://arxiv.org/abs/2511.08667).
- **Why stakeholders care:** the World Bank calls Fay–Herriot the most popular area-level SAE model for poverty mapping — [World Bank SAE guidelines](https://documents1.worldbank.org/curated/en/099115306242236696/pdf/P1694340364c9803d0b7df097798bc42eac.pdf).

#### SURVIVOR 5 (NARROWED, confidence medium-low): tabular FMs on structured verbal-autopsy (VA) questionnaires
- **Narrowing evidence — the LLM and narrative side is taken:**
  - LLMs vs physicians on 6,939 Sierra Leone deaths — [BMC Med 2025](https://doi.org/10.1186/s12916-025-04584-z).
  - LLM VA vs CHAMPS biologically confirmed causes — [Malaria J 2026](https://doi.org/10.1186/s12936-025-05774-z).
  - LAVA — [arXiv 2509.09602](https://arxiv.org/abs/2509.09602).
  - Fine-tuned pretrained language models on narratives (South Africa) — [arXiv 2508.19274](https://arxiv.org/abs/2508.19274).
  - The closest paper is a South African national benchmark of 4,999 records. It ran "ML models on structured responses", fusion models and a local LLM against InSilicoVA; supervised pipelines gained 8.5–15.9 percentage points in top-1 accuracy. The specific structured-data models are not named in the abstract, and medRxiv was unreachable — [medRxiv 2026](https://doi.org/10.64898/2026.10.15.26364476). **This must be read in full before committing.**
- **What remains open:** no hit for TabPFN or tabular FMs on VA in arXiv, OpenAlex (title/abstract and full text) or WebSearch. Citation-chasing the PHMRC dataset paper (213 citers; terms transformer, foundation, in-context, neural, deep learning) found no tabular FM — [PHMRC design paper](https://doi.org/10.1186/1478-7954-9-27).
- **Methods to beat:** distribution shift across sites is a known failure mode, addressed by Bayesian federated VA — [arXiv 2505.02257](https://arxiv.org/abs/2505.02257). Standard metrics are chance-corrected concordance and CSMF accuracy — [PMC3912496](https://pmc.ncbi.nlm.nih.gov/articles/PMC3912496/).

#### SURVIVOR 6 (NARROWED, confidence low-medium): TSFMs on WFP multi-country market food prices (fragile states)
- **Narrowing evidence:**
  - USDA ERS monthly commodity prices 1997–2025: 5 TSFMs beat classical methods and USDA futures-based forecasts on 3 of 4 commodities — [arXiv 2601.06371](https://arxiv.org/abs/2601.06371).
  - Indian APMC daily prices, 10 crops, 2014–2025: zero-shot FMs best, Toto 2.0 strongest, and price-only models miss the size and timing of shocks — [arXiv 2612.05503](https://arxiv.org/abs/2612.05503).
  - Indonesian PIHPS daily food prices (309 + 398 series): Chronos-2, Chronos-Bolt, TimesFM 2.5 and Moirai-2 zero-shot, plus a point-mass fix for sticky prices — [Zenodo 2026](https://doi.org/10.5281/zenodo.23840467).
  - FedChronos commodity prices — [arXiv 2608.01290](https://arxiv.org/abs/2608.01290).
- **What remains open:** no hits for WFP/HDX/FEWS NET market prices combined with FMs. Closest ML work is food-security trend forecasting — [arXiv 2312.00626](https://arxiv.org/abs/2312.00626). The World Bank's Real-Time Prices dataset already uses ML to impute missing prices — [WFP VAM research list](https://vamresources.manuals.wfp.org/docs/vam-related-research.md).
- **Data:** HDX "Global WFP Food Prices", https://data.humdata.org/dataset/global-wfp-food-prices (not opened this session).

#### Weakened or killed candidates (killers named)
- **Transit ridership, NTD (NARROWED weak / near-KILLED).**
  - Chronos-2 is presented as a strong baseline across 10 transportation datasets — [arXiv 2602.24238](https://arxiv.org/abs/2602.24238).
  - TimesFM and Chronos have been used as counterfactuals for NYC bus ridership — [arXiv 2606.17530](https://arxiv.org/abs/2606.17530).
  - TimesFM and Chronos have been tested on Salvador public-transport demand — [GitHub LabIA-UFBA/fm-forecasting](https://github.com/LabIA-UFBA/fm-forecasting).
  - Only "first on NTD" remains, which is incremental.
- **Public revenue / tax receipts (NARROWED weak).** Killer: foundation models already compared with local and global methods on Pernambuco (Brazil) public revenues and expenditures — [ENIAC 2026](https://doi.org/10.5753/eniac.2026.31171). Chronos T5 tested on self-employed revenue for social-security contributions — [IJCIS 2026](https://doi.org/10.1007/s44196-026-01582-8). Only a US state-revenue (Census QTAX) or Daily Treasury Statement angle against official forecasts remains.
- **VLMs for climate-data rescue, Rainfall Rescue (NARROWED weak).**
  - Human-in-the-loop VLM benchmark on Congo-basin handwritten tables (Qwen2-VL beats OCR) — [IJDAR 2025](https://doi.org/10.1007/s10032-025-00524-y).
  - EGU26 abstract: multimodal LLM pipeline reaching up to 97% precision — [EGU26-2509](https://doi.org/10.5194/egusphere-egu26-2509).
  - Newspaper data rescue at archive scale: 69,192 pages, 98.9% precision — [ESS Open Archive 2026](https://doi.org/10.22541/essoar.15013400/v1).
  - Met Office rainfall rescue activities are ongoing — [PoS 2025](https://doi.org/10.22323/1.490.0358).
  - No hit for "Rainfall Rescue" combined with ML, but scooping risk is high.
- **Rubin DP1/DP2 with astronomy FMs (NARROWED, feasibility doubt).**
  - DP1 ML so far uses classical models: RAIL photo-z — [arXiv 2510.07370](https://arxiv.org/abs/2510.07370); RF/SVM/XGB classification on DP1 and DP2 — [arXiv 2610.20746](https://arxiv.org/abs/2610.20746); RF star–galaxy — [arXiv 2603.25262](https://arxiv.org/abs/2603.25262).
  - AION-1 is being actively audited — [arXiv 2608.23626](https://arxiv.org/abs/2608.23626), [arXiv 2606.07771](https://arxiv.org/abs/2606.07771).
  - No AION-1 or AstroCLIP transfer to DP1 was found. DP1 access may require Rubin data rights; not verified this session.
- **KILLED — groundwater TSFMs.**
  - [J. Hydrology 2026, zero-shot groundwater TSFM](https://doi.org/10.1016/j.jhydrol.2026.136917).
  - [GeoAI-GWFM-KR Chronos-2 adapter](https://doi.org/10.22541/essoar.15011386/v1).
  - [Sources of skill in the zero-shot FM era](https://doi.org/10.22541/essoar.15009801/v1).
- **KILLED — notifiable-disease (NNDSS-type) multi-disease TSFMs.**
  - [BMC Public Health 2026, over 70 diseases × 6 countries](https://doi.org/10.1186/s12889-026-29918-1).
  - [PLOS Digital Health 2026, LLMs for notifiable diseases](https://doi.org/10.1371/journal.pdig.0001527).
- **KILLED — power-outage (EAGLE-I) FM forecasting.**
  - [OutageDiT foundation model, arXiv 2609.01896](https://arxiv.org/abs/2609.01896).
  - [Leakage audit of outage models, arXiv 2608.24665](https://arxiv.org/abs/2608.24665).

#### Query log (all executed this session; arXiv = export.arxiv.org API, OA = OpenAlex `title_and_abstract.search` from 2023, OA-FT = OpenAlex full text from 2024, WS = WebSearch)
- **Survivor 1, excess mortality** (32 queries + citation chase).
  - arXiv: "excess mortality"+"foundation model"; "excess mortality"+(chronos|timesfm|moirai|zero-shot); "Short-term Mortality Fluctuations"; "Human Mortality Database"+forecasting+transformer; "weekly deaths"+baseline+forecasting; "expected deaths"+"machine learning"; "all-cause mortality"+"foundation model"+forecast; mortality+"time series foundation model"; "P-score"+mortality+counterfactual; heatwave+"excess deaths"+forecasting; EuroMOMO; "mortality monitoring"+"deep learning"+weekly.
  - OA: excess mortality foundation model / chronos / timesfm / baseline zero-shot forecasting; short-term mortality fluctuations machine learning; excess deaths expected baseline deep learning; weekly all-cause mortality foundation model; mortality time series foundation model; counterfactual expected deaths pretrained transformer; excess mortality estimation method comparison 2025; STMF weekly deaths forecasting; EuroMOMO baseline machine learning; mortality surveillance baseline transformer pretrained.
  - OA-FT: "excess mortality" TimesFM; "excess mortality" Chronos forecasting; "excess deaths" "foundation model".
  - WS: (extended) excess mortality baseline TSFM zero-shot HMD STMF; (standard) "excess mortality" "foundation model"/TimesFM/Chronos expected deaths 2026.
  - Citation chase of the STMF paper with 4 filter terms.
- **Survivor 2, wastewater** (37 queries).
  - arXiv: wastewater+"foundation model"; wastewater+(chronos|timesfm|moirai|zero-shot); "wastewater surveillance"+forecasting; "wastewater-based epidemiology"+"deep learning"; sewage+SARS-CoV-2+transformer; sewershed+forecasting; WastewaterSCAN; "viral load"+wastewater+pretrained; wastewater+"large language model"+forecast; "wastewater viral activity"; wastewater+influenza+forecast; wastewater+nowcasting+hospital; title search "Cross-Site Transfer" wastewater; "limited wastewater surveillance data".
  - OA: wastewater surveillance TSFM; wastewater SARS-CoV-2 forecasting chronos; wastewater viral concentration zero-shot; NWSS wastewater forecasting; WBE foundation model; sewershed pretrained transformer; WastewaterSCAN forecasting; wastewater RSV influenza forecasting ML; SARS-CoV-2 RNA wastewater time series foundation; wastewater TimesFM; wastewater Moirai; wastewater viral activity level forecasting; wastewater influenza A forecasting deep learning; wastewater H5 avian influenza time series; wastewater transformer LSTM 2026; wastewater probabilistic forecasting WIS; wastewater covariate hospital admissions pretrained; wwinference evaluation; plus 2 title lookups for the NeurIPS paper.
  - OA-FT: wastewater TimesFM; wastewater "Chronos-Bolt"; wastewater "time series foundation model".
  - WS: (extended) wastewater surveillance forecasting TSFM Chronos TimesFM NWSS; (standard) medRxiv wastewater pretrained FM forecasting; (standard) "wastewater" "foundation model" Chronos/Moirai/TimesFM/Toto.
- **Survivor 3, seasonal adjustment** (23 queries).
  - arXiv: "seasonal adjustment"+"foundation model"; "seasonal adjustment"+(chronos|timesfm|zero-shot|transformer); "X-13ARIMA-SEATS"+forecast; "seasonal adjustment"+revisions+"machine learning"; "forecast extension"+seasonal; JDemetra+neural; "end-point problem"+seasonal; "asymmetric filters"+forecasts+revisions; "real-time trend"+"neural network"+revisions.
  - OA: seasonal adjustment foundation model; revisions forecast extension neural network; X-13 ML forecast extension; seasonal adjustment deep learning official statistics; seasonal adjustment transformer revisions; concurrent SA revisions ML forecasts; end-point problem SA forecasts revisions; asymmetric filter revisions ML; ARIMA extension alternative forecasts revisions; X-11 forecast extension neural network.
  - OA-FT: "seasonal adjustment" TimesFM; "seasonal adjustment" "foundation model" forecasts.
  - WS: (extended) X-13 forecast extension TSFM revisions agency; (standard) ML forecasts instead of ARIMA extension, central bank / statistics office.
- **Survivor 4, SAE / TabPFN** (24 queries + citation chase).
  - arXiv: "small area estimation"+(TabPFN|"foundation model"); TabPFN+survey; "tabular foundation model"+"official statistics"; TabPFN+imputation+census; "in-context learning"+"small area"; "Fay-Herriot"+(transformer|NN|ML); "poverty mapping"+tabular; "prior-data fitted network"+(survey|sampling|poverty); "small area"+"machine learning"+estimation.
  - OA: TabPFN small area estimation; TabPFN survey data; tabular FM official statistics; TabPFN census; tabular FM survey imputation; Fay-Herriot ML comparison; SAE deep learning transformer; PFN small area; poverty mapping tabular FM; in-context learning SAE; ML SAE random forest 2025.
  - OA-FT: "small area estimation" TabPFN; "small area" "tabular foundation model".
  - WS: (extended) TabPFN SAE Fay-Herriot poverty; (standard) tabular FM small-domain estimation, official statistics agency.
  - Citation chase of the TabPFN Nature paper with 7 terms.
- **Survivor 5, verbal autopsy** (14 queries + citation chase).
  - arXiv: VA+(TabPFN|FM|transformer); VA+LLM; VA+ML; "cause of death"+"tabular foundation"; PHMRC.
  - OA: VA TabPFN; VA foundation model; VA LLM; VA ML cause assignment 2025; InSilicoVA comparison deep learning; CHAMPS VA ML.
  - OA-FT: "verbal autopsy" TabPFN.
  - WS: (extended) TabPFN VA PHMRC CSMF.
  - Citation chase of the PHMRC paper with 5 terms.
- **Survivor 6, WFP food prices** (23 queries).
  - arXiv: "food price"+"foundation model"; "food price"+(chronos|timesfm|moirai); "World Food Programme"+forecasting; "food security"+"time series foundation"; "commodity price"+zero-shot+forecasting; "market prices"+famine+forecasting; FEWS+price+forecast; humanitarian+"price forecasting"; "food prices"+"deep learning"+Africa; "time series foundation model"+agricultur*.
  - OA: food price FM forecasting; food price chronos; food price timesfm; WFP market price ML; staple food price zero-shot; food insecurity early warning TSFM; HDX WFP food prices forecasting; FEWS NET price projection ML; food price fragile states conflict ML; Toto TSFM prices; zero-shot FM agricultural price developing countries.
  - WS: (extended) TSFM food price WFP Chronos; (standard) WFP VAM market price ML foundation models 2026.
- **Weak or killed candidates:**
  - Transit: 5 arXiv + 6 OA + 1 WS (extended).
  - Public revenue: 6 arXiv + 7 OA + 1 WS (extended).
  - Rainfall Rescue: 8 arXiv + 11 OA + 1 WS (extended).
  - Rubin: 6 arXiv + 4 OA.
  - Groundwater and NNDSS: 5 arXiv + 5 OA (shared batch).
  - Power outage: 5 arXiv + 5 OA.

### Inferences

#### Survivor 1 study plan — "Do 2026 TSFMs give better excess-mortality baselines than WHO/Acosta–Irizarry/GAM/linear-trend methods?"
- **Design:**
  - Rolling-origin pseudo-out-of-sample forecasts of weekly deaths for STMF countries, by sex and broad age, and for the WMD 122 countries at country level.
  - Two kinds of test windows: placebo pre-pandemic years (2015–2019 origins), and post-cutoff "normal" years (2023–2026). The post-cutoff years are the cleanest test against pretraining contamination.
  - Score with WIS/CRPS, P-score error and PI coverage, following the PHM 2024 protocol.
  - A stress test re-estimates 2020–2022 excess deaths under each baseline and quantifies the spread. This reproduces the "Germany" controversy setting from BMC MRM 2023.
  - Models: Chronos-2, TimesFM-2.5/3, Moirai-2, Toto. Baselines: WHO-style splines, Acosta–Irizarry, negative-binomial GAM (ABS/EuroMOMO-like), linear trend and 5-year mean.
- **Week-by-week plan:**
  - Week 1: data harmonisation and baselines.
  - Week 2: zero-shot FMs, plus covariates (temperature, ISO-week) for Chronos-2.
  - Week 3: placebo and post-cutoff evaluation, calibration, and failure analysis (heatwaves, flu seasons, short series).
  - Week 4: writing.
- **Compute:** inference only. A few thousand weekly series fit on one GPU, and probably on CPU.
- **Negative result:** fully publishable. "Pretrained models do not beat a well-tuned GAM baseline and are miscalibrated in flu peaks" directly informs WHO, ONS, ABS and OWID choices, and the 2023 and 2024 method-comparison papers show the field publishes classical-only comparisons.
- **Best fit:** Population Health Metrics, which published the closest STMF paper and reports a 12-day median to first decision. Alternatives: BMC Medical Research Methodology (7-day median) or Demographic Research.
- **Main risks:**
  - Pretraining contamination: the TSFM corpora may contain STMF or OWID series. Mitigate with post-cutoff windows.
  - A demographer could object that baselines need age-standardisation. Add an age-specific track.

#### Survivor 2 study plan — "Can zero-shot TSFMs forecast wastewater viral signals, and does wastewater as a covariate help TSFMs forecast hospital or ED burden?"
- **Design:**
  - Task A: forecast site-level and state-level concentrations or WVAL for SARS-CoV-2, influenza A and RSV, with measles and H5 as sparse/intermittent stress tests.
  - Task B: use Chronos-2 covariate mode to forecast NHSN admissions or NSSP ED percentages with wastewater as a covariate, compared against the same model without wastewater, ARIMA/GAM, n-sub-epidemic models (arXiv 2512.01074), and EWMA alarms.
  - Score with WIS, coverage, and peak-timing error.
  - Failure modes to analyse: changes in sampling or lab methods, non-detects and left-censoring, and the preliminary data revised each Friday. Keep weekly snapshots to quantify that revision.
- **Week-by-week plan:**
  - Week 1: data pull via the Socrata API, plus vintage snapshots if obtainable.
  - Week 2: Task A.
  - Week 3: Task B and alarm evaluation.
  - Week 4: writing.
- **Compute:** inference only, on one GPU.
- **Negative result:** publishable. CDC, state health departments and WastewaterSCAN need evidence that generic forecasters fail on censored, noisy wastewater data. The OSF preregistration shows that null wastewater results are considered worth reporting.
- **Best fit:** Epidemics (Elsevier), PLOS Computational Biology, or BMC Public Health. No verified decision times for Epidemics or PLOS Comp Bio; see Key Question 2.
- **Before starting:** pull and read the NeurIPS 2026 "cross-site transfer" paper and the medRxiv EWMA paper.

#### Survivor 3 study plan — "Do TSFM forecast extensions reduce X-13 concurrent-adjustment revisions relative to regARIMA extensions?"
- **Design:**
  - Corpus: several hundred not-seasonally-adjusted official monthly and quarterly series.
  - For each origin, run X-13 with (i) regARIMA extension (default), (ii) no extension, and (iii) a 12- or 24-month extension forecast by Chronos-2, TimesFM or Moirai, injected via X-13's user-supplied forecast/extension facility or by appending the forecasts before X-11.
  - Measure revisions: |concurrent SA − final SA| for levels and month-on-month changes, turning-point stability and sign-of-change agreement. Also examine the COVID-break period, outlier handling and short series. The two-cycle regime is where 2610.00589 says TimesFM is robust and classical methods fail.
- **Compute:** trivial; this is a CPU job.
- **Negative result:** useful. "TSFM extensions do not reduce revisions, because revisions are dominated by filter asymmetry rather than forecast error" answers Czaplicki's open question and still informs Census, BLS, Eurostat and ONS.
- **Best fit:** Journal of Official Statistics or Statistical Journal of the IAOS (domain journals; no decision times found), JSSAM (about 48 days average to decision), or International Journal of Forecasting.
- **Risks:**
  - Must check that X-13 accepts external forecasts cleanly in the chosen toolchain; X-13 has a user-defined regressor and forecast facility, not verified here.
  - The novelty claim needs one more check of the ONS, ECB, Eurostat and Bundesbank working-paper series, which were not searched individually.

#### Survivor 4 study plan (NARROWED) — "Are tabular FMs valid SAE predictors? A design-based evaluation against EBLUP, MERF and GRF"
- **Design:**
  - Use ACS PUMS (https://www.census.gov/programs-surveys/acs/microdata.html) as a pseudo-population, with PUMAs or counties as areas. Draw repeated complex samples and target area means and poverty rates.
  - Compare unit-level and area-level TabPFN-2.5 (plus TabICL / LimiX-type models if licences permit) with Fay–Herriot EBLUP, NERM, MERF and GRF, including within the "small area learning" cross-fitted estimator (arXiv 2610.15953).
  - Report design-based bias, RMSE, MSE-estimate accuracy and CI coverage, especially for out-of-sample and non-sampled areas. Also report spatial-dependence failure (cf. IJGIS 2026).
  - Real-data check: SAIPE (https://www.census.gov/programs-surveys/saipe.html) or CDC PLACES.
- **Compute:** one GPU; TabPFN contexts of 10k–50k rows may need subsampling.
- **Negative result:** highly publishable for survey methodologists. Overconfident TabPFN intervals and poor coverage would be an important warning, given that the 2026 sanitation paper already publishes TabPFN-based subnational intervals.
- **Novelty claim to make:** "first design-based evaluation of tabular FMs for SAE". Not "first use of TabPFN for subnational estimation".
- **Best fit:** JSSAM (about 48 days), Statistical Journal of the IAOS, or JRSS-A.

#### Survivor 5 study plan (NARROWED) — "Tabular in-context learners for VA cause assignment under cross-site shift"
- **Design:**
  - PHMRC gold-standard adult, child and neonatal modules (GHDx). Leave-one-site-out across the 6 sites.
  - TabPFN-2.5 / TabICL against InSilicoVA, InterVA, Tariff, NBC, XGBoost and Bayesian-federated VA.
  - Report CSMF accuracy and chance-corrected concordance, plus small-label regimes of 50–500 local labelled deaths, where in-context learning should matter.
- **Compute:** one GPU, small data.
- **Best fit:** Population Health Metrics (home of PHMRC papers; 12-day first decision in 2023) or BMC Medical Research Methodology (7 days).
- **Kill check:** read the full medRxiv RSA benchmark first. If it includes TabPFN, drop or narrow further.

#### Survivor 6 study plan (NARROWED) — "TSFMs on fragile-state market prices: missingness, currency collapse and conflict shocks"
- **Design:** about 90 countries of WFP monthly market prices. Stratify results by data gaps, hyperinflation episodes and conflict onset. Add an early-warning task: probability of a 20% price rise, mirroring the PIHPS design.
- **Compute:** inference only.
- **Status:** lowest novelty margin among the survivors. The general question "do TSFMs beat baselines on food prices" is already answered positively three times (USDA, APMC, PIHPS), so a negative or heterogeneous result in fragile states is the main selling point.
- **Best fit:** Food Policy, Global Food Security or Food Security (no decision times found).

#### Cross-cutting inferences
- **Novelty pattern:** across 2025–2026, TSFMs were evaluated quickly in every domain with a standard "forecast the series" framing: commodity prices, groundwater, notifiable diseases, transport, outages and influenza. The surviving gaps are where the FM output feeds a downstream statistical product rather than being the end target: excess-death baselines, X-13 revisions, SAE estimators with design-based validity, and wastewater-to-burden pipelines. Domain metrics such as P-scores, revisions, design MSE and CSMF accuracy also make these studies harder to scoop with a generic benchmark paper.
- **Contamination:** every TSFM study should include an audit of pretraining-corpus overlap, or post-cutoff test windows. arXiv 2610.00589 notes that few benchmark datasets are absent from all pretraining corpora.

### Gaps
- Not readable here, so novelty for survivors 2 and 5 rests partly on abstracts:
  - medRxiv full texts: the 2026 RSA VA multimodal benchmark and the 2026 WastewaterSCAN EWMA paper.
  - The NeurIPS 2026 wastewater "cross-site transfer" paper.
  - The EGU26-2509 abstract (Rainfall Rescue relevance unknown).
  - Census Bureau working papers (Czaplicki 2015 full text).
- Semantic Scholar was not used (rate-limited, per instructions). Google Scholar and SSRN were covered only indirectly through OpenAlex.
- Not verified this session:
  - Whether Rubin DP1 is accessible without data rights.
  - WastewaterSCAN's own public repository URL; CDC datasets were confirmed instead.
  - Whether X-13's user-forecast facility supports injecting external forecasts in the R `seasonal` toolchain.
  - The ACS PUMS 2024 release date and TabICL / LimiX licence terms.
- The survivors' pretraining-contamination status, i.e. whether STMF, NWSS or Census NSA series sit in the Chronos-2, TimesFM or Moirai corpora, was not checked.

## Key Question 2: Which domain journals accept such studies, and what are their typical times to first decision?

### Takeaway
Of the journals considered, only a few publish verifiable speed metrics.
- BMC journals are fastest to first decision: BMC Medical Research Methodology median 7 days; Population Health Metrics median 12 days (2023), but with a long acceptance tail (300 days in 2023, 218 days in 2024).
- JSSAM averages about 48 days to decision.
- Third-party figures put PLOS ONE at a 32-day median and Cell Press titles at 3–19 days.
- No reliable first-decision figures were found for Scientific Data, Patterns, Environmental Data Science, Energy and AI, Journal of Big Data, Epidemics, IJF or JOS; several publisher pages were blocked from this session.

### Cited Findings
- Population Health Metrics: median 12 days from submission to first editorial decision and 300 days to acceptance (2023). A mirror shows a 2024 median of 218 days to acceptance — [BMC Population Health Metrics](https://pophealthmetrics.biomedcentral.com) / [mirror](https://biomedcentral-pophealthmetrics.publicaciones.saludcastillayleon.es/about).
- BMC Medical Research Methodology: submission to first decision, median 7 days — [Springer journal page](https://link.springer.com/journal/12874). BMC Methods: median 18 days — [Springer](https://link.springer.com/journal/44330).
- JSSAM: overall time to decision held steady at about 48 days (about 7 weeks), with desk rejections averaging about one week, per the 2023 annual report — [AAPOR JSSAM Annual Report 2023](https://aapor.org/wp-content/uploads/2024/04/Journal-of-Survey-Statistics-and-MethodologyAnnualReport2023.pdf). The author instructions state that peer review typically takes 3–4 months — [OUP JSSAM](https://academic.oup.com/jssam/pages/General_Instructions).
- PLOS ONE: 32-day median to first decision and 209-day median to publication (2025), according to third-party summaries of PLOS data. PLOS publishes per-journal medians at plos.org/metrics, but the journal rows could not be resolved — [PLOS metrics](https://plos.org/metrics/).
- Cell Press: a third-party 2026 compilation reports 3–19 days to first editorial decision across 8 Cell Press journals. Patterns is not named individually — [manusights roundup](https://manusights.com/blog/average-review-times-100-journals-2026).
- Cambridge (which publishes Environmental Data Science) defines time to first decision as the median calendar days from completed submission to reject or send-to-review. EDS's own metrics page lists only its 2022 launch and its ESCI/Scopus indexing — [Cambridge publishing statistics](https://cambridge.org/core/services/authors/journals/journal-publishing-statistics); [EDS metrics](https://resolve.cambridge.org/core/journals/environmental-data-science/information/about-this-journal/journal-metrics).
- Epidemics: an aggregator lists a "Publication Time" of 47 without defining it; treat as unverified — [researcher.life](https://researcher.life/journal/epidemics/5252?openScopeMatch=true).
- Venue precedents:
  - Population Health Metrics published the STMF prediction-interval study — [PHM 2024](https://doi.org/10.1186/s12963-024-00355-9).
  - BMC MRM published the baseline-method comparison — [BMC MRM 2023](https://doi.org/10.1186/s12874-023-02061-w).
  - BMC Public Health published the 70-disease TSFM benchmark — [BMC PH 2026](https://doi.org/10.1186/s12889-026-29918-1).
  - J. Hydrology published a zero-shot groundwater TSFM — [J Hydrol 2026](https://doi.org/10.1016/j.jhydrol.2026.136917).
  - JRSS-A published GRF-based SAE — [JRSS-A 2026](https://doi.org/10.1093/jrsssa/qnag092).
  - IJGIS published the TabPFN geospatial study — [IJGIS 2026](https://doi.org/10.1080/13658816.2026.2691066).
  - These show that domain journals accept "FM evaluation in our domain" papers.

### Inferences
- For a 4-week solo project wanting a fast first decision, BMC-family journals fit the survivors best:
  - Population Health Metrics for excess mortality and verbal autopsy.
  - BMC MRM as a methods alternative.
  - BMC Public Health for wastewater.
- Expect long revise-and-accept tails: Population Health Metrics' median to acceptance was 218–300 days.
- For SAE and seasonal adjustment, the official-statistics journals (JSSAM, JOS, SJIAOS) carry the most stakeholder credibility, and JSSAM's roughly 7-week decision time is acceptable.
- ML venues such as IEEE TNNLS or TKDE are a poor fit. Their reviewers would treat these papers as applications, and no speed data was found for them.
- Negative results look most publishable where a methods-comparison tradition already exists: excess-mortality baselines (BMC MRM/PHM), SAE (JSSAM/JRSS-A) and seasonal adjustment (Census working-paper tradition).

### Gaps
- No verified first-decision times for Scientific Data, Patterns, Environmental Data Science, Energy and AI, Journal of Big Data, Epidemics, International Journal of Forecasting, Journal of Official Statistics, PLOS Computational Biology or PLOS Digital Health. The publisher pages (plos.org, cambridge.org, biomedcentral.com, manusights.com) were blocked by this session's network allowlist, and search snippets did not expose the numbers.
- The BMC figures are partly from 2023 and may have changed.
