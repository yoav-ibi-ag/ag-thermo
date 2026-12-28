# Thermostability Predictor v2 — Unified Nanobody & De Novo Miniprotein Report

**Date:** December 28, 2026  
**Deliverable:** `scripts/score_tm_v2.py` + `data/tm_predictor/v2/tm_v2_reference_bundle.joblib`

## Executive Summary & Operational Scope

> **Bottom line:** Use `v2` today as an **in-campaign triage / negative-selection ranker**, **not** an absolute-temperature (°C) predictor.

* **De novo miniproteins (`--mode full`):** Actionable pre-synthesis triage. Within-target **Top-50% vs. Bottom-50% separation is `+12.95 °C`** (High-tier median `80.3 °C` vs. Low-tier median `64.1 °C`, Mann–Whitney \(p = 0.032\); `NAT` Spearman \(\rho = +0.502\) clean / `+0.535` all-29; `HSP-BT` \(\rho = +0.429\)). Best used to drop the bottom 30–50% of BindCraft/RFdiffusion candidates or break ties among similar-ipTM designs before ordering DNA.
* **Nanobodies (`--mode seq`):** Useful as a **within-target tie-breaker and bottom-quartile instability filter** (`HSP-BT +0.721`, `TRH +0.486`, `CDA +0.299`, GenScript `CDA2D-D*` mutational series `+0.245`; All-150 `P@20 = 0.41`), with modest top-vs-bottom half lift (`+0.76–1.12 °C`) on a narrow 3–5 °C within-target spread. Sit it *behind* binding, affinity, and expression filters.
* **Absolute \(T_m\) (°C) regression remains unusable:** Every assay-calibrated Ridge regressor had worse RMSE (`12.4–13.5 °C`) than the dummy per-(modality, assay) mean (`12.06 °C`), and cross-assay offsets on identical VHH controls span `+4` to `+30 °C`.

---

## 1. Unified Benchmark & Data-Integrity Audit

We expanded the original 77-VHH benchmark to **150 experimental \(T_m\) measurements (146 unique tag-stripped core sequences)** across **2 modalities** and **3 assays** from `ibi_poc.db` (`tm_measurement`):

| Modality | Assay | Total Rows | Clean Exact | Targets | Length (aa) | \(T_m\) Range (°C) | Notes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Miniprotein** | Technion nanoDSF | 52 | 44 | 6 (`NAT`: 26, `HSP-BT`: 7, `HSP-SF`: 5, +3 small) | 60–119 | 35.5–105.7 (med 77.2) | 36/38 unique sequence clusters; 8 `tm_suspect=1` flagged |
| **Nanobody** | Lab Tm workbook | 82 | 77 | 10 (6 with \(n \ge 6\)) | 110–130 | 46.0–69.0 | 5 right-censored (`> 64 °C`) flagged |
| **Nanobody** | GenScript DSF | 12 | 12 | 1 (`CDA2D` + 11 `CDA2D-D*` variants) | 121 | 47.0–71.4 | Single-scaffold mutational series (1 cluster, SD 9.1 °C) |
| **Nanobody** | Technion nanoDSF | 4 | 4 | 3 (`CDA-2D`, `HSP-BT-1D`, `HSP-BT-13`, `TRH-BT-1E`) | 111–125 | 56.4–85.1 | 3 cross-assay bridge controls |

### Critical data-integrity bugs caught & resolved

1. **17 `NAT-SF-*` sequences in `ibi_poc.db` were completely different proteins (NOT a His-tag issue):** `ibi_poc.db` had ingested the obsolete `seq_prev` sheet from `designs_r2.xlsx` instead of the synthesized GenScript constructs. Anchoring to GenScript plasmid FASTAs fixed all 17 (while confirming 25/25 non-NAT miniproteins already matched 100%).
2. **24 previously-NULL sequences recovered to 100% (150/150):**
   * 12 GenScript `CDA2D-D*` sequences recovered from SharePoint Scala order sheet and mathematically verified to `0.0002 kDa` max MW discrepancy across all 31 constructs.
   * 8 missing `NAT-SF-38/39/40/48A/48B/48C/82/83` sequences recovered from GenScript plasmid FASTAs and `design` — **confirmed 8/8 residue-for-residue** by Michal Slutzki (`Re: missing sequence data for Tm Model`, Dec 27, 2026).
   * 4 Technion VHH controls mapped to canonical library clones.
   * All 40 binder fixes/inserts were patched back into `ibi_poc.db` with backup and verified (`PRAGMA integrity_check = ok`, 0 FK violations, 150/150 sequence resolution).
3. **Oct 2026 (`ag-thermo` v1) vs. Dec 2026 (`ibi_poc.db` / SharePoint workbook) label updates:** 35 of 67 matched Lab VHHs had updated \(T_m\) values in the current workbook (e.g., clones re-tested above 64 °C: `CDA01A01-S` 64→69 °C, `CHS03B01` 53→61 °C, `TRH1801-S` 52→59 °C; `TRH` old-vs-new rank correlation \(\rho = 0.635\)).
4. **Cross-assay offsets on identical VHH bridge controls:** `CDA02D01-S` (62.0 °C Lab / 65.8 °C Technion / 68.7 °C GenScript), `TRH-BT-01E` (55.0 °C Lab / 63.1 °C Technion), `HSP70-BT-01D` (55.0 °C Lab / 85.1 °C Technion, onset 61.5 °C). Models must rank strictly within `(modality, assay, target)`.

---

## 2. Why `v1` Collapsed & What Actually Worked

### Failure modes discovered
* **`v1` legacy `PCA(16)` pairwise ranker collapsed on the unified updated benchmark (`LOTO = -0.008` on `esmc_600m`):** Unsupervised PCA(16) on mixed modalities spends its top components on Ig-fold vs. synthetic-bundle separation and target clustering, making it sign-fragile on cold targets. Replacing PCA with **direct L2-regularized pairwise ranking (`pca_k=None`, `C=0.01`)** stabilized mean-pooled ESM-C (`+0.214–0.247` LOTO, decisively beating `esm2_650m` at `+0.063`), but mean-pooling still washed out single-site mutations and 3D packing defects.
* **External pretrained \(T_m\)/\(\Delta G\) predictors failed zero-shot:**
  * `TmProt` (`esm2_lora`): `-0.091` overall (`-0.038` NB, `-0.200` MP).
  * `SaProtΔG` (3-ckpt augmented LoRA ensemble on uniform ESMFold monomers): `+0.017` overall (`+0.028` NB, `-0.005` MP).
  * `NanoMelt` (VHH-only): `+0.225` on VHHs (`+0.251` Lab77, `+0.077` `CDA2D`), cannot run on miniproteins.
* **Learned in-house NNLS meta-weights underperformed 0-parameter equal weights (`+0.270` vs. `+0.359` LOTO):** When holding out `NAT` (`n=26`), only 12 clean miniproteins remain, so fitting even 7 weights adds pure estimation variance.

### Breakthrough signals (all 0 in-house parameters)

| Signal Family | Best Feature | Overall FZ \(\rho\) | Nanobodies (`Lab77` / `CDA2D`) | Miniproteins (`NAT`) | Why It Works |
| --- | --- | ---: | ---: | ---: | --- |
| **`ESM-C 600M` Masked-Marginal PLL** | `+wt_top3_frac` / `+pll_p10` / `+wt_top1_frac` | **`+0.298`** (\(p=0.001\)) | **`+0.388`** (`+0.477` / `+0.308`) | **`+0.344`** (**`+0.511`**) | Exact per-position \(\log P(x_i \mid x_{-i})\) captures weakest-link frustrated residues and point mutations that mean-pooling buries. `600M` beats `300M` everywhere. |
| **VHH Framework vs. CDR Split** | `+esmc600m_pll_fr_mean` (`FR1–4` only) | — | **`+0.351`** (\(p=0.003\)) | — | **`CDR1–3` PLL is noise (`+0.032`) and `CDR3` is strongly anti-correlated (`-0.134`, `-0.783` on `CDA2D`)**. Isolating `FR1–4` removes target-binding loop confounders. |
| **Uniform `ESMFold_v1` Confidence** | `+ef2_plddt_mean` | `+0.051` | `-0.065` (`-0.322` `CDA2D`) | **`+0.287`** (**`+0.433`**) | Modality-specific: measures synthetic foldability on de novo miniproteins (on VHHs it tracks CDR3 flexibility). |
| **Uniform `Rosetta FastRelax` (`ref2015`)** | `-rama_prepro/res`, `-reu/res`, `-hbond/res` | `+0.177` (`hbond`) | **`+0.233`** (`Lab77 +0.302`) | **`+0.311`** (**`+0.414`** / **`+0.393`**) | Refolding all 146 monomers under ONE protocol eliminated cross-source energy confounders. |
| **Uniform `ThermoMPNN` SSM Headroom** | `+tmpnn_site_best_p10` | **`+0.199`** (\(p=0.029\)) | `+0.209` (`+0.201` / **`+0.252`**) | `+0.178` (`+0.249`) | Weakest-10% site stabilization headroom generalizes across both modalities and mutants. |
| **Public `MegaScale ΔG` (1,239 domains)** | `RidgeCV` on `esmc_300m` | **`+0.211`** (\(p=0.034\)) | `+0.283` (`Lab77 +0.332`) | `+0.053` (`NAT +0.308`) | Single-domain folding physics transfers zero-shot better than multi-lab `Public-VHH (759)` (`+0.077`). |

---

## 3. Benchmark Results (`v0` → `v1` → `v2` Research & Live CLI)

### Research LOTO / Zero-Shot Comparison (Clean-Exact `n = 137`)

| Model | Params Fit on In-House | Clean-Exact LOTO FZ \(\rho\) [95% CI] | \(p_{\text{perm}}\) | NB FZ (`Lab77` / `CDA2D`) | MP FZ (`NAT`) | All-150 FZ \(\rho\) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| `v0`: `TmProt` (`esm2_lora`) | 0 | `-0.091` `[-0.45, +0.21]` | `0.799` | `-0.038` (`-0.086` / `+0.235`) | `-0.200` (`+0.109`) | `+0.044` |
| `v0`: `NanoMelt` (VHH-only) | 0 | `+0.225` `[-0.20, +0.50]` | `0.041` | `+0.225` (`+0.251` / `+0.077`) | *N/A* | `+0.286` |
| `v1`: `esm2_650m` Direct L2 Mean-Pool | 1,280 | `+0.063` `[-0.21, +0.38]` | `0.306` | `+0.116` (`+0.133` / `+0.021`) | `-0.048` (`-0.237`) | `+0.054` |
| `v1`: `esmc_600m` Direct L2 Mean-Pool | 1,152 | `+0.214` `[-0.08, +0.51]` | `0.023` | `+0.249` (`+0.217` / `+0.420`) | `+0.136` (`+0.095`) | `+0.313` |
| `v1`: `esmc_300m` Direct L2 + MegaScale | 961 | `+0.247` `[+0.02, +0.55]` | `0.012` | `+0.310` (`+0.330` / `+0.189`) | `+0.110` (`+0.201`) | `+0.229` |
| **`v2-ZS-SeqOnly` (research)** | **0** | **`+0.347`** `[+0.05, +0.62]` | **`0.0010`** | **`+0.353`** (`+0.362` / `+0.301`) | `+0.333` (`+0.402`) | **`+0.418`** |
| **`v2-ZS-3D+PLL` (research)** | **0** | **`+0.359`** `[+0.07, +0.64]` | **`0.0015`** | `+0.349` (`+0.375` / `+0.189`) | **`+0.380`** (**`+0.496`**) | `+0.379` |

### Live End-to-End CLI Verification (`scripts/score_tm_v2.py` directly on `ibi_poc.db`)

| CLI Mode | Runtime (146 uniq) | Clean-Exact (`n=137`) FZ \(\rho\) [95% CI] | \(p_{\text{perm}}\) | NB FZ (`Lab77` / `CDA2D`) | MP FZ (`NAT`) | All-150 FZ \(\rho\) [95% CI] | All-150 `P@20` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`--mode seq`** | **76.3s** (~0.5s/seq) | **`+0.310`** `[+0.013, +0.621]` | `0.0020` | **`+0.318`** (`+0.331` / **`+0.245`**) | `+0.294` (`+0.329`) | **`+0.406`** `[+0.170, +0.657]` (`p=0.0005`) | **`0.41`** |
| **`--mode full`** | **303.1s** (~2.1s/seq) | **`+0.341`** `[+0.048, +0.632]` | `0.0020` | `+0.312` (`+0.340` / `+0.147`) | **`+0.398`** (**`+0.502`**) | **`+0.373`** `[+0.136, +0.616]` (`p=0.0005`) | `0.31` |

**Per-Target Clean-Exact CLI Breakdown (`n = 137`):**

| Group | \(n\) | `--mode seq` \(\rho\) | `--mode full` \(\rho\) |
| --- | ---: | ---: | ---: |
| Miniprotein / Technion / `NAT` | 26 | `+0.329` | **`+0.502`** (`+0.535` All-29) |
| Miniprotein / Technion / `HSP-BT` | 7 | `+0.357` | **`+0.429`** |
| Miniprotein / Technion / `HSP-SF` | 5 | `+0.000` | `-0.300` |
| Nanobody / Lab / `HSP-BT` | 12 | **`+0.721`** | **`+0.725`** |
| Nanobody / Lab / `TRH` | 12 | **`+0.486`** | **`+0.546`** |
| Nanobody / Lab / `CDA` | 20 | **`+0.299`** | `+0.244` |
| Nanobody / GenScript / `CDA2D-D*` | 12 | **`+0.245`** | `+0.147` |
| Nanobody / Lab / `CHS` | 8 | `+0.060` | `+0.060` |
| Nanobody / Lab / `TRH-BT` | 10 | `+0.073` | `-0.031` |
| Nanobody / Lab / `CDA-SF` | 6 | `-0.213` | `+0.091` |

*(Honest caveat: while 0 numeric weights were fit to in-house \(T_m\), modality routing — e.g. excluding `ESMFold pLDDT` and `CDR3 PLL` from VHHs and excluding `SaProtΔG` — was selected after inspecting the zero-shot feature diagnostics. Prospective blind validation on the next wet-lab batch remains the true test.)*

### Figures

![v1 to v2 LOTO Jump](tm_v2_before_after_loto.png)

![CLI Scorer Performance & Tier Enrichment](tm_v2_cli_performance.png)

![v2 Per-Group LOTO Scatter](tm_v2_best_loto_per_group.png)

---

## 4. Exact Model Formulas & CLI Usage

* **`--mode seq` (`v2-ZS-SeqOnly`):** Equal-weight standardized average of reference-normalized features:
  * **Nanobody:** `[+esmc600m_pll_fr_mean, +esmc600m_pll_p10, +esmc600m_wt_top3_frac, +megascale_dg_esmc_300m, +nanomelt_tm]`
  * **Miniprotein:** `[+esmc600m_wt_top1_frac, +esmc600m_margin_mean, +esmc600m_pll_p10]`
* **`--mode full` (`v2-ZS-3D+PLL`):** Equal-weight standardized average of:
  * **Nanobody:** `[+esmc600m_pll_fr_mean, +esmc600m_pll_p10, +esmc600m_wt_top3_frac, +tmpnn_site_best_p10, -rosetta_hbond_per_res, +megascale_dg_esmc_300m]`
  * **Miniprotein:** `[+esmc600m_wt_top1_frac, +esmc600m_margin_mean, +esmc600m_pll_p10, +ef2_plddt_mean, -rosetta_reu_per_res, -rosetta_rama_prepro_per_res, +tmpnn_site_best_p10]`

```bash
# Fast sequence-only screening (VHHs & large libraries, ~0.5s/seq on GPU)
python scripts/score_tm_v2.py -i candidates.fasta -o scored_seq.csv --mode seq --device cuda:0

# Full 3D + PLL scoring (De Novo Miniprotein finalist triage, ~2.1s/seq with pre-folded PDBs)
python scripts/score_tm_v2.py -i candidates.csv -o scored_full.csv --mode full \
  --pdb-dir /path/to/monomer_pdbs --device cuda:0 --rosetta-workers 12
```

---

## 5. Roadmap to Move Beyond an In-Campaign Ranker

1. **Zero new wet-lab data (computational upside, especially for VHHs & mutational series):**
   * Pretrain an `ESM-C 600M` pairwise / residue-attention LoRA on the full **216,919-row MegaScale `ddG_ML` training split** (239 domains) + 759 `public_nb_tm` VHHs.
   * Add an **antibody-native language model PLL** (`AbLang2` / `AntiBERTy` / `IgLM`) for VHHs to better separate camelid framework stability from CDR loop diversity.
2. **To unlock calibrated absolute \(T_m\) (°C) or \(\rho > 0.65\) across campaigns (data bottleneck):**
   * Collect **~300–500 measurements on ONE standardized assay protocol** (e.g., all Technion nanoDSF or all GenScript DSF, eliminating cross-assay offsets and workbook repeat noise) spanning both diverse scaffolds and within-scaffold mutational series (like `CDA2D-D*` across 5–10 parents).
