# ag-thermo

Thermostability (\(T_m\)) ranking and analysis for **both Nanobodies (VHHs) and De Novo Miniproteins** in IBI-Ag binder design.

> **Current Production Deliverable (`v2`, Dec 2026):** `scripts/score_tm_v2.py` — a **0-parameter modality-aware physics + `ESM-C 600M` masked-marginal PLL ranker** validated across **150 experimental measurements (146 unique sequences)** spanning Nanobodies (3 assays) and De Novo Miniproteins (Technion nanoDSF).  
> **Operational scope:** Use as an **in-campaign triage / negative-selection ranker**, **not** an absolute-°C predictor.

---

## v2 Production Scorer (Recommended)

Two zero-fitting modes calibrated against the clean-exact `n = 137` in-house benchmark (`data/tm_predictor/v2/tm_v2_reference_bundle.joblib`):

* **`--mode seq` (~0.5s/seq on GPU):** `ESM-C 600M` exact masked-marginal PLL (with VHH IMGT `FR1–4` vs. `CDR1–3` split) + `ESM-C 300M` `MegaScale ΔG` Ridge prior (+ `NanoMelt` for VHHs). Best for **Nanobodies** and large initial libraries.
* **`--mode full` (~2.1s/seq with `--pdb-dir`):** Adds uniform monomer 3D physics (`pLDDT` from CA B-factor + `ThermoMPNN` SSM stabilization headroom + 12-core `Rosetta FastRelax` `ref2015`). Best for **De Novo Miniprotein** pre-synthesis finalist triage.

```bash
# Fast sequence-only screening (VHHs or 1,000+ initial candidates)
python scripts/score_tm_v2.py -i candidates.fasta -o scored_seq.csv --mode seq --device cuda:0

# Full 3D + PLL scoring (De Novo Miniprotein finalists with monomer PDBs)
python scripts/score_tm_v2.py -i candidates.csv -o scored_full.csv --mode full \
  --pdb-dir /path/to/monomer_pdbs --device cuda:0 --rosetta-workers 12
```

Accepts FASTA or CSV (`name`, `sequence`, optional `modality`), auto-strips standard N/C-terminal His/HA/Myc purification tags (`--keep-tags` to disable), auto-detects modality (`--modality` to override), and outputs ranked `tm_v2_score`, `percentile_in_modality`, `stability_tier` (`High`/`Medium`/`Low`), and every physical subscore.

### v2 End-to-End CLI Performance (Directly on Patched `ibi_poc.db`, `n = 150` / `137` Clean-Exact)

| Model / Mode | Clean-Exact (`n=137`) FZ \(\rho\) [95% CI] | \(p_{\text{perm}}\) | Nanobody (`Lab77` / `CDA2D`) | Miniprotein (`NAT`) | All-150 FZ \(\rho\) | Practical Top-50% vs. Bottom-50% \(\Delta T_m\) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `TmProt` (`esm2_lora`, external ZS) | `-0.091` `[-0.45, +0.21]` | `0.799` | `-0.038` (`-0.086` / `+0.235`) | `-0.200` (`+0.109`) | `+0.044` | — |
| `NanoMelt` (VHH-only, external ZS) | `+0.225` `[-0.20, +0.50]` | `0.041` | `+0.225` (`+0.251` / `+0.077`) | *N/A* | `+0.286` | — |
| `v1` `esmc_600m` Direct L2 (mean-pool, LOTO) | `+0.214` `[-0.08, +0.51]` | `0.023` | `+0.249` (`+0.217` / `+0.420`) | `+0.136` (`+0.095`) | `+0.313` | — |
| **`v2` CLI `--mode seq`** (76s / 146 seq) | **`+0.310`** `[+0.01, +0.62]` | **`0.0020`** | **`+0.318`** (`+0.331` / **`+0.245`**) | `+0.294` (`+0.329`) | **`+0.406`** (`P@20=0.41`) | MP: `+8.42 °C` / Lab VHH: `+0.76 °C` |
| **`v2` CLI `--mode full`** (303s / 146 seq) | **`+0.341`** `[+0.05, +0.63]` | **`0.0020`** | `+0.312` (`+0.340` / `+0.147`) | **`+0.398`** (**`+0.502`**) | **`+0.373`** (`NAT +0.535`) | **MP: `+12.95 °C`** (`p=0.032`) / Lab VHH: `+1.12 °C` |

### Key v2 Findings (see `data/tm_predictor/v2/report_v2.md` for full write-up & plots)

1. **Exact masked-marginal PLL crushes mean-pooling:** Mean-pooled embeddings average away single destabilizing residues and 1–5 point mutations. Exact `ESM-C 600M` masked-marginal PLL (`wt_top1_frac`, `wt_top3_frac`, `pll_p10`) reaches **`+0.511`** zero-shot on `NAT` miniproteins and **`+0.477`** on Lab VHHs.
2. **VHH Framework vs. CDR split is critical:** On VHHs, `FR1–4` PLL hits **`+0.351`** (\(p=0.003\)), whereas `CDR1–3` PLL is pure noise (`+0.032`) and `CDR3` PLL is anti-correlated (`-0.134`, `-0.783` on `CDA2D-D*`).
3. **Uniform 3D folding unlocks Rosetta + ESMFold + ThermoMPNN:** Refolding all 146 monomers under one uniform protocol eliminated cross-source structure confounders, yielding strong miniprotein signals (`ESMFold pLDDT +0.433`, `Rosetta rama_prepro +0.414`, `REU/res +0.393` on `NAT`) and cross-modality headroom (`ThermoMPNN site_best_p10 +0.199`, \(p=0.029\)), while `SaProtΔG` was near-zero (`+0.017`).
4. **Why `v1` `PCA(16)` was superseded:** When updated Lab workbook measurements (35/67 shifted VHHs, `TRH` old-vs-new \(\rho = 0.635\)) and de novo miniproteins were combined, unsupervised `PCA(16)` collapsed to `LOTO = -0.008`, and fitting even 7 NNLS weights on in-house data underperformed the 0-parameter equal-weight physics composites (`+0.270` vs. `+0.359`).
5. **Absolute-\(T_m\) regression still fails:** Every assay-calibrated regressor got `RMSE = 12.4–13.5 °C` vs. dummy per-(modality, assay) mean `12.06 °C`, and 3 identical bridge VHHs showed `+4` to `+30 °C` offsets across Lab / Technion / GenScript assays.

---

## Legacy v1 Work (Oct 2026 — 77 Lab VHHs Only)

The original v1 artifacts (`scripts/tm_rank_score.py`, `data/tm_predictor/rank_model/ranker.joblib`, `data/tm_predictor/report.md`, `data/tm_predictor/power/README.md`, and `data/tm_predictor/rank_bakeoff/`) are preserved for reproducibility of the initial 77-VHH study (Oct 2026 workbook snapshot: LOO \(\rho = 0.438\), 95% CI `[0.18, 0.63]`, LOTO \(\rho = 0.446\), power analysis target of ~30 binders/target across 4–6 targets on a single assay).

## Layout

```text
scripts/
  score_tm_v2.py         # CURRENT production CLI scorer (v2, VHH + Miniprotein, --mode seq / full)
  tm_rank_score.py       # legacy v1 train/score CLI (77 Lab VHHs, PCA(16))
  tm_rank_bakeoff.py     # legacy v1 representation bake-off
  tm_predict_compare.py  # legacy v1 absolute-Tm predictor comparison
  tm_power_analysis.py   # Phase-0 ceiling / power / learning-curve analysis
  tm_rank_robustness.py  # legacy v1 bootstrap CI + permutation null + LOTO
  tm_rosetta_features.py / relax_score_monomer.xml  # FastRelax monomer energy (reused by v2)
  tm_thermompnn_features.py  # ThermoMPNN site-saturation ddG
  tm_embed_inhouse_esmc.py / tm_embed_nanobert.py / 02_embed_esmc.py
data/
  tm_predictor/v2/       # v2 report, reference bundle, CLI eval metrics/CSVs, plots
  tm_predictor/          # legacy v1 metrics, reports, figures, rank_model/
  pep_patch/             # legacy v1 77-VHH labels, features, Boltz PDBs
  nanomelt_eval/         # NanoMelt zero-shot predictions on legacy 77
  public_tm/             # public experimental Tm (764 VHHs)
embeddings_esmc_600m/public_tm/  # ESM-C 600M embeddings of the public 764
embeddings_esmc_6b/              # ESM-C 6B embeddings of the legacy 77
```

## Environments

* **`score_tm_v2.py` (`--mode seq`):** Python env with `torch`, `transformers`, `esm`, `joblib`, `pandas`, `scikit-learn` (e.g. `ppi_dev/.venv` or `agsolp-esmc`), with local HF cache for `biohub/ESMC-600M` and `biohub/ESMC-300M` (`HF_HUB_OFFLINE=1` default). Optionally invokes `/home/yoava/miniconda3/envs/nanomelt/bin/nanomelt` for VHHs (skip with `--no-nanomelt`).
* **`score_tm_v2.py` (`--mode full`):** Additionally invokes `/home/yoava/miniconda3/envs/esmfold2/bin/python` (ThermoMPNN) and `/home/yoava/software/rosetta/source/bin/rosetta_scripts.default.linuxgccrelease` (`ref2015`, parallel CPU pool). Pass `--pdb-dir` with pre-folded monomer PDBs (`<name>.pdb` or `<sha256>.pdb`).
