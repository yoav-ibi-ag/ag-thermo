"""Standalone CLI scorer for IBI-Ag Thermostability Ranker v2 (Nanobodies + De Novo Miniproteins).

Two modes (both 0-parameter modality-aware physics/PLL composites validated on clean-exact n=137):
  --mode seq   (default, ~0.3s/seq on GPU): v2-ZS-SeqOnly (LOTO +0.347 / All-150 +0.418)
               Uses ESM-C 600M masked-marginal PLL (with VHH IMGT FR1-4 split) +
               ESM-C 300M MegaScale dG prior (+ NanoMelt for VHHs unless --no-nanomelt).
  --mode full  (~2.5s/seq on GPU + CPU):    v2-ZS-3D+PLL  (LOTO +0.359; Miniproteins +0.380, NAT +0.496)
               Adds uniform facebook/esmfold_v1 monomer folding (pLDDT), ThermoMPNN SSM
               stabilization headroom, and Rosetta FastRelax (ref2015) monomer physics.

Usage:
  # Fast sequence-only screening (1,000+ candidates)
  python scripts/score_tm_v2.py \\
      -i candidates.fasta -o scored_seq.csv --mode seq

  # Full 3D + PLL scoring (top 50-100 pre-synthesis triage)
  python scripts/score_tm_v2.py \\
      -i candidates.csv -o scored_full.csv --mode full \\
      --pdb-dir /path/to/monomer_pdbs --rosetta-workers 12
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

os.environ.setdefault("HF_HUB_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[1]
BUNDLE_PATH = ROOT / "data/tm_predictor/v2/tm_v2_reference_bundle.joblib"
NANOMELT_BIN = "/home/yoava/miniconda3/envs/nanomelt/bin/nanomelt"
ESMFOLD2_PY = "/home/yoava/miniconda3/envs/esmfold2/bin/python"
ROSE_BIN = "/home/yoava/software/rosetta/source/bin/rosetta_scripts.default.linuxgccrelease"
ROSE_XML = ROOT / "scripts/relax_score_monomer.xml"

def strip_tags(seq: str, modality: str | None = None) -> str:
    """Strip standard N/C-terminal His/Myc/HA/GS affinity tags to core protein sequence."""
    s = re.sub(r"[^A-Za-z]", "", str(seq).strip().upper())
    if not s:
        return ""
    s = re.sub(r"^M?H{6,}(GS|SG|SSG|GSS|ENLYFQG|SSGLVPRGSHM?)?", "", s)
    s = re.sub(r"(AAAEQKLISEEDLNGAA|AAAYPYDVPDYGSHHHHHH|AAAHHHHHHGAAEQKLISEEDLNGAA|EQKLISEEDL|YPYDVPDYA)+$", "", s)
    s = re.sub(r"(AAA|GS|SG|LE|G|GG|GSS|GGS|KLAAALE)?H{6,}(GAAEQKLISEEDLNGAA|EQKLISEEDL)?$", "", s)
    if modality == "Nanobody" or (modality is None and detect_modality(s) == "Nanobody"):
        m = re.search(r"(WG[QK]GT[QK]VTVSS)", s)
        if m and len(s) - m.end() <= 35:
            tail = s[m.end() :]
            if any(tok in tail for tok in ("HHHH", "EQKLI", "YPYDV", "GS", "AAA", "EPKT", "GG")):
                s = s[: m.end()]
        if s.startswith("M") and len(s) > 100 and s[1:5] in (
            "QVQL", "EVQL", "DVQL", "QLQL", "QLHL", "QVKL", "ELQL", "QVHL", "QVLL", "DLQL", "ELLL", "QVLI", "AVQL"
        ):
            s = s[1:]
    return s


def detect_modality(seq: str) -> str:
    """Heuristic VHH vs. Miniprotein detector (overridable via --modality or CSV column)."""
    s = seq.upper()
    has_vhh_j = bool(re.search(r"WG.GT.{0,4}TVSS", s))
    has_vhh_n = s.startswith(("QVQL", "EVQL", "DVQL", "AVQL", "QLQL"))
    if len(s) >= 105 and (has_vhh_j or has_vhh_n):
        return "Nanobody"
    return "Miniprotein"


def locate_vhh_fr_indices(seq: str) -> list[int]:
    """Locate VHH IMGT framework (FR1-4) residue indices (0..L-1), excluding CDR1-3 loops.
    Uses conserved VHH landmarks (Cys~22, Trp~36, Cys~95, WG.GT~L-11) — zero external dependencies!
    """
    s = seq.upper()
    L = len(s)
    c1 = s.find("C", 15, min(30, L))
    w1 = s.find("W", max(c1 + 8, 28), min(48, L)) if c1 >= 0 else -1
    c2 = s.rfind("C", max(65, L - 42), max(66, L - 8))
    w2 = s.rfind("WG", max(75, L - 22))
    if c1 > 0 and w1 > c1 and c2 > w1 and w2 > c2:
        fr = []
        for i in range(L):
            is_cdr1 = (c1 + 4) <= i < w1
            is_cdr2 = (w1 + 14) <= i < (w1 + 24)
            is_cdr3 = (c2 + 3) <= i < w2
            if not (is_cdr1 or is_cdr2 or is_cdr3):
                fr.append(i)
        if len(fr) >= 50:
            return fr
    return list(range(L))


def read_input_table(path: Path, modality_arg: str, keep_tags: bool) -> pd.DataFrame:
    suf = path.suffix.lower()
    rows = []
    if suf in (".fa", ".fasta", ".faa"):
        cur_name, buf = None, []
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_name is not None:
                    rows.append({"name": cur_name, "seq_input": "".join(buf)})
                cur_name = line[1:].split()[0]
                buf = []
            else:
                buf.append(line)
        if cur_name is not None:
            rows.append({"name": cur_name, "seq_input": "".join(buf)})
        df = pd.DataFrame(rows)
    else:
        df_raw = pd.read_csv(path)
        cols_l = {c.lower(): c for c in df_raw.columns}
        name_col = next((cols_l[k] for k in ("name", "binder_name", "id", "nb_name", "seq_id") if k in cols_l), None)
        seq_col = next((cols_l[k] for k in ("seq_core", "sequence", "seq", "aa_seq", "vhh_seq") if k in cols_l), None)
        if seq_col is None:
            raise ValueError(f"Could not find sequence column in {list(df_raw.columns)}")
        df = pd.DataFrame({
            "name": df_raw[name_col].astype(str) if name_col else [f"cand_{i+1}" for i in range(len(df_raw))],
            "seq_input": df_raw[seq_col].astype(str),
        })
        if "modality" in cols_l:
            df["modality"] = df_raw[cols_l["modality"]].astype(str)

    if modality_arg != "auto":
        canon = "Nanobody" if modality_arg.lower().startswith("nano") else "Miniprotein"
        df["modality"] = canon
    elif "modality" not in df.columns:
        df["modality"] = df["seq_input"].map(lambda s: detect_modality(re.sub(r"[^A-Za-z]", "", s.strip().upper())))
    else:
        df["modality"] = df["modality"].map(
            lambda x: "Nanobody" if str(x).lower().startswith(("nano", "vhh", "nb")) else "Miniprotein"
        )

    df["seq_core"] = [
        re.sub(r"[^A-Za-z]", "", str(s).strip().upper()) if keep_tags else strip_tags(str(s), str(m))
        for s, m in zip(df["seq_input"], df["modality"])
    ]
    df["seq_len"] = df["seq_core"].str.len()
    df["seq_sha256"] = df["seq_core"].map(lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest())
    return df


# ---------------------------------------------------------------------------
# Sequence Features: ESM-C 600M Masked-Marginal PLL + ESM-C 300M MegaScale Prior + NanoMelt
# ---------------------------------------------------------------------------
def compute_esmc600_pll(uniq: pd.DataFrame, device: torch.device, batch_size: int = 64) -> pd.DataFrame:
    from esm.tokenization import get_esmc_model_tokenizers
    from transformers import AutoModelForMaskedLM

    t0 = time.perf_counter()
    tok = get_esmc_model_tokenizers()
    cls_id, eos_id, mask_id = tok.cls_token_id, tok.eos_token_id, tok.mask_token_id
    aa_vocab = list("ACDEFGHIKLMNPQRSTVWY")
    aa_ids = torch.tensor([tok.convert_tokens_to_ids(a) for a in aa_vocab], dtype=torch.long, device=device)

    print(f"[ESM-C 600M PLL] Scoring {len(uniq)} unique sequences on {device}...", flush=True)
    model = AutoModelForMaskedLM.from_pretrained(
        "biohub/ESMC-600M", dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to(device).eval()

    rows = []
    with torch.inference_mode():
        for idx, r in enumerate(uniq.itertuples(index=False), start=1):
            seq = str(r.seq_core)
            L = len(seq)
            seq_ids = tok.encode(seq, add_special_tokens=False)
            full_ids = torch.tensor([cls_id] + seq_ids + [eos_id], dtype=torch.long, device=device)

            pos_ll = np.zeros(L, dtype=np.float64)
            pos_rank = np.zeros(L, dtype=np.float64)
            pos_margin = np.zeros(L, dtype=np.float64)

            for start in range(0, L, batch_size):
                end = min(L, start + batch_size)
                B = end - start
                batch_ids = full_ids.unsqueeze(0).repeat(B, 1)
                pos_range = torch.arange(start, end, device=device)
                batch_ids[torch.arange(B, device=device), pos_range + 1] = mask_id

                logits = model(input_ids=batch_ids).logits
                masked_logits = logits[torch.arange(B, device=device), pos_range + 1]
                aa_logits = masked_logits[:, aa_ids].float()
                log_probs = F.log_softmax(aa_logits, dim=-1)

                for bi, pi in enumerate(range(start, end)):
                    aa = seq[pi]
                    a_idx = aa_vocab.index(aa) if aa in aa_vocab else -1
                    lp = log_probs[bi]
                    if a_idx >= 0:
                        wt_lp = float(lp[a_idx].item())
                        rank = int((lp > lp[a_idx]).sum().item()) + 1
                        other = torch.cat([lp[:a_idx], lp[a_idx + 1 :]])
                        margin = wt_lp - float(other.max().item())
                    else:
                        wt_lp, rank, margin = float(lp.mean().item()), 10, 0.0
                    pos_ll[pi], pos_rank[pi], pos_margin[pi] = wt_lp, float(rank), margin

            fr_idx = locate_vhh_fr_indices(seq) if r.modality == "Nanobody" else []
            rows.append({
                "seq_sha256": str(r.seq_sha256),
                "esmc600m_pll_mean": float(pos_ll.mean()),
                "esmc600m_pll_p10": float(np.percentile(pos_ll, 10)),
                "esmc600m_wt_top1_frac": float((pos_rank == 1).mean()),
                "esmc600m_wt_top3_frac": float((pos_rank <= 3).mean()),
                "esmc600m_margin_mean": float(pos_margin.mean()),
                "esmc600m_pll_fr_mean": float(pos_ll[fr_idx].mean()) if fr_idx else np.nan,
            })
            if idx % 25 == 0 or idx == len(uniq):
                print(f"  [ESM-C 600M PLL] {idx}/{len(uniq)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    del model
    torch.cuda.empty_cache()
    return pd.DataFrame(rows)


def compute_megascale_prior_esmc300(
    uniq: pd.DataFrame, ms_art: dict[str, Any], device: torch.device
) -> pd.DataFrame:
    from esm.tokenization import get_esmc_model_tokenizers
    from transformers import AutoModelForMaskedLM

    t0 = time.perf_counter()
    tok = get_esmc_model_tokenizers()
    cls_id, eos_id, pad_id = tok.cls_token_id, tok.eos_token_id, tok.pad_token_id
    model = AutoModelForMaskedLM.from_pretrained(
        "biohub/ESMC-300M", dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to(device).eval()

    seqs = uniq["seq_core"].tolist()
    embs = []
    with torch.inference_mode():
        for start in range(0, len(seqs), 32):
            chunk = seqs[start : start + 32]
            enc = [[cls_id] + tok.encode(s, add_special_tokens=False) + [eos_id] for s in chunk]
            ml = max(len(x) for x in enc)
            ids = torch.full((len(enc), ml), pad_id, dtype=torch.long, device=device)
            mask = torch.zeros((len(enc), ml), dtype=torch.long, device=device)
            for bi, row in enumerate(enc):
                ids[bi, : len(row)] = torch.tensor(row, dtype=torch.long, device=device)
                mask[bi, : len(row)] = 1
            out = model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
            last = out.hidden_states[-1].float()
            for bi, s in enumerate(chunk):
                embs.append(last[bi, 1 : 1 + len(s)].mean(dim=0).cpu().numpy())

    del model
    torch.cuda.empty_cache()
    X = np.stack(embs, axis=0)
    preds = ms_art["reg"].predict(ms_art["scaler"].transform(X)).astype(float)
    print(f"[ESM-C 300M MegaScale Prior] Scored {len(uniq)} seqs ({time.perf_counter()-t0:.1f}s)", flush=True)
    return pd.DataFrame({"seq_sha256": uniq["seq_sha256"].tolist(), "megascale_dg_esmc_300m": preds})


def compute_nanomelt_vhhs(uniq: pd.DataFrame, gpu_id: str) -> pd.DataFrame:
    vhhs = uniq[uniq["modality"] == "Nanobody"]
    if len(vhhs) == 0 or not Path(NANOMELT_BIN).exists():
        return pd.DataFrame({"seq_sha256": uniq["seq_sha256"].tolist(), "nanomelt_tm": np.nan})

    with tempfile.TemporaryDirectory() as td:
        fa = Path(td) / "vhh.fasta"
        out_csv = Path(td) / "nm.csv"
        fa.write_text("".join(f">{r.seq_sha256}\n{r.seq_core}\n" for r in vhhs.itertuples(index=False)))
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_id
        env["PATH"] = f"/home/yoava/miniconda3/envs/nanomelt/bin:{env.get('PATH', '')}"
        cmd = [NANOMELT_BIN, "predict", "-i", str(fa), "-o", str(out_csv), "-align", "-ncpu", "4"]
        print(f"[NanoMelt] Scoring {len(vhhs)} VHHs...", flush=True)
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if res.returncode != 0 or not out_csv.exists():
            print(f"  [NanoMelt warning] Failed (rc={res.returncode}); skipping NanoMelt term.", flush=True)
            return pd.DataFrame({"seq_sha256": uniq["seq_sha256"].tolist(), "nanomelt_tm": np.nan})
        df_nm = pd.read_csv(out_csv)
        id_col = [c for c in df_nm.columns if c.lower() in ("id", "name")][0]
        tm_col = [c for c in df_nm.columns if "tm" in c.lower()][0]
        sub = df_nm[[id_col, tm_col]].rename(columns={id_col: "seq_sha256", tm_col: "nanomelt_tm"})
        sub["nanomelt_tm"] = pd.to_numeric(sub["nanomelt_tm"], errors="coerce")
        return uniq[["seq_sha256"]].merge(sub.drop_duplicates("seq_sha256"), on="seq_sha256", how="left")


# ---------------------------------------------------------------------------
# Full 3D Mode: Uniform ESMFold_v1 + ThermoMPNN (in esmfold2 env) + Parallel Rosetta
# ---------------------------------------------------------------------------
_HELPER_3D_CODE = r'''
import sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch

in_csv, struct_dir, out_csv = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
struct_dir.mkdir(parents=True, exist_ok=True)
uniq = pd.read_csv(in_csv)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def read_bfactor_plddt(pdb_path: Path) -> float:
    vals = []
    for line in pdb_path.read_text().splitlines():
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            try:
                vals.append(float(line[60:66]))
            except ValueError:
                pass
    if not vals:
        return float("nan")
    arr = np.asarray(vals, dtype=float)
    if np.nanmax(arr) <= 1.5:
        arr = arr * 100.0
    return float(np.mean(arr))

# 1. Check which PDBs already exist vs need folding
ef_rows = []
need_fold = []
for r in uniq.itertuples(index=False):
    h = str(r.seq_sha256)
    p = Path(str(r.pdb_path)) if (hasattr(r, "pdb_path") and pd.notna(r.pdb_path) and str(r.pdb_path)) else (struct_dir / f"{h}.pdb")
    if p.exists():
        ef_rows.append({"seq_sha256": h, "pdb_resolved": str(p), "ef2_plddt_mean": read_bfactor_plddt(p)})
    else:
        need_fold.append(r)

if need_fold:
    snaps = sorted(Path.home().glob(".cache/huggingface/hub/models--facebook--esmfold_v1/snapshots/*"))
    if not snaps:
        raise RuntimeError(
            f"{len(need_fold)} structure(s) missing and local facebook/esmfold_v1 cache not found. "
            "Pass --pdb-dir pointing to folded monomer PDBs or run --mode seq."
        )
    from transformers import AutoTokenizer, EsmForProteinFolding
    tok = AutoTokenizer.from_pretrained(str(snaps[0]), local_files_only=True)
    model = EsmForProteinFolding.from_pretrained(str(snaps[0]), local_files_only=True)
    model.esm = model.esm.half()
    model = model.to(device).eval()
    t0 = time.perf_counter()
    with torch.inference_mode():
        for i, r in enumerate(need_fold, start=1):
            h, seq = str(r.seq_sha256), str(r.seq_core)
            pdb_path = struct_dir / f"{h}.pdb"
            inp = {k: v.to(device) for k, v in tok([seq], return_tensors="pt", add_special_tokens=False).items()}
            out = model(**inp)
            pdb_path.write_text(model.output_to_pdb(out)[0])
            plddt = out["plddt"][0, :, 1].detach().float().cpu().numpy()
            if np.nanmax(plddt) <= 1.5:
                plddt = plddt * 100.0
            ef_rows.append({"seq_sha256": h, "pdb_resolved": str(pdb_path), "ef2_plddt_mean": float(np.mean(plddt))})
            if i % 10 == 0 or i == len(need_fold):
                print(f"  [ESMFold_v1] {i}/{len(need_fold)} folded ({time.perf_counter()-t0:.1f}s)", flush=True)
    del model
    torch.cuda.empty_cache()
else:
    print(f"  [3D Structures] Loaded {len(ef_rows)}/{len(uniq)} existing PDBs (pLDDT from CA B-factor)", flush=True)

df_ef = pd.DataFrame(ef_rows)
pdb_map = dict(zip(df_ef["seq_sha256"], df_ef["pdb_resolved"]))

# 2. ThermoMPNN SSM
from omegaconf import OmegaConf
tmpnn_dir = Path("/home/yoava/software/ThermoMPNN")
sys.path.insert(0, str(tmpnn_dir / "analysis"))
sys.path.insert(0, str(tmpnn_dir))
from protein_mpnn_utils import alt_parse_PDB
from datasets import Mutation
from thermompnn_benchmarking import get_trained_model, ALPHABET
from SSM import get_ssm_mutations

cfg = OmegaConf.merge(OmegaConf.load(tmpnn_dir / "local.yaml"), OmegaConf.create({
    "training": {"num_workers": 4, "learn_rate": 0.001, "epochs": 100, "lr_schedule": True},
    "model": {"hidden_dims": [64, 32], "subtract_mut": True, "num_final_layers": 2,
              "freeze_weights": True, "load_pretrained": True, "lightattn": True, "lr_schedule": True},
}))
cfg.platform.thermompnn_dir = str(tmpnn_dir)
tm_model = get_trained_model(str(tmpnn_dir / "models/thermoMPNN_default.pt"), config=cfg, override_custom=True).eval().to(device)

tm_rows = []
t1 = time.perf_counter()
for i, r in enumerate(uniq.itertuples(index=False), start=1):
    h = str(r.seq_sha256)
    mut_pdb = alt_parse_PDB(pdb_map[h], "A")
    muts = []
    for m in get_ssm_mutations(mut_pdb[0]):
        if m is None:
            muts.append(None); continue
        m = m.strip(); wt, pos, mt = str(m[0]), int(str(m[1:-1])), str(m[-1])
        muts.append(Mutation(position=pos, wildtype=wt, mutation=mt, ddG=None, pdb=mut_pdb[0]["name"])
                    if (wt in ALPHABET and mt in ALPHABET) else None)
    with torch.no_grad():
        pred, _ = tm_model(mut_pdb, muts)
    df_l = pd.DataFrame([(m.position, float(o["ddG"].cpu().item())) for m, o in zip(muts, pred) if m is not None], columns=["pos", "ddg"])
    site_best = df_l.groupby("pos")["ddg"].min()
    tm_rows.append({
        "seq_sha256": h,
        "tmpnn_site_best_p10": float(np.percentile(site_best, 10)),
        "tmpnn_ddg_mean": float(df_l["ddg"].mean()),
    })
print(f"  [ThermoMPNN] {len(uniq)}/{len(uniq)} done ({time.perf_counter()-t1:.1f}s)", flush=True)
df_ef.merge(pd.DataFrame(tm_rows), on="seq_sha256", how="left").to_csv(out_csv, index=False)
'''

SCORE_RE = re.compile(r"Weighted score of total_score\s+(-?\d+\.\d+)")


def _rosetta_one(args: tuple[str, int, str]) -> dict[str, Any]:
    h, seq_len, pdb_str = args
    with tempfile.TemporaryDirectory() as td:
        cmd = [
            ROSE_BIN, "-parser:protocol", str(ROSE_XML), "-s", pdb_str,
            "-out:path:all", td, "-nstruct", "1", "-relax:default_repeats", "1",
            "-ignore_unrecognized_res", "-overwrite",
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        except subprocess.TimeoutExpired:
            return {"seq_sha256": h}
        m = SCORE_RE.search(res.stdout)
        total = float(m.group(1)) if m else np.nan
        rec: dict[str, Any] = {
            "seq_sha256": h,
            "rosetta_reu_per_res": (total / seq_len) if np.isfinite(total) else np.nan,
        }
        rpdbs = list(Path(td).glob("*.pdb"))
        if rpdbs:
            hdr = None
            for line in rpdbs[0].read_text().splitlines():
                if line.startswith("label "):
                    hdr = line.split()
                elif line.startswith("pose ") and hdr is not None:
                    kv = dict(zip(hdr[1:], [float(x) for x in line.split()[1:]]))
                    rec["rosetta_rama_prepro_per_res"] = kv.get("rama_prepro", np.nan) / seq_len
                    rec["rosetta_hbond_per_res"] = (
                        kv.get("hbond_sr_bb", 0.0) + kv.get("hbond_lr_bb", 0.0) + kv.get("hbond_sc", 0.0)
                    ) / seq_len
                    break
        return rec


def compute_3d_features(
    uniq: pd.DataFrame,
    df_full: pd.DataFrame,
    gpu_id: str,
    rosetta_workers: int,
    structures_dir: Path | None,
    pdb_dir: Path | None,
) -> pd.DataFrame:
    tmp_ctx = tempfile.TemporaryDirectory() if structures_dir is None else None
    sdir = Path(tmp_ctx.name) if tmp_ctx is not None else structures_dir
    sdir.mkdir(parents=True, exist_ok=True)
    # Match pre-existing PDBs in --pdb-dir by <name>.pdb or <seq_sha256>.pdb (tolerant to start Met)
    name_map = df_full.groupby("seq_sha256")["name"].first().to_dict()
    pdb_paths = []
    for r in uniq.itertuples(index=False):
        h = str(r.seq_sha256)
        seq = str(r.seq_core)
        found = ""
        if pdb_dir is not None and pdb_dir.is_dir():
            cands = [pdb_dir / f"{name_map.get(h, '')}.pdb", pdb_dir / f"{h}.pdb"]
            for alt in (f"M{seq}", seq.lstrip("M"), f"S{seq}", seq[:-1]):
                cands.append(pdb_dir / f"{hashlib.sha256(alt.encode('utf-8')).hexdigest()}.pdb")
            for cand in cands:
                if cand.is_file():
                    found = str(cand)
                    break
        pdb_paths.append(found)
    uniq_3d = uniq[["seq_sha256", "seq_core", "seq_len"]].copy()
    uniq_3d["pdb_path"] = pdb_paths

    try:
        with tempfile.TemporaryDirectory() as work_td:
            in_csv = Path(work_td) / "uniq.csv"
            out_3d = Path(work_td) / "ef_tmpnn.csv"
            helper_py = Path(work_td) / "helper_3d.py"
            uniq_3d.to_csv(in_csv, index=False)
            helper_py.write_text(_HELPER_3D_CODE)

            env = os.environ.copy()
            env["HF_HUB_OFFLINE"] = "1"
            env["CUDA_VISIBLE_DEVICES"] = gpu_id
            print(f"[3D Mode] Running 3D prep + ThermoMPNN on {len(uniq)} monomers (GPU {gpu_id})...", flush=True)
            res = subprocess.run([ESMFOLD2_PY, "-u", str(helper_py), str(in_csv), str(sdir), str(out_3d)], env=env)
            if res.returncode != 0:
                raise RuntimeError(f"3D helper failed with exit code {res.returncode}")
            df_ef_tm = pd.read_csv(out_3d)

        pdb_resolved = dict(zip(df_ef_tm["seq_sha256"], df_ef_tm["pdb_resolved"]))
        print(f"[3D Mode] Running Rosetta FastRelax ({rosetta_workers} CPU workers) on {len(uniq)} monomers...", flush=True)
        t0 = time.perf_counter()
        jobs = [(str(r.seq_sha256), int(r.seq_len), pdb_resolved[str(r.seq_sha256)]) for r in uniq.itertuples(index=False)]
        r_rows = []
        with ProcessPoolExecutor(max_workers=rosetta_workers) as ex:
            futs = [ex.submit(_rosetta_one, j) for j in jobs]
            for f in as_completed(futs):
                r_rows.append(f.result())
        print(f"  [Rosetta] {len(r_rows)}/{len(jobs)} done ({time.perf_counter()-t0:.1f}s)", flush=True)
        df_ef_tm = df_ef_tm.drop(columns=["pdb_resolved"], errors="ignore")
        return df_ef_tm.merge(pd.DataFrame(r_rows), on="seq_sha256", how="left")
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


# ---------------------------------------------------------------------------
# Score Aggregation using Reference Calibration Bundle
# ---------------------------------------------------------------------------
def compute_v2_scores(df: pd.DataFrame, bundle: dict[str, Any], mode: str) -> pd.DataFrame:
    ref_stats = bundle["ref_stats"][mode]
    ref_scores = bundle["ref_scores"][mode]

    scores = np.full(len(df), np.nan, dtype=float)
    pcts = np.full(len(df), np.nan, dtype=float)
    tiers = []

    for i, r in df.iterrows():
        mod = str(r["modality"])
        st_map = ref_stats[mod]
        z_vals = []
        for col, info in st_map.items():
            if col in df.columns and pd.notna(r[col]):
                val = float(r[col]) * info["sign"]
                z_vals.append((val - info["mean"]) / info["std"])
        raw_sc = float(np.mean(z_vals)) if z_vals else np.nan
        # Normalize to reference score distribution (0 = reference mean, +1 = +1 SD)
        rs = ref_scores[mod]
        ref_arr = np.asarray(rs["scores"], dtype=float)
        z_sc = (raw_sc - rs["mean"]) / rs["std"] if np.isfinite(raw_sc) else np.nan
        pct = float((ref_arr < raw_sc).mean() * 100.0) if np.isfinite(raw_sc) else np.nan
        scores[i] = z_sc
        pcts[i] = pct
        if not np.isfinite(pct):
            tiers.append("NA")
        elif pct >= 75.0:
            tiers.append("High")
        elif pct >= 35.0:
            tiers.append("Medium")
        else:
            tiers.append("Low")

    out = df.copy()
    out["tm_v2_score"] = np.round(scores, 4)
    out["percentile_in_modality"] = np.round(pcts, 1)
    out["stability_tier"] = tiers
    out = out.sort_values(["modality", "tm_v2_score"], ascending=[True, False]).reset_index(drop=True)
    out["rank_in_modality"] = out.groupby("modality").cumcount() + 1
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-i", "--input", required=True, type=Path, help="Input FASTA or CSV file")
    p.add_argument("-o", "--output", required=True, type=Path, help="Output ranked CSV path")
    p.add_argument("--mode", choices=["seq", "full"], default="seq", help="seq (fast, ~0.3s/seq) or full (3D+PLL, ~2.5s/seq)")
    p.add_argument("--modality", choices=["auto", "nanobody", "miniprotein"], default="auto")
    p.add_argument("--no-nanomelt", action="store_true", help="Skip NanoMelt in seq mode")
    p.add_argument("--keep-tags", action="store_true", help="Do not strip C-terminal His/HA purification tags")
    p.add_argument("--device", default="cuda:0", help="CUDA device (e.g., cuda:0)")
    p.add_argument("--rosetta-workers", type=int, default=12, help="CPU workers for Rosetta FastRelax in full mode")
    p.add_argument("--pdb-dir", type=Path, default=None, help="Directory of pre-folded monomer PDBs (<name>.pdb or <sha256>.pdb) for full mode")
    p.add_argument("--structures-dir", type=Path, default=None, help="Optional dir to save newly folded PDBs in full mode")
    p.add_argument("--bundle", type=Path, default=BUNDLE_PATH, help="Path to tm_v2_reference_bundle.joblib")
    args = p.parse_args()

    t_start = time.perf_counter()
    bundle = joblib.load(args.bundle)
    df = read_input_table(args.input, args.modality, args.keep_tags)
    uniq = df[["seq_sha256", "seq_core", "seq_len", "modality"]].drop_duplicates("seq_sha256").reset_index(drop=True)
    print(f"Loaded {len(df)} candidates ({len(uniq)} unique) | mode={args.mode} | modalities={df['modality'].value_counts().to_dict()}", flush=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    gpu_id = args.device.split(":")[1] if ":" in args.device else "0"

    # 1. ESM-C 600M masked-marginal PLL (always used in both seq and full modes)
    df_pll = compute_esmc600_pll(uniq, device)
    feats = uniq[["seq_sha256"]].merge(df_pll, on="seq_sha256", how="left")

    # 2. ESM-C 300M MegaScale dG prior (used for Nanobodies in both modes)
    if (uniq["modality"] == "Nanobody").any():
        df_ms = compute_megascale_prior_esmc300(uniq, bundle["megascale_esmc300m"], device)
        feats = feats.merge(df_ms, on="seq_sha256", how="left")

    # 3. Mode-specific experts
    if args.mode == "seq" and not args.no_nanomelt and (uniq["modality"] == "Nanobody").any():
        df_nm = compute_nanomelt_vhhs(uniq, gpu_id)
        feats = feats.merge(df_nm, on="seq_sha256", how="left")
    elif args.mode == "full":
        df_3d = compute_3d_features(uniq, df, gpu_id, args.rosetta_workers, args.structures_dir, args.pdb_dir)
        feats = feats.merge(df_3d, on="seq_sha256", how="left")

    merged = df.merge(feats, on="seq_sha256", how="left")
    scored = compute_v2_scores(merged, bundle, args.mode)

    # Tidy column ordering
    lead = ["rank_in_modality", "name", "modality", "seq_len", "tm_v2_score", "percentile_in_modality", "stability_tier"]
    sub_cols = [c for c in scored.columns if c not in lead + ["seq_input", "seq_core", "seq_sha256"]]
    ordered = scored[lead + sub_cols + ["seq_core"]]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ordered.to_csv(args.output, index=False)

    print(f"\nDONE in {time.perf_counter()-t_start:.1f}s -> {args.output}")
    print(ordered[lead].to_string(index=False))


if __name__ == "__main__":
    main()
