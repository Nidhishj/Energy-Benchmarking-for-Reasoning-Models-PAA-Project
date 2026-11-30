"""E1 (remaining_work.md §3.1), first version, CPU only: does the live energy of thinking carry information about
correctness, beyond its context length? Expected: no (a dense model's step cost is content-free).

Data, both already saved:
  - live energy: E(k) checkpoints every 512 output tokens of the 120 AIME thinking-on answers (B2b_aime, two copies,
    copy 1 = trial 0 on Ada GPU 1, copy 2 = trial 1 on Ada GPU 0). Never pooled across the two GPUs.
  - content signals: Probe_signals (27 Nov), every 1,024 thinking tokens: entropy of the first forced-answer token
    (H_first), its top-1 probability (p_first), DEER confidence (geometric mean of the answer tokens' top-1
    probabilities) and whether the forced answer is right ("correct if stopped here"). H_eat is not used: it is ~0
    for Qwen3-8B (the next token after </think> is always a blank line).

Energy residual of one 512-token interval [k, k+512) of thinking at context L = prompt + k:
  r = J/token of the interval / c_GPU(L) - 1,
  where c_GPU(L) is the median J/token of all OTHER problems' intervals on the same GPU in the same 512-token L bin
  (leave-one-problem-out, so a trace never sets its own baseline). A probe at thinking position k gets the mean
  residual of the two intervals before it, [k-1024, k).

Outputs (results/tables/E1_energy_entropy.md):
  1. Size of the residuals (how much energy varies at equal L at all).
  2. Correlation, residual vs H_first / p_first / DEER (pooled, and within trace after removing each trace's mean).
  3. AUC (rank, no fitting) for (a) the trace's final correctness and (b) "correct if stopped here", from the
     energy residual vs the content signals, with 95% bootstrap intervals resampled by problem.
Limitation: content signals are measured at checkpoints (one forced answer every 1k tokens), not the per-token
entropy averaged over the interval that the full E1 plan asks for (that needs a GPU pass).

Usage: python analysis/e1_energy_entropy.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

from common import RESULTS, write_md

COPIES = {  # run dir -> (label, trial)
    "B2b_aime/20261117-000045_B2b_aime_gpu1_725358c0": ("copy 1, Ada GPU 1", 0),
    "B2b_aime/20261117-000045_B2b_aime_gpu0_4d9566a3": ("copy 2, Ada GPU 0", 1),
}
PROBES = "Probe_signals/20261127-083833_Probe_signals_gpu0_4044c1cd"
W = 512
N_BOOT = 2000
rng = np.random.default_rng(0)


def intervals() -> pd.DataFrame:
    rows = []
    for run, (gpu, _) in COPIES.items():
        for line in open(RESULTS / "runs" / run / "measurements.jsonl"):
            r = json.loads(line)
            if r["mode"] != "on" or not r.get("checkpoints"):
                continue
            ck = {c["k"]: c for c in r["checkpoints"]}
            end = r["think_end_pos"] if r["think_end_pos"] is not None else r["output_len"]
            for k in sorted(ck):
                if k < W or k % W or k + W not in ck or k + W > end:
                    continue  # thinking intervals only, on the every-512 grid
                a, b = ck[k], ck[k + W]
                rows.append({"gpu": gpu, "problem_id": r["problem_id"], "trial": r["trial"], "k": k,
                             "L": r["prompt_len"] + k, "J_tok": (b["E_mJ"] - a["E_mJ"]) / W / 1e3,
                             "ms_tok": 1e3 * (b["t_s"] - a["t_s"]) / W, "final_correct": bool(r["correct"]),
                             "capped": bool(r["hit_token_cap"])})
    df = pd.DataFrame(rows)
    df["Lbin"] = df.L // W
    # leave-one-problem-out median per (GPU, L bin)
    base = []
    for (g, lb), grp in df.groupby(["gpu", "Lbin"]):
        for idx, row in grp.iterrows():
            others = grp.J_tok[grp.problem_id != row.problem_id]
            base.append((idx, others.median() if len(others) >= 3 else np.nan))
    df["c_L"] = pd.Series(dict(base))
    df["resid"] = df.J_tok / df.c_L - 1
    return df.dropna(subset=["resid"])


def probes() -> pd.DataFrame:
    rows = [json.loads(x) for x in open(RESULTS / "runs" / PROBES / "measurements.jsonl")]
    df = pd.DataFrame(rows)
    df["deer"] = df.answer_probs.apply(lambda p: float(np.exp(np.mean(np.log(np.clip(p, 1e-12, 1))))) if p else np.nan)
    df["gpu"] = df.trial.map({t: g for g, t in COPIES.values()})
    return df[["gpu", "problem_id", "trial", "k", "H_first", "p_first", "deer", "correct", "orig_correct",
               "parse_ok"]]


def boot_auc(y, x, groups):
    """AUC of score x for label y, 95% interval from resampling problems."""
    y, x, groups = np.asarray(y), np.asarray(x), np.asarray(groups)
    if len(set(y)) < 2:
        return np.nan, np.nan, np.nan
    auc = roc_auc_score(y, x)
    ug = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ug}
    bs = []
    for _ in range(N_BOOT):
        take = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        if len(set(y[take])) == 2:
            bs.append(roc_auc_score(y[take], x[take]))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return auc, lo, hi


def fmt_auc(t):
    a, lo, hi = t
    return "—" if np.isnan(a) else f"{a:.2f} [{lo:.2f}, {hi:.2f}]"


def main():
    iv = intervals()
    pr = probes()
    # residual of the 1,024 thinking tokens before each probe: intervals starting at k-1024 and k-512
    iv["probe_k"] = (iv.k // 1024 + 1) * 1024
    blk = iv.groupby(["gpu", "problem_id", "trial", "probe_k"]).agg(resid=("resid", "mean"), n=("resid", "size"),
                                                                    L=("L", "max")).reset_index()
    blk = blk[blk.n == 2]
    m = pr.merge(blk, left_on=["gpu", "problem_id", "trial", "k"], right_on=["gpu", "problem_id", "trial", "probe_k"])

    out = ["# E1 (first version, CPU only): does live thinking energy carry information about correctness?", ""]
    out += ["Live energy: E(k) every 512 tokens in the AIME thinking-on runs (`B2b_aime`, Ada). Content signals: "
            f"`{PROBES.split('/')[1]}` (forced answer every 1,024 thinking tokens). Each GPU analysed on its own.", "",
            "Residual r = J/token of a 512-token thinking interval ÷ c(L) − 1, with c(L) the median of the other "
            "problems' intervals on the same GPU at the same context (512-token bins).", ""]

    out += ["## 1. How much does energy vary at equal context?", "",
            "| GPU | Traces | Intervals | Residual std | Middle 90% of residuals | Residual vs ms/token (Pearson) |",
            "|---|---|---|---|---|---|"]
    for g, d in iv.groupby("gpu"):
        rt = d.ms_tok / d.groupby("Lbin").ms_tok.transform("median") - 1
        out.append(f"| {g} | {d.problem_id.nunique()} | {len(d)} | {100 * d.resid.std():.1f}% | "
                   f"{100 * d.resid.quantile(.05):+.1f}% … {100 * d.resid.quantile(.95):+.1f}% | "
                   f"{pearsonr(d.resid, rt)[0]:.2f} |")

    out += ["", "## 2. Energy residual vs content signals (per probe, 1,024 tokens before it)", "",
            "Pooled = all probes; within trace = both variables minus the trace's own mean (removes per-trace "
            "offsets such as temperature or clocks).", "",
            "| GPU | Probes | Signal | Pearson (pooled) | Spearman (pooled) | Pearson (within trace) |",
            "|---|---|---|---|---|---|"]
    for g, d in m.groupby("gpu"):
        for s in ["H_first", "p_first", "deer"]:
            dd = d.dropna(subset=[s])
            wr = dd.resid - dd.groupby(["problem_id", "trial"]).resid.transform("mean")
            ws = dd[s] - dd.groupby(["problem_id", "trial"])[s].transform("mean")
            pp, ppv = pearsonr(dd.resid, dd[s])
            sp, spv = spearmanr(dd.resid, dd[s])
            wp, wpv = pearsonr(wr, ws)
            out.append(f"| {g} | {len(dd)} | {s} | {pp:+.3f} (p={ppv:.2g}) | {sp:+.3f} (p={spv:.2g}) | "
                       f"{wp:+.3f} (p={wpv:.2g}) |")

    out += ["", "## 3. Predicting correctness: AUC [95% bootstrap by problem]", "",
            "Scores are oriented so that higher = more likely correct (−residual, −H_first, p_first, DEER). "
            "0.5 = no information.", "",
            "| GPU | Label | Probes (positive) | −Energy residual | −H_first | p_first | DEER | −Context L |",
            "|---|---|---|---|---|---|---|---|"]
    for g, d in m.groupby("gpu"):
        for lab, name in [("orig_correct", "final answer right"), ("correct", "right if stopped here")]:
            dd = d.dropna(subset=["deer"])
            y = dd[lab].astype(int)
            gr = dd.problem_id
            cells = [fmt_auc(boot_auc(y, -dd.resid, gr)), fmt_auc(boot_auc(y, -dd.H_first, gr)),
                     fmt_auc(boot_auc(y, dd.p_first, gr)), fmt_auc(boot_auc(y, dd.deer, gr)),
                     fmt_auc(boot_auc(y, -dd.L, gr))]
            out.append(f"| {g} | {name} | {len(dd)} ({y.sum()}) | " + " | ".join(cells) + " |")

    out += ["", "Trace level (one row per answer: mean residual over all its thinking intervals):", "",
            "| GPU | Traces (correct) | −Mean energy residual | −Thinking length |", "|---|---|---|---|"]
    for g, d in iv.groupby("gpu"):
        t = d.groupby("problem_id").agg(r=("resid", "mean"), y=("final_correct", "first"), n=("k", "max"))
        out.append(f"| {g} | {len(t)} ({int(t.y.sum())}) | {fmt_auc(boot_auc(t.y.astype(int), -t.r, t.index))} | "
                   f"{fmt_auc(boot_auc(t.y.astype(int), -t.n, t.index))} |")

    out += ["", "Notes:",
            "- −Context L is a reference: it carries the length effect (wrong answers are longer), which the energy "
            "residual removes by construction. The question is whether energy says anything *beyond* L.",
            "- Probes whose two preceding intervals are not both thinking (near the end of thinking) are dropped; "
            f"{len(pr) - len(m)} of {len(pr)} probes have no matching energy block.",
            f"- Unparseable forced answers count as wrong ({int((~pr.parse_ok).sum())} of {len(pr)}).",
            "- Limitation: content signals come from one forced answer per 1,024 tokens, not per-token entropy "
            "averaged over the interval (the full E1 needs a teacher-forced GPU pass)."]
    write_md(RESULTS / "tables" / "E1_energy_entropy.md", out)


if __name__ == "__main__":
    main()
