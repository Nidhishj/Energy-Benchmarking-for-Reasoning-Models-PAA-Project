"""DEER and Dynasor-CoT with the papers' own settings, simulated on recorded probes (no tuning).

Probes: forced answers every 1,024 thinking tokens (expc/run_probe_signals.py for Qwen3,
expc/run_probe_signals_nemotron.py for Nemotron), each a short greedy answer after
"</think> ... The final answer is \\boxed{".

Rules (one probe = one check; the papers check more often, see notes):
  DEER (Yang et al., arXiv:2504.15895): stop at the first probe whose answer confidence, the geometric mean of the
      answer tokens' top-1 probabilities, is >= lambda. lambda = 0.95 (paper default); 0.90 also shown.
  Dynasor-CoT (Fu et al., arXiv:2412.20993): stop when the last N probe answers are identical. Probes whose answer is
      unparsed, unclosed or hesitant ("wait", "hmm") break the run. N = 2 and 3.
  cap 16k: stop thinking at 16k tokens (forced answer = the 16k probe).
  oracle: stop at the first probe that is right (needs the gold answer): the ceiling on this probe grid.
On stopping, the probe's answer is the output. A trace the rule never stops keeps its own answer.

Energy: measured, per trace. Thinking energy up to the stop = the trace's own E(k) checkpoints (linear between
checkpoints); probe energy = (1 + answer tokens + probe-text tokens) x the trace's own J/token at that position
(as if the probe were decoded on the same cache, which is what a deployed rule does); not stopping = the trace's
whole measured energy plus every probe. So each model is priced on the GPU and code it ran with.

Usage:
  python analysis/paper_rules.py --probes <Probe_signals run> [--only-source <run id>] [--only-prefix aime2025/I-]
      --label "Qwen3-8B" [--probes ... --label ...] --out Paper_rules_aime
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import RESULTS, write_md

HESITANT = ("wait", "hmm")


def find_run(rid):
    hits = list((RESULTS / "runs").glob(f"*/{rid}"))
    if len(hits) != 1:
        raise SystemExit(f"source run {rid}: {len(hits)} matches")
    return hits[0]


def load(probe_dir, only_source=None, only_prefix=None):
    probe_dir = Path(probe_dir)
    cfg = json.loads((probe_dir / "run.json").read_text())["config"]
    n_probe_text = len(cfg.get("probe_ids", [])) or 10
    pr = pd.read_json(probe_dir / "measurements.jsonl", lines=True)
    if only_source:
        pr = pr[pr.source_run == only_source]
    if only_prefix:
        pr = pr[pr.problem_id.str.startswith(only_prefix)]
    src = {}
    for rid in pr.source_run.unique():
        for r in map(json.loads, open(find_run(rid) / "measurements.jsonl")):
            if r.get("mode") == "on" and r.get("method", "nvml") == "nvml":
                src[(rid, r["problem_id"], r["trial"])] = r
    traces = []
    for (rid, pid, trial), g in pr.groupby(["source_run", "problem_id", "trial"]):
        g = g.sort_values("k")
        o = src[(rid, pid, trial)]
        ck = sorted((c["k"], c["E_mJ"] / 1e3) for c in o["checkpoints"])
        ck_k = np.array([0] + [k for k, _ in ck], float)
        ck_E = np.array([0.0] + [e for _, e in ck])
        s = g.answer_probs.apply(lambda p: float(np.exp(np.mean(np.log(np.clip(p, 1e-12, 1))))) if len(p) else 0.0)
        valid = [bool(pok) and bool(cl) and not any(h in str(txt).lower() for h in HESITANT)
                 for pok, cl, txt in zip(g.parse_ok, g.closed, g.answer_text)]
        traces.append({
            "problem_id": pid, "trial": trial, "source": rid, "k": g.k.to_numpy(), "s": s.to_numpy(),
            "ans": [str(p) if v else None for p, v in zip(g.pred, valid)], "correct": g.correct.astype(bool).to_numpy(),
            "m": g.answer_tokens.to_numpy() + n_probe_text, "orig_correct": bool(o["correct"]),
            "E_total": (o["E_end_mJ"] - o["E_start_mJ"]) / 1e3, "ck_k": ck_k, "ck_E": ck_E,
            "hit_cap": bool(o.get("hit_token_cap")), "out": int(o["output_len"]),
        })
    return traces


def j_per_token(t, k):
    """The trace's own J/token around position k (checkpoint slope)."""
    i = int(np.clip(np.searchsorted(t["ck_k"], k), 1, len(t["ck_k"]) - 1))
    return (t["ck_E"][i] - t["ck_E"][i - 1]) / max(t["ck_k"][i] - t["ck_k"][i - 1], 1)


def deer(lam):
    return lambda t: next((i for i in range(len(t["k"])) if t["s"][i] >= lam), None)


def dynasor(n):
    def f(t):
        for i in range(n - 1, len(t["k"])):
            last = t["ans"][i - n + 1:i + 1]
            if last[0] is not None and all(a == last[0] for a in last):
                return i
        return None
    return f


def cap(T):
    return lambda t: next((i for i in range(len(t["k"])) if t["k"][i] == T), None)


def oracle(t):
    idx = np.flatnonzero(t["correct"])
    return int(idx[0]) if len(idx) else None


def outcome(t, i, probes_used=True):
    if i is None:
        n = len(t["k"]) if probes_used else 0
        E, correct, T = t["E_total"], t["orig_correct"], None
    else:
        n = i + 1 if probes_used else 1
        T = int(t["k"][i])
        E, correct = float(np.interp(T, t["ck_k"], t["ck_E"])), bool(t["correct"][i])
    ks, ms = (t["k"][:n], t["m"][:n]) if probes_used else ((t["k"][i:i + 1], t["m"][i:i + 1]) if i is not None
                                                             else ([], []))
    E += sum((1 + m) * j_per_token(t, k) for k, m in zip(ks, ms))
    return {"correct": correct, "kJ": E / 1e3, "early": i is not None, "probes": len(ks),
            "runaway_saved": i is not None and t["hit_cap"]}


POLICIES = [("full thinking", lambda t: None, False), ("cap 16k", cap(16384), False),
            ("DEER λ=0.95 (paper)", deer(0.95), True), ("DEER λ=0.90", deer(0.90), True),
            ("Dynasor N=2", dynasor(2), True), ("Dynasor N=3 (paper-style)", dynasor(3), True),
            ("oracle: first correct probe", oracle, True)]


def table(label, traces):
    rows = {name: pd.DataFrame([outcome(t, pol(t), used) for t in traces]) for name, pol, used in POLICIES}
    full, c16 = rows["full thinking"], rows["cap 16k"]
    n = len(traces)
    caps = sum(t["hit_cap"] for t in traces)
    out = [f"## {label}: {n} thinking traces ({caps} ran to the token cap), "
           f"{sum(len(t['k']) for t in traces)} probes", "",
           "| Rule | Correct | Accuracy | kJ / answer | Saved vs full | Saved vs 16k cap | kJ / correct "
           "| Stopped early | Capped traces stopped | Probes / trace |", "|---|---|---|---|---|---|---|---|---|---|"]
    for name, d in rows.items():
        c = int(d.correct.sum())
        out.append(f"| {name} | {c}/{n} | {100 * c / n:.0f}% | {d.kJ.mean():.1f} | "
                   f"{100 * (1 - d.kJ.sum() / full.kJ.sum()):+.0f}% | {100 * (1 - d.kJ.sum() / c16.kJ.sum()):+.0f}% | "
                   f"{d.kJ.sum() / c if c else float('nan'):.1f} | {int(d.early.sum())} | "
                   f"{int(d.runaway_saved.sum())}/{caps} | {d.probes.mean():.1f} |")
    out.append("")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probes", action="append", required=True)
    ap.add_argument("--label", action="append", required=True)
    ap.add_argument("--only-source", action="append")
    ap.add_argument("--only-prefix", action="append")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    n = len(a.probes)
    srcs = (a.only_source or [None] * n) + [None] * n
    pfx = (a.only_prefix or [None] * n) + [None] * n
    out = ["# DEER and Dynasor-CoT with the papers' settings, on recorded probes (AIME, thinking on)", "",
           "Measured energy of each trace on the GPU it was generated on; probes priced at the trace's own J/token. "
           "Settings are the papers' defaults, not tuned, so there is no train/test split.", ""]
    for i in range(n):
        every = json.loads((Path(a.probes[i]) / "run.json").read_text())["config"]["every"]
        out += [f"Probes `{Path(a.probes[i]).name}` (every {every} thinking tokens)" + (f", source `{srcs[i]}`" if srcs[i] else "")
                + (f", problems `{pfx[i]}*`" if pfx[i] else ""), ""]
        out += table(a.label[i], load(a.probes[i], srcs[i] if srcs[i] != "-" else None,
                                      pfx[i] if pfx[i] != "-" else None))
    out += ["Notes:",
            "- Probe spacing is given per table (1,024, 256 or 128 thinking tokens). DEER checks at every \"Wait\" and "
            "Dynasor every 32-128 tokens, so on a coarse grid both can only stop later than in the papers.",
            "- DEER confidence = geometric mean of the forced answer tokens' top-1 probabilities (DEER Eq. 4).",
            "- Dynasor: a probe answer that is unparsed, unclosed or contains \"wait\"/\"hmm\" counts as no answer.",
            "- 'Capped traces stopped': traces that originally ran to the token cap and the rule stopped early.",
            "- Joules compare only within one table (one GPU and one model's code)."]
    write_md(RESULTS / "tables" / f"{a.out}.md", out)


if __name__ == "__main__":
    main()
