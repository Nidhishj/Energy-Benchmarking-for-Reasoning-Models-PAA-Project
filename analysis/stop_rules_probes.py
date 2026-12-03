"""E2: energy-aware stopping rules simulated on the probe signals (expc/run_probe_signals.py), stopping_rules_memo.md.

Every 1,024 thinking tokens of the 120 saved AIME thinking traces (Qwen3-8B, two seeds of 60 problems), the probe run
forced an answer (`</think> ... \\boxed{`, greedy, <= 24 tokens) and recorded it, its grade and its confidence. A rule
that stops at probe k emits exactly that probe's answer, so its accuracy is read off the probes; nothing is
regenerated. A rule that never fires keeps the original answer (thinking ended on its own) or, for the 5 traces that
hit the 32k cap, the original (wrong) output.

Energy (deterministic, the same accounting for every policy):
  - thinking: E(P, P+k) = integral of c(L) over the positions, c(L) = a + b L fitted on the live teacher-forced decode
    windows of one GPU and cache (expa/run_live_trace.py);
  - each probe taken: (1 + m_k) c(L_k) (one suffix prefill + m_k answer tokens, then cropped);
  - answer: the probe's answer when the rule stops; the original answer tokens priced with c(L) when it doesn't.
  The shared prompt prefill is left out. Accounting is reported for the PRO 5000 (DynamicCache, the default), the PRO
  5000 with the in-place KV cache, the RTX 6000 Ada, and "measured Ada" (thinking energy read from each trace's own
  NVML checkpoints on the Ada GPU it was generated on; probes and answers priced).

Rules (one or two scalars each, chosen leave-one-problem-out: on the other 59 problems, the cheapest setting whose
accuracy is >= full thinking's on those problems, else the most accurate; both seeds of a problem are held out together):
  cap T          stop at T thinking tokens (R1: a joule cap is a token cap on one GPU, shown in its own table)
  agree-twice    stop when two consecutive probes give the same answer (Dynasor-style, parameter-free)
  R2(tau0, g)    stop iff s_k >= 1 - (1 - tau0) (c(L_k)/a)^g; s = geometric mean of the answer-token probabilities
  R3(W, g)       stop iff every probe within the last W cost units gives the same answer (>= 2 probes)
  R4(Bg, g)      give up once E_g >= Bg if the last 3 answers are pairwise distinct or their max s < 0.5
                 (emit the modal answer of the 3, latest on ties); otherwise keep going
  R6(tau0, Bg, g) R2 or R4
  probe-LR       reference: LOPO logistic regression on the probe's final hidden state, stop iff p >= tau
  oracle         first correct probe (uses the gold answer)
Cost units for g: E_g(L) = integral (c(l)/a)^g dl, i.e. tokens for g = 0 and joules / a for g = 1 (the gamma test of the
memo: g = 0 is the pure token rule, g = 1 the measured physics, g = 2, 4 exaggerated).

Outputs results/tables/E2_stop_rules.md and results/figures/E2_stop_rules.png.

Usage:
  python analysis/stop_rules_probes.py [--probes results/runs/Probe_signals/<run>] [--no-lr] [--boot 2000]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analysis.common import INK, INK_2, RESULTS, SERIES, load_run, style, write_md  # noqa: E402

PROBES = "results/runs/Probe_signals/20261127-083833_Probe_signals_gpu0_4044c1cd"
AIME = {"20261117-000045_B2b_aime_gpu1_725358c0": "copy 1", "20261117-000045_B2b_aime_gpu0_4d9566a3": "copy 2"}
LIVE = {  # accounting name -> live-decode run dirs (one GPU, one cache)
    "PRO 5000": ["Live_trace_dyn/20261127-061052_Live_trace_dyn_gpu0_94061297",
                 "Live_trace_I11_rep_dynamic/20261127-091554_Live_trace_I11_rep_dynamic_gpu0_94061297",
                 "Live_trace_I7_t0_dynamic/20261127-084215_Live_trace_I7_t0_dynamic_gpu0_d1b70611",
                 "Live_trace_I7_t1_dynamic/20261127-084903_Live_trace_I7_t1_dynamic_gpu0_e7eef3d8"],
    "PRO 5000, in-place KV": ["Live_trace_inplace/20261127-064545_Live_trace_inplace_gpu0_5f38d3a7",
                              "Live_trace_I11_rep_inplace/20261127-092822_Live_trace_I11_rep_inplace_gpu0_5f38d3a7",
                              "Live_trace_I7_t0_inplace/20261127-090003_Live_trace_I7_t0_inplace_gpu0_bf573b6f",
                              "Live_trace_I7_t1_inplace/20261127-090619_Live_trace_I7_t1_inplace_gpu0_7709b825"],
    "RTX 6000 Ada": ["Live_trace_dyn/20261129-125025_Live_trace_dyn_gpu1_94061297"],
}
GAMMAS = [0, 1, 2, 4]
REF_P = 300  # prompt length used to express give-up positions in gamma cost units
EVERY = 1024


# ---------------------------------------------------------------- cost model

class Cost:
    """c(L) = a + b L (J/token) and its integrals."""

    def __init__(self, name, a, b, n, rmse):
        self.name, self.a, self.b, self.n, self.rmse = name, a, b, n, rmse

    def c(self, L):
        return self.a + self.b * np.asarray(L, float)

    def E(self, L0, L1):  # J for positions L0..L1
        L0, L1 = np.asarray(L0, float), np.asarray(L1, float)
        return self.a * (L1 - L0) + self.b * (L1 ** 2 - L0 ** 2) / 2

    def Eg(self, L, g):  # cost units for the gamma test: integral (c/a)^g, in token-equivalents
        L = np.asarray(L, float)
        if g == 0:
            return L
        r = self.b / self.a
        return ((1 + r * L) ** (g + 1) - 1) / (r * (g + 1))


def fit_cost(name, runs):
    xs, ys = [], []
    for d in runs:
        _, _, df = load_run(RESULTS / "runs" / d)
        df = df[df.method == "live_window"]
        xs += list(df.window_start + df.n_tokens / 2)
        ys += list((df.E_end_mJ - df.E_start_mJ) / df.n_tokens / 1e3)
    x, y = np.array(xs), np.array(ys)
    b, a = np.polyfit(x, y, 1)
    rmse = float(np.sqrt(np.mean((a + b * x - y) ** 2)))
    return Cost(name, a, b, len(x), rmse)


# ---------------------------------------------------------------- data

def load_traces(probe_dir):
    probes = pd.read_json(Path(probe_dir) / "measurements.jsonl", lines=True)
    probes["s"] = probes.answer_probs.apply(lambda p: float(np.exp(np.mean(np.log(np.clip(p, 1e-12, 1))))))
    probes["ans"] = [p if isinstance(p, str) and p else f"<none {i}>" for i, p in enumerate(probes.pred)]
    probes["m"] = probes.answer_tokens
    src = {}
    for rid in AIME:
        for r in map(json.loads, open(RESULTS / "runs" / "B2b_aime" / rid / "measurements.jsonl")):
            if r["mode"] == "on":
                src[(rid, r["problem_id"], r["trial"])] = r
    hidden_dir = Path(probe_dir) / "hidden"
    traces = []
    for (rid, pid, trial), g in probes.groupby(["source_run", "problem_id", "trial"]):
        g = g.sort_values("k")
        o = src[(rid, pid, trial)]
        think = o["natural_len"] if o["natural_len"] is not None else o["output_len"]
        ck = {c["k"]: c["E_mJ"] / 1e3 for c in o["checkpoints"]}
        hid = None
        hp = hidden_dir / f"{rid[-8:]}_{pid.replace('/', '_')}_t{trial}.pt"
        if hp.exists():
            import torch
            h = torch.load(hp)
            dim = next(iter(h.values())).shape[0]  # the trace stopped by the OOM lost its first probes' states
            hid = np.stack([h[int(k)].float().numpy() if int(k) in h else np.full(dim, np.nan) for k in g.k])
        traces.append({
            "copy": AIME[rid], "problem_id": pid, "trial": trial, "P": int(g.prompt_len.iloc[0]),
            "think": int(think), "out": int(o["output_len"]), "ended": o["natural_len"] is not None,
            "orig_correct": bool(o["correct"]), "k": g.k.to_numpy(), "ans": list(g.ans), "s": g.s.to_numpy(),
            "correct": g.correct.astype(bool).to_numpy(), "m": g.m.to_numpy(), "hidden": hid,
            "E_meas_total": (o["E_end_mJ"] - o["E_start_mJ"]) / 1e3,
            "ck_k": np.array(sorted(ck)), "ck_E": np.array([ck[k] for k in sorted(ck)]),
        })
    return traces


# ---------------------------------------------------------------- policies: index of the stopping probe or None

def pol_cap(T):
    def f(t, cost):
        i = np.searchsorted(t["k"], T)
        return int(i) if i < len(t["k"]) and t["k"][i] == T else None
    return f


def pol_agree():
    def f(t, cost):
        for i in range(1, len(t["k"])):
            if t["ans"][i] == t["ans"][i - 1]:
                return i
        return None
    return f


def r2_fires(t, cost, i, tau0, g):
    L = t["P"] + t["k"][i]
    return t["s"][i] >= 1 - (1 - tau0) * (cost.c(L) / cost.a) ** g


def r4_fires(t, cost, i, Bg, g):
    if i < 2 or cost.Eg(t["P"] + t["k"][i], g) < Bg:
        return False
    last = t["ans"][i - 2:i + 1]
    return len(set(last)) == 3 or max(t["s"][i - 2:i + 1]) < 0.5


def pol_r2(tau0, g):
    def f(t, cost):
        for i in range(len(t["k"])):
            if r2_fires(t, cost, i, tau0, g):
                return i
        return None
    return f


def pol_r3(W, g):
    def f(t, cost):
        e = cost.Eg(t["P"] + t["k"], g)
        for i in range(1, len(t["k"])):
            j = i
            while j > 0 and e[i] - e[j - 1] <= W:
                j -= 1
            j = min(j, i - 1)  # at least 2 probes
            if len(set(t["ans"][j:i + 1])) == 1:
                return i
        return None
    return f


def pol_r4(Bg, g):
    def f(t, cost):
        for i in range(len(t["k"])):
            if r4_fires(t, cost, i, Bg, g):
                return ("giveup", i)
        return None
    return f


def pol_r6(tau0, Bg, g):
    def f(t, cost):
        for i in range(len(t["k"])):
            if r2_fires(t, cost, i, tau0, g):
                return i
            if r4_fires(t, cost, i, Bg, g):
                return ("giveup", i)
        return None
    return f


def pol_oracle(giveup=False):
    def f(t, cost):
        idx = np.flatnonzero(t["correct"])
        if len(idx):
            return int(idx[0])
        return 0 if giveup and not t["orig_correct"] and len(t["k"]) else None
    return f


def pol_scores(scores, tau):  # scores: dict trace id -> per-probe p(correct)
    def f(t, cost):
        p = scores[(t["copy"], t["problem_id"])]
        idx = np.flatnonzero(p >= tau)
        return int(idx[0]) if len(idx) else None
    return f


# ---------------------------------------------------------------- outcome of one policy on one trace

def outcome(t, stop, cost, probes_used=True, measured=False):
    """dict(correct, J, tokens, early) for a stop decision (probe index, ("giveup", i) or None)."""
    P = t["P"]
    giveup = isinstance(stop, tuple)
    i = stop[1] if giveup else stop
    if i is None:
        n_probe = len(t["k"]) if probes_used else 0
        T, correct = t["think"], t["orig_correct"]
        ans_tok = t["out"] - t["think"]
    else:
        n_probe = i + 1 if probes_used else 1
        T = int(t["k"][i])
        if giveup:
            last = t["ans"][i - 2:i + 1]
            cnt = Counter(last)
            top = max(cnt.values())
            pick = max(j for j in range(i - 2, i + 1) if cnt[t["ans"][j]] == top)
            correct = bool(t["correct"][pick])
        else:
            correct = bool(t["correct"][i])
        ans_tok = 0
    if probes_used:
        pk, pm = t["k"][:n_probe], t["m"][:n_probe]
    else:  # a cap probes once, at the cap
        pk, pm = (t["k"][i:i + 1], t["m"][i:i + 1]) if i is not None else (t["k"][:0], t["m"][:0])
    E_probe = float(np.sum((1 + pm) * cost.c(P + pk)))
    if measured:
        E_think = float(np.interp(T, t["ck_k"], t["ck_E"]))
        E_ans = (t["E_meas_total"] - E_think) if i is None else 0.0
    else:
        E_think = float(cost.E(P, P + T))
        E_ans = float(cost.E(P + T, P + T + ans_tok))
    return {"correct": correct, "J": E_think + E_probe + E_ans, "tokens": T + ans_tok + int(np.sum(1 + pm)),
            "think_tokens": T, "early": i is not None, "probes": len(pk)}


def evaluate(traces, policy, cost, probes_used=True, measured=False):
    return pd.DataFrame([{**{"copy": t["copy"], "problem_id": t["problem_id"]},
                          **outcome(t, policy(t, cost), cost, probes_used, measured)} for t in traces])


def full_thinking(traces, cost, measured=False):
    return evaluate(traces, lambda t, c: None, cost, probes_used=False, measured=measured)


# ---------------------------------------------------------------- LOPO selection

def lopo(traces, grid, cost, probes_used=True):
    """grid: list of (label, policy). Returns per-trace outcomes (held-out) and the chosen labels per problem."""
    res = {lab: evaluate(traces, pol, cost, probes_used) for lab, pol in grid}
    full = full_thinking(traces, cost)
    problems = sorted({t["problem_id"] for t in traces})
    out, chosen = [], []
    for p in problems:
        tr = full.problem_id != p
        bar = full.correct[tr].mean()
        cands = [(r.J[tr].mean(), -r.correct[tr].mean(), lab) for lab, r in res.items()]
        ok = [c for c in cands if -c[1] >= bar - 1e-9]
        best = min(ok) if ok else min(cands, key=lambda c: (c[1], c[0]))
        chosen.append(best[2])
        out.append(res[best[2]][res[best[2]].problem_id == p])
    return pd.concat(out).sort_index(), Counter(chosen), res, dict(zip(problems, chosen))


def lr_scores(traces):
    """LOPO logistic regression on the probe hidden state (PCA 64): per trace, held-out p(correct) per probe."""
    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X = np.concatenate([t["hidden"] for t in traces])
    y = np.concatenate([t["correct"] for t in traces])
    pid = np.concatenate([[t["problem_id"]] * len(t["k"]) for t in traces])
    pos = np.cumsum([0] + [len(t["k"]) for t in traces])
    scores = {}
    for p in sorted(set(pid)):
        m = pid != p
        clf = make_pipeline(SimpleImputer(), StandardScaler(), PCA(64, random_state=0), LogisticRegression(C=0.1, max_iter=2000))
        clf.fit(X[m], y[m])
        for n, t in enumerate(traces):
            if t["problem_id"] == p:
                scores[(t["copy"], p)] = clf.predict_proba(X[pos[n]:pos[n + 1]])[:, 1]
    return scores


# ---------------------------------------------------------------- statistics

def boot_ci(df, base, n_boot, rng):
    """Problem-cluster bootstrap 95% CIs: accuracy, mean kJ and saving vs base (same traces, same order)."""
    probs = df.problem_id.unique()
    idx = {p: np.flatnonzero(df.problem_id.values == p) for p in probs}
    acc, kj, sav = [], [], []
    for _ in range(n_boot):
        ii = np.concatenate([idx[p] for p in rng.choice(probs, len(probs))])
        acc.append(df.correct.values[ii].mean())
        kj.append(df.J.values[ii].mean() / 1e3)
        sav.append(1 - df.J.values[ii].sum() / base.J.values[ii].sum())
    q = lambda v: np.percentile(v, [2.5, 97.5])  # noqa: E731
    return q(acc), q(kj), q(sav)


def mcnemar(a, b):
    from scipy.stats import binomtest
    n01 = int(((~a.correct.values) & b.correct.values).sum())
    n10 = int((a.correct.values & ~b.correct.values).sum())
    p = binomtest(n01, n01 + n10).pvalue if n01 + n10 else 1.0
    return n01, n10, p


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probes", default=str(RESULTS.parent / PROBES))
    ap.add_argument("--no-lr", action="store_true", help="skip the hidden-state probe reference")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    rng = np.random.default_rng(0)

    costs = {name: fit_cost(name, runs) for name, runs in LIVE.items()}
    pro = costs["PRO 5000"]
    _PRO.append(pro)
    traces = load_traces(a.probes)
    have_hidden = all(t["hidden"] is not None for t in traces)
    full = full_thinking(traces, pro)
    acc_full = full.correct.mean()

    # grids
    caps = list(range(2 * EVERY, 32 * EVERY, EVERY))
    taus = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999]
    Ws = [EVERY * x for x in (1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24)]
    Bgs = [EVERY * x for x in range(4, 31)]  # give-up position in tokens (1k grid, so gamma cannot gain from grid gaps)

    rows, frontier, lopo_out, chosen_all = [], {}, {}, {}

    def run(name, grid, probes_used=True):
        out, chosen, res, by_p = lopo(traces, grid, pro, probes_used)
        lopo_out[name], chosen_all[name], frontier[name] = out, chosen, res
        _FOLD_CHOICE[name] = by_p
        return out

    run("cap", [(f"T={T // 1024}k", pol_cap(T)) for T in caps], probes_used=False)
    lopo_out["agree-twice"] = evaluate(traces, pol_agree(), pro)
    for g in GAMMAS:
        run(f"R2 g={g}", [(f"tau0={t}", pol_r2(t, g)) for t in taus])
        run(f"R3 g={g}", [(f"W={W / 1024:g}k", pol_r3(W, g)) for W in Ws])
        run(f"R4 g={g}", [(f"Bg={B / 1024:g}k", pol_r4(pro.Eg(REF_P + B, g), g)) for B in Bgs])
        run(f"R6 g={g}", [(f"tau0={t},Bg={B / 1024:g}k", pol_r6(t, pro.Eg(REF_P + B, g), g))
                          for t in taus for B in Bgs])
    if have_hidden and not a.no_lr:
        sc = lr_scores(traces)
        run("probe-LR", [(f"tau={t}", pol_scores(sc, t)) for t in taus])
    lopo_out["oracle"] = evaluate(traces, pol_oracle(), pro)
    lopo_out["oracle+giveup"] = evaluate(traces, pol_oracle(giveup=True), pro)

    cap16 = evaluate(traces, pol_cap(16 * EVERY), pro, probes_used=False)
    tok_full = full.tokens.sum()

    def summarize(name, df):
        (al, ah), (kl, kh), (sl, sh) = boot_ci(df, full, a.boot, rng)
        n01, n10, p = mcnemar(full, df)
        sav = 1 - df.J.sum() / full.J.sum()
        tsav = 1 - df.tokens.sum() / tok_full
        return {"Policy": name, "acc": df.correct.mean(), "acc_ci": (al, ah), "kJ": df.J.mean() / 1e3,
                "sav": sav, "sav_ci": (sl, sh), "sav16": 1 - df.J.sum() / cap16.J.sum(), "tsav": tsav,
                "amp": sav / tsav if abs(tsav) > 1e-9 else float("nan"),
                "kJ_corr": df.J.sum() / 1e3 / max(df.correct.sum(), 1), "early": int(df.early.sum()),
                "probes": df.probes.mean(), "mc": f"+{n01}/−{n10}, p={p:.2f}"}

    rows.append(summarize("full thinking", full))
    rows.append(summarize("cap 16k (fixed)", cap16))
    order = ["cap", "agree-twice"] + [f"R{r} g={g}" for r in (2, 3, 4, 6) for g in GAMMAS] + \
            (["probe-LR"] if "probe-LR" in lopo_out else []) + ["oracle", "oracle+giveup"]
    for name in order:
        lab = {"cap": "cap T (LOPO)", "oracle": "oracle: first correct probe",
               "oracle+giveup": "oracle: first correct probe, else first probe"}.get(name, name)
        rows.append(summarize(lab, lopo_out[name]))

    f1 = lambda x: f"{100 * x:.0f}%"  # noqa: E731
    lines = ["# E2: stopping rules on the probe signals (Qwen3-8B, AIME 2024+2025, 120 thinking traces)", "",
             f"Probes: `{Path(a.probes).name}` ({sum(len(t['k']) for t in traces)} probes, one every {EVERY} "
             f"thinking tokens). Traces: `B2b_aime` copies 1 and 2 (60 problems × 2 seeds). Hidden states: "
             f"{'yes' if have_hidden else 'not found (probe-LR skipped)'}.", "",
             "## 1. Cost model c(L) = a + b·L (J/token), fitted on live teacher-forced decode windows", "",
             "| Accounting | a (J/token) | b (J/token²) | c(32k)/c(0) | Windows | RMSE (J/token) |", "|---|---|---|---|---|---|"]
    for c in costs.values():
        lines.append(f"| {c.name} | {c.a:.3f} | {c.b:.2e} | {c.c(32768) / c.a:.2f} | {c.n} | {c.rmse:.3f} |")
    lines += ["", "## 2. Leave-one-problem-out results, PRO 5000 (DynamicCache) accounting", "",
              f"Selection on the other 59 problems: cheapest setting with accuracy ≥ full thinking on them "
              f"(full: {f1(acc_full)}). Brackets: 95% problem-bootstrap ranges. McNemar vs full thinking: "
              "+answers fixed / −answers broken.", "",
              "| Policy | Accuracy | kJ/answer | Saved vs full | Saved vs 16k cap | Tokens saved | Amplification (J/tokens) | kJ per correct | Stopped early | Probes/trace | vs full |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['Policy']} | {f1(r['acc'])} [{f1(r['acc_ci'][0])}, {f1(r['acc_ci'][1])}] | {r['kJ']:.1f} | "
                     f"{f1(r['sav'])} [{f1(r['sav_ci'][0])}, {f1(r['sav_ci'][1])}] | {f1(r['sav16'])} | {f1(r['tsav'])} | "
                     f"{r['amp']:.2f} | {r['kJ_corr']:.0f} | {r['early']} | {r['probes']:.1f} | {r['mc']} |")

    lines += ["", "Settings chosen across the 60 folds (most common first):", ""]
    for name in order:
        if name in chosen_all:
            lines.append(f"- {name}: " + ", ".join(f"{k} ×{v}" for k, v in chosen_all[name].most_common(4)))

    # gamma test: paired differences g vs g=0 per rule
    lines += ["", "## 3. γ test: does the measured energy shape (γ = 1) beat the token rule (γ = 0)?", "",
              "Paired over the same 120 traces (LOPO outputs). Δ = γ minus γ = 0; 95% problem-bootstrap ranges.", "",
              "| Rule | γ | Δ accuracy (pp) | Δ kJ/answer | Δ kJ range |", "|---|---|---|---|---|"]
    probs = full.problem_id.unique()
    for r in (2, 3, 4, 6):
        base = lopo_out[f"R{r} g=0"]
        for g in GAMMAS[1:]:
            d = lopo_out[f"R{r} g={g}"]
            dacc = d.correct.mean() - base.correct.mean()
            dk = (d.J.mean() - base.J.mean()) / 1e3
            idx = {p: np.flatnonzero(full.problem_id.values == p) for p in probs}
            bs = []
            for _ in range(a.boot):
                ii = np.concatenate([idx[p] for p in rng.choice(probs, len(probs))])
                bs.append((d.J.values[ii] - base.J.values[ii]).mean() / 1e3)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            lines.append(f"| R{r} | {g} | {100 * dacc:+.1f} | {dk:+.1f} | [{lo:+.1f}, {hi:+.1f}] |")

    # same policies under other accountings
    lines += ["", "## 4. The LOPO policies priced on other hardware / cache", "",
              "Same stopping decisions as section 2 (chosen with PRO 5000 pricing), energy re-priced. "
              "'Measured Ada' reads the thinking energy from each trace's own NVML checkpoints on the Ada GPU it was "
              "generated on (probes still priced with the Ada fit).", "",
              "| Policy | " + " | ".join(f"{n}: kJ/answer (saved)" for n in list(costs)[1:]) + " | measured Ada: kJ/answer (saved) |",
              "|---|" + "---|" * len(costs)]
    pick = ["full thinking", "cap 16k (fixed)", "cap", "R2 g=1", "R4 g=0", "R4 g=1", "R6 g=0", "R6 g=1", "oracle+giveup"]
    dec = {}
    for name in pick:
        if name == "full thinking":
            dec[name] = (lambda t, c: None, False)
        elif name == "cap 16k (fixed)":
            dec[name] = (pol_cap(16 * EVERY), False)
    for name in pick:
        cells = []
        for acc_name, measured in [(n, False) for n in list(costs)[1:]] + [("RTX 6000 Ada", True)]:
            cost = costs[acc_name]
            if name in dec:
                pol, used = dec[name]
                d = evaluate(traces, pol, cost, used, measured)
                fb = full_thinking(traces, cost, measured)
            else:
                d = reprice(traces, lopo_out[name], name, chosen_all, cost, measured)
                fb = full_thinking(traces, cost, measured)
            cells.append(f"{d.J.mean() / 1e3:.1f} ({f1(1 - d.J.sum() / fb.J.sum())})")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")

    # R1: a joule budget is a token cap; transfer across GPUs
    lines += ["", "## 5. R1: a joule budget per answer is a token cap, and it differs per GPU", "",
              "Thinking tokens T reached by a thinking budget B (prompt 300 tokens). The accuracy-optimal cap is a "
              "property of the traces (tokens), not of the GPU, so a budget calibrated in tokens transfers between GPUs "
              "unchanged, while the same joule budget lands on different caps.", "",
              "| Budget B (kJ) | " + " | ".join(f"T on {n}" for n in costs) + " |", "|---|" + "---|" * len(costs)]
    for B in (25, 50, 75, 100, 150, 200):
        cells = []
        for c in costs.values():
            P = 300
            disc = (c.a + c.b * P) ** 2 + 2 * c.b * B * 1e3
            T = (-(c.a + c.b * P) + np.sqrt(disc)) / c.b
            cells.append(f"{T / 1e3:.1f}k")
        lines.append(f"| {B} | " + " | ".join(cells) + " |")

    lines += ["", "Notes:",
              "- A stop at probe k emits the probe's ≤24-token greedy answer; a trace a rule never stops keeps its "
              "original answer, including its written solution, priced with c(L). Caps probe only once, at the cap.",
              "- The probes are spaced 1,024 tokens apart, so R5 (probe only while probes cost ≤ 2% of thinking) never "
              "binds: a probe costs (1 + m)·c(L) with m ≈ 3–5, about 0.5% of the 1,024 tokens before it.",
              "- R1 and R4's trigger are thresholds on position, so γ only relabels them (a monotone map of L). R4's "
              "grid is every 1k tokens, converted to γ cost units at a 300-token prompt, so all γ see the same "
              "positions; residual R4 differences come from prompt lengths. γ acts through R2's threshold shape, "
              "R3's window and R6's combination.",
              "- 'oracle: first correct probe, else first probe' also gives up at the first probe on traces whose "
              "probes are never right and whose final answer is wrong: the ceiling for any rule on this probe grid.",
              "- EAT (entropy right after `</think>`) is 0 for Qwen3 here and is not used (memo §2).",
              "- Prompt prefill is the same for every policy and is left out; thinking off is not a policy here.",
              "- Command: `python analysis/stop_rules_probes.py`"]
    write_md(RESULTS / "tables" / "E2_stop_rules.md", lines)
    plot(frontier, lopo_out, full, cap16, traces, pro)


def reprice(traces, df_lopo, name, chosen, cost, measured):
    """Re-price a policy's LOPO decisions under another cost model: rebuild the per-fold chosen policy."""
    base = name.split(" g=")[0]
    g = int(name.split(" g=")[1]) if " g=" in name else None
    problems = sorted({t["problem_id"] for t in traces})
    if name in ("agree-twice", "oracle", "oracle+giveup"):
        pol = {"agree-twice": pol_agree(), "oracle": pol_oracle(), "oracle+giveup": pol_oracle(True)}[name]
        return evaluate(traces, pol, cost, True, measured)
    out = []
    for p in problems:
        lab = _FOLD_CHOICE[name][p]
        pol = _make(base, lab, g)
        sub = [t for t in traces if t["problem_id"] == p]
        out.append(evaluate(sub, pol, cost, base != "cap", measured))
    return pd.concat(out)


_FOLD_CHOICE = {}
_PRO = []  # the PRO 5000 cost model the give-up grid was expressed with


def _make(base, lab, g):
    kv = dict(x.split("=") for x in lab.split(","))
    num = lambda s: float(s[:-1]) * 1024 if s.endswith("k") else float(s)  # noqa: E731
    if base == "cap":
        return pol_cap(int(num(kv["T"])))
    if base == "R2":
        return pol_r2(float(kv["tau0"]), g)
    if base == "R3":
        return pol_r3(num(kv["W"]), g)
    if base == "R4":
        return pol_r4(_PRO[0].Eg(REF_P + num(kv["Bg"]), g), g)
    if base == "R6":
        return pol_r6(float(kv["tau0"]), _PRO[0].Eg(REF_P + num(kv["Bg"]), g), g)
    raise ValueError(base)


def plot(frontier, lopo_out, full, cap16, traces, pro):
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=160)
    kj = lambda d: d.J.mean() / 1e3  # noqa: E731
    acc = lambda d: 100 * d.correct.mean()  # noqa: E731
    pts = sorted((kj(d), acc(d)) for d in frontier["cap"].values())
    ax.plot(*zip(*pts), color=INK_2, lw=2, label="fixed token cap (2k–31k)")
    for name, col, lab in (("R2 g=0", SERIES[0], "R2 confidence, token rule (γ=0)"),
                           ("R2 g=1", SERIES[1], "R2 confidence, energy-shaped (γ=1)")):
        pts = sorted((kj(d), acc(d)) for d in frontier[name].values())
        ax.plot(*zip(*pts), color=col, lw=2, marker="o", ms=4, label=lab)
    marks = [("full thinking", full, INK, "s", (-10, -16)), ("16k cap", cap16, INK_2, "D", (-14, -16)),
             ("R6 give-up + confidence (LOPO)", lopo_out["R6 g=1"], SERIES[1], "*", (-60, 12)),
             ("agree-twice", lopo_out["agree-twice"], SERIES[2], "^", (8, -4)),
             ("oracle", lopo_out["oracle"], INK_2, "x", (8, 4)),
             ("oracle with give-up (ceiling)", lopo_out["oracle+giveup"], INK_2, "x", (8, -4))]
    if "probe-LR" in lopo_out:
        marks.append(("hidden-state probe (LOPO)", lopo_out["probe-LR"], SERIES[2], "P", (-40, -18)))
    for lab, d, col, m, off in marks:
        ax.scatter(kj(d), acc(d), color=col, marker=m, s=70 if m != "*" else 160, zorder=5,
                   edgecolor="white" if m != "x" else None, linewidth=1.5)
        ax.annotate(lab, (kj(d), acc(d)), textcoords="offset points", xytext=off, fontsize=8, color=INK)
    style(ax, "Energy per answer (kJ, PRO 5000 pricing)", "Accuracy (%)")
    ax.legend(frameon=False, fontsize=8, loc="lower right", labelcolor=INK)
    ax.set_ylim(10, 78)
    ax.set_title("Stopping rules on 120 AIME thinking traces (in-sample sweeps; markers are LOPO points)",
                 fontsize=9, color=INK)
    fig.tight_layout()
    out = RESULTS / "figures" / "E2_stop_rules.png"
    fig.savefig(out)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
