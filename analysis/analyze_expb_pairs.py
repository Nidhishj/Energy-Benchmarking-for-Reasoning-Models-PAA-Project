"""Experiment B (Phase 3): at equal context L, does a decode step of a wrong answer cost more than a correct one?

Replays (Exp A runner, one decode step at context L, layer 18) of the traces of five AIME problems that the model
answered correctly in one trial and wrongly in the other (B2b_aime, thinking on), plus thinking-off traces and the
Phase-3 baseline trace (aime2025/I-11 t0, capped, wrong) as a reference. All runs from one GPU and one session.

Tables (raw mJ per call, std/mean over trials):
  1. per trace: attention / MLP / full step at each context;
  2. per class (correct, wrong, thinking off): mean ± std across traces and the spread (max - min) / mean;
  3. paired difference within each problem, (wrong - correct) / correct, with mean and range over problems;
  4. noise reference: the same trace measured twice (other session or other run of this session).

Correctness comes from the source B2b_aime runs (problem_id, trial, mode -> correct, output_len).

Usage:
  python analysis/analyze_expb_pairs.py --base results/runs/A_decode_p3base/<run> \
      --runs results/runs/A_decode_B*/20261127-* \
      --source results/runs/B2b_aime/<trial-0 run> results/runs/B2b_aime/<trial-1 run> \
      --repeat <run A> <run B> [--repeat ...] --live-repeat <Live_trace_dyn run> <Live_trace_I11_rep_dynamic run> \
      --out P3_expb_pairs_pro5000
"""

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analysis.common import GRID, INK, INK_2, RESULTS, SERIES, load_run, style, write_md  # noqa: E402

COMPS = ["attention", "mlp", "full_step"]
LABEL = {"attention": "Attention", "mlp": "MLP", "full_step": "Full step"}


def replay(run_dir):
    """Per (context, component): mean mJ per call, std, µs per call, trials, mean GPU temperature."""
    run, session, df = load_run(Path(run_dir))
    err = df[df.trial < 0] if "trial" in df else df.iloc[:0]
    df = df[df.method == "clear"].copy()
    df["mJ"] = (df.E_end_mJ - df.E_start_mJ) / df.N
    df["us"] = 1e6 * df.dur_s / df.N
    out = df.groupby(["context", "component"]).agg(mJ=("mJ", "mean"), sd=("mJ", "std"), us=("us", "mean"),
                                                   n=("mJ", "size"), temp=("temp_C", "mean"))
    return run, session, out, err


def live(run_dir):
    run, session, df = load_run(Path(run_dir))
    df = df[df.method == "live_window"].copy()
    df["J_tok"] = (df.E_end_mJ - df.E_start_mJ) / df.n_tokens / 1e3
    return run, session, df.set_index("window_start").sort_index()


def nearest(df, L):
    """Live window that contains context L (start <= L), else the first one."""
    below = df.index[df.index <= L]
    return df.loc[below.max()] if len(below) else df.iloc[0]


def cell(r):
    return f"{r.mJ:.1f} ({100 * r.sd / r.mJ:.1f}%)"


def pct(x):
    return f"{100 * x:+.1f}%"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="A_decode_p3base run (I-11 t0, reference trace)")
    ap.add_argument("--runs", nargs="+", required=True, help="A_decode_B_* and A_decode_Boff_* runs")
    ap.add_argument("--source", nargs="+", required=True, help="B2b_aime runs the traces came from")
    ap.add_argument("--repeat", nargs=2, action="append", default=[], metavar=("RUN_A", "RUN_B"),
                    help="two replays of the same trace (noise reference); can be given several times")
    ap.add_argument("--live-repeat", nargs=2, metavar=("RUN_A", "RUN_B"), help="two live runs of the same trace")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    src = {}
    for d in a.source:
        r, _, df = load_run(Path(d))
        src[r["run_id"]] = df.set_index(["problem_id", "trial", "mode"])

    traces = []
    for d in a.runs + [a.base]:
        run, sess, v, err = replay(d)
        cfg = run["config"]
        mode = cfg.get("trace_mode", "on")
        s = src[cfg["source_run"]].loc[(cfg["problem_id"], cfg["trace_trial"], mode)]
        is_base = d == a.base
        cls = "reference" if is_base else ("thinking off" if mode == "off" else
                                           ("correct" if s.correct else "wrong"))
        traces.append(dict(run=run, sess=sess, v=v, err=err, problem=cfg["problem_id"], trial=cfg["trace_trial"],
                           mode=mode, correct=bool(s.correct), out_len=int(s.output_len),
                           capped=bool(s.hit_token_cap), cls=cls))
    gpus = {t["sess"]["gpu_uuid"] for t in traces}
    if len(gpus) != 1:
        raise SystemExit(f"runs come from different physical GPUs {gpus}: never mix joules across GPUs")
    order = {"correct": 0, "wrong": 1, "thinking off": 2, "reference": 3}
    traces.sort(key=lambda t: (order[t["cls"]], t["problem"], t["trial"]))
    ctxs = sorted(set.intersection(*[{L for L, _ in t["v"].index} for t in traces if t["cls"] != "thinking off"]))
    g0 = traces[0]

    md = [f"# Phase 3, Experiment B: decode-step energy of correct vs wrong traces at equal context "
          f"({g0['sess']['gpu_name']})", "",
          f"GPU `…{g0['sess']['gpu_uuid'][-8:]}`, Qwen3-8B bf16, {g0['run']['config']['attn_impl']}, layer "
          f"{g0['run']['config']['layer']}, T = {g0['run']['config']['T']} trials per cell, DynamicCache. "
          f"One call = one module (or the whole model forward) for one new token with L tokens in the KV cache.", "",
          "Traces (correctness and length from the source B2b_aime run, same trial and mode):", "",
          "| Trace | Mode | Class | Output tokens | Replay run | Idle W | Mean GPU temp |", "|---|---|---|---|---|---|---|"]
    for t in traces:
        flag = " (hit token cap)" if t["capped"] else ""
        md.append(f"| {t['problem']} t{t['trial']} | {t['mode']} | {t['cls']}"
                  f"{' (wrong)' if t['cls'] in ('reference', 'thinking off') and not t['correct'] else ''} | "
                  f"{t['out_len']}{flag} | `{t['run']['run_id']}` ({t['run']['status']}) | "
                  f"{t['sess']['idle']['mean_W']:.1f} | {t['v'].temp.mean():.1f} °C |")
    errs = [t for t in traces if len(t["err"])]
    for t in errs:
        for e in t["err"].itertuples():
            md.append(f"\n- {t['problem']} t{t['trial']}, L = {e.context}, {e.component}: cannot run ({e.error})")

    md += ["", "## 1. Per trace: mJ per call (std/mean over trials), raw", ""]
    for c in COMPS:
        md += [f"**{LABEL[c]}**", "", "| Trace | Class | " + " | ".join(f"L = {L}" for L in ctxs) + " |",
               "|---|---|" + "---|" * len(ctxs)]
        for t in traces:
            md.append(f"| {t['problem']} t{t['trial']} ({t['mode']}) | {t['cls']} | " + " | ".join(
                cell(t["v"].loc[(L, c)]) if (L, c) in t["v"].index else "–" for L in ctxs) + " |")
        md.append("")

    md += ["## 2. Per class: mean ± std across traces (spread = (max − min) / mean)", "",
           "| L | Component | Correct | Wrong | Thinking off | I-11 t0 (reference) | Wrong − correct (class means) |",
           "|---|---|---|---|---|---|---|"]
    by_cls = {}
    for L in ctxs:
        for c in COMPS:
            cells = []
            for k in ["correct", "wrong", "thinking off"]:
                x = np.array([t["v"].loc[(L, c)].mJ for t in traces if t["cls"] == k and (L, c) in t["v"].index])
                by_cls[(L, c, k)] = x
                cells.append(f"{x.mean():.1f} ± {x.std(ddof=1):.1f}, spread {100 * np.ptp(x) / x.mean():.1f}% "
                             f"(n = {len(x)})" if len(x) > 1 else (f"{x[0]:.1f} (n = 1)" if len(x) else "–"))
            ref = [t for t in traces if t["cls"] == "reference"][0]["v"]
            cells.append(f"{ref.loc[(L, c)].mJ:.1f}" if (L, c) in ref.index else "–")
            cells.append(pct(by_cls[(L, c, 'wrong')].mean() / by_cls[(L, c, 'correct')].mean() - 1))
            md.append(f"| {L} | {LABEL[c]} | " + " | ".join(cells) + " |")

    probs = sorted({t["problem"] for t in traces if t["cls"] in ("correct", "wrong")})
    pairs = {}
    for p in probs:
        cw = {t["cls"]: t for t in traces if t["problem"] == p and t["cls"] in ("correct", "wrong")}
        if set(cw) == {"correct", "wrong"}:
            pairs[p] = cw
    md += ["", "## 3. Paired difference within each problem: (wrong − correct) / correct", "",
           "Each problem has one correct and one wrong thinking-on trace (trial in brackets: correct / wrong). "
           "Noise column: two-run error from the within-run std, ±2·sqrt(cv_w² + cv_c²)/sqrt(T), averaged over the "
           "pairs.", "",
           "| L | Component | " + " | ".join(f"{p} (t{pairs[p]['correct']['trial']}/t{pairs[p]['wrong']['trial']})"
                                           for p in pairs) + " | Mean | Range | Within-run noise (2σ) |",
           "|---|---|" + "---|" * (len(pairs) + 3)]
    diffs, over, n_cells = {}, [], 0
    for c in COMPS:
        for L in ctxs:
            d, nz = [], []
            for p, cw in pairs.items():
                w, k = cw["wrong"]["v"].loc[(L, c)], cw["correct"]["v"].loc[(L, c)]
                d.append(w.mJ / k.mJ - 1)
                nz.append(2 * np.hypot(w.sd / w.mJ, k.sd / k.mJ) / np.sqrt(min(w.n, k.n)))
            diffs[(c, L)] = np.array(d)
            over += [(x, f"{LABEL[c]} L = {L} {p} {pct(x)} (±{100 * n:.1f}%)")
                     for p, x, n in zip(pairs, d, nz) if abs(x) > n]
            n_cells += len(d)
            md.append(f"| {L} | {LABEL[c]} | " + " | ".join(pct(x) for x in d) + f" | {pct(np.mean(d))} | "
                      f"{pct(min(d))} … {pct(max(d))} | ±{100 * np.mean(nz):.1f}% |")

    md += ["", "## 4. Noise reference: the same trace measured twice", "",
           "| Repeat | Component | " + " | ".join(f"L = {L}" for L in ctxs) + " |", "|---|---|" + "---|" * len(ctxs)]
    rep_abs = {c: [] for c in COMPS}
    rep_by = {(c, L): [] for c in COMPS for L in ctxs}
    for ra, rb in a.repeat:
        A, B = replay(ra), replay(rb)
        ca, cb = A[0]["config"], B[0]["config"]
        if A[1]["gpu_uuid"] != B[1]["gpu_uuid"]:
            raise SystemExit(f"repeat {ra} / {rb} on different GPUs")
        lab = (f"{ca['problem_id']} t{ca['trace_trial']}: `{A[0]['run_id'][:15]}` {A[0]['experiment']} → "
               f"`{B[0]['run_id'][:15]}` {B[0]['experiment']}")
        for c in COMPS:
            row = []
            for L in ctxs:
                if (L, c) in A[2].index and (L, c) in B[2].index:
                    x, y = A[2].loc[(L, c)], B[2].loc[(L, c)]
                    rep_abs[c].append(abs(y.mJ / x.mJ - 1))
                    rep_by[(c, L)].append(abs(y.mJ / x.mJ - 1))
                    row.append(f"{pct(y.mJ / x.mJ - 1)} ({x.temp:.0f}→{y.temp:.0f} °C)")
                else:
                    row.append("–")
            if any(r != "–" for r in row):
                md.append(f"| {lab} | {LABEL[c]} | " + " | ".join(row) + " |")
    if a.live_repeat:
        la, lb = live(a.live_repeat[0]), live(a.live_repeat[1])
        row = [f"{100 * (nearest(lb[2], L).J_tok / nearest(la[2], L).J_tok - 1):+.2f}%" for L in ctxs]
        md.append(f"| {la[0]['config']['problem_id']} live J/token: `{la[0]['run_id'][:15]}` → "
                  f"`{lb[0]['run_id'][:15]}` | live step | " + " | ".join(row) + " |")

    md += ["", "Notes:",
           "- Cells are raw mJ per call (idle not subtracted; idle power was similar across these runs, see the trace "
           "table). Full step = whole model forward for one token with logits, so it already counts all 36 layers.",
           "- Within-run std/mean is 0.1–2.6% per cell; differences between two runs of the *same* trace (table 4) "
           "are larger than that, so the run-to-run spread, not the within-run std, is the noise floor for a "
           "wrong-vs-correct comparison.",
           "- The traces differ only in which tokens fill the KV cache and form the input; the tensor shapes and "
           "kernels are identical at equal L, so any difference would have to come from data-dependent power.",
           "- Thinking-off traces are both wrong (each hit the 8192-token cap) and only reach L = 8192. The I-11 "
           "reference trace is wrong and hit the 32768-token cap; it is not in the class means.",
           "- Same-trace repeats (table 4): full step and MLP agree to within 0.9%; single attention cells move by "
           "2–10% between runs (also within one session: the I-11 attention cell at L = 1024 in the baseline run is "
           "~9% above every other trace and above the flash rerun of the same trace, so treat it as an outlier "
           "cell). The GPU temperature during each cell is shown; the cross-session offsets coincide with ~8–12 °C "
           "hotter cells on 2026-11-27, but this is not tested further here.",
           "- Live row: whole-model J/token of the 512-token window containing L, two live runs of I-11 t0 in the "
           "same session (a repeat measured without replay).",
           "- In four of five problems the correct trace is trial 0, which was replayed first (II-11 is the "
           "exception), so order/drift and correctness are partly confounded; the run times are in the run ids."]
    fw = [t["v"].loc[(L, "full_step")].mJ / t["v"].loc[(L, "full_step")].us * 1e3 for t in traces for L in ctxs
          if (L, "full_step") in t["v"].index]
    aw = [t["v"].loc[(L, "attention")].mJ / t["v"].loc[(L, "attention")].us * 1e3 for t in traces for L in ctxs
          if (L, "attention") in t["v"].index]
    md.insert(-1, f"- Mean power during a cell (mJ / µs): full step {min(fw):.0f}–{max(fw):.0f} W, attention "
              f"{min(aw):.0f}–{max(aw):.0f} W; board power limit {g0['sess'].get('power_limit_W', float('nan')):.0f} W. "
              "The full step runs at the limit, so its energy is ≈ limit × time: a data-dependent power "
              "difference would show up as a clock/time change, which the µs per call would also show.")
    max_pair = {c: max(np.abs(diffs[(c, L)]).max() for L in ctxs) for c in COMPS}
    md += ["", "Summary: largest |wrong − correct| over problems and contexts: " + ", ".join(
        f"{LABEL[c]} {100 * max_pair[c]:.1f}%" for c in COMPS) + "; mean over problems at each L: " + ", ".join(
        f"{LABEL[c]} {pct(min(diffs[(c, L)].mean() for L in ctxs))} … {pct(max(diffs[(c, L)].mean() for L in ctxs))}"
        for c in COMPS) + ". Largest same-trace repeat difference: " + ", ".join(
        f"{LABEL[c]} {100 * max(rep_abs[c]):.1f}%" for c in COMPS if rep_abs[c]) + f". Paired cells beyond their "
        f"within-run 2σ: {len(over)} of {n_cells}, {sum(x > 0 for x, _ in over)} with wrong higher and "
        f"{sum(x < 0 for x, _ in over)} with wrong lower" + (f" ({'; '.join(t for _, t in over)})" if over else "") + "."]
    md += ["", "Command: `python " + " ".join(Path(x).as_posix() if i else "analysis/" + Path(x).name
                                       for i, x in enumerate(sys.argv)) + "`"]
    write_md(RESULTS / "tables" / f"{a.out}.md", md)

    # Figure: paired differences per component vs context, one dot per problem; grey box = largest same-trace
    # repeat difference at that context and component (table 4).
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    jit = np.linspace(-0.12, 0.12, len(pairs))
    for ax, c, col in zip(axes, COMPS, SERIES):
        ax.axhline(0, color=INK_2, lw=0.8)
        lim = 0
        for i, L in enumerate(ctxs):
            band = rep_by[(c, L)]
            if band:
                b = 100 * max(band)
                ax.add_patch(plt.Rectangle((i - 0.3, -b), 0.6, 2 * b, color=GRID, lw=0, zorder=0))
                lim = max(lim, b)
            d = 100 * diffs[(c, L)]
            ax.plot(i + jit, d, "o", color=col, ms=8, mec="white", mew=2, zorder=3)
            ax.plot([i - 0.25, i + 0.25], [d.mean()] * 2, color=INK, lw=2, zorder=4)
            lim = max(lim, np.abs(d).max())
        ax.set_ylim(-1.15 * lim, 1.15 * lim)
        ax.set_xticks(range(len(ctxs)), [f"{L // 1024}k" for L in ctxs])
        style(ax, "Context length", "Wrong − correct, same problem (%)" if c == COMPS[0] else "")
        ax.set_title(LABEL[c], fontsize=10, color=INK, loc="left")
    axes[-1].text(0.98, 0.03, "grey: largest same-trace repeat difference", transform=axes[-1].transAxes,
                  ha="right", fontsize=8, color=INK_2)
    fig.suptitle("Wrong vs correct trace at equal context: one dot per problem, black bar = mean over problems", fontsize=10,
                 color=INK, x=0.01, ha="left")
    fig.tight_layout()
    out = RESULTS / "figures" / f"{a.out}.png"
    fig.savefig(out, dpi=150)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
