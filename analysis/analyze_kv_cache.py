"""Phase 3 KV-cache ablation: DynamicCache (torch.cat every step) vs the cache written in place (llm/inplace_cache.py).

Two tables from runs of ONE GPU and one session:
  1. Replay (Exp A runner): mJ per call of attention / MLP / layer and the full step, both caches, per context.
     Attention share of the step = 36 x attention / full step.
  2. Live teacher-forced decode of the same trace: J/token and ms/token per 512-token window, both caches, at the
     replay contexts, with the replayed full step next to it (live vs replay), plus the whole-trace energy.

Usage:
  python analysis/analyze_kv_cache.py --base <A_decode_p3base run> --inplace <A_decode_inplace run> \
      --live-dyn <Live_trace_dyn run> --live-inplace <Live_trace_inplace run> --out P3_kv_cache_ada
"""

import argparse
from pathlib import Path

from common import RESULTS, load_run, write_md

N_LAYERS = 36


def replay(run_dir):
    run, session, df = load_run(Path(run_dir))
    df = df[df.method == "clear"].copy()
    df["mJ"] = (df.E_end_mJ - df.E_start_mJ) / df.N
    df["us"] = 1e6 * df.dur_s / df.N
    g = df.groupby(["context", "component"])
    out = g.agg(mJ=("mJ", "mean"), sd=("mJ", "std"), us=("us", "mean"), n=("mJ", "size"))
    return run, session, out


def live(run_dir):
    run, session, df = load_run(Path(run_dir))
    df = df[df.method == "live_window"].copy()
    df["J_tok"] = (df.E_end_mJ - df.E_start_mJ) / df.n_tokens / 1e3
    df["ms_tok"] = 1e3 * df.dur_s / df.n_tokens
    return run, session, df.set_index("window_start").sort_index()


def nearest(df, L):
    """Live window that contains context L (window [s, s+512) with s <= L), else the closest one."""
    below = df.index[df.index <= L]
    return df.loc[below.max()] if len(below) else df.iloc[0]


def pct(a, b):
    return f"{100 * (b / a - 1):+.0f}%"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--inplace", required=True)
    ap.add_argument("--live-dyn", required=True)
    ap.add_argument("--live-inplace", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rb, sb, b = replay(a.base)
    ri, si, i = replay(a.inplace)
    rld, sld, ld = live(a.live_dyn)
    rli, sli, li = live(a.live_inplace)
    gpus = {s["gpu_uuid"] for s in (sb, si, sld, sli)}
    if len(gpus) != 1:
        raise SystemExit(f"runs come from different physical GPUs {gpus}: never mix joules across GPUs")
    ctxs = sorted({L for L, _ in b.index} & {L for L, _ in i.index})

    L = [f"# Phase 3: KV cache written in place vs DynamicCache ({sb['gpu_name']})", ""]
    L += [f"GPU `…{sb['gpu_uuid'][-8:]}`, trace {rb['config']['problem_id']} t{rb['config']['trace_trial']}, "
          f"layer {rb['config']['layer']}, bf16, {rb['config']['attn_impl']}, T = {rb['config']['T']}.", ""]
    L += ["Runs:", ""]
    for name, r, s in [("replay, DynamicCache", rb, sb), ("replay, in place", ri, si),
                       ("live, DynamicCache", rld, sld), ("live, in place", rli, sli)]:
        L.append(f"- {name}: `{r['run_id']}` ({r['status']}), idle {s['idle']['mean_W']:.1f} W")
    L += ["", "## 1. Replay (CLEAR, one decode step at context L): mJ per call (std/mean), raw", "",
          "| Context | Attention dyn → in place | MLP dyn → in place | Layer dyn → in place | "
          "Full step J/token dyn → in place | Attention share dyn → in place |",
          "|---|---|---|---|---|---|"]
    for c in ctxs:
        cells = []
        for comp in ["attention", "mlp", "layer"]:
            x, y = b.loc[(c, comp)], i.loc[(c, comp)]
            cells.append(f"{x.mJ:.1f} ({100 * x.sd / x.mJ:.0f}%) → {y.mJ:.1f} ({100 * y.sd / y.mJ:.0f}%), "
                         f"{pct(x.mJ, y.mJ)}")
        fx, fy = b.loc[(c, "full_step")], i.loc[(c, "full_step")]
        cells.append(f"{fx.mJ / 1e3:.2f} → {fy.mJ / 1e3:.2f}, {pct(fx.mJ, fy.mJ)}")
        sx = N_LAYERS * b.loc[(c, "attention")].mJ / fx.mJ
        sy = N_LAYERS * i.loc[(c, "attention")].mJ / fy.mJ
        cells.append(f"{100 * sx:.0f}% → {100 * sy:.0f}%")
        L.append(f"| {c} | " + " | ".join(cells) + " |")

    L += ["", "## 2. Live decode (teacher-forced, 512-token windows) vs the replayed full step", "",
          "J/token (ms/token). The live window is the one that starts at or just below the context.", "",
          "| Context | Live dyn | Live in place | Live change | Replay dyn | Replay in place | "
          "Replay / live, dyn | Replay / live, in place |",
          "|---|---|---|---|---|---|---|---|"]
    for c in ctxs:
        wd, wi = nearest(ld, c), nearest(li, c)
        fx, fy = b.loc[(c, "full_step")], i.loc[(c, "full_step")]
        L.append(f"| {c} | {wd.J_tok:.2f} ({wd.ms_tok:.1f}) | {wi.J_tok:.2f} ({wi.ms_tok:.1f}) | "
                 f"{pct(wd.J_tok, wi.J_tok)} | {fx.mJ / 1e3:.2f} ({fx.us / 1e3:.1f}) | "
                 f"{fy.mJ / 1e3:.2f} ({fy.us / 1e3:.1f}) | {100 * fx.mJ / 1e3 / wd.J_tok:.0f}% | "
                 f"{100 * fy.mJ / 1e3 / wi.J_tok:.0f}% |")
    last_d, last_i = ld.iloc[-1], li.iloc[-1]
    if ld.index[-1] > max(ctxs):
        L.append(f"| {int(ld.index[-1])} (last window) | {last_d.J_tok:.2f} ({last_d.ms_tok:.1f}) | "
                 f"{last_i.J_tok:.2f} ({last_i.ms_tok:.1f}) | {pct(last_d.J_tok, last_i.J_tok)} | | | | |")
    common = ld.index.intersection(li.index)
    ed = (ld.loc[common].E_end_mJ - ld.loc[common].E_start_mJ).sum() / 1e6
    ei = (li.loc[common].E_end_mJ - li.loc[common].E_start_mJ).sum() / 1e6
    td = ld.loc[common].dur_s.sum()
    ti = li.loc[common].dur_s.sum()
    n_tok = int(ld.loc[common].n_tokens.sum())
    L += ["", f"**Whole trace, live ({len(common)} windows, {n_tok} tokens):** "
          f"{ed:.0f} kJ → {ei:.0f} kJ ({pct(ed, ei)}), {td / 60:.1f} → {ti / 60:.1f} min ({pct(td, ti)}).", ""]
    L += ["Notes:",
          "- In place = `llm/inplace_cache.py`: K/V written into a preallocated buffer, no `torch.cat` copy of the "
          "cache every step. Attention includes q/k/v/o projections, norms, RoPE, the cache update and SDPA.",
          "- Attention share = 36 × layer-18 attention / full step.",
          "- Live = one forward per token with logits for that token (no sampling), synced counter reads per window.",
          "- All four runs are on the same physical GPU; joules are not comparable with other cards."]
    write_md(RESULTS / "tables" / f"{a.out}.md", L)


if __name__ == "__main__":
    main()
