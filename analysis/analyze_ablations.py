"""Phase 3 ablations of the Exp A replay (one decode step at context L, Qwen3-8B, layer 18), all on ONE GPU:

  1. Attention kernel: eager attention and forced SDPA backends (math / flash / efficient / cudnn) vs the baseline
     (SDPA, PyTorch picks the kernel): mJ and µs per call of attention and of the full step, change vs baseline,
     attention share of the step (36 x attention / full step). Backends that produced only error rows are reported
     as "cannot run" with the error and, if the run log is given, PyTorch's reason.
  2. Measurement method: counter read without torch.cuda.synchronize (--no-sync) and per-layer components cycled over
     all 36 layers instead of replaying layer 18 (--cycle-layers), vs a complete synced one-layer run of the same
     trace (all 9 components) and the baseline (4 components). CLEAR checks as in analyze_a_decode.py:
     block %Capture = (input_norm + attention + post_norm + mlp) / layer;
     model %Capture = (36 x layer + embed + final_norm + lm_head) / full_step.
  3. Optional: live teacher-forced decode with eager attention vs SDPA, J/token per 512-token window.

Usage:
  python analysis/analyze_ablations.py --base results/runs/A_decode_p3base/<run> \
      --eager results/runs/A_decode_eager/<run> --sdpa results/runs/A_decode_sdpa_*/<run> \
      --logs results/logs/phase3_pro5000_20261127 \
      --nosync results/runs/A_decode_nosync/<run> --cycled results/runs/A_decode_cycled/<run> \
      --ref results/runs/A_decode/<complete PRO 5000 run> [--other-layers <layer0 run> <layer35 run>] \
      [--live-sdpa <Live_trace_dyn run> --live-eager <Live_trace_I11_eager run>] --out P3_ablations_pro5000
"""

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analysis.common import RESULTS, load_run, write_md  # noqa: E402

N_LAYERS = 36
COMP9 = ["input_norm", "attention", "post_norm", "mlp", "layer", "embed", "final_norm", "lm_head", "full_step"]


def replay(run_dir):
    run, session, df = load_run(Path(run_dir))
    err = df[df.method == "error"] if "error" in df else df.iloc[:0]
    df = df[df.method == "clear"].copy()
    if len(df):
        df["mJ"] = (df.E_end_mJ - df.E_start_mJ) / df.N
        df["us"] = 1e6 * df.dur_s / df.N
        out = df.groupby(["context", "component"]).agg(mJ=("mJ", "mean"), sd=("mJ", "std"), us=("us", "mean"),
                                                       n=("mJ", "size"), temp=("temp_C", "mean"))
    else:
        out = None
    return dict(run=run, sess=session, v=out, err=err)


def live(run_dir):
    run, session, df = load_run(Path(run_dir))
    df = df[df.method == "live_window"].copy()
    df["J_tok"] = (df.E_end_mJ - df.E_start_mJ) / df.n_tokens / 1e3
    df["ms_tok"] = 1e3 * df.dur_s / df.n_tokens
    return dict(run=run, sess=session, df=df.set_index("window_start").sort_index())


def has(r, L, c):
    return r["v"] is not None and (L, c) in r["v"].index


def pct(a, b):
    return f"{100 * (b / a - 1):+.1f}%"


def cv(x):
    return f"{100 * x.sd / x.mJ:.1f}%"


def capture(v, L):
    """Block and model %Capture and 36 x layer / full step, for a run with all 9 components (else None)."""
    g = {c: v.loc[(L, c)].mJ for c in COMP9 if (L, c) in v.index}
    blk = (g["input_norm"] + g["attention"] + g["post_norm"] + g["mlp"]) / g["layer"] \
        if all(c in g for c in ["input_norm", "attention", "post_norm", "mlp", "layer"]) else None
    mdl = (N_LAYERS * g["layer"] + g["embed"] + g["final_norm"] + g["lm_head"]) / g["full_step"] \
        if all(c in g for c in ["layer", "embed", "final_norm", "lm_head", "full_step"]) else None
    lay = N_LAYERS * g["layer"] / g["full_step"] if "layer" in g and "full_step" in g else None
    return blk, mdl, lay


def log_reasons(log_dir, experiment):
    """PyTorch's reasons for refusing an SDPA kernel, from the run log (UserWarning lines that state a cause)."""
    p = Path(log_dir) / f"{experiment}.log" if log_dir else None
    if not p or not p.exists():
        return []
    seen = []
    for m in re.finditer(r"UserWarning: (.*?) \(Triggered", p.read_text()):
        s = m.group(1)
        if "not used because" in s or "runtime disabled" in s:
            continue
        s = re.sub(r"Key sizes\(\): \[1, 8, \d+, 128\], Value sizes\(\): \[1, 8, \d+, 128\]",
                   "Key/Value sizes(): [1, 8, L+1, 128]", s)
        s = s.split(" To broadcast")[0]
        if s not in seen:
            seen.append(s)
    return seen


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="A_decode_p3base run (SDPA, default kernel, synced, layer 18)")
    ap.add_argument("--eager", required=True)
    ap.add_argument("--sdpa", nargs="+", required=True, help="A_decode_sdpa_<backend> runs")
    ap.add_argument("--logs", help="directory with <experiment>.log files of these runs (for error reasons)")
    ap.add_argument("--nosync", required=True)
    ap.add_argument("--cycled", required=True)
    ap.add_argument("--ref", required=True, help="complete synced one-layer run of the same trace, all 9 components")
    ap.add_argument("--other-layers", nargs="*", default=[], help="replays of other single layers (same trace)")
    ap.add_argument("--live-sdpa")
    ap.add_argument("--live-eager")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    base = replay(a.base)
    eager = replay(a.eager)
    sdpa = [replay(d) for d in a.sdpa]
    nos, cyc, ref = replay(a.nosync), replay(a.cycled), replay(a.ref)
    others = [replay(d) for d in a.other_layers]
    allr = [base, eager, nos, cyc, ref] + sdpa + others
    lives = [live(d) for d in (a.live_sdpa, a.live_eager) if d]
    gpus = {r["sess"]["gpu_uuid"] for r in allr + lives}
    if len(gpus) != 1:
        raise SystemExit(f"runs come from different physical GPUs {gpus}: never mix joules across GPUs")
    traces = {(r["run"]["config"]["problem_id"], r["run"]["config"]["trace_trial"]) for r in allr + lives}
    if len(traces) != 1:
        raise SystemExit(f"runs replay different traces {traces}")
    bc = base["run"]["config"]

    L = [f"# Phase 3 ablations: attention kernel and measurement method ({base['sess']['gpu_name']})", "",
         f"GPU `…{base['sess']['gpu_uuid'][-8:]}`, Qwen3-8B bf16, trace {bc['problem_id']} t{bc['trace_trial']} "
         f"(thinking on), layer {bc['layer']}, DynamicCache. One call = one module (or the whole model forward) "
         f"for one new token with L tokens in the KV cache. Raw mJ per call (std/mean over trials).", "", "Runs:", ""]
    for name, r in [("baseline (SDPA, default kernel)", base), ("eager attention", eager)] + \
            [(f"SDPA forced to {r['run']['config']['sdpa_backend']}", r) for r in sdpa] + \
            [("no sync before counter reads", nos), ("layers cycled", cyc), ("reference, all 9 components", ref)] + \
            [(f"single layer {r['run']['config']['layer']}", r) for r in others] + \
            [(f"live, {r['run']['config']['attn_impl']}", r) for r in lives]:
        rc = r["run"]["config"]
        extra = f", T = {rc['T']}, contexts {rc['contexts']}" if "T" in rc else ""
        L.append(f"- {name}: `{r['run']['run_id']}` ({r['run']['status']}), idle {r['sess']['idle']['mean_W']:.1f} W"
                 f"{extra}")

    # 1. Attention kernel
    impls = [("SDPA default (baseline)", base), ("eager", eager)] + \
        [(f"SDPA {r['run']['config']['sdpa_backend']}", r) for r in sdpa]
    ok = [(n, r) for n, r in impls if r["v"] is not None]
    ctxs = sorted({Lc for _, r in ok for Lc, _ in r["v"].index})
    L += ["", "## 1. Attention kernel", "",
          "### Attention module, per call: mJ (std/mean), µs, change in mJ vs baseline", "",
          "| Context | " + " | ".join(n for n, _ in ok) + " |", "|---|" + "---|" * len(ok)]
    for Lc in ctxs:
        cells = []
        for n, r in ok:
            if not has(r, Lc, "attention"):
                cells.append("–")
                continue
            x = r["v"].loc[(Lc, "attention")]
            d = "" if r is base or not has(base, Lc, "attention") else \
                f", {pct(base['v'].loc[(Lc, 'attention')].mJ, x.mJ)}"
            cells.append(f"{x.mJ:.1f} ({cv(x)}), {x.us:.0f} µs{d}")
        L.append(f"| {Lc} | " + " | ".join(cells) + " |")
    L += ["", "### Full step (whole model, one token): J/token, ms/token, mean W, change vs baseline; attention share "
          "= 36 × attention / full step", "",
          "| Context | " + " | ".join(n for n, _ in ok) + " |", "|---|" + "---|" * len(ok)]
    for Lc in ctxs:
        cells = []
        for n, r in ok:
            if not has(r, Lc, "full_step"):
                cells.append("–")
                continue
            f = r["v"].loc[(Lc, "full_step")]
            d = "" if r is base or not has(base, Lc, "full_step") else \
                f", {pct(base['v'].loc[(Lc, 'full_step')].mJ, f.mJ)}"
            sh = f", share {100 * N_LAYERS * r['v'].loc[(Lc, 'attention')].mJ / f.mJ:.0f}%" \
                if has(r, Lc, "attention") else ""
            cells.append(f"{f.mJ / 1e3:.2f} J ({cv(f)}), {f.us / 1e3:.1f} ms, {f.mJ / f.us * 1e3:.0f} W{d}{sh}")
        L.append(f"| {Lc} | " + " | ".join(cells) + " |")
    failed = [(n, r) for n, r in impls if len(r["err"])]
    if failed:
        L += ["", "### Backends that cannot run", ""]
        for n, r in failed:
            e = r["err"]
            msgs = sorted(set(e.error))
            L.append(f"- **{n}** (`{r['run']['run_id']}`): cannot run at any context "
                     f"({', '.join(str(c) for c in sorted(set(e.context)))}; components "
                     f"{', '.join(sorted(set(e.component)))}): \"{'; '.join(msgs)}\". "
                     + (f"PyTorch's reason (run log): \"{' / '.join(log_reasons(a.logs, r['run']['experiment']))}\""
                        if log_reasons(a.logs, r["run"]["experiment"]) else ""))

    # 2. Measurement method
    mctx = sorted({Lc for Lc, _ in nos["v"].index} & {Lc for Lc, _ in cyc["v"].index})
    cols = [("reference (sync, layer 18)", ref), ("baseline (sync, layer 18)", base), ("no sync", nos),
            ("cycled (sync, 36 layers)", cyc)] + [(f"layer {r['run']['config']['layer']}", r) for r in others]
    L += ["", "## 2. Measurement method: no sync, cycling over all layers", "",
          f"mJ per call (std/mean), µs per call; change in mJ vs the reference run "
          f"`{ref['run']['run_id']}` (same GPU, same trace, synced, layer 18, all 9 components, "
          f"T = {ref['run']['config']['T']}).", ""]
    for Lc in mctx:
        L += [f"**L = {Lc}**", "", "| Component | " + " | ".join(n for n, _ in cols) + " |",
              "|---|" + "---|" * len(cols)]
        for c in COMP9:
            cells = []
            for n, r in cols:
                if not has(r, Lc, c):
                    cells.append("–")
                    continue
                x = r["v"].loc[(Lc, c)]
                d = "" if r is ref else f", {pct(ref['v'].loc[(Lc, c)].mJ, x.mJ)}"
                cells.append(f"{x.mJ:.1f} ({cv(x)}), {x.us:.0f} µs{d}")
            L.append(f"| {c} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["### CLEAR checks", "",
          "| Context | Run | Block %Capture | Model %Capture | 36 × layer / full step |", "|---|---|---|---|---|"]
    for Lc in mctx:
        for n, r in cols[:4]:
            blk, mdl, lay = capture(r["v"], Lc)
            f = (lambda x: f"{100 * x:.1f}%" if x is not None else "– (components not measured)")
            L.append(f"| {Lc} | {n} | {f(blk)} | {f(mdl)} | {f(lay)} |")
    dev = {n: max(abs(r["v"].loc[(Lc, c)].mJ / ref["v"].loc[(Lc, c)].mJ - 1) for Lc in mctx
                  for c in ["attention", "mlp", "layer", "full_step"]) for n, r in [("no sync", nos), ("cycled", cyc)]}
    cap = {n: [capture(r["v"], Lc)[1] - capture(ref["v"], Lc)[1] for Lc in mctx]
           for n, r in [("no sync", nos), ("cycled", cyc)]}
    L += ["", "Summary: largest change vs the reference for attention / MLP / layer / full step: "
          + ", ".join(f"{n} {100 * d:.1f}%" for n, d in dev.items())
          + "; model %Capture change vs the reference (points, per context "
          + ", ".join(str(c) for c in mctx) + "): "
          + ", ".join(f"{n} " + " / ".join(f"{100 * x:+.1f}" for x in v) for n, v in cap.items()) + "."]

    # 3. Live
    if a.live_sdpa and a.live_eager:
        ls, le = lives
        common = ls["df"].index.intersection(le["df"].index)
        L += ["", "## 3. Live decode (teacher-forced, 512-token windows): eager vs SDPA", "",
              "J/token (ms/token) of the window that starts at or just below L (windows both runs have); replayed "
              "full step for comparison.", "",
              "| Context | Window | Live SDPA | Live eager | Live change | Replay SDPA | Replay eager | "
              "Replay / live, SDPA | Replay / live, eager |", "|---|---|---|---|---|---|---|---|---|"]
        for Lc in [c for c in ctxs if common.min() <= c <= le["df"].window_end.max()]:
            w = common[common <= Lc].max()
            s, e = ls["df"].loc[w], le["df"].loc[w]
            rs = base["v"].loc[(Lc, "full_step")] if has(base, Lc, "full_step") else None
            re_ = eager["v"].loc[(Lc, "full_step")] if has(eager, Lc, "full_step") else None
            L.append(f"| {Lc} | {int(w)}–{int(s.window_end)} | {s.J_tok:.2f} ({s.ms_tok:.1f}) | "
                     f"{e.J_tok:.2f} ({e.ms_tok:.1f}) | {pct(s.J_tok, e.J_tok)} | "
                     + (f"{rs.mJ / 1e3:.2f} ({rs.us / 1e3:.1f})" if rs is not None else "–") + " | "
                     + (f"{re_.mJ / 1e3:.2f} ({re_.us / 1e3:.1f})" if re_ is not None else "–") + " | "
                     + (f"{100 * rs.mJ / 1e3 / s.J_tok:.0f}%" if rs is not None else "–") + " | "
                     + (f"{100 * re_.mJ / 1e3 / e.J_tok:.0f}%" if re_ is not None else "–") + " |")
        es = (ls["df"].loc[common].E_end_mJ - ls["df"].loc[common].E_start_mJ).sum() / 1e6
        ee = (le["df"].loc[common].E_end_mJ - le["df"].loc[common].E_start_mJ).sum() / 1e6
        ts, te = ls["df"].loc[common].dur_s.sum(), le["df"].loc[common].dur_s.sum()
        L += ["", f"**Common part of the trace, live ({len(common)} windows, tokens {int(common.min())}–"
              f"{int(le['df'].loc[common.max()].window_end)}):** SDPA {es:.0f} kJ → eager {ee:.0f} kJ "
              f"({pct(es, ee)}), {ts / 60:.1f} → {te / 60:.1f} min ({pct(ts, te)}). Mean power over these windows: "
              f"SDPA {es * 1e3 / ts:.0f} W, eager {ee * 1e3 / te:.0f} W (board limit "
              f"{ls['sess'].get('power_limit_W', float('nan')):.0f} W), so on this card live energy differences "
              f"are time differences."]

    L += ["", "Notes:",
          "- Baseline = `attn_implementation=\"sdpa\"` with all SDPA backends enabled. Forcing flash reproduces it "
          "(compare columns), consistent with flash being the kernel PyTorch picks for this decode step; the "
          "remaining gap is of the size of the run-to-run differences in P3_expb_pairs_pro5000 table 4 (the "
          "baseline attention cell at L = 1024 is ~9% above other measurements of the same trace).",
          "- Eager = transformers' matmul + softmax attention (no SDPA); SDPA math = PyTorch's reference "
          "implementation; both compute the full score matrix with separate matmul and softmax kernels, and their "
          "extra cost grows with L.",
          "- Efficient / cuDNN failed for every cell, so no energy exists for them: the memory-efficient kernel "
          "needs equal query and key/value head counts (Qwen3-8B uses GQA, 32 query / 8 KV heads), and cuDNN "
          "attention does not accept query length 1 (a decode step). Error text from measurements.jsonl, reason "
          "from the run log.",
          "- No sync: N is set from a synced timing probe, but each trial's counter and clock are read without "
          "waiting for the GPU, so work still queued at the end read is not counted. Only lm_head (the one "
          "module that is not launch-bound) moves much: −28% in both mJ and µs per call, with std/mean 12–14% "
          "instead of ~1.6%. Cycled: call i replays layer i mod 36 with that layer's own inputs and KV "
          "cache, so per-layer components are the mean over all layers; embed / final_norm / lm_head / full_step "
          "are not per-layer and are measured as in the reference. The norm cells (~2.4 mJ, std/mean 2–6%) move by up "
          "to ±10% in both runs, including final_norm, which is not cycled, so that is session-level noise.",
          "- %Capture below 100% is therefore not explained by either fix: the block and model %Capture of the "
          "cycled and no-sync runs stay within ~2 points of the reference; the remainder is the step's glue "
          "(residual adds, mask/rotary set-up, Python overhead), see analyze_a_decode.py.",
          "- Reference and baseline are different sessions (2026-11-18 vs 2026-11-27); the same-trace repeat "
          "differences in P3_expb_pairs_pro5000 table 4 are the noise scale for comparing them.",
          "- Live = one forward per token with logits (no sampling); the eager live run stops at 16384 tokens."]
    L += ["", "Command: `python " + " ".join(Path(x).as_posix() if i else "analysis/" + Path(x).name
                                       for i, x in enumerate(sys.argv)) + "`"]
    write_md(RESULTS / "tables" / f"{a.out}.md", L)


if __name__ == "__main__":
    main()
