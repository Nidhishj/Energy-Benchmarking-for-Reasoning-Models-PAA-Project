"""CUDA-graph ablation (scripts/run_graphs_ada0.sh), one GPU (RTX 6000 Ada GPU 0), all arms from one queue.

Qwen3-8B: DynamicCache / + graph / in-place cache / in-place + graph.
Nemotron-Nano-9B-v2 (in-place KV + GQA, unused causal mask skipped): positions on the GPU (a host sync in every
Mamba layer, as generate() runs it) / positions on the CPU / CPU positions + graph.

  1. Full decode step per arm and context: J, ms, change vs the first arm.
  2. Components per arm at 1k and 32k (mJ; µs) and %Capture.
  3. A 32k-token answer: the full step integrated over L = 0 .. 32k (trapezoid, flat below the first context).

Usage:
  python analysis/analyze_graphs.py --qwen R1 R2 R3 R4 --nemotron R5 R6 R7 [--gate <repro_check.md>] --out Graphs_ada0
"""

import argparse
from pathlib import Path

from common import RESULTS, load_run, write_md

QWEN_NAMES = ["DynamicCache", "DynamicCache + graph", "in-place cache", "in-place cache + graph"]
NEMO_NAMES = ["positions on GPU (host syncs)", "positions on CPU", "positions on CPU + graph"]
COUNTS = {"m": 27, "f": 25, "a": 4}


def per_call(run_dir):
    run, session, df = load_run(Path(run_dir))
    err = df[df.method == "error"] if "method" in df else df.iloc[0:0]
    df = df[df.method == "clear"].copy()
    df["mJ"] = (df.E_end_mJ - df.E_start_mJ) / df.N
    df["us"] = 1e6 * df.dur_s / df.N
    g = df.groupby(["context", "component"]).agg(mJ=("mJ", "mean"), sd=("mJ", "std"), us=("us", "mean"))
    return run, session, g, err


def get(g, L, c, col="mJ"):
    return g.loc[(L, c), col] if (L, c) in g.index else float("nan")


def integrate(ctxs, vals, upto):
    tot, pL, pv = ctxs[0] * vals[0], ctxs[0], vals[0]
    for L, v in zip(ctxs[1:], vals[1:]):
        tot += (L - pL) * (pv + v) / 2
        pL, pv = L, v
    return tot + (upto - pL) * pv


def capture_qwen(g, L, lay):
    model = (36 * get(g, L, "layer") + get(g, L, "embed") + get(g, L, "final_norm") + get(g, L, "lm_head")) \
        / get(g, L, "full_step")
    block = sum(get(g, L, c) for c in ["input_norm", "attention", "post_norm", "mlp"]) / get(g, L, "layer")
    return model, block


def capture_nemo(g, L, lay):
    m, f, a = lay["mamba"][0], lay["mlp"][0], lay["attn"][0]
    parts = (COUNTS["m"] * get(g, L, f"m_block@{m}") + COUNTS["f"] * get(g, L, f"f_block@{f}")
             + COUNTS["a"] * get(g, L, f"a_block@{a}") + get(g, L, "embed") + get(g, L, "final_norm")
             + get(g, L, "lm_head"))
    mixer = sum(get(g, L, f"m_{c}@{m}") for c in ["in_proj", "conv", "ssm", "gnorm", "out_proj"]) \
        / get(g, L, f"m_mixer@{m}")
    return parts / get(g, L, "full_step"), mixer


def section(title, names, runs, comps, capture, cap_names, out):
    R = [per_call(r) for r in runs]
    uuids = {ses["gpu_uuid"] for _, ses, _, _ in R}
    if len(uuids) != 1:
        raise SystemExit(f"{title}: runs from different GPUs {uuids}")
    ctxs = sorted({L for L, _ in R[0][2].index})
    out += [f"## {title}", ""]
    for name, (run, ses, g, err) in zip(names, R):
        out.append(f"- {name}: `{run['run_id']}` ({run['status']}, idle {ses['idle']['mean_W']:.1f} W, "
                   f"T = {run['config']['T']})" + (f", **{len(err)} capture errors**" if len(err) else ""))
    out += ["", "### Full decode step: J (ms), change vs the first arm", "",
            "| Context | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    g0 = R[0][2]
    for L in ctxs:
        cells = []
        for i, (_, _, g, _) in enumerate(R):
            j, ms = get(g, L, "full_step") / 1e3, get(g, L, "full_step", "us") / 1e3
            d = "" if i == 0 else f", {100 * (get(g, L, 'full_step') / get(g0, L, 'full_step') - 1):+.1f}%"
            cells.append(f"{j:.2f} J ({ms:.1f} ms){d}")
        out.append(f"| {L} | " + " | ".join(cells) + " |")
    last = ctxs[-1]
    out += ["", f"### A {last}-token answer (full step integrated over L = 0 .. {last})", "",
            "| Arm | kJ | vs first arm | minutes |", "|---|---|---|---|"]
    t0 = None
    for name, (_, _, g, _) in zip(names, R):
        kj = integrate(ctxs, [get(g, L, "full_step") for L in ctxs], last) / 1e6
        mins = integrate(ctxs, [get(g, L, "full_step", "us") for L in ctxs], last) / 1e6 / 60
        t0 = kj if t0 is None else t0
        out.append(f"| {name} | {kj:.0f} | {'—' if t0 == kj else f'{100 * (kj / t0 - 1):+.1f}%'} | {mins:.1f} |")
    for L in [c for c in (1024, last) if c in ctxs]:
        out += ["", f"### Components at L = {L}: mJ per call (µs)", "",
                "| Component | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        for c in comps(R[0][0]["config"]):
            out.append(f"| {c} | " + " | ".join(f"{get(g, L, c):.1f} ({get(g, L, c, 'us'):.0f})" for _, _, g, _ in R)
                       + " |")
        caps = [capture(g, L, R[0][0]["config"].get("layers")) for _, _, g, _ in R]
        for k, cname in enumerate(cap_names):
            out.append(f"| *{cname}* | " + " | ".join(f"{100 * c[k]:.1f}%" for c in caps) + " |")
    worst = max(100 * (g.sd / g.mJ).max() for _, _, g, _ in R)
    out += ["", f"Largest trial-to-trial std/mean in this section: {worst:.1f}%.", ""]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--qwen", nargs=4, required=True)
    ap.add_argument("--nemotron", nargs=3, required=True)
    ap.add_argument("--gate")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    out = ["# CUDA-graph ablation: CPU launch overhead in decode (RTX 6000 Ada, GPU 0)", "",
           "A CUDA graph records one call of a component and replays it with one launch: the same kernels on the same "
           "inputs, without Python and per-kernel launch cost. Graph vs no graph = the CPU launch overhead. All graph "
           "replays give the same logits as the normal step (results/logs/graph_check_qwen_20261203.log, "
           "results/logs/mamba/graph_check_20261203.log). All arms ran in one queue on one GPU, I-11 text, T = 10.", ""]
    if a.gate:
        out += ["**Repro gate (GPU 0 vs 28 Oct): failed at 6.9%** (all six lower; same time per token, ~5% lower power "
                "at ~10 °C lower temperature than the throttled reference). Decision 2026-12-03: continue; these joules "
                "are compared only within this queue, never with older GPU 0 runs.", ""]
    section("Qwen3-8B", QWEN_NAMES, a.qwen,
            lambda cfg: ["input_norm", "attention", "post_norm", "mlp", "layer", "embed", "final_norm", "lm_head",
                         "full_step"],
            capture_qwen, ["model %Capture", "block %Capture"], out)
    section("Nemotron-Nano-9B-v2 (in-place KV + GQA)", NEMO_NAMES, a.nemotron,
            lambda cfg: [f"m_{c}@{cfg['layers']['mamba'][0]}" for c in
                         ["block", "norm", "mixer", "in_proj", "conv", "ssm", "gnorm", "out_proj"]]
            + [f"f_{c}@{cfg['layers']['mlp'][0]}" for c in ["block", "mixer"]]
            + [f"a_{c}@{cfg['layers']['attn'][0]}" for c in ["block", "mixer", "sdpa"]]
            + ["embed", "final_norm", "lm_head", "full_step"],
            capture_nemo, ["model %Capture", "Mamba mixer %Capture"], out)
    out += ["Joules are only comparable within this GPU and this queue; the % changes transfer."]
    path = RESULTS / "tables" / f"{a.out}.md"
    write_md(path, out)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
