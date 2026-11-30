"""Nemotron-Nano-9B-v2 attention ablation (scripts/run_nemotron_attn_ada.sh), one GPU, 2 x 2 design:
KV cache torch.cat (NVIDIA) vs in place, and repeat_kv + SDPA (NVIDIA) vs SDPA enable_gqa on the 8 KV heads.

  1. Attention block 14 per call: block / mixer / SDPA (mJ, µs) per variant and context.
  2. Full decode step per variant: J, ms, change vs NVIDIA's code (cat + repeat), attention share (4 x block / step).
  3. Where the saving comes from at each context: cache (cat -> in place) and head expansion (repeat -> gqa).
  4. Whole decode of a 32k-token answer: the measured c(L) integrated over L = 0 .. 32k (trapezoid between measured
     contexts, flat below the first one).
  5. Control (optional --main): this session's cat + repeat vs the main Nemotron_decode run (drift between sessions).

Usage:
  python analysis/analyze_nemotron_attn.py --cat-repeat R1 --cat-gqa R2 --inplace-repeat R3 --inplace-gqa R4 \
      [--main <Nemotron_decode run>] --out Nemotron_attn_ada
"""

import argparse
from pathlib import Path

from common import RESULTS, load_run, write_md

VARIANTS = [("cat_repeat", "cat + repeat_kv (NVIDIA)"), ("cat_gqa", "cat + GQA"),
            ("inplace_repeat", "in place + repeat_kv"), ("inplace_gqa", "in place + GQA")]
N_ATTN = 4


def per_call(run_dir):
    run, session, df = load_run(Path(run_dir))
    df = df[df.method == "clear"].copy()
    df["mJ"] = (df.E_end_mJ - df.E_start_mJ) / df.N
    df["us"] = 1e6 * df.dur_s / df.N
    g = df.groupby(["context", "component"]).agg(mJ=("mJ", "mean"), sd=("mJ", "std"), us=("us", "mean"))
    return run, session, g


def get(g, L, c, col="mJ"):
    return g.loc[(L, c), col] if (L, c) in g.index else float("nan")


def integrate(ctxs, vals, upto):
    """Energy of decoding tokens 1 .. upto: sum over L of c(L), c linear between measured contexts, flat below."""
    tot, prev_L, prev_v = ctxs[0] * vals[0], ctxs[0], vals[0]
    for L, v in zip(ctxs[1:], vals[1:]):
        tot += (L - prev_L) * (prev_v + v) / 2
        prev_L, prev_v = L, v
    return tot + (upto - prev_L) * prev_v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k, _ in VARIANTS:
        ap.add_argument("--" + k.replace("_", "-"), required=True)
    ap.add_argument("--main", help="main Nemotron_decode run on the same GPU (control check)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    R = {}
    for k, _ in VARIANTS:
        run, ses, g = per_call(getattr(a, k))
        cfg = run["config"]
        if f"{cfg.get('kv')}_{cfg.get('attn')}" != k:
            raise SystemExit(f"--{k}: run {run['run_id']} is kv={cfg.get('kv')} attn={cfg.get('attn')}")
        R[k] = (run, ses, g)
    uuids = {ses["gpu_uuid"] for _, ses, _ in R.values()}
    if len(uuids) != 1:
        raise SystemExit(f"runs from different GPUs {uuids}: joules are not comparable")
    run0, ses0, g0 = R["cat_repeat"]
    t = run0["config"]["layers"]["attn"][0]
    ctxs = sorted({L for L, _ in g0.index})

    out = [f"# Nemotron-Nano-9B-v2 attention ablation: KV cache and head expansion ({ses0['gpu_name']})", ""]
    out += [f"GPU `…{ses0['gpu_uuid'][-8:]}`, bf16, batch 1, T = {run0['config']['T']}, attention block {t} "
            f"(x {N_ATTN} for the model), same context text as the main Nemotron run. Runs:", ""]
    for k, name in VARIANTS:
        run, ses, _ = R[k]
        out.append(f"- {name}: `{run['run_id']}` ({run['status']}, idle {ses['idle']['mean_W']:.1f} W)")
    out += ["", "- **cat**: NVIDIA's cache, `torch.cat` of the whole K/V every step. **in place**: pre-allocated "
            "buffer, one slot written per step.",
            "- **repeat_kv**: NVIDIA's attention copies K/V from 8 to 40 heads before SDPA. **GQA**: SDPA "
            "`enable_gqa=True` reads the 8 KV heads directly (FlashAttention split-KV kernel), as transformers does for "
            "Qwen3.",
            "- All four variants reproduce the uncached model's logits (results/logs/mamba/attn_check_20261130.log).", ""]

    out += [f"## 1. Attention block {t}, one call (mJ; µs)", "",
            "| Context | " + " | ".join(f"{name}: block / mixer / SDPA" for _, name in VARIANTS) + " |",
            "|---|" + "---|" * len(VARIANTS)]
    for L in ctxs:
        cells = []
        for k, _ in VARIANTS:
            g = R[k][2]
            cells.append(f"{get(g, L, f'a_block@{t}'):.1f} / {get(g, L, f'a_mixer@{t}'):.1f} / "
                         f"{get(g, L, f'a_sdpa@{t}'):.1f} ({get(g, L, f'a_block@{t}', 'us'):.0f} µs)")
        out.append(f"| {L} | " + " | ".join(cells) + " |")

    out += ["", "## 2. Full decode step (J; ms; change vs NVIDIA's code; attention share = 4 x block / step)", "",
            "| Context | " + " | ".join(name for _, name in VARIANTS) + " |", "|---|" + "---|" * len(VARIANTS)]
    for L in ctxs:
        base = get(g0, L, "full_step")
        cells = []
        for k, _ in VARIANTS:
            g = R[k][2]
            fs = get(g, L, "full_step")
            share = N_ATTN * get(g, L, f"a_block@{t}") / fs
            d = "" if k == "cat_repeat" else f", {100 * (fs / base - 1):+.1f}%"
            cells.append(f"{fs / 1e3:.2f} J, {get(g, L, 'full_step', 'us') / 1e3:.1f} ms{d}, attn {100 * share:.0f}%")
        out.append(f"| {L} | " + " | ".join(cells) + " |")
    first, last = ctxs[0], ctxs[-1]
    out += ["", "Growth of the full step from {} to {}: ".format(first, last) + "; ".join(
        f"{name} {100 * (get(R[k][2], last, 'full_step') / get(R[k][2], first, 'full_step') - 1):+.0f}%"
        for k, name in VARIANTS) + "."]

    out += ["", "## 3. Where the saving comes from (full step, J, vs NVIDIA's code)", "",
            "| Context | cat -> in place (with repeat_kv) | repeat_kv -> GQA (with cat) | both | sum of the two alone |",
            "|---|---|---|---|---|"]
    for L in ctxs:
        b = get(g0, L, "full_step")
        dc = get(R["inplace_repeat"][2], L, "full_step") - b
        dg = get(R["cat_gqa"][2], L, "full_step") - b
        db = get(R["inplace_gqa"][2], L, "full_step") - b
        out.append(f"| {L} | {dc / 1e3:+.2f} | {dg / 1e3:+.2f} | {db / 1e3:+.2f} | {(dc + dg) / 1e3:+.2f} |")

    out += ["", f"## 4. Decoding a {last}-token answer (whole-model energy, integral of c(L) over L = 0 .. {last})", "",
            "| Variant | kJ | vs NVIDIA's code | of which attention (kJ) |", "|---|---|---|---|"]
    tot0 = None
    for k, name in VARIANTS:
        g = R[k][2]
        tot = integrate(ctxs, [get(g, L, "full_step") for L in ctxs], last) / 1e6
        att = integrate(ctxs, [N_ATTN * get(g, L, f"a_block@{t}") for L in ctxs], last) / 1e6
        tot0 = tot if tot0 is None else tot0
        out.append(f"| {name} | {tot:.0f} | {'—' if k == 'cat_repeat' else f'{100 * (tot / tot0 - 1):+.1f}%'} "
                   f"| {att:.0f} |")
    out += ["", "Prompt prefill not included. The integral assumes c(L) linear between the measured contexts."]

    if a.main:
        run_m, ses_m, gm = per_call(a.main)
        if ses_m["gpu_uuid"] not in uuids:
            raise SystemExit("--main is from a different GPU")
        out += ["", f"## 5. Control: this session's NVIDIA variant vs the main run `{run_m['run_id']}`", "",
                "| Context | Component | Main run (mJ) | This session (mJ) | Difference |", "|---|---|---|---|---|"]
        for L in ctxs:
            for c in ["full_step", f"a_block@{t}", f"a_mixer@{t}", f"a_sdpa@{t}"]:
                x, y = get(gm, L, c), get(g0, L, c)
                out.append(f"| {L} | {c} | {x:.1f} | {y:.1f} | {100 * (y / x - 1):+.1f}% |")

    out += ["", "Joules are only comparable within this GPU; the shares and % changes transfer."]
    path = RESULTS / "tables" / f"{a.out}.md"
    write_md(path, out)
    print("\n".join(out[-40:]))
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
