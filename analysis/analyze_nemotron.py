"""Tables for the Nemotron-Nano-9B-v2 component runs (expa/run_nemotron_components.py), one GPU.

  1. Per call: mJ (std/mean) and µs of every component at every context.
  2. Whole model, one new token: Mamba (27 x block) / MLP (25 x block) / attention (4 x block) / embed / norm /
     LM head shares of the full step, and model %Capture.
  3. Inside each block type: parts as a share of the block, glue (block or mixer minus its parts), %Capture.
  4. State check (optional): Mamba state restored before every call (copy cost subtracted) vs left to evolve.
  5. Layer check (optional): a second block of each type vs the main one.
  6. Qwen3-8B on the same GPU (optional): J per decode step and attention share, same contexts.

Usage:
  python analysis/analyze_nemotron.py <main run> [--statecheck <run>] [--layercheck <run>] [--qwen <A_decode run>] \
      --out Nemotron_decode_ada
"""

import argparse
from pathlib import Path

from common import RESULTS, load_run, write_md

COUNTS = {"mamba": 27, "mlp": 25, "attention": 4}


def per_call(run_dir):
    run, session, df = load_run(Path(run_dir))
    df = df[df.method == "clear"].copy()
    df["mJ"] = (df.E_end_mJ - df.E_start_mJ) / df.N
    df["us"] = 1e6 * df.dur_s / df.N
    g = df.groupby(["context", "component"]).agg(mJ=("mJ", "mean"), sd=("mJ", "std"), us=("us", "mean"))
    return run, session, g


def v(g, L, c):
    return g.loc[(L, c)].mJ if (L, c) in g.index else float("nan")


def pct(x):
    return f"{100 * x:.0f}%" if x == x else "—"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("main")
    ap.add_argument("--statecheck")
    ap.add_argument("--layercheck")
    ap.add_argument("--qwen", help="Qwen3 A_decode run on the SAME GPU (DynamicCache)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    run, ses, g = per_call(a.main)
    cfg = run["config"]
    lay = cfg["layers"]
    m, f, t = lay["mamba"][0], lay["mlp"][0], lay["attn"][0]
    ctxs = sorted({L for L, _ in g.index})
    comps = list(dict.fromkeys(c for _, c in g.index))

    out = [f"# Nemotron-Nano-9B-v2: component energy of one decode step vs context ({ses['gpu_name']})", ""]
    out += [f"Run `{run['run_id']}` ({run['status']}), GPU `…{ses['gpu_uuid'][-8:]}`, idle {ses['idle']['mean_W']:.1f} W. "
            f"bf16, batch 1, T = {cfg['T']}, ~{cfg['target_s']} s per trial, Mamba state `{cfg['state']}`. "
            f"Blocks measured: Mamba {m}, MLP {f}, attention {t}; counts {cfg['layer_counts']}. "
            f"Context text: {cfg['context_text']['text_from']} (Qwen3 thinking text re-tokenized for Nemotron).", ""]

    out += ["## 1. Energy per call (mJ, raw; std/mean over trials) and time per call", ""]
    out += ["| Component | " + " | ".join(str(L) for L in ctxs) + " |", "|---|" + "---|" * len(ctxs)]
    for c in comps:
        cells = []
        for L in ctxs:
            if (L, c) in g.index:
                r = g.loc[(L, c)]
                cells.append(f"{r.mJ:.1f} ({100 * r.sd / r.mJ:.0f}%), {r.us:.0f} µs")
            else:
                cells.append("—")
        out.append(f"| {c} | " + " | ".join(cells) + " |")

    out += ["", "## 2. Where one new token's energy goes (whole model)", "",
            "| Context | Full step (J) | ms | Mamba (27 blocks) | MLP (25) | Attention (4) | Embed + final norm + "
            "LM head | Other | Model %Capture |", "|---|---|---|---|---|---|---|---|---|"]
    for L in ctxs:
        fs = v(g, L, "full_step")
        parts = {"mamba": COUNTS["mamba"] * v(g, L, f"m_block@{m}"), "mlp": COUNTS["mlp"] * v(g, L, f"f_block@{f}"),
                 "attention": COUNTS["attention"] * v(g, L, f"a_block@{t}"),
                 "head": v(g, L, "embed") + v(g, L, "final_norm") + v(g, L, "lm_head")}
        s = sum(parts.values())
        out.append(f"| {L} | {fs / 1e3:.2f} | {g.loc[(L, 'full_step')].us / 1e3:.1f} | {pct(parts['mamba'] / fs)} | "
                   f"{pct(parts['mlp'] / fs)} | {pct(parts['attention'] / fs)} | {pct(parts['head'] / fs)} | "
                   f"{100 * (fs - s) / fs:+.0f}% | {100 * s / fs:.1f}% |")

    out += ["", "## 3. Inside each block (share of the block; glue = whole minus parts)", "",
            f"### Mamba block {m}", "",
            "| Context | Block (mJ) | Input norm | in_proj | conv | SSM step | gated norm | out_proj | Mixer glue | "
            "Residual | Mixer %Capture | Block %Capture |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for L in ctxs:
        b, mx = v(g, L, f"m_block@{m}"), v(g, L, f"m_mixer@{m}")
        p = {k: v(g, L, f"m_{k}@{m}") for k in ["norm", "in_proj", "conv", "ssm", "gnorm", "out_proj"]}
        inner = p["in_proj"] + p["conv"] + p["ssm"] + p["gnorm"] + p["out_proj"]
        out.append(f"| {L} | {b:.1f} | {pct(p['norm'] / b)} | {pct(p['in_proj'] / b)} | {pct(p['conv'] / b)} | "
                   f"{pct(p['ssm'] / b)} | {pct(p['gnorm'] / b)} | {pct(p['out_proj'] / b)} | "
                   f"{100 * (mx - inner) / b:+.0f}% | {100 * (b - mx - p['norm']) / b:+.0f}% | "
                   f"{100 * inner / mx:.1f}% | {100 * (mx + p['norm']) / b:.1f}% |")
    out += ["", f"### MLP block {f}", "",
            "| Context | Block (mJ) | Input norm | up_proj | ReLU² | down_proj | Mixer glue | Residual | Mixer %Capture | "
            "Block %Capture |", "|---|---|---|---|---|---|---|---|---|---|"]
    for L in ctxs:
        b, mx = v(g, L, f"f_block@{f}"), v(g, L, f"f_mixer@{f}")
        p = {k: v(g, L, f"f_{k}@{f}") for k in ["norm", "up", "act", "down"]}
        inner = p["up"] + p["act"] + p["down"]
        out.append(f"| {L} | {b:.1f} | {pct(p['norm'] / b)} | {pct(p['up'] / b)} | {pct(p['act'] / b)} | "
                   f"{pct(p['down'] / b)} | {100 * (mx - inner) / b:+.0f}% | {100 * (b - mx - p['norm']) / b:+.0f}% | "
                   f"{100 * inner / mx:.1f}% | {100 * (mx + p['norm']) / b:.1f}% |")
    out += ["", f"### Attention block {t}", "",
            "SDPA runs on K/V already expanded from 8 to 40 heads (repeat_kv). 'Cache + repeat_kv' = mixer − "
            "projections − SDPA (the KV-cache torch.cat, the 8 → 40 head copy, reshapes).", "",
            "| Context | Block (mJ) | Input norm | q | k | v | o | SDPA | Cache + repeat_kv | Residual | "
            "Block %Capture |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for L in ctxs:
        b, mx = v(g, L, f"a_block@{t}"), v(g, L, f"a_mixer@{t}")
        p = {k: v(g, L, f"a_{k}@{t}") for k in ["norm", "q", "k", "v", "o", "sdpa"]}
        proj = p["q"] + p["k"] + p["v"] + p["o"]
        out.append(f"| {L} | {b:.1f} | {pct(p['norm'] / b)} | {pct(p['q'] / b)} | {pct(p['k'] / b)} | "
                   f"{pct(p['v'] / b)} | {pct(p['o'] / b)} | {pct(p['sdpa'] / b)} | "
                   f"{100 * (mx - proj - p['sdpa']) / b:+.0f}% | {100 * (b - mx - p['norm']) / b:+.0f}% | "
                   f"{100 * (mx + p['norm']) / b:.1f}% |")

    if a.statecheck:
        rs, ss, gs = per_call(a.statecheck)
        if ss["gpu_uuid"] != ses["gpu_uuid"]:
            raise SystemExit("state check is from another GPU")
        out += ["", "## 4. State check: Mamba state restored before every call vs left to evolve", "",
                f"Restore run `{rs['run_id']}`. Restored value = measured − cost of the copy alone "
                "(conv: conv state; SSM: SSM state; mixer and block: both).", "",
                "| Context | Component | Evolve (mJ) | Restore − copy (mJ) | Difference |", "|---|---|---|---|---|"]
        copy = {"m_conv": "m_copy_conv", "m_ssm": "m_copy_ssm", "m_mixer": "m_copy_states", "m_block": "m_copy_states"}
        for L in sorted({L for L, _ in gs.index}):
            for c, cp in copy.items():
                e = v(g, L, f"{c}@{m}")
                r = v(gs, L, f"{c}@{m}") - v(gs, L, f"{cp}@{m}")
                out.append(f"| {L} | {c} | {e:.2f} | {r:.2f} (copy {v(gs, L, f'{cp}@{m}'):.2f}) | "
                           f"{100 * (r - e) / e:+.1f}% |")

    if a.layercheck:
        rl, sl, gl = per_call(a.layercheck)
        if sl["gpu_uuid"] != ses["gpu_uuid"]:
            raise SystemExit("layer check is from another GPU")
        ll = rl["config"]["layers"]
        out += ["", "## 5. Layer check: a second block of each type", "",
                f"Run `{rl['run_id']}`: Mamba {ll['mamba'][0]} vs {m}, MLP {ll['mlp'][0]} vs {f}, attention "
                f"{ll['attn'][0]} vs {t}.", "",
                "| Context | Component | Main block (mJ) | Second block (mJ) | Difference |", "|---|---|---|---|---|"]
        pairs = [(f"{k}@{m}", f"{k}@{ll['mamba'][0]}") for k in ["m_block", "m_in_proj", "m_conv", "m_ssm",
                                                                  "m_gnorm", "m_out_proj"]]
        pairs += [(f"{k}@{f}", f"{k}@{ll['mlp'][0]}") for k in ["f_block", "f_up", "f_down"]]
        pairs += [(f"{k}@{t}", f"{k}@{ll['attn'][0]}") for k in ["a_block", "a_mixer", "a_sdpa"]]
        for L in sorted({L for L, _ in gl.index}):
            for x, y in pairs:
                e1, e2 = v(g, L, x), v(gl, L, y)
                out.append(f"| {L} | {x} vs {y} | {e1:.2f} | {e2:.2f} | {100 * (e2 - e1) / e1:+.1f}% |")

    if a.qwen:
        rq, sq, gq = per_call(a.qwen)
        if sq["gpu_uuid"] != ses["gpu_uuid"]:
            raise SystemExit("Qwen3 run is from another GPU: never compare joules across GPUs")
        nq = rq["config"].get("n_layers", 36)
        out += ["", "## 6. Qwen3-8B vs Nemotron on the same GPU: one decode step at context L", "",
                f"Qwen3 run `{rq['run_id']}` (DynamicCache). Per decode step, i.e. per token of each model's own "
                "tokenizer: Nemotron's tokens hold somewhat more text, so per-answer comparisons need token counts.", "",
                "| Context | Qwen3 J/step | Qwen3 ms | Qwen3 attention share | Nemotron J/step | Nemotron ms | "
                "Nemotron attention share | Nemotron Mamba share |", "|---|---|---|---|---|---|---|---|"]
        for L in ctxs:
            if (L, "full_step") not in gq.index:
                continue
            qf = gq.loc[(L, "full_step")]
            att = nq * gq.loc[(L, "attention")].mJ / qf.mJ if (L, "attention") in gq.index else float("nan")
            nf = g.loc[(L, "full_step")]
            out.append(f"| {L} | {qf.mJ / 1e3:.2f} | {qf.us / 1e3:.1f} | {pct(att)} | {nf.mJ / 1e3:.2f} | "
                       f"{nf.us / 1e3:.1f} | {pct(4 * v(g, L, f'a_block@{t}') / nf.mJ)} | "
                       f"{pct(27 * v(g, L, f'm_block@{m}') / nf.mJ)} |")
        q0, q1 = gq.loc[(min(ctxs), "full_step")].mJ, gq.loc[(max(ctxs), "full_step")].mJ
        n0, n1 = g.loc[(min(ctxs), "full_step")].mJ, g.loc[(max(ctxs), "full_step")].mJ
        out += ["", f"Growth from {min(ctxs)} to {max(ctxs)}: Qwen3 {100 * (q1 / q0 - 1):+.0f}%, "
                f"Nemotron {100 * (n1 / n0 - 1):+.0f}%."]

    out += ["", "Notes:",
            "- One call = one module for one new token with L tokens before it. Shares multiply the measured block "
            "by the number of blocks of its type (27 Mamba, 25 MLP, 4 attention).",
            "- m_conv / m_ssm / a_sdpa are function calls inside the mixer (causal_conv1d_update, "
            "selective_state_update, scaled_dot_product_attention), replayed directly with their recorded arguments.",
            "- 'Other' = full step minus the parts: glue between blocks, mask set-up, Python overhead.",
            "- Joules are only comparable within this GPU."]
    write_md(RESULTS / "tables" / f"{a.out}.md", out)


if __name__ == "__main__":
    main()
