"""S0: Nemotron-Nano-9B-v2 vs Qwen3-8B answering the same problems on the same GPU (whole-answer energy).

Inputs: a Nemotron_gen run (b2/run_nemotron_gen.py) and the Qwen3 B2b run of the same GPU (same problem ids, same
trial index and seed scheme). Only problems present in both are compared.

  1. Per mode: accuracy, tokens per answer, thinking tokens, kJ per answer, J per token, kJ per correct answer,
     answers that hit the token cap.
  2. Per problem (thinking on): tokens, kJ and correct for both models.
  3. Energy vs length: J per token in 4k-token bands from the E(k) checkpoints (thinking on).

Tokens are each model's own tokens (different tokenizers); per-answer energy is the comparable number.

Usage:
  python analysis/analyze_nemotron_gen.py <Nemotron_gen run> <Qwen3 B2b run> --out Nemotron_gen_aime_ada
"""

import argparse
import json
from pathlib import Path

from common import RESULTS, write_md


def load(run_dir):
    d = Path(run_dir)
    run = json.loads((d / "run.json").read_text())
    ses = json.loads((RESULTS / "sessions" / f"{run['session_id']}.json").read_text())
    rows = [json.loads(line) for line in open(d / "measurements.jsonl")]
    rows = [r for r in rows if r.get("method") == "nvml"]
    for r in rows:
        r["kJ"] = (r["E_end_mJ"] - r["E_start_mJ"]) / 1e6
        r["s"] = r["t_end_s"] - r["t_start_s"]
    return run, ses, {(r["problem_id"], r["mode"], r["trial"]): r for r in rows}


def bands(rows, width=4096, upto=32768):
    """J per token in [a, a + width) from E(k) checkpoints, pooled over answers that reach a + width."""
    out = {}
    for a in range(0, upto, width):
        e = n = 0.0
        for r in rows:
            ck = {c["k"]: c["E_mJ"] for c in r["checkpoints"]}
            lo, hi = (a if a else 512), a + width
            if lo in ck and hi in ck:
                e += ck[hi] - ck[lo]
                n += hi - lo
        out[a] = (e / n / 1e3, int(n)) if n else (float("nan"), 0)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("nemotron")
    ap.add_argument("qwen")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rn, sn, N = load(a.nemotron)
    rq, sq, Q = load(a.qwen)
    if sn["gpu_uuid"] != sq["gpu_uuid"]:
        raise SystemExit(f"different GPUs ({sn['gpu_uuid']} vs {sq['gpu_uuid']}): energy is not comparable")
    def natural(k):  # aime2025/I-2 before aime2025/I-10
        head, _, num = k[0].rpartition("-")
        return (head, int(num) if num.isdigit() else num, k[1], k[2])
    keys = sorted(set(N) & set(Q), key=natural)
    out = [f"# S0: Nemotron-Nano-9B-v2 vs Qwen3-8B on the same problems ({sn['gpu_name']}, same GPU)", ""]
    out += [f"- Nemotron: `{rn['run_id']}` ({rn['status']}), {rn['config'].get('kv')} KV, {rn['config'].get('attn')} "
            f"attention, positions on {rn['config'].get('positions')}; own decode loop. Idle {sn['idle']['mean_W']:.1f} W.",
            f"- Qwen3: `{rq['run_id']}` ({rq['status']}), HF generate, DynamicCache. Idle {sq['idle']['mean_W']:.1f} W.",
            f"- {len({k[0] for k in keys})} problems in both runs; token limits on 32k / off 8k; same seeds scheme "
            "(different models, so different samples).", ""]
    out += ["## 1. Per mode", "",
            "| Mode | Model | Answers | Correct | Accuracy | Tokens / answer | Thinking tokens | kJ / answer | J / token "
            "| kJ / correct | Hit cap | Minutes / answer |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for mode in ["off", "on"]:
        for name, D in [("Qwen3-8B", Q), ("Nemotron-Nano-9B-v2", N)]:
            rs = [D[k] for k in keys if k[1] == mode]
            if not rs:
                continue
            c = sum(r["correct"] for r in rs)
            kj = sum(r["kJ"] for r in rs)
            tok = sum(r["output_len"] for r in rs)
            out.append(f"| {mode} | {name} | {len(rs)} | {c} | {100 * c / len(rs):.0f}% | {tok / len(rs):.0f} | "
                       f"{sum(r['thinking_tokens'] for r in rs) / len(rs):.0f} | {kj / len(rs):.1f} | "
                       f"{1e3 * kj / tok:.2f} | {kj / c if c else float('nan'):.1f} | "
                       f"{sum(bool(r['hit_token_cap']) for r in rs)} | {sum(r['s'] for r in rs) / len(rs) / 60:.1f} |")
    out += ["", "## 2. Per problem, thinking on", "",
            "| Problem | Qwen3 tokens | Qwen3 kJ | Qwen3 | Nemotron tokens | Nemotron kJ | Nemotron | Gold |",
            "|---|---|---|---|---|---|---|---|"]
    for k in [k for k in keys if k[1] == "on"]:
        q, n = Q[k], N[k]
        out.append(f"| {k[0]} | {q['output_len']}{' CAP' if q['hit_token_cap'] else ''} | {q['kJ']:.1f} | "
                   f"{'✓' if q['correct'] else '✗'} | {n['output_len']}{' CAP' if n['hit_token_cap'] else ''} | "
                   f"{n['kJ']:.1f} | {'✓' if n['correct'] else '✗'} | {n['gold']} |")
    out += ["", "## 3. J per token by position (thinking on, from E(k) checkpoints)", "",
            "| Tokens | Qwen3 J/token (tokens pooled) | Nemotron J/token (tokens pooled) |", "|---|---|---|"]
    bq = bands([Q[k] for k in keys if k[1] == "on"])
    bn = bands([N[k] for k in keys if k[1] == "on"])
    for s in bq:
        out.append(f"| {s or 512}–{s + 4096} | {bq[s][0]:.2f} ({bq[s][1]}) | {bn[s][0]:.2f} ({bn[s][1]}) |")
    out += ["", "Same GPU, so joules compare directly. The implementations differ (Qwen3: HF generate with "
            "DynamicCache; Nemotron: fixed attention, own loop); price both with the same-GPU replay curves for an "
            "implementation-matched comparison."]
    path = RESULTS / "tables" / f"{a.out}.md"
    write_md(path, out)


if __name__ == "__main__":
    main()
