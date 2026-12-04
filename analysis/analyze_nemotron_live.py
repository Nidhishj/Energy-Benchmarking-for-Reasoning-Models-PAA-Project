"""Nemotron-Nano-9B-v2: live teacher-forced decode (expa/run_nemotron_live.py) vs the replayed full step
(expa/run_nemotron_components.py) on the same text and GPU, for NVIDIA's code and for the fixed attention.

  1. Per context L: live J/token (and ms/token) of the 512-token window starting at or just below L vs the replayed
     full step at L; replay / live.
  2. Whole decode of the text: live sum over all windows vs the replay curve integrated over the same tokens.

Usage:
  python analysis/analyze_nemotron_live.py --live-cat-repeat R1 --live-inplace-gqa R2 \
      --replay-cat-repeat R3 --replay-inplace-gqa R4 --out Nemotron_live_ada
"""

import argparse
from pathlib import Path

from common import RESULTS, load_run, write_md

VARIANTS = [("cat_repeat", "NVIDIA's code (cat + repeat_kv)"), ("inplace_gqa", "fixed (in place + GQA)")]


def live(run_dir):
    run, ses, df = load_run(Path(run_dir))
    df = df[df.method == "live_window"].sort_values("window_start").copy()
    df["J"] = (df.E_end_mJ - df.E_start_mJ) / df.n_tokens / 1e3
    df["ms"] = 1e3 * (df.t_end_s - df.t_start_s) / df.n_tokens
    return run, ses, df


def replay(run_dir):
    run, ses, df = load_run(Path(run_dir))
    df = df[(df.method == "clear") & (df.component == "full_step")].copy()
    df["J"] = (df.E_end_mJ - df.E_start_mJ) / df.N / 1e3
    df["ms"] = 1e3 * df.dur_s / df.N
    return run, ses, df.groupby("context")[["J", "ms"]].mean()


def interp(c, L):
    xs = list(c.index)
    if L <= xs[0]:
        return c.J.iloc[0]
    for (x0, y0), (x1, y1) in zip(zip(xs, c.J), zip(xs[1:], c.J.iloc[1:])):
        if L <= x1:
            return y0 + (y1 - y0) * (L - x0) / (x1 - x0)
    return c.J.iloc[-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k, _ in VARIANTS:
        ap.add_argument(f"--live-{k.replace('_', '-')}", required=True)
        ap.add_argument(f"--replay-{k.replace('_', '-')}", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    D, uuids = {}, set()
    for k, _ in VARIANTS:
        lr, ls, ldf = live(getattr(a, f"live_{k}"))
        rr, rs, rc = replay(getattr(a, f"replay_{k}"))
        for run in (lr, rr):
            v = f"{run['config'].get('kv')}_{run['config'].get('attn')}"
            if v != k:
                raise SystemExit(f"{run['run_id']} is {v}, expected {k}")
        uuids |= {ls["gpu_uuid"], rs["gpu_uuid"]}
        D[k] = (lr, ls, ldf, rr, rc)
    if len(uuids) != 1:
        raise SystemExit(f"runs from different GPUs {uuids}: joules are not comparable")
    lr0, ls0, *_ = D["cat_repeat"]

    out = [f"# Nemotron-Nano-9B-v2: live decode vs replayed step ({ls0['gpu_name']})", ""]
    out += [f"GPU `…{ls0['gpu_uuid'][-8:]}`, bf16, batch 1. Same text in all runs: "
            f"{lr0['config']['context_text']['text_from']} re-tokenized for Nemotron, prompt "
            f"{lr0['config']['prompt_len']} tokens. Live = teacher-forced decode, energy per {lr0['config']['window']}"
            "-token window; replay = CLEAR full step at context L (T = 10).", ""]
    for k, name in VARIANTS:
        lr, ls, ldf, rr, _ = D[k]
        out.append(f"- {name}: live `{lr['run_id']}` ({lr['status']}, {len(ldf)} windows, idle "
                   f"{ls['idle']['mean_W']:.1f} W); replay `{rr['run_id']}`")
    out += ["", "## 1. J/token (ms/token) at context L", "",
            "| Context | " + " | ".join(f"{n}: live | replay | replay / live" for _, n in VARIANTS) + " |",
            "|---|" + "---|" * (3 * len(VARIANTS))]
    ctxs = sorted(set(D["cat_repeat"][4].index))
    for L in ctxs:
        cells = []
        for k, _ in VARIANTS:
            _, _, ldf, _, rc = D[k]
            w = ldf[ldf.window_start <= L]
            if w.empty or L not in rc.index:
                cells.append("— | — | —")
                continue
            w = w.iloc[-1]
            r = rc.loc[L]
            cells.append(f"{w.J:.2f} ({w.ms:.1f}) | {r.J:.2f} ({r.ms:.1f}) | {100 * r.J / w.J:.0f}%")
        out.append(f"| {L} | " + " | ".join(cells) + " |")
    out += ["", "The live window is the one that starts at or just below L (windows start at the prompt length).",
            "", "## 2. Whole live decode of the text", "",
            "| Variant | Tokens | Live kJ | Replay curve kJ (same tokens) | Replay / live | Live minutes |",
            "|---|---|---|---|---|---|"]
    tot0 = None
    for k, name in VARIANTS:
        _, _, ldf, _, rc = D[k]
        lkj = (ldf.E_end_mJ - ldf.E_start_mJ).sum() / 1e6
        rkj = sum(interp(rc, s + n / 2) * n for s, n in zip(ldf.window_start, ldf.n_tokens)) / 1e3
        mins = (ldf.t_end_s - ldf.t_start_s).sum() / 60
        tot0 = lkj if tot0 is None else tot0
        d = "" if k == "cat_repeat" else f" ({100 * (lkj / tot0 - 1):+.1f}%)"
        out.append(f"| {name} | {int(ldf.n_tokens.sum())} | {lkj:.0f}{d} | {rkj:.0f} | {100 * rkj / lkj:.0f}% | "
                   f"{mins:.1f} |")
    out += ["", "Replay curve: the replayed full step, linear between measured contexts, evaluated at each window's "
            "midpoint. Prefill not included.", "", "Joules are only comparable within this GPU."]
    path = RESULTS / "tables" / f"{a.out}.md"
    write_md(path, out)


if __name__ == "__main__":
    main()
