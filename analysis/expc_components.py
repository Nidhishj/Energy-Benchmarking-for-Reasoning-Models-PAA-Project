"""Experiment C at the component level: which component's energy drops when thinking is cut.

Every Exp C query (thinking cut at budget b, then the answer) is priced token by token with the per-token component
energies of an Exp A run on the same physical GPU (expa/run_decode_components.py), as compare_on_off.py prices whole
answers: whole-model attention = n_layers x attention per call, MLP = n_layers x MLP, norms = n_layers x (input +
post-attention norm) + final norm, LM head + embed, other = full step - those parts. Per-context values are
interpolated linearly in the context length L and held flat outside the measured contexts.

Decode steps priced per query (P = prompt length, b = thinking budget, n = answer tokens; L = tokens in the KV cache):
  thinking  b - 1 teacher-forced steps at L = P, ..., P + b - 2 (as expc/run_expc.py replays them);
  answer    n generate() forwards: the first at L = P + b - 1 (it feeds thinking token b plus the forced end of thinking,
            or the trace's own </think> for "full"), then n - 1 single-token steps continuing from there.
Not priced: the prompt prefill (one forward of P <= ~250 tokens per query), sampling and generate() bookkeeping.

Budgets and the set of traces follow analyze_expc.py: only traces with every percentage budget and full; an absolute
budget falls back to the trace's full row where it does not cut. Priced energy is compared with the measured raw
energy (think_E_mJ, answer_E_mJ, total_E_mJ) of the same rows.

Optional --alt: a second Exp A run (e.g. the Phase 3 4-component baseline: attention, mlp, layer, full_step) used as a
sensitivity check; components it lacks (norms, embed, final norm, LM head) are taken from the main run.

Usage: python analysis/expc_components.py results/runs/C/<run> --curves results/runs/A_decode/<run> \
           [--alt results/runs/A_decode_p3base/<run>] --out C_components_<gpu>
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analysis.analyze_expc import KEY, budget_table  # noqa: E402
from analysis.common import RESULTS, load_run, write_md  # noqa: E402

PARTS = ["attention", "MLP", "norms", "LM head + embed", "other"]
ALL9 = ["input_norm", "attention", "post_norm", "mlp", "layer", "embed", "final_norm", "lm_head", "full_step"]


def per_call(run_dir):
    """run, session, {component: (contexts, mean mJ per call)}."""
    run, sess, rows = load_run(Path(run_dir))
    rows["mJ"] = (rows.E_end_mJ - rows.E_start_mJ) / rows.N
    m = rows.groupby(["context", "component"]).mJ.mean().unstack()
    return run, sess, {c: (m[c].dropna().index.to_numpy(float), m[c].dropna().to_numpy()) for c in m.columns}


def cumulative(calls: dict, nl: int, fallback: dict | None, Lmax: int) -> dict:
    """{part: cum} with cum[L] = sum of the per-token energy (mJ) over cache lengths 0..L-1."""
    L = np.arange(Lmax + 1, dtype=float)

    def f(c):
        x, y = calls[c] if c in calls else fallback[c]
        return np.interp(L, x, y)

    e = {"attention": nl * f("attention"), "MLP": nl * f("mlp"),
         "norms": nl * (f("input_norm") + f("post_norm")) + f("final_norm"),
         "LM head + embed": f("lm_head") + f("embed"), "full": f("full_step")}
    e["other"] = e["full"] - sum(e[p] for p in PARTS[:-1])
    return {p: np.concatenate([[0.0], np.cumsum(v)]) for p, v in e.items()}


def price_rows(t, cum, n_end: int):
    """Add priced think_/ans_<part> columns (J) to a per-trace budget table."""
    t = t.copy()
    P = t.prompt_len.to_numpy()
    b = t.budget_tokens.to_numpy()
    n = t.answer_tokens.to_numpy()
    is_full = (t.label == "full").to_numpy()
    k = np.where(is_full, 2, 1 + n_end)  # tokens fed by the first answer forward
    a0 = P + b - 1  # cache length at the first answer forward
    for p in PARTS + ["full"]:
        c = cum[p]
        t[f"think_{p}"] = (c[P + b - 1] - c[P]) / 1000
        first = (c[a0 + 1] - c[a0])
        rest = np.where(n > 1, c[a0 + k + n - 1] - c[a0 + k], 0.0)
        t[f"ans_{p}"] = (first + rest) / 1000
        t[f"q_{p}"] = t[f"think_{p}"] + t[f"ans_{p}"]
    t["L_max"] = a0 + k + n - 2
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="Exp C run")
    ap.add_argument("--curves", required=True, help="Exp A run with all 9 components, same GPU")
    ap.add_argument("--alt", help="second Exp A run for a sensitivity check (missing components from --curves)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    run, sess, rows = load_run(Path(a.run_dir))
    cfg = run["config"]
    need = {f"p{p}" for p in cfg["pct"]} | {"full"}
    have = rows.groupby(KEY).label.agg(set)
    complete = have[have.apply(lambda s: need <= s)].index
    rows = rows.set_index(KEY).loc[complete].reset_index()
    tabs = budget_table(rows, cfg["pct"], cfg["abs"])
    labels = [f"p{p}" for p in cfg["pct"]] + ["full"] + [f"t{k}" for k in cfg["abs"]]
    n_end = len(cfg["end_ids"])
    Lmax = int((rows.prompt_len + rows.budget_tokens + n_end + rows.answer_tokens).max()) + 2

    a_run, a_sess, calls = per_call(a.curves)
    missing = [c for c in ALL9 if c not in calls]
    if missing:
        sys.exit(f"--curves run lacks {missing}; use a run with all 9 components")
    nl = a_run["config"]["n_layers"]
    cum = cumulative(calls, nl, None, Lmax)
    same = a_sess["gpu_uuid"] == sess["gpu_uuid"]
    ctx = calls["full_step"][0]

    def priced(cum_):
        return {lab: price_rows(tabs[lab], cum_, n_end) for lab in labels}

    pr = priced(cum)
    allp = np.concatenate([np.r_[t.prompt_len.to_numpy()] for t in pr.values()])
    Lhi = max(int(t.L_max.max()) for t in pr.values())

    # Per-budget means (J/query).
    S = {}
    for lab in labels:
        t = pr[lab]
        S[lab] = {"n": len(t), "think_tok": t.budget_tokens.mean(), "ans_tok": t.answer_tokens.mean(),
                  "acc": t.correct.mean(), "meas": t.total_E_mJ.mean() / 1000,
                  "meas_think": t.think_E_mJ.mean() / 1000, "meas_ans": t.answer_E_mJ.mean() / 1000,
                  **{p: t[f"q_{p}"].mean() for p in PARTS + ["full"]},
                  **{f"think_{p}": t[f"think_{p}"].mean() for p in PARTS + ["full"]},
                  **{f"ans_{p}": t[f"ans_{p}"].mean() for p in PARTS + ["full"]}}
    F = S["full"]
    gpu = sess["gpu_name"]

    md = ["# Experiment C by component: where the energy saved by cutting thinking comes from (Qwen3-8B, MATH-500)", "",
          f"- Exp C run `{run['run_id']}` ({run['status']}), {len(complete)} traces, GPU {gpu} (`…{sess['gpu_uuid'][-8:]}`).",
          f"- Per-token component curves: Exp A run `{a_run['run_id']}` (trace `{a_run['config']['problem_id']}`, layer "
          f"{a_run['config']['layer']} x {nl}, contexts {', '.join(str(int(c)) for c in ctx)}), same physical GPU: "
          + ("yes" if same else "**no**") + ".",
          f"- Contexts priced: L = {int(allp.min())} … {Lhi} tokens in the KV cache. Below {int(ctx.min())} the "
          f"{int(ctx.min())}-token value is used (prompt + first thinking tokens only); no token is beyond the largest "
          f"measured context ({int(ctx.max())})." if Lhi <= ctx.max() else
          f"- Contexts priced: up to {Lhi}, **beyond the largest measured context {int(ctx.max())} (held flat)**.",
          f"- Command: `python analysis/expc_components.py {a.run_dir} --curves {a.curves}"
          + (f" --alt {a.alt}" if a.alt else "") + f" --out {a.out}`", "",
          "## 1. Priced energy per query by component (J/query, thinking + answer)", "",
          "| Budget | Traces | Thinking tok | Answer tok | Accuracy | " + " | ".join(PARTS)
          + " | Priced total | Measured | Priced ÷ measured: thinking / answer / total |",
          "|---|---|---|---|---|" + "---|" * len(PARTS) + "---|---|---|"]
    for lab in labels:
        s = S[lab]
        md.append(f"| {lab} | {s['n']} | {s['think_tok']:.0f} | {s['ans_tok']:.0f} | {100 * s['acc']:.1f}% | "
                  + " | ".join(f"{s[p]:.0f}" for p in PARTS) + f" | {s['full']:.0f} | {s['meas']:.0f} | "
                  f"{100 * s['think_full'] / s['meas_think']:.0f}% / {100 * s['ans_full'] / s['meas_ans']:.0f}% / "
                  f"{100 * s['full'] / s['meas']:.0f}% |")

    md += ["", "## 2. Share of the priced energy per component", "",
           "| Budget | " + " | ".join(PARTS) + " | Attention share, thinking part only | Attention share, answer part only |",
           "|---|" + "---|" * len(PARTS) + "---|---|"]
    for lab in labels:
        s = S[lab]
        md.append(f"| {lab} | " + " | ".join(f"{100 * s[p] / s['full']:.1f}%" for p in PARTS)
                  + f" | {100 * s['think_attention'] / s['think_full']:.1f}% | "
                  f"{100 * s['ans_attention'] / s['ans_full']:.1f}% |")

    md += ["", "## 3. Energy saved vs full thinking, by component", "",
           "Saved = priced(full) − priced(budget), mean J/query on the same traces. 'Drop' = saved ÷ that component's "
           "own energy at full thinking; compare it with the drop in thinking tokens.", "",
           "| Budget | Thinking tokens cut | Priced saved (J) | Measured saved (J) | Attention: J, % of saving, drop | "
           "MLP: J, % of saving, drop | Rest (norms + head + other): J, % of saving, drop |",
           "|---|---|---|---|---|---|---|"]
    rest = PARTS[2:]
    for lab in labels:
        if lab == "full":
            continue
        s = S[lab]
        d = {p: F[p] - s[p] for p in PARTS + ["full"]}
        dr = sum(d[p] for p in rest)
        Fr = sum(F[p] for p in rest)
        cells = []
        for v, base in [(d["attention"], F["attention"]), (d["MLP"], F["MLP"]), (dr, Fr)]:
            cells.append(f"{v:.0f}, {100 * v / d['full']:.0f}%, {100 * v / base:.0f}%")
        md.append(f"| {lab} | {100 * (1 - s['think_tok'] / F['think_tok']):.0f}% | {d['full']:.0f} | "
                  f"{F['meas'] - s['meas']:.0f} | " + " | ".join(cells) + " |")
    md += ["", f"Attention share of the priced energy at full thinking: {100 * F['attention'] / F['full']:.1f}% "
           f"(thinking part {100 * F['think_attention'] / F['think_full']:.1f}%). A component whose '% of saving' is "
           "above its share at full thinking saves more than proportionally."]

    # By natural thinking length: longer traces reach larger contexts, where attention per token is higher.
    nat = pr["full"].natural_len
    groups = [("< 2048", nat < 2048), ("2048–4095", (nat >= 2048) & (nat < 4096)), (">= 4096", nat >= 4096)]
    md += ["", "### 3b. By natural thinking length (percentage budgets)", "",
           "| Natural length | Traces | Budget | Attention % at full | Attention % of saving | Attention drop | "
           "MLP drop | Thinking tokens cut |", "|---|---|---|---|---|---|---|---|"]
    for gname, sel in groups:
        sel = sel.to_numpy()
        if not sel.any():
            continue
        Fg = {p: pr["full"][f"q_{p}"].to_numpy()[sel].mean() for p in PARTS + ["full"]}
        tf = pr["full"].budget_tokens.to_numpy()[sel].mean()
        for lab in [f"p{p}" for p in cfg["pct"]]:
            t = pr[lab]
            sg = {p: t[f"q_{p}"].to_numpy()[sel].mean() for p in PARTS + ["full"]}
            d = {p: Fg[p] - sg[p] for p in PARTS + ["full"]}
            md.append(f"| {gname} | {int(sel.sum())} | {lab} | {100 * Fg['attention'] / Fg['full']:.1f}% | "
                      f"{100 * d['attention'] / d['full']:.0f}% | {100 * d['attention'] / Fg['attention']:.0f}% | "
                      f"{100 * d['MLP'] / Fg['MLP']:.0f}% | "
                      f"{100 * (1 - t.budget_tokens.to_numpy()[sel].mean() / tf):.0f}% |")

    # Thinking part only: what is removed is thinking tokens; the answer is regenerated and differs per budget.
    md += ["", "## 4. Thinking part only (the tokens that are removed)", "",
           "| Budget | Thinking tok | Attention J/query | MLP J/query | Rest J/query | Attention % | "
           "Attention per thinking token (J) | MLP per thinking token (J) |", "|---|---|---|---|---|---|---|---|"]
    for lab in labels:
        s = S[lab]
        r_ = sum(s[f"think_{p}"] for p in rest)
        nt = max(s["think_tok"] - 1, 1)
        md.append(f"| {lab} | {s['think_tok']:.0f} | {s['think_attention']:.0f} | {s['think_MLP']:.0f} | {r_:.0f} | "
                  f"{100 * s['think_attention'] / s['think_full']:.1f}% | {s['think_attention'] / nt:.2f} | "
                  f"{s['think_MLP'] / nt:.2f} |")

    if a.alt:
        b_run, b_sess, calls_b = per_call(a.alt)
        cum_b = cumulative(calls_b, nl, calls, Lmax)
        pb = priced(cum_b)
        from_main = [c for c in ALL9 if c not in calls_b]
        md += ["", "## 5. Sensitivity: alternative Exp A curves", "",
               f"Run `{b_run['run_id']}` (session `{b_run['session_id']}`, same GPU: "
               f"{'yes' if b_sess['gpu_uuid'] == sess['gpu_uuid'] else '**no**'}; contexts "
               f"{', '.join(str(int(c)) for c in calls_b['full_step'][0])})"
               + (f"; {', '.join(from_main)} taken from the main curves." if from_main else "."), "",
               "| Budget | Priced total (J) | Priced ÷ measured | Attention % | MLP % | Attention % of saving | "
               "MLP % of saving |", "|---|---|---|---|---|---|---|"]
        Fb = {p: pb["full"][f"q_{p}"].mean() for p in PARTS + ["full"]}
        for lab in labels:
            t = pb[lab]
            sb = {p: t[f"q_{p}"].mean() for p in PARTS + ["full"]}
            sav = "| – | – |" if lab == "full" else \
                f"| {100 * (Fb['attention'] - sb['attention']) / (Fb['full'] - sb['full']):.0f}% | " \
                f"{100 * (Fb['MLP'] - sb['MLP']) / (Fb['full'] - sb['full']):.0f}% |"
            md.append(f"| {lab} | {sb['full']:.0f} | {100 * sb['full'] / S[lab]['meas']:.0f}% | "
                      f"{100 * sb['attention'] / sb['full']:.1f}% | {100 * sb['MLP'] / sb['full']:.1f}% " + sav)

    md += ["", "Notes:",
           "- Priced ÷ measured: the thinking part is a teacher-forced replay (one forward per token, logits for the "
           "last position only), the same work as the Exp A full step, so its ratio checks the curves; the measured "
           "thinking energy also contains the prompt prefill, and the replay ran ~2% faster than generate(). The answer "
           "part is a generate() call, which adds sampling and bookkeeping the Exp A full step does not include.",
           "- Answer tokens after the forced `</think>` are included (section 1–3). Their number changes a little "
           "between budgets, so part of each budget's saving (or cost) comes from a different answer length.",
           "- The first answer forward feeds several tokens at once (thinking token b + the forced end text); it is "
           "priced as one decode step at its cache length.",
           "- The curves come from one layer (18) of one AIME trace, scaled by the number of layers; 'other' is the "
           "full step minus the parts. Exp A attention includes the DynamicCache concatenation (`torch.cat`).",
           "- Raw energy throughout (idle not subtracted), as in compare_on_off.py; Exp A and Exp C were measured in "
           "different sessions on the same card."]
    write_md(RESULTS / "tables" / f"{a.out}.md", md)


if __name__ == "__main__":
    main()
