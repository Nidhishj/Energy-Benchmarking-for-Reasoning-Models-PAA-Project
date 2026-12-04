"""Stopping signals for Nemotron-Nano-9B-v2 thinking traces: the Nemotron version of expc/run_probe_signals.py.

For each thinking-on trace of a Nemotron_gen run (b2/run_nemotron_gen.py), at thinking positions k = Δ, 2Δ, ...
before its end of thinking:
  1. Prefill prompt + first k output tokens in one pass on a fresh cache (unmeasured). NVIDIA's code treats any
     input with an existing cache as a single decode step and Mamba state cannot be cropped, so each probe starts
     from a fresh prefill instead of extending one cache.
  2. Probe (measured, synced reads): decode the probe text token by token (forced end of thinking +
     "The final answer is \\boxed{"), then greedy-decode the answer until the box closes, EOS or --max-answer.
     Recorded as in the Qwen3 runner: entropy after "</think>", entropy and top-1 probability of the first answer
     token, every answer token's top-1 probability, the answer and its grade, probe energy and time.
Records have the same fields as Probe_signals, so analysis/paper_rules.py reads both. No hidden states.

Usage:
  python expc/run_probe_signals_nemotron.py --source results/runs/Nemotron_gen_aime/<run>
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from energy import GpuBusy, Recorder, get_meter  # noqa: E402
from expc.run_expc import load_source  # noqa: E402
from llm import nemotron, qwen  # noqa: E402

EOS_IDS = (2, 11, 12)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", nargs="+", required=True)
    p.add_argument("--every", type=int, default=1024)
    p.add_argument("--probe-text", default="\n</think>\n\nThe final answer is \\boxed{")
    p.add_argument("--max-answer", type=int, default=24)
    p.add_argument("--limit", type=int)
    p.add_argument("--model", default="models/nvidia--NVIDIA-Nemotron-Nano-9B-v2")
    p.add_argument("--model-id", default="nvidia/NVIDIA-Nemotron-Nano-9B-v2")
    p.add_argument("--dtype", default="bf16")
    p.add_argument("--idle-s", type=float, default=10.0)
    p.add_argument("--allow-busy", action="store_true")
    p.add_argument("--resume")
    p.add_argument("--tag", default="")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def entropy(logp):
    return float(-(logp.exp() * logp).sum())


def step(model, tok_id, cache, pos):
    out = model(input_ids=tok_id.view(1, 1), cache_params=cache, use_cache=True,
                cache_position=torch.tensor([pos]), logits_to_keep=1)
    return out.logits[0, -1].float().log_softmax(-1)


@torch.inference_mode()
def prefill(model, ids_prefix, extra, device):
    """Fresh cache holding the prefix (one prefill pass; not measured)."""
    L = ids_prefix.shape[1]
    cache = nemotron.make_cache(model, kv="inplace", max_len=L + extra + 8)
    out = model(input_ids=ids_prefix, cache_params=cache, use_cache=True,
                cache_position=torch.arange(L, device=device), logits_to_keep=1)
    del out
    return cache


@torch.inference_mode()
def forced_answer(model, tok, cache, L, probe_ids, think_pos, max_answer, device):
    pos, lps = L, []
    for t in probe_ids:
        lps.append(step(model, torch.tensor(t, device=device), cache, pos))
        pos += 1
    rec = {"H_eat": entropy(lps[think_pos]), "H_first": entropy(lps[-1]), "p_first": float(lps[-1].max().exp())}
    toks, probs, cur, closed = [], [], lps[-1], False
    for _ in range(max_answer):
        p, t = cur.max(-1)
        toks.append(int(t))
        probs.append(float(p.exp()))
        text = tok.decode(toks, skip_special_tokens=True)
        if text.count("}") > text.count("{"):
            closed = True
            break
        if int(t) in EOS_IDS:
            break
        cur = step(model, t, cache, pos)
        pos += 1
    rec.update({"answer_ids": toks, "answer_probs": probs, "answer_tokens": len(toks), "closed": closed,
                "answer_text": tok.decode(toks, skip_special_tokens=True)})
    return rec


@torch.inference_mode()
def main():
    a = parse_args()
    traces = []
    for s in a.source:
        rid = json.loads((Path(s) / "run.json").read_text())["run_id"]
        traces += [{**t, "source_run": rid} for t in load_source(Path(s))]
    if a.limit:
        traces = traces[:a.limit]
    meter = get_meter(False)
    others = meter.other_processes()
    if others and not a.allow_busy:
        sys.exit(f"GPU in use by other processes {others}; pick a free GPU or --allow-busy")
    meter.strict = not a.allow_busy
    tok, model = nemotron.load_model(a.model, a.dtype, a.device, attn="gqa")
    nemotron.patch_skip_causal_mask(model)  # needed for CPU positions in the decode steps
    probe_ids = tok(a.probe_text, add_special_tokens=False).input_ids
    # "</think>" is several tokens here: EAT entropy is read after its last token
    think_pos = next(i for i in range(len(probe_ids)) if "</think>" in tok.decode(probe_ids[:i + 1]))
    print(f"GPU: {meter.name}; {len(traces)} traces; probe every {a.every}; probe = {len(probe_ids)} tokens "
          f"{tok.convert_ids_to_tokens(probe_ids)}", flush=True)
    idle = meter.measure_idle(a.idle_s)
    config = {"sources": a.source, "every": a.every, "probe_text": a.probe_text, "probe_ids": probe_ids,
              "think_pos": think_pos, "max_answer": a.max_answer, "decoding": "greedy", "dtype": a.dtype,
              "kv": "inplace", "attn": "gqa", "positions": "cpu (decode)", "prefill": "fresh per probe",
              "limit": a.limit}
    experiment = "Probe_signals_nemotron" + (f"_{a.tag}" if a.tag else "")
    rec = Recorder(experiment, config, nemotron.model_info(model, a.model_id, a.model, a.dtype), meter, idle,
                   resume_dir=a.resume)
    done = rec.done_keys(["source_run", "problem_id", "trial", "k"])
    print(f"Run dir: {rec.dir}", flush=True)
    status = "failed"
    try:
        for n, tr in enumerate(traces):
            P = len(tr["prompt_ids"])
            ended = tr["natural_len"] is not None
            think_len = tr["natural_len"] if ended else len(tr["output_ids"])
            ks = [k for k in range(a.every, think_len, a.every)
                  if (tr["source_run"], tr["problem_id"], tr["trial"], k) not in done]
            if not ks:
                continue
            ids = torch.tensor([tr["prompt_ids"] + tr["output_ids"]], device=a.device)
            t_tr = time.time()
            for k in ks:
                L = P + k
                cache = prefill(model, ids[:, :L], len(probe_ids) + a.max_answer, a.device)
                e0, t0 = meter.read()
                r = forced_answer(model, tok, cache, L, probe_ids, think_pos, a.max_answer, a.device)
                e1, t1 = meter.read()
                del cache
                g = qwen.grade("\\boxed{" + r["answer_text"], tr["gold"])
                rec.write({"experiment": experiment, "source_run": tr["source_run"], "problem_id": tr["problem_id"],
                           "trial": tr["trial"], "k": k, "L": L, "prompt_len": P, "think_len": think_len,
                           "thinking_ended": ended, "orig_correct": tr["orig_correct"], "gold": tr["gold"],
                           **r, **g, "E_start_mJ": e0, "E_end_mJ": e1, "t_start_s": t0, "t_end_s": t1})
            print(f"  [{n + 1}/{len(traces)}] {tr['problem_id']} t{tr['trial']}: {len(ks)} probes, "
                  f"think {think_len} tok, {time.time() - t_tr:.0f} s", flush=True)
        status = "complete"
    except GpuBusy:
        status = "gpu_busy"
        raise
    except KeyboardInterrupt:
        status = "interrupted"
        raise
    finally:
        rec.finish(status)
        print(f"Run {status}: {rec.dir}", flush=True)


if __name__ == "__main__":
    main()
