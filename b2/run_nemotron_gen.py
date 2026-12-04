"""S0 (plan_ssm_hybrid.md): Nemotron-Nano-9B-v2 answers math problems, thinking on vs off, with whole-answer energy.

The Nemotron counterpart of b2/run_b2b.py (same records, same E(k) checkpoints, same grading, same seeds scheme), but
with our own decode loop instead of HF generate(): NVIDIA's remote code does not hand generate() its cache properly,
and the loop lets the decode step use the checked fixes (llm/nemotron.py, all reproduce the uncached logits):
  --kv inplace     attention KV cache written in place (no torch.cat copy of the cache every step)
  --attn gqa       SDPA on the 8 KV heads (no repeat_kv 8 -> 40 copy)
  --positions cpu  cache_position on the CPU (no host sync in every Mamba layer); needs the unused causal mask skipped
Defaults are these fixes; `--kv cat --attn repeat --positions gpu` is NVIDIA's code path.

Each generation is one measurement:
  - whole-answer energy: raw NVML counter around prefill + decode (method "nvml"), Zeus window as a cross-check;
  - E(k) after k generated tokens (1, 2, 4, ..., 512, then every 512), read inside the loop with a GPU sync;
  - accuracy (math-verify on the text after "</think>"), token counts, thinking length, token-cap flag;
  - the full trace in traces.jsonl.

Sampling (model card): thinking on T = 0.6, top-p 0.95 (no top-k); thinking off greedy. Seeded per
(problem, mode, trial) with the same hash as the Qwen3 runs. Thinking switch: "/think" or "/no_think" system message;
the chat template then opens the answer with "<think>\\n" or "<think></think>". Note: "<think>" / "</think>" are not
single tokens in this tokenizer, so the end of thinking is found in the decoded text.

Usage:
  python b2/run_nemotron_gen.py --subset configs/aime_subset.json --problems aime2025/I-1 aime2025/I-2 \\
      --modes off on --max-new-on 32768 --max-new-off 8192 --tag aime --stop-at 21:00
"""

import argparse
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from energy import GpuBusy, Recorder, get_meter  # noqa: E402
from energy.checkpoint import checkpoint_grid  # noqa: E402
from energy.window import Window  # noqa: E402
from llm import nemotron, qwen  # noqa: E402

INSTRUCTION = qwen.MATH_INSTRUCTION
SAMPLING = {"on": {"temperature": 0.6, "top_p": 0.95, "top_k": None}, "off": {"greedy": True}}
EOS_IDS = (2, 11, 12)  # generation_config.json eos_token_id


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="models/nvidia--NVIDIA-Nemotron-Nano-9B-v2")
    p.add_argument("--model-id", default="nvidia/NVIDIA-Nemotron-Nano-9B-v2")
    p.add_argument("--dtype", choices=list(nemotron.DTYPES), default="bf16")
    p.add_argument("--kv", choices=["cat", "inplace"], default="inplace")
    p.add_argument("--attn", choices=["repeat", "gqa"], default="gqa")
    p.add_argument("--positions", choices=["gpu", "cpu"], default="cpu")
    p.add_argument("--modes", nargs="+", choices=["off", "on"], default=["off", "on"])
    p.add_argument("--T-on", type=int, default=1)
    p.add_argument("--T-off", type=int, default=1)
    p.add_argument("--max-new-on", type=int, default=32768)
    p.add_argument("--max-new-off", type=int, default=8192)
    p.add_argument("--subset", default="configs/aime_subset.json")
    p.add_argument("--problems", nargs="+")
    p.add_argument("--limit", type=int)
    p.add_argument("--no-zeus", action="store_true")
    p.add_argument("--stop-at", help="local time HH:MM; no generation is started that would not finish before it")
    p.add_argument("--idle-s", type=float, default=30.0)
    p.add_argument("--allow-busy", action="store_true")
    p.add_argument("--resume")
    p.add_argument("--tag", default="")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def deadline(stop_at):
    if not stop_at:
        return None
    h, m = map(int, stop_at.split(":"))
    now = dt.datetime.now()
    t = now.replace(hour=h, minute=m, second=0, microsecond=0)
    if t <= now:  # a time earlier than now means tomorrow (overnight queues)
        t += dt.timedelta(days=1)
    return t.timestamp()


def sample(logits: torch.Tensor, mode: str, gen: torch.Generator) -> torch.Tensor:
    """Next token (0-dim tensor on the GPU). Thinking on: temperature + nucleus; thinking off: greedy."""
    if mode == "off":
        return logits.argmax()
    s = SAMPLING["on"]
    probs = torch.softmax(logits.float() / s["temperature"], dim=-1)
    p_sorted, idx = probs.sort(descending=True)
    cum = p_sorted.cumsum(-1)
    p_sorted = p_sorted.masked_fill(cum - p_sorted > s["top_p"], 0.0)  # keep the smallest prefix with mass >= top_p
    choice = torch.multinomial(p_sorted / p_sorted.sum(), 1, generator=gen)
    return idx[choice[0]]


@torch.inference_mode()
def generate(model, ids: torch.Tensor, mode: str, max_new: int, seed: int, a, meter, ks: set):
    """Prefill + decode until EOS or max_new tokens. Returns output ids and E(k) rows (counter values)."""
    P = ids.shape[1]
    cache = nemotron.make_cache(model, kv=a.kv, max_len=P + max_new + 8)
    gen = torch.Generator(device=ids.device).manual_seed(seed)
    out = model(input_ids=ids, cache_params=cache, use_cache=True,
                cache_position=torch.arange(P, device=ids.device), logits_to_keep=1)
    logits = out.logits[0, -1]
    toks, ckpts = [], []
    pos_dev = "cpu" if a.positions == "cpu" else ids.device
    for k in range(1, max_new + 1):
        nxt = sample(logits, mode, gen)
        t = int(nxt.item())  # one host sync per token, as in generate()
        toks.append(t)
        if k in ks:
            e, ts = meter.read()
            ckpts.append({"k": k, "E_mJ": e, "t_s": ts})
        if t in EOS_IDS or k == max_new:
            break
        out = model(input_ids=nxt.view(1, 1), cache_params=cache, use_cache=True,
                    cache_position=torch.tensor([P + k - 1], device=pos_dev), logits_to_keep=1)
        logits = out.logits[0, -1]
    del cache
    return toks, ckpts


def split_output(tok, out_ids: list[int], mode: str, max_new: int) -> dict:
    """Thinking / answer split on the decoded text ("</think>" is three tokens here)."""
    ended_with_eos = bool(out_ids) and out_ids[-1] in EOS_IDS
    hit_cap = len(out_ids) >= max_new and not ended_with_eos
    text = tok.decode(out_ids, skip_special_tokens=False)
    pos = None
    if mode == "on" and "</think>" in text:
        lo, hi = 1, len(out_ids)  # first k whose decoded prefix contains "</think>"
        while lo < hi:
            mid = (lo + hi) // 2
            if "</think>" in tok.decode(out_ids[:mid], skip_special_tokens=False):
                hi = mid
            else:
                lo = mid + 1
        pos = lo - 1  # index of the last token of "</think>"
    if mode == "off":
        natural_len, answer_text = 0, tok.decode(out_ids, skip_special_tokens=True)
    elif pos is None:
        natural_len, answer_text = None, ""
    else:
        natural_len, answer_text = pos + 1, text.split("</think>", 1)[1]
        answer_text = tok.decode(tok(answer_text, add_special_tokens=False).input_ids, skip_special_tokens=True)
    return {"output_len": len(out_ids), "think_end_pos": pos, "natural_len": natural_len,
            "answer_tokens": len(out_ids) - (pos + 1) if pos is not None else (len(out_ids) if mode == "off" else 0),
            "thinking_tokens": (pos + 1 if pos is not None else len(out_ids)) if mode == "on" else 0,
            "hit_token_cap": hit_cap, "answer_text": answer_text, "text": text}


def main():
    a = parse_args()
    if not torch.cuda.is_available():
        sys.exit("CUDA not available")
    stop_ts = deadline(a.stop_at)
    meter = get_meter(False)
    others = meter.other_processes()
    if others and not a.allow_busy:
        sys.exit(f"GPU in use by other processes {others}; pick a free GPU or --allow-busy")
    meter.strict = not a.allow_busy
    print(f"GPU: {meter.name}", flush=True)

    subset = qwen.load_subset(Path(a.subset))
    problems = subset["problems"]
    if a.problems:
        want = set(a.problems)
        problems = [p for p in problems if p["problem_id"] in want]
        missing = want - {p["problem_id"] for p in problems}
        if missing:
            sys.exit(f"not in {a.subset}: {sorted(missing)}")
    if a.limit:
        problems = problems[:a.limit]

    tok, model = nemotron.load_model(a.model, a.dtype, a.device, attn=a.attn)
    if a.positions == "cpu":
        nemotron.patch_skip_causal_mask(model)
    max_new = {"on": a.max_new_on, "off": a.max_new_off}
    T = {"on": a.T_on, "off": a.T_off}
    window = Window(meter, use_zeus=not a.no_zeus)
    print(f"Measuring idle power for {a.idle_s:.0f} s ...", flush=True)
    idle = meter.measure_idle(a.idle_s)
    print(f"  idle: {idle['mean_W']:.1f} W", flush=True)

    config = {
        "dataset": subset["source"], "subset_file": Path(a.subset).name,
        "problem_ids": [p["problem_id"] for p in problems], "modes": a.modes, "T": T, "max_new_tokens": max_new,
        "decoding": {m: SAMPLING[m] for m in a.modes}, "instruction": INSTRUCTION,
        "thinking_switch": "system message /think or /no_think (chat template)", "eos_ids": list(EOS_IDS),
        "dtype": a.dtype, "batch_size": 1, "kv": a.kv, "attn": a.attn, "positions": a.positions,
        "skip_causal_mask": a.positions == "cpu", "decode_loop": "own loop (llm.nemotron cache), one host sync per token",
        "zeus": window.zeus is not None, "checkpoints": "1,2,4,...,512 then every 512",
        "grader": "math-verify on the text after </think>", "seed": "llm.qwen.seed_for(problem, mode, trial)",
        "order": "mode, then trial, then problem",
    }
    experiment = "Nemotron_gen" + (f"_{a.tag}" if a.tag else "")
    rec = Recorder(experiment, config, nemotron.model_info(model, a.model_id, a.model, a.dtype), meter, idle,
                   resume_dir=a.resume)
    done = rec.done_keys(["problem_id", "mode", "trial"])
    traces = open(rec.dir / "traces.jsonl", "a")
    print(f"Run dir: {rec.dir}", flush=True)

    # untimed warm-up: kernels, allocator, Triton
    for mode in a.modes:
        ids = nemotron.prompt_ids(tok, problems[0]["problem"], mode, INSTRUCTION, a.device)
        generate(model, ids, mode, 32, 0, a, meter, set())
    meter.sync()

    durations = {"on": [], "off": []}
    status = "failed"
    try:
        for mode in a.modes:
            for trial in range(T[mode]):
                for prob in problems:
                    key = (prob["problem_id"], mode, trial)
                    if key in done:
                        continue
                    if stop_ts is not None:
                        guess = max(durations[mode]) if durations[mode] else (max_new[mode] * 0.025)
                        if time.time() + 1.1 * guess > stop_ts:
                            print(f"Stopping: next {mode} generation (~{guess:.0f} s) would pass --stop-at", flush=True)
                            status = "stopped"
                            raise StopIteration
                    seed = qwen.seed_for(prob["problem_id"], mode, trial)
                    ids = nemotron.prompt_ids(tok, prob["problem"], mode, INSTRUCTION, a.device)
                    P = ids.shape[1]
                    ks = set(checkpoint_grid(max_new[mode]))
                    others = meter.other_processes()
                    with window.measure() as w:
                        out_ids, ck = generate(model, ids, mode, max_new[mode], seed, a, meter, ks)
                    split = split_output(tok, out_ids, mode, max_new[mode])
                    g = qwen.grade(split["answer_text"], prob["answer"])
                    dur = w["t_end_s"] - w["t_start_s"]
                    durations[mode].append(dur)
                    rec.write({
                        "experiment": experiment, "method": "nvml", "problem_id": prob["problem_id"],
                        "level": prob["level"], "mode": mode, "trial": trial, "seed": seed, "prompt_len": P,
                        **{k: v for k, v in split.items() if k not in ("answer_text", "text")},
                        **g, "gold": prob["answer"], **w,
                        "checkpoints": [{"k": c["k"], "E_mJ": c["E_mJ"] - w["E_start_mJ"],
                                         "t_s": c["t_s"] - w["t_start_s"]} for c in ck],
                        **meter.state(), "other_processes": others,
                    })
                    traces.write(json.dumps({"problem_id": prob["problem_id"], "mode": mode, "trial": trial,
                                             "seed": seed, "prompt_ids": ids[0].tolist(), "output_ids": out_ids,
                                             "think_end_pos": split["think_end_pos"], "text": split["text"]}) + "\n")
                    traces.flush()
                    os.fsync(traces.fileno())
                    E_J = (w["E_end_mJ"] - w["E_start_mJ"]) / 1000
                    zeus = f" zeus {w['zeus_mJ'] / 1000:8.1f} J" if "zeus_mJ" in w else ""
                    print(f"{mode:3s} t{trial} {prob['problem_id']:16s} {split['output_len']:6d} tok "
                          f"{dur:7.1f} s {E_J:9.1f} J{zeus} {1000 * E_J / max(split['output_len'], 1):7.1f} mJ/tok "
                          f"{'OK ' if g['correct'] else 'BAD'} pred={g['pred']} gold={prob['answer']}"
                          f"{' CAP' if split['hit_token_cap'] else ''}", flush=True)
        status = "complete"
    except StopIteration:
        pass
    except GpuBusy:
        status = "gpu_busy"
        raise
    except KeyboardInterrupt:
        status = "interrupted"
        raise
    finally:
        traces.close()
        rec.finish(status)
        print(f"Run {status}: {rec.dir}", flush=True)


if __name__ == "__main__":
    main()
