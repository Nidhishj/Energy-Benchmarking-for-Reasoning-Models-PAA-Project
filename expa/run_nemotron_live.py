"""Live decode of a long text with Nemotron-Nano-9B-v2, energy every `--window` tokens (live vs replayed step).

The Nemotron counterpart of expa/run_live_trace.py, on the same text as the Nemotron component runs
(expa/run_nemotron_components.py: Nemotron chat prompt + the Qwen3 aime2025/I-11 t0 thinking text, re-tokenized).
Teacher-forced: one forward pass per token with that token's logits, i.e. the work of a decode step minus sampling.
The energy per token of window [L, L + W) is compared with the replayed full step at context L (analysis/
analyze_nemotron_live.py).

  1. Warm-up on a separate short cache (unmeasured, then thrown away: the Mamba state cannot be cut back).
  2. Prefill the prompt in one pass (the Mamba mixer cannot prefill in chunks; unmeasured).
  3. For each window of W tokens: synced counter read, W one-token forward passes, synced counter read.

--kv / --attn select NVIDIA's code (cat, repeat) or the fixed attention (inplace, gqa), as in the component runner.
--resume rebuilds the cache with one prefill up to the first missing window.

Usage:
  python expa/run_nemotron_live.py --source results/runs/B2b_aime/<run> --kv inplace --attn gqa --tag inplace_gqa
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from energy import GpuBusy, Recorder, get_meter  # noqa: E402
from expa.run_nemotron_components import context_ids  # noqa: E402
from llm import nemotron  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", required=True, help="B2b run dir with saved Qwen3 thinking traces (text is reused)")
    p.add_argument("--problem", default="aime2025/I-11")
    p.add_argument("--trial", type=int, default=0)
    p.add_argument("--kv", choices=["cat", "inplace"], default="cat")
    p.add_argument("--attn", choices=["repeat", "gqa"], default="repeat")
    p.add_argument("--window", type=int, default=512)
    p.add_argument("--max-len", type=int, default=33280, help="stop at this many tokens in the cache")
    p.add_argument("--model", default="models/nvidia--NVIDIA-Nemotron-Nano-9B-v2")
    p.add_argument("--model-id", default="nvidia/NVIDIA-Nemotron-Nano-9B-v2")
    p.add_argument("--dtype", choices=list(nemotron.DTYPES), default="bf16")
    p.add_argument("--idle-s", type=float, default=30.0)
    p.add_argument("--allow-busy", action="store_true")
    p.add_argument("--resume")
    p.add_argument("--tag", default="")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


@torch.inference_mode()
def main():
    a = parse_args()
    if not torch.cuda.is_available():
        sys.exit("CUDA not available")
    meter = get_meter(False)
    others = meter.other_processes()
    if others and not a.allow_busy:
        sys.exit(f"GPU in use by other processes {others}; pick a free GPU or --allow-busy")
    meter.strict = not a.allow_busy

    tok, model = nemotron.load_model(a.model, a.dtype, a.device, attn=a.attn)
    ids, ctx = context_ids(tok, Path(a.source), a.problem, a.trial, a.max_len)
    P = ctx["prompt_len"]
    end = min(len(ids), a.max_len)
    print(f"GPU: {meter.name}; text {ctx['text_from']}: prompt {P}, live decode to {end}, kv {a.kv}, attn {a.attn}",
          flush=True)
    print(f"Measuring idle power for {a.idle_s:.0f} s ...", flush=True)
    idle = meter.measure_idle(a.idle_s)
    print(f"  idle: {idle['mean_W']:.1f} W", flush=True)

    config = {"source_run": json.loads((Path(a.source) / "run.json").read_text())["run_id"], "problem_id": a.problem,
              "trace_trial": a.trial, "context_text": ctx, "prompt_len": P, "end": end, "window": a.window,
              "kv": a.kv, "attn": a.attn, "dtype": a.dtype, "batch_size": 1,
              "method": "teacher-forced decode, one forward per token, logits_to_keep=1; synced reads per window; "
                        "one-pass prefill (unmeasured); warm-up on a separate cache"}
    experiment = "Nemotron_live" + (f"_{a.tag}" if a.tag else "")
    rec = Recorder(experiment, config, nemotron.model_info(model, a.model_id, a.model, a.dtype), meter, idle,
                   resume_dir=a.resume)
    done = {k[0] for k in rec.done_keys(["window_start"])}
    print(f"Run dir: {rec.dir}", flush=True)

    starts = list(range(P, end - a.window + 1, a.window))
    todo = [s for s in starts if s not in done]
    status = "failed"
    try:
        if todo:
            dev_ids = torch.tensor([ids[:end]], device=a.device)
            # warm-up: kernels and allocator, on a throwaway cache
            w = nemotron.make_cache(model, kv=a.kv, max_len=1024)
            nemotron.prefill(model, w, dev_ids[:, :512])
            for i in range(512, 576):
                nemotron.decode_step(model, w, dev_ids[:, i:i + 1], i)
            del w
            torch.cuda.empty_cache()
            first = todo[0]
            cache = nemotron.make_cache(model, kv=a.kv, max_len=end + 16)
            nemotron.prefill(model, cache, dev_ids[:, :first])  # prompt (+ already measured windows), unmeasured
            meter.sync()
            assert cache.get_seq_length() == first
            t_run = time.time()
            for s in starts:
                if s < first:
                    continue
                e0, t0 = meter.read()
                for i in range(s, s + a.window):
                    nemotron.decode_step(model, cache, dev_ids[:, i:i + 1], i)
                e1, t1 = meter.read()
                if s in done:
                    continue
                rec.write({"experiment": experiment, "method": "live_window", "window_start": s,
                           "window_end": s + a.window, "n_tokens": a.window, "E_start_mJ": e0, "E_end_mJ": e1,
                           "t_start_s": t0, "t_end_s": t1, "kv": a.kv, "attn": a.attn, **meter.state()})
                if (s - P) % (8 * a.window) == 0:
                    print(f"  L={s:6d}: {(e1 - e0) / a.window / 1e3:6.3f} J/token, "
                          f"{1e3 * (t1 - t0) / a.window:6.2f} ms/token  ({time.time() - t_run:5.0f} s)", flush=True)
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
