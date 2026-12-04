"""Exp A for a hybrid Mamba-2 / attention model (Nemotron-Nano-9B-v2): CLEAR component energy of ONE decode step at
growing context L, for each block type and inside each block. Runs in the separate env /scratch/nidhish/envs/mamba.

Nemotron has 56 blocks, each RMSNorm -> one mixer -> residual: 27 Mamba-2 (M), 25 MLP (-), 4 attention (*)
(config hybrid_override_pattern). One block of each type is measured (default: Mamba 0, MLP 1, attention 14) and
multiplied by its count; --mamba-layers / --mlp-layers / --attn-layers add more blocks for a layer check.

Components (one call = one module for one new token with L tokens before it):
  Mamba block   m_block (norm + mixer + residual), m_norm (input RMSNorm), m_mixer, and inside the mixer:
                m_in_proj (Linear 4480 -> 22656: z, x, B, C, dt), m_conv (causal_conv1d_update: width-4 depthwise conv,
                state updated in place), m_ssm (selective_state_update: h <- exp(dt A) h + dt B x^T, y = C h + D x, state
                updated in place), m_gnorm (gated RMSNorm: norm(y) * silu(z)), m_out_proj (Linear 10240 -> 4480)
  MLP block     f_block, f_norm, f_mixer, f_up (Linear 4480 -> 15680), f_act (ReLU^2), f_down (Linear 15680 -> 4480)
  Attention     a_block, a_norm, a_mixer (projections + KV cache cat + repeat_kv + SDPA), a_q, a_k, a_v, a_o (Linear),
                a_sdpa (the SDPA call alone, on the repeated K/V: 40 query heads over L+1 tokens)
  Model         embed, final_norm, lm_head, full_step (model forward for one token, logits for that token)

How each is replayed:
  - Modules (norms, projections, mixers, blocks): inputs captured with forward pre-hooks during one real decode step.
  - m_conv, m_ssm, a_sdpa are function calls inside the mixer, not modules: the functions are wrapped during the real
    step to record their exact arguments, then called directly.
  - Attention gets a frozen KV cache (returns cat(cached K/V, new K/V), stores nothing), as for Qwen3.
  - Mamba state: the conv and SSM kernels update their state in place, so N replays are N recurrent steps.
    --state evolve (default): the state is left to evolve (cost is data-independent: fixed shapes).
    --state restore: the state is copied back from a snapshot before every call; the copies alone are measured as
    m_copy_conv / m_copy_ssm / m_copy_states and are subtracted in the analysis. The two modes should agree.
  - full_step: the real cache; after each call the attention KV is cut back to L (views, no copy) and the Mamba state
    evolves (as in --state evolve).

Context text: Nemotron's chat prompt for a saved AIME problem + "<think>\n" + the saved Qwen3 thinking text,
re-tokenized with Nemotron's tokenizer (a decode step's cost depends on L, not content: Exp B). If one trace is too
short, the thinking of the next longest traces is appended.

Usage:
  CUDA_VISIBLE_DEVICES=1 /scratch/nidhish/envs/mamba/bin/python expa/run_nemotron_components.py \
      --source results/runs/B2b_aime/20261117-000045_B2b_aime_gpu1_725358c0 --contexts 256 1024 4096 8192 16384 32768
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from energy import GpuBusy, Recorder, clear_measure, get_meter  # noqa: E402
from energy.graphs import graphed  # noqa: E402
from llm import nemotron  # noqa: E402

MAMBA = ["m_block", "m_norm", "m_mixer", "m_in_proj", "m_conv", "m_ssm", "m_gnorm", "m_out_proj"]
MLP = ["f_block", "f_norm", "f_mixer", "f_up", "f_act", "f_down"]
ATTN = ["a_block", "a_norm", "a_mixer", "a_q", "a_k", "a_v", "a_o", "a_sdpa"]
MODEL = ["embed", "final_norm", "lm_head", "full_step"]
COPIES = ["m_copy_conv", "m_copy_ssm", "m_copy_states"]
STATEFUL = {"m_block", "m_mixer", "m_conv", "m_ssm"}
INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", required=True, help="B2b run dir with saved Qwen3 thinking traces (text is reused)")
    p.add_argument("--problem", default="aime2025/I-11")
    p.add_argument("--trial", type=int, default=0)
    p.add_argument("--contexts", type=int, nargs="+", default=[256, 1024, 4096, 8192, 16384, 32768])
    p.add_argument("--components", nargs="+", default=MAMBA + MLP + ATTN + MODEL)
    p.add_argument("--mamba-layers", type=int, nargs="+", default=[0])
    p.add_argument("--mlp-layers", type=int, nargs="+", default=[1])
    p.add_argument("--attn-layers", type=int, nargs="+", default=[14])
    p.add_argument("--state", choices=["evolve", "restore"], default="evolve")
    p.add_argument("--kv", choices=["cat", "inplace"], default="cat",
                   help="attention KV cache: NVIDIA's torch.cat (default) or written in place")
    p.add_argument("--attn", choices=["repeat", "gqa"], default="repeat",
                   help="attention: NVIDIA's repeat_kv + SDPA (default) or SDPA enable_gqa on the 8 KV heads")
    p.add_argument("--positions", choices=["gpu", "cpu"], default="gpu",
                   help="cache_position on the GPU (as generate() passes it: every Mamba layer's `cache_position[0] > 0` "
                        "check is then a host sync) or on the CPU (no syncs; needs --skip-causal-mask)")
    p.add_argument("--skip-causal-mask", action="store_true",
                   help="do not build the unused 4-D attention mask each step (llm.nemotron.patch_skip_causal_mask)")
    p.add_argument("--graph", action="store_true",
                   help="replay each component as a CUDA graph (implies --positions cpu --skip-causal-mask)")
    p.add_argument("--T", type=int, default=10)
    p.add_argument("--target-s", type=float, default=2.0)
    p.add_argument("--pause-s", type=float, default=0.5)
    p.add_argument("--warmup-calls", type=int, default=100)
    p.add_argument("--model", default="models/nvidia--NVIDIA-Nemotron-Nano-9B-v2")
    p.add_argument("--model-id", default="nvidia/NVIDIA-Nemotron-Nano-9B-v2")
    p.add_argument("--dtype", choices=list(nemotron.DTYPES), default="bf16")
    p.add_argument("--idle-s", type=float, default=30.0)
    p.add_argument("--allow-busy", action="store_true")
    p.add_argument("--resume")
    p.add_argument("--tag", default="")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def context_ids(tok, src: Path, problem: str, trial: int, need: int) -> tuple[list[int], dict]:
    """Nemotron tokens: chat prompt of `problem` + <think> + Qwen3 thinking text, padded with other traces' thinking."""
    traces = [json.loads(line) for line in open(src / "traces.jsonl")]
    traces = [t for t in traces if t["mode"] == "on"]
    main = next(t for t in traces if t["problem_id"] == problem and t["trial"] == trial)
    problems = json.loads((Path(__file__).resolve().parent.parent / "configs" / "aime_subset.json").read_text())
    rows = problems["problems"] if isinstance(problems, dict) and "problems" in problems else problems
    text = next((r.get("problem") or r.get("question")) for r in rows if (r.get("id") or r.get("problem_id")) == problem)
    prompt = nemotron.prompt_ids(tok, text, "on", INSTRUCTION, "cpu")[0].tolist()
    ids = prompt + tok("<think>\n", add_special_tokens=False).input_ids
    used = []
    for t in [main] + sorted([t for t in traces if t is not main], key=lambda t: -len(t["output_ids"])):
        if len(ids) > need:
            break
        thinking = t["text"].split("</think>")[0].replace("<think>", "")
        ids += tok(thinking, add_special_tokens=False).input_ids
        used.append(f"{t['problem_id']} t{t['trial']}")
    return ids, {"prompt_len": len(prompt), "text_from": used, "n_tokens": len(ids)}


class FrozenInplaceKV:
    """In-place counterpart of FrozenKV: K/V for L tokens in a buffer; one call writes the new token into slot L (the
    same slot every replay) and returns views of L + 1 tokens, i.e. exactly the real in-place decode step."""

    def __init__(self, kbuf, vbuf, L):
        self.kbuf, self.vbuf, self.L = kbuf, vbuf, L

    def update(self, k, v, layer_idx, cache_kwargs=None):
        L = self.L
        self.kbuf[:, :, L:L + 1].copy_(k)
        self.vbuf[:, :, L:L + 1].copy_(v)
        return self.kbuf[:, :, :L + 1], self.vbuf[:, :, :L + 1]


class FrozenKV:
    """In place of the cache inside one attention call: cat(cached K/V, new K/V), nothing stored."""

    def __init__(self, k, v):
        self.k, self.v = k, v

    def update(self, k, v, layer_idx, cache_kwargs=None):
        return torch.cat([self.k, k], dim=2), torch.cat([self.v, v], dim=2)


@torch.inference_mode()
def capture(model, ids: list[int], L: int, layers: dict, device: str, kv: str = "cat"):
    """Cache for ids[:L] (one-pass prefill), then one real decode step of ids[L] with hooks and function wrappers."""
    mod = nemotron.remote_module(model)
    cache = nemotron.make_cache(model, kv=kv, max_len=L + 8)
    nemotron.prefill(model, cache, torch.tensor([ids[:L]], device=device))
    assert cache.get_seq_length() == L
    kv0 = {i: (cache.key_cache[i], cache.value_cache[i]) for i in cache.attention_layers}
    snap = {i: (cache.conv_states[i].clone(), cache.ssm_states[i].clone()) for i in layers["mamba"]}
    B = model.backbone.layers
    got, current = {}, [None]

    def grab(name):
        def hook(m, args, kwargs):
            got[name] = (args, dict(kwargs))
        return hook

    def enter(name):
        def hook(m, args, kwargs):
            current[0] = name
        return hook

    def leave(m, args, out):
        current[0] = None

    mods = [("embed", model.backbone.embeddings), ("final_norm", model.backbone.norm_f), ("lm_head", model.lm_head)]
    for i in layers["mamba"]:
        mx = B[i].mixer
        mods += [(f"m_block@{i}", B[i]), (f"m_norm@{i}", B[i].norm), (f"m_mixer@{i}", mx),
                 (f"m_in_proj@{i}", mx.in_proj), (f"m_gnorm@{i}", mx.norm), (f"m_out_proj@{i}", mx.out_proj)]
    for i in layers["mlp"]:
        mx = B[i].mixer
        mods += [(f"f_block@{i}", B[i]), (f"f_norm@{i}", B[i].norm), (f"f_mixer@{i}", mx), (f"f_up@{i}", mx.up_proj),
                 (f"f_act@{i}", mx.act_fn), (f"f_down@{i}", mx.down_proj)]
    for i in layers["attn"]:
        mx = B[i].mixer
        mods += [(f"a_block@{i}", B[i]), (f"a_norm@{i}", B[i].norm), (f"a_mixer@{i}", mx), (f"a_q@{i}", mx.q_proj),
                 (f"a_k@{i}", mx.k_proj), (f"a_v@{i}", mx.v_proj), (f"a_o@{i}", mx.o_proj)]
    hs = [m.register_forward_pre_hook(grab(n), with_kwargs=True) for n, m in mods]
    for i in layers["mamba"] + layers["attn"]:
        hs.append(B[i].mixer.register_forward_pre_hook(enter(i), with_kwargs=True))
        hs.append(B[i].mixer.register_forward_hook(leave))

    orig = {"conv": mod.causal_conv1d_update, "ssm": mod.selective_state_update,
            "sdpa": torch.nn.functional.scaled_dot_product_attention}

    def wrap(kind, name):
        def f(*args, **kwargs):
            if current[0] is not None:
                got[f"{name}@{current[0]}"] = (args, dict(kwargs))
            return orig[kind](*args, **kwargs)
        return f

    mod.causal_conv1d_update = wrap("conv", "m_conv")
    mod.selective_state_update = wrap("ssm", "m_ssm")
    torch.nn.functional.scaled_dot_product_attention = wrap("sdpa", "a_sdpa")
    step_in = {"input_ids": torch.tensor([[ids[L]]], device=device), "cache_position": torch.tensor([L], device=device)}
    try:
        model(**step_in, cache_params=cache, use_cache=True, logits_to_keep=1)
    finally:
        mod.causal_conv1d_update, mod.selective_state_update = orig["conv"], orig["ssm"]
        torch.nn.functional.scaled_dot_product_attention = orig["sdpa"]
        for h in hs:
            h.remove()
    # back to L tokens: attention KV to the saved views, Mamba state to the snapshot
    for i, (k, v) in kv0.items():
        cache.key_cache[i], cache.value_cache[i] = k, v
    for i, (c, s) in snap.items():
        cache.conv_states[i].copy_(c)
        cache.ssm_states[i].copy_(s)
    assert cache.get_seq_length() == L
    missing = [n for n in [f"m_conv@{i}" for i in layers["mamba"]] + [f"m_ssm@{i}" for i in layers["mamba"]]
               + [f"a_sdpa@{i}" for i in layers["attn"]] if n not in got]
    if missing:
        raise RuntimeError(f"not captured (decode path not taken?): {missing}")
    return cache, got, step_in, kv0, snap


def make_fns(model, cache, got, step_in, kv0, snap, layers: dict, state: str) -> dict:
    B = model.backbone.layers
    fns = {}

    def restore(i, conv=True, ssm=True):
        if conv:
            cache.conv_states[i].copy_(snap[i][0])
        if ssm:
            cache.ssm_states[i].copy_(snap[i][1])

    def call(fn, i=None, conv=True, ssm=True):
        if state == "restore" and i is not None:
            def g():
                restore(i, conv, ssm)
                return fn()
            return g
        return fn

    for i in layers["mamba"]:
        blk, mx = B[i], B[i].mixer
        cargs, ckw = got[f"m_conv@{i}"]
        sargs, skw = got[f"m_ssm@{i}"]
        mod = nemotron.remote_module(model)
        for name, f, c, s in [
            ("m_block", lambda a=got[f"m_block@{i}"], b=blk: b(*a[0], **a[1]), True, True),
            ("m_mixer", lambda a=got[f"m_mixer@{i}"], m=mx: m(*a[0], **a[1]), True, True),
            ("m_conv", lambda: mod.causal_conv1d_update(*cargs, **ckw), True, False),
            ("m_ssm", lambda: mod.selective_state_update(*sargs, **skw), False, True),
        ]:
            fns[f"{name}@{i}"] = call(f, i, c, s)
        fns[f"m_norm@{i}"] = lambda a=got[f"m_norm@{i}"], m=blk.norm: m(*a[0], **a[1])
        fns[f"m_in_proj@{i}"] = lambda a=got[f"m_in_proj@{i}"], m=mx.in_proj: m(*a[0], **a[1])
        fns[f"m_gnorm@{i}"] = lambda a=got[f"m_gnorm@{i}"], m=mx.norm: m(*a[0], **a[1])
        fns[f"m_out_proj@{i}"] = lambda a=got[f"m_out_proj@{i}"], m=mx.out_proj: m(*a[0], **a[1])
        fns[f"m_copy_conv@{i}"] = lambda i=i: restore(i, True, False)
        fns[f"m_copy_ssm@{i}"] = lambda i=i: restore(i, False, True)
        fns[f"m_copy_states@{i}"] = lambda i=i: restore(i, True, True)
    for i in layers["mlp"]:
        blk, mx = B[i], B[i].mixer
        for name, m in [("f_block", blk), ("f_norm", blk.norm), ("f_mixer", mx), ("f_up", mx.up_proj),
                        ("f_act", mx.act_fn), ("f_down", mx.down_proj)]:
            fns[f"{name}@{i}"] = lambda a=got[f"{name}@{i}"], m=m: m(*a[0], **a[1])
    for i in layers["attn"]:
        blk, mx = B[i], B[i].mixer
        frozen = FrozenInplaceKV(cache.kbuf[i], cache.vbuf[i], kv0[i][0].shape[-2]) if cache.kv_mode == "inplace" \
            else FrozenKV(*kv0[i])
        bargs, bkw = got[f"a_block@{i}"]
        margs, mkw = got[f"a_mixer@{i}"]
        fns[f"a_block@{i}"] = lambda b=blk, x=bargs, kw={**bkw, "cache_params": frozen}: b(*x, **kw)
        fns[f"a_mixer@{i}"] = lambda m=mx, x=margs, kw={**mkw, "past_key_value": frozen}: m(*x, **kw)
        for name, m in [("a_norm", blk.norm), ("a_q", mx.q_proj), ("a_k", mx.k_proj), ("a_v", mx.v_proj),
                        ("a_o", mx.o_proj)]:
            fns[f"{name}@{i}"] = lambda a=got[f"{name}@{i}"], m=m: m(*a[0], **a[1])
        qargs, qkw = got[f"a_sdpa@{i}"]
        fns[f"a_sdpa@{i}"] = lambda x=qargs, kw=qkw: torch.nn.functional.scaled_dot_product_attention(*x, **kw)

    fns["embed"] = lambda: model.backbone.embeddings(step_in["input_ids"])
    fns["final_norm"] = lambda a=got["final_norm"]: model.backbone.norm_f(*a[0], **a[1])
    fns["lm_head"] = lambda a=got["lm_head"]: model.lm_head(*a[0], **a[1])

    def full_step():
        model(**step_in, cache_params=cache, use_cache=True, logits_to_keep=1)
        for i, (k, v) in kv0.items():
            cache.key_cache[i], cache.value_cache[i] = k, v
    fns["full_step"] = full_step
    return fns


def targets(components: list[str], layers: dict, state: str) -> list[str]:
    out = []
    for c in components:
        if c in MAMBA or c in COPIES:
            out += [f"{c}@{i}" for i in layers["mamba"]]
        elif c in MLP:
            out += [f"{c}@{i}" for i in layers["mlp"]]
        elif c in ATTN:
            out += [f"{c}@{i}" for i in layers["attn"]]
        else:
            out.append(c)
    if state == "restore" and not any(c in COPIES for c in components):
        out += [f"{c}@{i}" for c in COPIES for i in layers["mamba"]]
    return out


def time_per_call(fn, meter, n: int = 50) -> float:
    with torch.inference_mode():
        for _ in range(10):
            fn()
        meter.sync()
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        meter.sync()
    return (time.perf_counter() - t0) / n


def main():
    a = parse_args()
    if a.graph:
        a.positions, a.skip_causal_mask = "cpu", True
    if a.positions == "cpu" and not a.skip_causal_mask:
        sys.exit("--positions cpu needs --skip-causal-mask (the unused mask is built from the positions on the GPU)")
    if not torch.cuda.is_available():
        sys.exit("CUDA not available")
    meter = get_meter(False)
    others = meter.other_processes()
    if others and not a.allow_busy:
        sys.exit(f"GPU in use by other processes {others}; pick a free GPU or --allow-busy")
    meter.strict = not a.allow_busy

    tok, model = nemotron.load_model(a.model, a.dtype, a.device, attn=a.attn)
    if a.skip_causal_mask:
        nemotron.patch_skip_causal_mask(model)
    if a.graph:
        nemotron.patch_blocks_current_stream(model)
    kinds = nemotron.layer_kinds(model)
    layers = {"mamba": a.mamba_layers, "mlp": a.mlp_layers, "attn": a.attn_layers}
    for kind, want in [("mamba", "mamba"), ("mlp", "mlp"), ("attn", "attention")]:
        bad = [i for i in layers[kind] if kinds[i] != want]
        if bad:
            sys.exit(f"--{kind}-layers {bad} are not {want} blocks")
    ids, ctx = context_ids(tok, Path(a.source), a.problem, a.trial, max(a.contexts) + 1)
    contexts = [L for L in a.contexts if L < len(ids)]
    print(f"GPU: {meter.name}; context text {ctx}; contexts {contexts}", flush=True)
    print(f"Measuring idle power for {a.idle_s:.0f} s ...", flush=True)
    idle = meter.measure_idle(a.idle_s)
    print(f"  idle: {idle['mean_W']:.1f} W", flush=True)

    todo_names = targets(a.components, layers, a.state)
    config = {"source_run": json.loads((Path(a.source) / "run.json").read_text())["run_id"], "problem_id": a.problem,
              "trace_trial": a.trial, "context_text": ctx, "contexts": contexts, "components": todo_names,
              "layers": layers, "state": a.state, "kv": a.kv, "attn": a.attn,
              "positions": a.positions, "skip_causal_mask": a.skip_causal_mask, "graph": a.graph, "T": a.T, "target_s": a.target_s, "pause_s": a.pause_s,
              "warmup_calls": a.warmup_calls, "dtype": a.dtype, "batch_size": 1,
              "layer_counts": {k: kinds.count(k) for k in ("mamba", "attention", "mlp")},
              "prefill": "one pass (chunked prefill unsupported by the Mamba mixer)",
              "replay": "modules via pre-hooks; conv/ssm/sdpa via recorded function args; attention: frozen KV (cat, "
                        "no store); full_step: real cache, KV cut back to L, Mamba state evolves"}
    experiment = "Nemotron_decode" + (f"_{a.tag}" if a.tag else "")
    rec = Recorder(experiment, config, nemotron.model_info(model, a.model_id, a.model, a.dtype), meter, idle,
                   resume_dir=a.resume)
    done = rec.done_keys(["context", "component", "trial"])
    print(f"Run dir: {rec.dir}", flush=True)

    status = "failed"
    try:
        for L in contexts:
            todo_c = [c for c in todo_names if any((L, c, t) not in done for t in range(a.T))]
            if not todo_c:
                continue
            cache, got, step_in, kv0, snap = capture(model, ids, L, layers, a.device, a.kv)
            if a.positions == "cpu":  # recorded kwargs and the full step get the positions on the CPU
                step_in["cache_position"] = step_in["cache_position"].cpu()
                for name, (args_, kw) in got.items():
                    if isinstance(kw.get("cache_position"), torch.Tensor):
                        kw["cache_position"] = kw["cache_position"].cpu()
            fns = make_fns(model, cache, got, step_in, kv0, snap, layers, a.state)
            print(f"\n== context {L} (cache {cache.get_seq_length()} tokens, state {a.state}) ==", flush=True)
            for comp in todo_c:
                todo = [t for t in range(a.T) if (L, comp, t) not in done]
                fn = fns[comp]
                if a.graph:
                    try:
                        fn = graphed(fn)
                    except RuntimeError as e:
                        print(f"  {comp:18s} graph capture failed: {str(e)[:200]}", flush=True)
                        rec.write({"experiment": experiment, "method": "error", "context": L, "component": comp,
                                   "trial": -1, "error": str(e)[:2000]})
                        continue
                t_call = time_per_call(fn, meter)
                N = max(10, math.ceil(a.target_s / t_call))
                vals = []
                for i, row in enumerate(clear_measure(fn, meter, N=N, T=len(todo), pause_s=a.pause_s,
                                                      warmup_calls=a.warmup_calls)):
                    row["trial"] = todo[i]
                    base, _, lay = comp.partition("@")
                    rec.write({"experiment": experiment, "method": "clear", "context": L, "component": comp,
                               "kv": a.kv, "attn": a.attn, "positions": a.positions, "graph": a.graph,
                               "kind": base, "layer": int(lay) if lay else None, "state": a.state,
                               "t_call_probe_s": t_call, **row})
                    vals.append((row["E_end_mJ"] - row["E_start_mJ"]) / N)
                del fn
                m = sum(vals) / len(vals)
                sd = (sum((v - m) ** 2 for v in vals) / max(1, len(vals) - 1)) ** 0.5
                print(f"  {comp:18s} N={N:7d} {1e6 * t_call:9.1f} us/call  {m:10.3f} mJ/call  "
                      f"(std {100 * sd / m if m else 0:4.1f}%)", flush=True)
            del cache, got, fns, kv0, snap
            torch.cuda.empty_cache()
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
