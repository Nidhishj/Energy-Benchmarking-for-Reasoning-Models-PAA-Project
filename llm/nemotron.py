"""Nemotron-Nano-9B-v2 (hybrid Mamba-2 / attention, `NemotronHForCausalLM`, NVIDIA's remote code) helpers.

Runs only in the separate env `/scratch/nidhish/envs/mamba` (mamba-ssm 2.3.2, causal-conv1d 1.7.0, same torch 2.8 and
transformers 4.57 as the Qwen3 env). The model files in `models/` are NVIDIA's, unchanged; two incompatibilities of
that code with transformers 4.57 are fixed here instead:

1. `HybridMambaAttentionDynamicCache` keeps the Mamba states as per-layer lists, but its `update_conv_state` /
   `update_ssm_state` call `.device` on the list, and the mixer reads `cache_params.conv_kernel_size`, which the class
   never sets, and its `get_seq_length` reads an MLP block (no KV), so an empty cache reports length 1 and generate()
   starts at position 1. `make_cache` returns a subclass that fixes all three. At decode the mixer updates the states in place
   (`causal_conv1d_update`, `selective_state_update`); the attention layers' KV cache grows by `torch.cat`, like
   transformers' DynamicCache for Qwen3.
2. `prepare_inputs_for_generation` passes the cache as `past_key_values`, but `forward` only takes `cache_params`, so
   in plain `generate()` the cache is silently dropped and every step recomputes the whole sequence.
   `patch_generate` maps one onto the other; pass `past_key_values=make_cache(model)` to `generate()`.
3. `NemotronHBlock.forward` calls the attention layers without their KV cache, so with a cache their decode is wrong
   (only the uncached full recompute is right). `patch_attention_blocks` passes it.
4. The Mamba mixer treats ANY forward with cache_position[0] > 0 as a one-token decode step, so a prompt cannot be
   prefilled in chunks. `prefill` runs the whole prompt in one pass (fits 32k+ tokens on a 48 GB card).
Optional attention variants (Phase 3 ablation): `make_cache(kv="inplace")` (KV written in place, no torch.cat) and
`load_model(attn="gqa")` (SDPA on the 8 KV heads, no repeat_kv). Defaults are NVIDIA's code paths.
Checked in results/logs/mamba/check_20261130.log: cached decode reproduces the uncached forward.

Layer pattern (config `hybrid_override_pattern`): 56 blocks = 27 Mamba-2 mixers (M), 4 attention layers (*),
25 MLPs (-). Each block is norm + one mixer + residual.

Thinking switch: "/think" or "/no_think" as the system message (model card). Model card sampling: reasoning on
T = 0.6, top-p 0.95; reasoning off greedy.
"""

import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DTYPES = {"fp16": torch.float16, "fp32": torch.float32, "bf16": torch.bfloat16}
DECODING = {"on": {"do_sample": True, "temperature": 0.6, "top_p": 0.95}, "off": {"do_sample": False}}


def remote_module(model):
    return sys.modules[type(model).__module__]


def make_cache(model, batch_size: int = 1, kv: str = "cat", max_len: int | None = None):
    """kv="cat": NVIDIA's attention KV cache, grown by torch.cat every step (reads and rewrites the whole cache).
    kv="inplace": per attention layer one pre-allocated [batch, kv_heads, max_len, head_dim] buffer; a step copies only
    the new token into the next slot and the cache entry is a view of the filled part. The filled length is the view's
    length, so pointing key_cache[i] back at a shorter view cuts the cache back (no counter to keep in sync)."""
    base = remote_module(model).HybridMambaAttentionDynamicCache
    if kv not in ("cat", "inplace"):
        raise ValueError(kv)
    if kv == "inplace" and not max_len:
        raise ValueError("kv='inplace' needs max_len")

    class FixedHybridCache(base):
        def __init__(self, config, batch_size, dtype, device):
            super().__init__(config, batch_size, dtype=dtype, device=device)
            self.conv_kernel_size = config.conv_kernel
            self.attention_layers = [i for i, c in enumerate(config.hybrid_override_pattern) if c == "*"]
            self.kv_mode, self.max_len, self.kbuf, self.vbuf = kv, max_len, {}, {}

        def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
            if self.kv_mode == "cat":
                return super().update(key_states, value_states, layer_idx, cache_kwargs)
            if layer_idx not in self.kbuf:
                b, h, _, d = key_states.shape
                self.kbuf[layer_idx] = key_states.new_empty(b, h, self.max_len, d)
                self.vbuf[layer_idx] = value_states.new_empty(b, h, self.max_len, d)
            k = self.key_cache[layer_idx]
            n = k.shape[-2] if k.dim() == 4 else 0
            m = key_states.shape[-2]
            if n + m > self.max_len:
                raise RuntimeError(f"in-place KV cache full: {n} + {m} > {self.max_len}")
            self.kbuf[layer_idx][:, :, n:n + m].copy_(key_states)
            self.vbuf[layer_idx][:, :, n:n + m].copy_(value_states)
            self.key_cache[layer_idx] = self.kbuf[layer_idx][:, :, :n + m]
            self.value_cache[layer_idx] = self.vbuf[layer_idx][:, :, :n + m]
            return self.key_cache[layer_idx], self.value_cache[layer_idx]

        def get_seq_length(self, layer_idx=None):
            # NVIDIA's version reads the first non-Mamba block, an MLP with no KV (an empty (1, 0) tensor: length 1)
            k = self.key_cache[self.attention_layers[0]]
            return 0 if k.dim() < 4 else k.shape[-2]

        def update_conv_state(self, layer_idx, new_conv_state, cache_init=False):
            cur = self.conv_states[layer_idx]
            if cache_init:
                self.conv_states[layer_idx] = new_conv_state.to(device=cur.device, dtype=self.dtype).contiguous()
            else:
                cur.copy_(cur.roll(shifts=-1, dims=-1))
                cur[:, :, -1] = new_conv_state[:, 0, :].to(cur.device)
            return self.conv_states[layer_idx]

        def update_ssm_state(self, layer_idx, new_ssm_state):
            cur = self.ssm_states[layer_idx]
            self.ssm_states[layer_idx] = new_ssm_state.to(device=cur.device, dtype=self.dtype).contiguous()
            return self.ssm_states[layer_idx]

        def reset(self):
            for t in self.conv_states + self.ssm_states:
                t.zero_()

    p = next(model.parameters())
    return FixedHybridCache(model.config, batch_size, p.dtype, p.device)


def patch_attention_blocks(model):
    """NVIDIA's `NemotronHBlock.forward` calls an attention mixer as `mixer(hidden_states, cache_position=...)`, without
    its KV cache, so a cached decode step attends to itself only. Here each attention block passes its cache
    (`past_key_value`). No mask is passed: the prefill is one causal pass over the whole prompt (SDPA is_causal, as
    for Qwen3), and a decode step attends to every cached token. Chunked prefill is not supported (see `prefill`).
    Mamba and MLP blocks are unchanged."""
    import types

    def forward(self, hidden_states, cache_params=None, cache_position=None, attention_mask=None):
        with torch.cuda.stream(torch.cuda.default_stream(hidden_states.device)):
            residual = hidden_states
            hidden_states = self.norm(hidden_states.to(dtype=self.norm.weight.dtype))
            if self.residual_in_fp32:
                residual = residual.to(torch.float32)
            if cache_position is not None and cache_position[0] > 0 and hidden_states.shape[1] > 1:
                raise ValueError("chunked prefill is not supported by NVIDIA's Mamba mixer: prefill in one pass")
            hidden_states = self.mixer(hidden_states, attention_mask=None, past_key_value=cache_params,
                                       cache_position=cache_position)[0]
            return residual + hidden_states

    for blk in model.backbone.layers:
        if blk.block_type == "attention":
            blk.forward = types.MethodType(forward, blk)


def patch_attention_gqa(model):
    """NVIDIA's `NemotronHAttention.forward` expands K/V from 8 to 40 heads (`repeat_kv`: a 5x copy of the whole cache
    every step) before SDPA. Here SDPA reads the 8 KV heads directly (`enable_gqa=True`), as transformers' own SDPA
    path does for Qwen3. Same maths; projections and cache update unchanged. No mask: one causal pass for the prefill
    (is_causal), and a decode step attends to every cached token (same as `patch_attention_blocks`)."""
    import types

    def forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_value=None,
                output_attentions=False, use_cache=False, cache_position=None):
        bsz, q_len, _ = hidden_states.size()
        q = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        if past_key_value is not None:
            k, v = past_key_value.update(k, v, self.layer_idx)
        if attention_mask is not None:
            raise ValueError("patch_attention_gqa: attention masks are not supported (batch 1, no padding)")
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=q_len > 1, enable_gqa=True)
        out = out.transpose(1, 2).contiguous().view(bsz, q_len, self.num_heads * self.head_dim)
        return self.o_proj(out), None, past_key_value

    for blk in model.backbone.layers:
        if blk.block_type == "attention":
            blk.mixer.forward = types.MethodType(forward, blk.mixer)


def patch_blocks_current_stream(model):
    """NVIDIA's `NemotronHBlock.forward` (and `patch_attention_blocks`) run each block inside
    `torch.cuda.stream(default_stream)`, "to avoid NaN issues when using multiple GPUs". On one GPU that is already the
    current stream, so it changes nothing, except under CUDA-graph capture: capture records only the capturing (side)
    stream, and the blocks' kernels would escape it. This rebinds every block to the same forward without the switch
    (attention blocks keep their KV cache, as in `patch_attention_blocks`). For CUDA-graph runs only."""
    import types

    def forward(self, hidden_states, cache_params=None, cache_position=None, attention_mask=None):
        residual = hidden_states
        hidden_states = self.norm(hidden_states.to(dtype=self.norm.weight.dtype))
        if self.residual_in_fp32:
            residual = residual.to(torch.float32)
        if self.block_type == "mamba":
            hidden_states = self.mixer(hidden_states, cache_params=cache_params, cache_position=cache_position)
        elif self.block_type == "attention":
            if cache_position is not None and cache_position[0] > 0 and hidden_states.shape[1] > 1:
                raise ValueError("chunked prefill is not supported by NVIDIA's Mamba mixer: prefill in one pass")
            hidden_states = self.mixer(hidden_states, attention_mask=None, past_key_value=cache_params,
                                       cache_position=cache_position)[0]
        elif self.block_type == "mlp":
            hidden_states = self.mixer(hidden_states)
        else:
            raise ValueError(f"Invalid block_type: {self.block_type}")
        return residual + hidden_states

    for blk in model.backbone.layers:
        blk.forward = types.MethodType(forward, blk)


def patch_skip_causal_mask(model):
    """NemotronHModel.forward builds a 4-D causal mask for the attention blocks on every step, but no block uses it:
    `patch_attention_blocks` (and NVIDIA's own block) call the attention mixer without a mask. Building it reads
    `cache_position[-1]` on the host (a GPU sync when the positions are on the GPU) and launches a few small kernels.
    This skips it. Needed for CUDA-graph capture and for CPU positions; changes no output."""
    model.backbone._update_causal_mask = lambda *args, **kwargs: None


def patch_generate(model):
    """Make generate() hand its cache to forward(cache_params=...). generate() must be given
    `past_key_values=make_cache(model)`: the cache it would build itself is NVIDIA's unfixed class."""
    if getattr(model, "_cache_patched", False):
        return model
    fwd, prep = model.forward, model.prepare_inputs_for_generation

    def forward(*args, past_key_values=None, cache_params=None, **kw):
        return fwd(*args, cache_params=cache_params if cache_params is not None else past_key_values, **kw)

    def prepare_inputs_for_generation(input_ids, past_key_values=None, **kw):
        if past_key_values is None or not hasattr(past_key_values, "conv_kernel_size"):
            raise ValueError("pass past_key_values=llm.nemotron.make_cache(model) to generate()")
        return prep(input_ids, past_key_values=past_key_values, **kw)

    model.forward = forward
    model.prepare_inputs_for_generation = prepare_inputs_for_generation
    model._cache_patched = True
    return model


@torch.inference_mode()
def prefill(model, cache, input_ids: torch.Tensor):
    """One forward over the whole prompt into an empty cache; returns the output (logits of the last token)."""
    assert cache.get_seq_length() == 0, "prefill needs an empty cache"
    n = input_ids.shape[1]
    return model(input_ids=input_ids, cache_params=cache, use_cache=True,
                 cache_position=torch.arange(n, device=input_ids.device), logits_to_keep=1)


@torch.inference_mode()
def decode_step(model, cache, token: torch.Tensor, position: int):
    """One decode step: token of shape (1, 1) at absolute position `position` (= tokens already in the cache)."""
    return model(input_ids=token, cache_params=cache, use_cache=True,
                 cache_position=torch.tensor([position], device=token.device), logits_to_keep=1)


def load_model(path: str, dtype: str = "bf16", device: str = "cuda", attn: str = "repeat"):
    """attn="repeat": NVIDIA's attention (repeat_kv, then SDPA); attn="gqa": `patch_attention_gqa`."""
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=DTYPES[dtype], trust_remote_code=True)
    model = model.to(device).eval()
    patch_attention_blocks(model)
    if attn == "gqa":
        patch_attention_gqa(model)
    elif attn != "repeat":
        raise ValueError(attn)
    patch_generate(model)
    if not remote_module(model).is_fast_path_available:
        raise RuntimeError("mamba-ssm / causal-conv1d kernels not found: the Mamba layers would use the slow torch path")
    return tok, model


def layer_kinds(model) -> list[str]:
    """'mamba' / 'attention' / 'mlp' per block, from the config pattern."""
    return [{"M": "mamba", "*": "attention", "-": "mlp"}[c] for c in model.config.hybrid_override_pattern]


def prompt_ids(tok, problem: str, mode: str, instruction: str, device: str) -> torch.Tensor:
    messages = [{"role": "system", "content": "/think" if mode == "on" else "/no_think"},
                {"role": "user", "content": f"{problem}\n{instruction}"}]
    return tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(device)


def model_info(model, model_id: str, path: str, dtype: str) -> dict:
    kinds = layer_kinds(model)
    return {"id": model_id, "local_path": path, "revision": getattr(model.config, "_commit_hash", None),
            "class": type(model).__name__, "dtype": dtype, "attn_impl": model.config._attn_implementation,
            "n_layers": model.config.num_hidden_layers,
            "layer_counts": {k: kinds.count(k) for k in ("mamba", "attention", "mlp")},
            "fast_path": bool(remote_module(model).is_fast_path_available)}
