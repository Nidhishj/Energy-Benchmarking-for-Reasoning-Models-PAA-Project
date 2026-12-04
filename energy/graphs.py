"""CUDA-graph replay for CLEAR measurements (Phase 3 ablation: "measurement fix: CUDA graphs").

A CLEAR replay calls the same module N times on the same captured inputs. Each Python call launches every kernel of
the module separately from the CPU; at batch 1 those launches can take longer than the kernels themselves (the
"launch-bound" regime on the RTX 6000 Ada below ~8k context). `graphed(fn)` records one call of `fn` as a CUDA graph
and returns a function that replays it with a single launch: the same kernels, on the same input addresses, with no
Python or per-kernel launch cost in between.

Requirements on `fn` (true for every replay in expa/): fixed shapes and input tensors, no host synchronisation
(`.item()`, printing a CUDA tensor, a Python `if` on a CUDA tensor), no CPU work whose effect the replay needs.
Python side effects run once, at capture; the replay repeats only the GPU work. Outputs live in the graph's private
memory pool and are overwritten by every replay. Stateful in-place updates (KV slot writes, Mamba state updates) are
recorded and repeated, exactly as in the non-graph replay.
"""

from typing import Callable

import torch


class GraphCaptureError(RuntimeError):
    pass


def graphed(fn: Callable[[], object], warmup: int = 3) -> Callable[[], None]:
    """Record one call of fn as a CUDA graph; return a function that replays it (and keeps the graph alive)."""
    with torch.inference_mode():
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):  # warm-up on a side stream: lazy init, Triton compilation, allocator caching
            for _ in range(warmup):
                fn()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g):
                fn()
        except Exception as e:  # noqa: BLE001 - report any capture failure with its cause
            raise GraphCaptureError(f"CUDA graph capture failed: {type(e).__name__}: {str(e).splitlines()[0][:300]}") from e
        torch.cuda.synchronize()

    def replay():
        g.replay()

    replay.graph = g
    return replay
