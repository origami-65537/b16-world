"""Validate that sageattention actually executes inside a captured CUDA graph.

Root-cause test for the fp8/cudagraph corruption: unpatched sageattention
sm89 CUDA kernels launch on the legacy default stream (no stream argument
in the <<<>>> launch). During graph capture on a non-default capture
stream those launches are illegal; the CUDA error is never checked, so
the kernels silently drop out of the captured graph. Replay then never
writes the attention output at all.

Test: capture ONE sageattn call, then mutate the inputs in-place (graphs
read the same input pointers, so a real kernel inside the graph must
recompute from the NEW inputs at replay). Compare the replay output
against an eager run on the mutated inputs.
  - unpatched sage: output is stale/uninitialized garbage -> large diff FAIL
  - stream-fixed sage: replay output matches the recomputation   -> PASS

(An earlier version zero-filled the output copy destination, but the copy
op itself is in the graph and overwrites it with whatever residual memory
the dropped kernel left — zero-fill cannot distinguish that. Mutating the
inputs can: residual garbage never tracks the input change.)

Run: python bench/sage_graph_test.py
"""
import torch


def main():
    from sageattention import sageattn

    torch.manual_seed(0)
    B, L, H, D = 1, 2048, 12, 128
    q = torch.randn(B, L, H, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(B, L, H, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(B, L, H, D, device="cuda", dtype=torch.bfloat16)

    # warmup + capture on a side stream, like torch.compile reduce-overhead
    out = None
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            sageattn(q, k, v, tensor_layout="NHD")
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(g):
        out = sageattn(q, k, v, tensor_layout="NHD")

    # mutate the inputs in-place; the graph reads these same pointers
    q.copy_(torch.randn_like(q))
    k.copy_(torch.randn_like(k))
    v.copy_(torch.randn_like(v))

    ref = sageattn(q, k, v, tensor_layout="NHD")  # eager on mutated inputs
    g.replay()
    torch.cuda.synchronize()

    diff = (out - ref).abs().max().item()
    rel = diff / ref.abs().max().item()
    finite = torch.isfinite(out).all().item()
    print(f"replay vs eager(mutated inputs): maxdiff {diff:.6f} "
          f"rel {rel:.4f} finite {finite}")
    if finite and rel < 1e-2:
        print("PASS: sage attention replays correctly inside cuda graphs — "
              "the kernel recomputed from the mutated inputs")
    else:
        print("FAIL: attention kernel is NOT correctly inside the captured "
              "graph (legacy-stream launch dropped during capture; output is "
              "stale/uninitialized rather than a recomputation)")


if __name__ == "__main__":
    main()
