"""FP32 EMA with an optional BF16 reference, one pass over each active CUDA tensor."""
import torch
import triton
import triton.language as tl


@triton.jit
def _average_kernel(source, average, target, count, decay, weight, block_size: tl.constexpr):
    i = tl.program_id(0) * block_size + tl.arange(0, block_size)
    valid = i < count
    x = tl.load(source + i, mask=valid, other=0.).to(tl.float32)
    previous = tl.load(average + i, mask=valid, other=0.)
    # Match the two eager operations. The FP32 multiply rounds before the weighted add.
    scaled = previous * decay
    value = tl.fma(x, tl.full((block_size,), weight, tl.float32), scaled)
    tl.store(average + i, value, mask=valid)
    if target is not None:
        tl.store(target + i, value.to(tl.bfloat16), mask=valid)


@torch.no_grad()
def average_and_copy(sources, averages, targets, decay):
    """Omit the teacher write for deployment-only averages, including local shards."""
    device = sources[0].device
    refs = [None] * len(sources) if targets is None else targets
    for src, avg, ref in zip(sources, averages, refs, strict=True):
        if not (device.type == "cuda" and src.device == avg.device == device
                and src.dtype == torch.bfloat16 and avg.dtype == torch.float32
                and src.shape == avg.shape and 0 < src.numel() < 2**31
                and src.is_contiguous() and avg.is_contiguous()):
            raise ValueError("Fused EMA needs contiguous BF16 weights and FP32 averages on CUDA")
        if targets is not None and not (
                ref.device == device and ref.dtype == torch.bfloat16 and not ref.requires_grad
                and src.shape == ref.shape and src.data_ptr() != ref.data_ptr() and ref.is_contiguous()):
            raise ValueError("Fused EMA needs a distinct contiguous frozen BF16 teacher")
    block = 1024
    weight = 1.0 - decay
    with torch.cuda.device(sources[0].device):
        for src, avg, ref in zip(sources, averages, refs, strict=True):
            n = src.numel()
            _average_kernel[(triton.cdiv(n, block),)](src, avg, ref, n, decay, weight, block_size=block)
    torch.autograd.graph.increment_version(averages)
    if targets is not None:
        torch.autograd.graph.increment_version(targets)
