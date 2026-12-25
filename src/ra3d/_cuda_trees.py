"""Optional Triton kernels for ordered, double-precision tree scores on NVIDIA GPUs."""

import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _indices(data, nodes, depths, choices, rows, missing, block: tl.constexpr):
    # One program walks one tree for adjacent rows in a feature-major byte array.
    tree = tl.program_id(0)
    row = tl.program_id(1) * block + tl.arange(0, block)
    node = tl.full((block,), 0, tl.int32)
    for _ in tl.range(0, tl.load(depths + tree)):
        word = tl.load(nodes + tree * 64 + node)
        feature = (word >> 12) & 127
        cut = (word >> 19) & 255
        missing_left = (word >> 27) & 1
        x = tl.load(data + feature * rows + row, mask=row < rows, other=0).to(tl.int32)
        left = tl.where(x == missing, missing_left == 1, x <= cut)
        node = tl.where(left, word & 63, (word >> 6) & 63)
    tl.store(choices + tree * rows + row, node.to(tl.uint8), mask=row < rows)


@triton.jit
def _ordered_sum(choices, values, baseline, result, rows, trees, block: tl.constexpr):
    # An unordered parallel reduction could change probabilities at ties.
    row = tl.program_id(0) * block + tl.arange(0, block)
    total = tl.full((block,), 0.0, tl.float64) + tl.load(baseline)
    for j in tl.range(0, trees, loop_unroll_factor=1):
        node = tl.load(choices + j * rows + row, mask=row < rows, other=0).to(tl.int32)
        total += tl.load(values + j * 64 + node)
    tl.store(result + row, total, mask=row < rows)


def score(packed, bins, missing, device):
    """Limit temporary leaf choices to one byte per row per tree in the current block."""
    block = 128
    chunk = 131072
    output = np.empty((len(bins), 1), dtype=np.float64)
    with torch.cuda.device(device):
        nodes, values, depths, baseline = (torch.from_numpy(t).to(device) for t in packed)
        trees = len(nodes)
        choices = torch.empty((trees, min(len(bins), chunk)), dtype=torch.uint8, device=device)
        for start in range(0, len(bins), chunk):
            part = bins[start : start + chunk]
            size = len(part)
            data = torch.from_numpy(np.ascontiguousarray(part.T)).to(device)
            result = torch.empty(size, dtype=torch.float64, device=device)
            programs = triton.cdiv(size, block)
            _indices[(trees, programs)](data, nodes, depths, choices, size, missing, block=block)
            _ordered_sum[(programs,)](choices, values, baseline, result, size, trees, block=block)
            output[start : start + size, 0] = result.cpu().numpy()
    return output
