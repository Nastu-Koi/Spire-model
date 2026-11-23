"""Pack field identities and the eleven FP32 numeric features for CUDA inference."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit(do_not_specialize=["nfields"])
def _pack_field_input(
    identity, numbers, output, nfields, width: tl.constexpr, meta: tl.constexpr,
    rows: tl.constexpr, cols: tl.constexpr,
):
    row = (tl.program_id(0) * rows + tl.arange(0, rows)).to(tl.int64)
    col = tl.arange(0, cols)
    active = row < nfields
    valid = active[:, None] & (col[None, :] < width)
    src = row[:, None] * width + col[None, :]
    dst = output + row * (width + 11)
    tl.store(dst[:, None] + col[None, :], tl.load(identity + src, valid, 0), valid)

    # Match numeric_features in model.py, including the rounded reciprocal
    # used by eager CUDA for division by a scalar.
    src_meta = numbers + row * meta
    value = tl.load(src_meta, active, 0)
    numeric = tl.load(src_meta + 3, active, 0)
    family = tl.load(src_meta + 5, active, 0)
    dst += width
    sign = (value > 0).to(tl.float32) - (value < 0).to(tl.float32)
    tl.store(dst, value * (1 / 100), active)
    tl.store(dst + 1, sign * libdevice.log1p(tl.abs(value)), active)
    tl.store(dst + 2, tl.load(src_meta + 1, active, 0), active)
    tl.store(dst + 3, tl.load(src_meta + 2, active, 0), active)
    tl.store(dst + 4, numeric, active)
    tl.store(dst + 5, value * (1 / 10), active)
    tl.store(dst + 6, tl.maximum(value - 1, 0.0, propagate_nan=tl.PropagateNan.ALL) * (1 / 10), active)
    tl.store(dst + 7, tl.maximum(value - 3, 0.0, propagate_nan=tl.PropagateNan.ALL) * (1 / 10), active)
    tl.store(dst + 8, tl.where(family == 2, value, value * (1 / 32)), active)
    tl.store(dst + 9, libdevice.sin(value) * numeric, active)
    tl.store(dst + 10, libdevice.cos(value) * numeric, active)


def pack_field_input(identity, numbers):
    """Pack contiguous FP32 fields for inference, with eager CUDA math semantics."""
    width = identity.shape[-1]
    count = identity.numel() // width
    output = identity.new_empty((*identity.shape[:-1], width + 11))
    if count:
        with torch.cuda.device(identity.device):
            _pack_field_input[(triton.cdiv(count, 8),)](
                identity, numbers, output, count, width, numbers.shape[-1],
                rows=8, cols=triton.next_power_of_2(width),
                # Match PyTorch CUDA libdevice on subnormals as well as ordinary values.
                enable_fp_fusion=False, enable_reflect_ftz=False,
            )
    return output
