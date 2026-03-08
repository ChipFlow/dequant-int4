import torch

from ._ops import ops


def dequantize_awq(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Dequantize AWQ int4-packed weights to fp16.

    Args:
        qweight: [in_features, out_features/8] packed uint32
        scales: [num_groups, out_features] fp16
        qzeros: [num_groups, out_features/8] packed uint32
        group_size: number of input channels per quantization group

    Returns:
        [in_features, out_features] fp16 dequantized weight matrix
    """
    return ops.dequantize_awq(qweight, scales, qzeros, group_size)


def dequantize_gptq(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor,
    g_idx: torch.Tensor,
    group_size: int,
    zero_adj: int = 1,
) -> torch.Tensor:
    """Dequantize GPTQ int4-packed weights to fp16.

    Args:
        qweight: [in_features/8, out_features] packed uint32
        scales: [num_groups, out_features] fp16
        qzeros: [num_groups, out_features/8] packed uint32
        g_idx: [in_features] int32 group index (empty tensor if no desc_act)
        group_size: number of input channels per quantization group
        zero_adj: zero-point adjustment (1 for GPTQ v1 format, 0 for v2)

    Returns:
        [in_features, out_features] fp16 dequantized weight matrix
    """
    return ops.dequantize_gptq(qweight, scales, qzeros, g_idx, group_size,
                               zero_adj)


__all__ = [
    "dequantize_awq",
    "dequantize_gptq",
    "ops",
]
