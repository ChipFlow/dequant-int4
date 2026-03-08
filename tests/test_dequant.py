"""Unit tests for int4 dequantization kernels (AWQ and GPTQ formats)."""
import platform

import pytest
import torch


def get_device():
    if platform.system() == "Darwin":
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ── Pure PyTorch reference implementations ──


def ref_dequant_awq(qweight, scales, qzeros, group_size):
    """Reference AWQ dequant in pure PyTorch."""
    # AWQ interleaved shifts: for position i in [0..7], the bit shift is:
    awq_shifts = torch.tensor(
        [0, 16, 4, 20, 8, 24, 12, 28], dtype=torch.int32, device=qweight.device
    )

    in_features = qweight.shape[0]
    out_features = scales.shape[1]
    packed_cols = out_features // 8

    output = torch.empty(
        (in_features, out_features), dtype=torch.float16, device=qweight.device
    )

    for k in range(in_features):
        group_idx = k // group_size
        for n in range(out_features):
            pack_idx = n // 8
            local_n = n % 8
            shift = awq_shifts[local_n].item()

            packed_w = qweight[k, pack_idx].item()
            w_int4 = (packed_w >> shift) & 0xF

            packed_z = qzeros[group_idx, pack_idx].item()
            z_int4 = (packed_z >> shift) & 0xF

            scale = scales[group_idx, n].float().item()
            output[k, n] = scale * (w_int4 - z_int4)

    return output


def ref_dequant_gptq(qweight, scales, qzeros, g_idx, group_size, zero_adj=0):
    """Reference GPTQ dequant in pure PyTorch."""
    out_features = qweight.shape[1]
    in_features = qweight.shape[0] * 8
    has_g_idx = g_idx.numel() > 0

    output = torch.empty(
        (in_features, out_features), dtype=torch.float16, device=qweight.device
    )

    zp_packed_cols = out_features // 8

    for k in range(in_features):
        pack_idx = k // 8
        nibble_idx = k % 8
        shift = nibble_idx * 4

        if has_g_idx:
            group_idx = g_idx[k].item()
        else:
            group_idx = k // group_size

        for n in range(out_features):
            packed_w = qweight[pack_idx, n].item()
            w_int4 = (packed_w >> shift) & 0xF

            zp_pack_idx = n // 8
            zp_nibble = n % 8
            zp_shift = zp_nibble * 4
            packed_z = qzeros[group_idx, zp_pack_idx].item()
            z_int4 = (packed_z >> zp_shift) & 0xF

            scale = scales[group_idx, n].float().item()
            output[k, n] = scale * (w_int4 - (z_int4 + zero_adj))

    return output


# ── Packing helpers ──


def pack_awq_int4(weights_int4, out_features):
    """Pack int4 weights in AWQ interleaved format.

    weights_int4: [in_features, out_features] tensor of int4 values (0..15)
    Returns: [in_features, out_features // 8] tensor of packed uint32
    """
    awq_shifts = [0, 16, 4, 20, 8, 24, 12, 28]
    in_features = weights_int4.shape[0]
    packed = torch.zeros(
        (in_features, out_features // 8), dtype=torch.int32, device=weights_int4.device
    )

    for n in range(out_features):
        pack_idx = n // 8
        local_n = n % 8
        shift = awq_shifts[local_n]
        packed[:, pack_idx] |= (weights_int4[:, n].to(torch.int32) & 0xF) << shift

    return packed


def pack_gptq_int4(weights_int4, out_features):
    """Pack int4 weights in GPTQ sequential format.

    weights_int4: [in_features, out_features] tensor of int4 values (0..15)
    Returns: [in_features // 8, out_features] tensor of packed uint32
    """
    in_features = weights_int4.shape[0]
    packed = torch.zeros(
        (in_features // 8, out_features),
        dtype=torch.int32,
        device=weights_int4.device,
    )

    for k in range(in_features):
        pack_idx = k // 8
        nibble_idx = k % 8
        shift = nibble_idx * 4
        packed[pack_idx, :] |= (weights_int4[k, :].to(torch.int32) & 0xF) << shift

    return packed


def pack_zeros_awq(zeros_int4, out_features):
    """Pack zero-points in AWQ format (same interleaved order)."""
    return pack_awq_int4(zeros_int4, out_features)


def pack_zeros_gptq(zeros_int4, out_features):
    """Pack zero-points in GPTQ format (sequential, packed along output dim)."""
    num_groups = zeros_int4.shape[0]
    packed = torch.zeros(
        (num_groups, out_features // 8),
        dtype=torch.int32,
        device=zeros_int4.device,
    )

    for n in range(out_features):
        pack_idx = n // 8
        nibble = n % 8
        shift = nibble * 4
        packed[:, pack_idx] |= (zeros_int4[:, n].to(torch.int32) & 0xF) << shift

    return packed


# ── Test fixtures ──


@pytest.fixture
def device():
    return get_device()


# ── AWQ Tests ──


@pytest.mark.kernels_ci
class TestAWQDequant:
    def test_basic_identity(self, device):
        """AWQ dequant with scale=1, zero=0 should return original int4 values."""
        import dequant_int4

        in_features = 16
        out_features = 16
        group_size = 16

        # Create known int4 values
        weights_int4 = torch.randint(
            0, 16, (in_features, out_features), dtype=torch.int32, device=device
        )
        zeros_int4 = torch.zeros(
            (in_features // group_size, out_features),
            dtype=torch.int32,
            device=device,
        )
        scales = torch.ones(
            (in_features // group_size, out_features),
            dtype=torch.float16,
            device=device,
        )

        qweight = pack_awq_int4(weights_int4, out_features)
        qzeros = pack_zeros_awq(zeros_int4, out_features)

        result = dequant_int4.dequantize_awq(qweight, scales, qzeros, group_size)

        expected = weights_int4.to(torch.float16)
        torch.testing.assert_close(result, expected, atol=0, rtol=0)

    def test_with_scale_and_zero(self, device):
        """AWQ dequant with non-trivial scales and zeros."""
        import dequant_int4

        in_features = 32
        out_features = 16
        group_size = 16

        weights_int4 = torch.randint(
            0, 16, (in_features, out_features), dtype=torch.int32, device=device
        )
        zeros_int4 = torch.randint(
            0, 16,
            (in_features // group_size, out_features),
            dtype=torch.int32,
            device=device,
        )
        scales = torch.randn(
            (in_features // group_size, out_features),
            dtype=torch.float16,
            device=device,
        )

        qweight = pack_awq_int4(weights_int4, out_features)
        qzeros = pack_zeros_awq(zeros_int4, out_features)

        result = dequant_int4.dequantize_awq(qweight, scales, qzeros, group_size)
        expected = ref_dequant_awq(qweight, scales, qzeros, group_size)

        torch.testing.assert_close(result, expected, atol=1e-3, rtol=1e-3)

    def test_larger_matrix(self, device):
        """AWQ dequant on a larger matrix."""
        import dequant_int4

        in_features = 128
        out_features = 64
        group_size = 32

        weights_int4 = torch.randint(
            0, 16, (in_features, out_features), dtype=torch.int32, device=device
        )
        zeros_int4 = torch.randint(
            0, 16,
            (in_features // group_size, out_features),
            dtype=torch.int32,
            device=device,
        )
        scales = torch.randn(
            (in_features // group_size, out_features),
            dtype=torch.float16,
            device=device,
        )

        qweight = pack_awq_int4(weights_int4, out_features)
        qzeros = pack_zeros_awq(zeros_int4, out_features)

        result = dequant_int4.dequantize_awq(qweight, scales, qzeros, group_size)
        expected = ref_dequant_awq(qweight, scales, qzeros, group_size)

        torch.testing.assert_close(result, expected, atol=1e-3, rtol=1e-3)


# ── GPTQ Tests ──


@pytest.mark.kernels_ci
class TestGPTQDequant:
    def test_basic_identity(self, device):
        """GPTQ dequant with scale=1, zero=0, zero_adj=0 returns int4 values."""
        import dequant_int4

        in_features = 16
        out_features = 16
        group_size = 16

        weights_int4 = torch.randint(
            0, 16, (in_features, out_features), dtype=torch.int32, device=device
        )
        zeros_int4 = torch.zeros(
            (in_features // group_size, out_features),
            dtype=torch.int32,
            device=device,
        )
        scales = torch.ones(
            (in_features // group_size, out_features),
            dtype=torch.float16,
            device=device,
        )
        g_idx = torch.empty(0, dtype=torch.int32, device=device)

        qweight = pack_gptq_int4(weights_int4, out_features)
        qzeros = pack_zeros_gptq(zeros_int4, out_features)

        result = dequant_int4.dequantize_gptq(
            qweight, scales, qzeros, g_idx, group_size, zero_adj=0
        )

        expected = weights_int4.to(torch.float16)
        torch.testing.assert_close(result, expected, atol=0, rtol=0)

    def test_with_scale_and_zero(self, device):
        """GPTQ dequant with non-trivial scales and zeros (v2 format)."""
        import dequant_int4

        in_features = 32
        out_features = 16
        group_size = 16

        weights_int4 = torch.randint(
            0, 16, (in_features, out_features), dtype=torch.int32, device=device
        )
        zeros_int4 = torch.randint(
            0, 16,
            (in_features // group_size, out_features),
            dtype=torch.int32,
            device=device,
        )
        scales = torch.randn(
            (in_features // group_size, out_features),
            dtype=torch.float16,
            device=device,
        )
        g_idx = torch.empty(0, dtype=torch.int32, device=device)

        qweight = pack_gptq_int4(weights_int4, out_features)
        qzeros = pack_zeros_gptq(zeros_int4, out_features)

        result = dequant_int4.dequantize_gptq(
            qweight, scales, qzeros, g_idx, group_size, zero_adj=0
        )
        expected = ref_dequant_gptq(qweight, scales, qzeros, g_idx, group_size,
                                    zero_adj=0)

        torch.testing.assert_close(result, expected, atol=1e-3, rtol=1e-3)

    def test_with_g_idx(self, device):
        """GPTQ dequant with desc_act g_idx mapping."""
        import dequant_int4

        in_features = 32
        out_features = 16
        group_size = 16

        weights_int4 = torch.randint(
            0, 16, (in_features, out_features), dtype=torch.int32, device=device
        )
        zeros_int4 = torch.randint(
            0, 16,
            (in_features // group_size, out_features),
            dtype=torch.int32,
            device=device,
        )
        scales = torch.randn(
            (in_features // group_size, out_features),
            dtype=torch.float16,
            device=device,
        )

        # Create a g_idx that shuffles group assignments
        # g_idx maps each input channel to a group index
        g_idx = torch.zeros(in_features, dtype=torch.int32, device=device)
        g_idx[:16] = 1  # first 16 channels map to group 1
        g_idx[16:] = 0  # last 16 channels map to group 0

        qweight = pack_gptq_int4(weights_int4, out_features)
        qzeros = pack_zeros_gptq(zeros_int4, out_features)

        result = dequant_int4.dequantize_gptq(
            qweight, scales, qzeros, g_idx, group_size, zero_adj=0
        )
        expected = ref_dequant_gptq(qweight, scales, qzeros, g_idx, group_size,
                                    zero_adj=0)

        torch.testing.assert_close(result, expected, atol=1e-3, rtol=1e-3)

    def test_larger_matrix(self, device):
        """GPTQ dequant on a larger matrix."""
        import dequant_int4

        in_features = 128
        out_features = 64
        group_size = 32

        weights_int4 = torch.randint(
            0, 16, (in_features, out_features), dtype=torch.int32, device=device
        )
        zeros_int4 = torch.randint(
            0, 16,
            (in_features // group_size, out_features),
            dtype=torch.int32,
            device=device,
        )
        scales = torch.randn(
            (in_features // group_size, out_features),
            dtype=torch.float16,
            device=device,
        )
        g_idx = torch.empty(0, dtype=torch.int32, device=device)

        qweight = pack_gptq_int4(weights_int4, out_features)
        qzeros = pack_zeros_gptq(zeros_int4, out_features)

        result = dequant_int4.dequantize_gptq(
            qweight, scales, qzeros, g_idx, group_size, zero_adj=0
        )
        expected = ref_dequant_gptq(qweight, scales, qzeros, g_idx, group_size,
                                    zero_adj=0)

        torch.testing.assert_close(result, expected, atol=1e-3, rtol=1e-3)

    def test_v1_zero_offset(self, device):
        """GPTQ v1 format: zero_adj=1 adds 1 to unpacked zero-points."""
        import dequant_int4

        in_features = 32
        out_features = 16
        group_size = 16

        weights_int4 = torch.randint(
            0, 16, (in_features, out_features), dtype=torch.int32, device=device
        )
        # Use non-zero zeros to verify the +1 offset matters
        zeros_int4 = torch.full(
            (in_features // group_size, out_features),
            7,  # stored as 7, effective = 7 + 1 = 8 in v1
            dtype=torch.int32,
            device=device,
        )
        scales = torch.randn(
            (in_features // group_size, out_features),
            dtype=torch.float16,
            device=device,
        )
        g_idx = torch.empty(0, dtype=torch.int32, device=device)

        qweight = pack_gptq_int4(weights_int4, out_features)
        qzeros = pack_zeros_gptq(zeros_int4, out_features)

        result = dequant_int4.dequantize_gptq(
            qweight, scales, qzeros, g_idx, group_size, zero_adj=1
        )
        expected = ref_dequant_gptq(qweight, scales, qzeros, g_idx, group_size,
                                    zero_adj=1)

        torch.testing.assert_close(result, expected, atol=1e-3, rtol=1e-3)
