#include <metal_stdlib>
using namespace metal;

// AWQ interleaved bit order: logical channel i within a pack of 8
// maps to these bit shifts in the uint32.
// Derived from Triton reference: reverse_awq_order = [0,4,1,5,2,6,3,7]
// shifts = reverse_awq_order * 4 = [0,16,4,20,8,24,12,28]
constant uint AWQ_SHIFTS[8] = {0, 16, 4, 20, 8, 24, 12, 28};

// Dequantize AWQ int4-packed weights to fp16.
//
// AWQ packs 8 x int4 values per uint32, along the output dimension.
//   qweight: [in_features, out_features / 8]  (packed uint32)
//   scales:  [in_features / group_size, out_features]  (half)
//   qzeros:  [in_features / group_size, out_features / 8]  (packed uint32)
//   output:  [in_features, out_features]  (half)
//
// Each thread dequantizes one element of the output matrix.
kernel void dequantize_awq_int4(
    device const uint32_t *qweight   [[buffer(0)]],
    device const half     *scales    [[buffer(1)]],
    device const uint32_t *qzeros    [[buffer(2)]],
    device       half     *output    [[buffer(3)]],
    constant     uint     &in_features   [[buffer(4)]],
    constant     uint     &out_features  [[buffer(5)]],
    constant     uint     &group_size    [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = in_features * out_features;
    if (gid >= total) return;

    uint k = gid / out_features;  // input dimension
    uint n = gid % out_features;  // output dimension

    // Which packed uint32 and which channel within the pack
    uint pack_idx = n / 8;
    uint local_n = n % 8;
    uint shift = AWQ_SHIFTS[local_n];

    // Extract int4 weight value
    uint packed_cols = out_features / 8;
    uint32_t packed_w = qweight[k * packed_cols + pack_idx];
    uint w_int4 = (packed_w >> shift) & 0xF;

    // Extract int4 zero-point (same AWQ interleaved packing)
    uint group_idx = k / group_size;
    uint32_t packed_z = qzeros[group_idx * packed_cols + pack_idx];
    uint z_int4 = (packed_z >> shift) & 0xF;

    // Scale
    half scale = scales[group_idx * out_features + n];

    // Dequantize: (weight - zero) * scale
    output[k * out_features + n] = scale * (half(w_int4) - half(z_int4));
}

// Dequantize GPTQ int4-packed weights to fp16.
//
// GPTQ packs 8 x int4 values per uint32, along the input dimension.
//   qweight: [in_features / 8, out_features]  (packed uint32)
//   scales:  [num_groups, out_features]  (half)
//   qzeros:  [num_groups, out_features / 8]  (packed uint32)
//   g_idx:   [in_features]  (int32, empty if no desc_act)
//   output:  [in_features, out_features]  (half)
//
// Each thread dequantizes one element of the output matrix.
// GPTQ uses sequential bit packing (nibble i at bits i*4).
// We handle the PRE-SHUFFLE format (original checkpoint layout).
kernel void dequantize_gptq_int4(
    device const uint32_t *qweight   [[buffer(0)]],
    device const half     *scales    [[buffer(1)]],
    device const uint32_t *qzeros    [[buffer(2)]],
    device const int32_t  *g_idx     [[buffer(3)]],
    device       half     *output    [[buffer(4)]],
    constant     uint     &in_features   [[buffer(5)]],
    constant     uint     &out_features  [[buffer(6)]],
    constant     uint     &group_size    [[buffer(7)]],
    constant     uint     &has_g_idx     [[buffer(8)]],
    constant     uint     &zero_adj      [[buffer(9)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = in_features * out_features;
    if (gid >= total) return;

    uint k = gid / out_features;  // input dimension
    uint n = gid % out_features;  // output dimension

    // GPTQ packs along input dim: 8 input channels per uint32
    uint pack_idx = k / 8;
    uint nibble_idx = k % 8;
    uint shift = nibble_idx * 4;  // sequential bit order

    // Extract int4 weight value
    uint32_t packed_w = qweight[pack_idx * out_features + n];
    uint w_int4 = (packed_w >> shift) & 0xF;

    // Determine group index
    uint group_idx;
    if (has_g_idx != 0) {
        group_idx = uint(g_idx[k]);
    } else {
        group_idx = k / group_size;
    }

    // Extract int4 zero-point (packed along output dim, sequential)
    uint zp_packed_cols = out_features / 8;
    uint zp_pack_idx = n / 8;
    uint zp_nibble = n % 8;
    uint zp_shift = zp_nibble * 4;

    uint32_t packed_z = qzeros[group_idx * zp_packed_cols + zp_pack_idx];
    uint z_int4 = (packed_z >> zp_shift) & 0xF;

    // Scale
    half scale = scales[group_idx * out_features + n];

    // Dequantize: (weight - (zero + adj)) * scale
    // zero_adj is 1 for GPTQ v1 format (stored zeros are offset by -1),
    // 0 for v2 format.
    output[k * out_features + n] = scale * (half(w_int4) - half(z_int4 + zero_adj));
}
