#pragma once

#include <torch/torch.h>

torch::Tensor dequantize_awq(torch::Tensor &qweight, torch::Tensor &scales,
                              torch::Tensor &qzeros, int64_t group_size);

torch::Tensor dequantize_gptq(torch::Tensor &qweight, torch::Tensor &scales,
                               torch::Tensor &qzeros, torch::Tensor &g_idx,
                               int64_t group_size, int64_t zero_adj);
