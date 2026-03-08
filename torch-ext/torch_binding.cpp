#include <torch/library.h>

#include "registration.h"
#include "torch_binding.h"

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops) {
  ops.def("dequantize_awq(Tensor qweight, Tensor scales, Tensor qzeros,"
          "               int group_size) -> Tensor");
  ops.def("dequantize_gptq(Tensor qweight, Tensor scales, Tensor qzeros,"
          "                Tensor g_idx, int group_size, int zero_adj) -> Tensor");
#if defined(METAL_KERNEL)
  ops.impl("dequantize_awq", torch::kMPS, dequantize_awq);
  ops.impl("dequantize_gptq", torch::kMPS, dequantize_gptq);
#endif
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
