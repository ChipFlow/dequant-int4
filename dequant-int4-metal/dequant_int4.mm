#include <ATen/mps/MPSStream.h>
#include <torch/torch.h>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

// Include the auto-generated header with embedded metallib.
#ifdef EMBEDDED_METALLIB_HEADER
#include EMBEDDED_METALLIB_HEADER
#else
#error "EMBEDDED_METALLIB_HEADER not defined"
#endif

static inline id<MTLBuffer> getMTLBufferStorage(const torch::Tensor &tensor) {
  return __builtin_bit_cast(id<MTLBuffer>, tensor.storage().data());
}

// Cache pipeline states to avoid recompilation per call.
static id<MTLComputePipelineState> getPipelineState(id<MTLDevice> device,
                                                     NSString *kernelName) {
  // Static cache — safe for single-device MPS usage.
  static NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *cache =
      [NSMutableDictionary new];

  id<MTLComputePipelineState> pso = cache[kernelName];
  if (pso) return pso;

  NSError *error = nil;
  id<MTLLibrary> lib =
      EMBEDDED_METALLIB_NAMESPACE::createLibrary(device, &error);
  TORCH_CHECK(lib, "Failed to create Metal library: ",
              error ? error.localizedDescription.UTF8String : "unknown error");

  id<MTLFunction> fn = [lib newFunctionWithName:kernelName];
  TORCH_CHECK(fn, "Missing Metal kernel function: ", kernelName.UTF8String);

  pso = [device newComputePipelineStateWithFunction:fn error:&error];
  TORCH_CHECK(pso, "Failed to create pipeline state: ",
              error ? error.localizedDescription.UTF8String : "unknown error");

  cache[kernelName] = pso;
  return pso;
}

torch::Tensor dequantize_awq(torch::Tensor &qweight, torch::Tensor &scales,
                              torch::Tensor &qzeros, int64_t group_size) {
  TORCH_CHECK(qweight.device().is_mps(), "qweight must be on MPS device");
  TORCH_CHECK(scales.device().is_mps(), "scales must be on MPS device");
  TORCH_CHECK(qzeros.device().is_mps(), "qzeros must be on MPS device");
  TORCH_CHECK(qweight.is_contiguous(), "qweight must be contiguous");
  TORCH_CHECK(scales.is_contiguous(), "scales must be contiguous");
  TORCH_CHECK(qzeros.is_contiguous(), "qzeros must be contiguous");

  // AWQ: qweight is [in_features, out_features/8], scales is [groups,
  // out_features]
  const int64_t in_features = qweight.size(0);
  const int64_t out_features = scales.size(1);

  TORCH_CHECK(qweight.size(1) == out_features / 8,
              "qweight dim 1 should be out_features/8, got ", qweight.size(1),
              " expected ", out_features / 8);

  // Allocate output
  auto output = torch::empty({in_features, out_features},
                              torch::dtype(torch::kHalf).device(qweight.device()));
  const uint32_t total_elements =
      static_cast<uint32_t>(in_features * out_features);

  @autoreleasepool {
    at::mps::MPSStream *stream = at::mps::getCurrentMPSStream();
    TORCH_CHECK(stream, "Failed to get MPS stream");

    id<MTLDevice> device = stream->device();
    id<MTLComputePipelineState> pso =
        getPipelineState(device, @"dequantize_awq_int4");

    dispatch_sync(stream->queue(), ^{
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      TORCH_CHECK(enc, "Failed to create compute encoder");

      [enc setComputePipelineState:pso];

      // Buffers
      [enc setBuffer:getMTLBufferStorage(qweight)
              offset:qweight.storage_offset() * qweight.element_size()
             atIndex:0];
      [enc setBuffer:getMTLBufferStorage(scales)
              offset:scales.storage_offset() * scales.element_size()
             atIndex:1];
      [enc setBuffer:getMTLBufferStorage(qzeros)
              offset:qzeros.storage_offset() * qzeros.element_size()
             atIndex:2];
      [enc setBuffer:getMTLBufferStorage(output)
              offset:0
             atIndex:3];

      // Scalar parameters
      uint32_t in_f = static_cast<uint32_t>(in_features);
      uint32_t out_f = static_cast<uint32_t>(out_features);
      uint32_t gs = static_cast<uint32_t>(group_size);
      [enc setBytes:&in_f length:sizeof(uint32_t) atIndex:4];
      [enc setBytes:&out_f length:sizeof(uint32_t) atIndex:5];
      [enc setBytes:&gs length:sizeof(uint32_t) atIndex:6];

      // Dispatch
      NSUInteger threadGroupSize =
          std::min<NSUInteger>(pso.maxTotalThreadsPerThreadgroup,
                               total_elements);
      MTLSize grid = MTLSizeMake(total_elements, 1, 1);
      MTLSize tg = MTLSizeMake(threadGroupSize, 1, 1);
      [enc dispatchThreads:grid threadsPerThreadgroup:tg];
    });

    stream->synchronize(at::mps::SyncType::COMMIT_AND_CONTINUE);
  }

  return output;
}

torch::Tensor dequantize_gptq(torch::Tensor &qweight, torch::Tensor &scales,
                               torch::Tensor &qzeros, torch::Tensor &g_idx,
                               int64_t group_size, int64_t zero_adj) {
  TORCH_CHECK(qweight.device().is_mps(), "qweight must be on MPS device");
  TORCH_CHECK(scales.device().is_mps(), "scales must be on MPS device");
  TORCH_CHECK(qzeros.device().is_mps(), "qzeros must be on MPS device");
  TORCH_CHECK(qweight.is_contiguous(), "qweight must be contiguous");
  TORCH_CHECK(scales.is_contiguous(), "scales must be contiguous");
  TORCH_CHECK(qzeros.is_contiguous(), "qzeros must be contiguous");

  // GPTQ: qweight is [in_features/8, out_features]
  const int64_t out_features = qweight.size(1);
  const int64_t in_features = qweight.size(0) * 8;

  // Allocate output
  auto output = torch::empty({in_features, out_features},
                              torch::dtype(torch::kHalf).device(qweight.device()));
  const uint32_t total_elements =
      static_cast<uint32_t>(in_features * out_features);

  // Check if g_idx is provided (non-empty tensor)
  const bool has_g_idx = g_idx.numel() > 0;
  if (has_g_idx) {
    TORCH_CHECK(g_idx.device().is_mps(), "g_idx must be on MPS device");
    TORCH_CHECK(g_idx.is_contiguous(), "g_idx must be contiguous");
  }

  @autoreleasepool {
    at::mps::MPSStream *stream = at::mps::getCurrentMPSStream();
    TORCH_CHECK(stream, "Failed to get MPS stream");

    id<MTLDevice> device = stream->device();
    id<MTLComputePipelineState> pso =
        getPipelineState(device, @"dequantize_gptq_int4");

    dispatch_sync(stream->queue(), ^{
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      TORCH_CHECK(enc, "Failed to create compute encoder");

      [enc setComputePipelineState:pso];

      // Buffers
      [enc setBuffer:getMTLBufferStorage(qweight)
              offset:qweight.storage_offset() * qweight.element_size()
             atIndex:0];
      [enc setBuffer:getMTLBufferStorage(scales)
              offset:scales.storage_offset() * scales.element_size()
             atIndex:1];
      [enc setBuffer:getMTLBufferStorage(qzeros)
              offset:qzeros.storage_offset() * qzeros.element_size()
             atIndex:2];

      // g_idx buffer — pass qweight as dummy if empty (kernel won't read it)
      if (has_g_idx) {
        [enc setBuffer:getMTLBufferStorage(g_idx)
                offset:g_idx.storage_offset() * g_idx.element_size()
               atIndex:3];
      } else {
        [enc setBuffer:getMTLBufferStorage(qweight) offset:0 atIndex:3];
      }

      [enc setBuffer:getMTLBufferStorage(output)
              offset:0
             atIndex:4];

      // Scalar parameters
      uint32_t in_f = static_cast<uint32_t>(in_features);
      uint32_t out_f = static_cast<uint32_t>(out_features);
      uint32_t gs = static_cast<uint32_t>(group_size);
      uint32_t hg = has_g_idx ? 1 : 0;
      uint32_t za = static_cast<uint32_t>(zero_adj);
      [enc setBytes:&in_f length:sizeof(uint32_t) atIndex:5];
      [enc setBytes:&out_f length:sizeof(uint32_t) atIndex:6];
      [enc setBytes:&gs length:sizeof(uint32_t) atIndex:7];
      [enc setBytes:&hg length:sizeof(uint32_t) atIndex:8];
      [enc setBytes:&za length:sizeof(uint32_t) atIndex:9];

      // Dispatch
      NSUInteger threadGroupSize =
          std::min<NSUInteger>(pso.maxTotalThreadsPerThreadgroup,
                               total_elements);
      MTLSize grid = MTLSizeMake(total_elements, 1, 1);
      MTLSize tg = MTLSizeMake(threadGroupSize, 1, 1);
      [enc dispatchThreads:grid threadsPerThreadgroup:tg];
    });

    stream->synchronize(at::mps::SyncType::COMMIT_AND_CONTINUE);
  }

  return output;
}
