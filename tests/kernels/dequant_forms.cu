// tests/kernels/dequant_forms.cu - see dequant_forms.hpp.
#include "dequant_forms.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "kernels/cuda/dequant_blocks.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace basalt::kernels {
namespace {
// iq_dequant_f16 writes FP16 bits; dequant_bf16's contract is BF16, so convert on the device (test only)
__global__ void half_to_bf16_kernel(const __half* __restrict__ in, uint16_t* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __bfloat16_as_ushort(__float2bfloat16_rn(__half2float(in[i])));
}
}  // namespace

void dequant_bf16(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, uint16_t* out,
                  void* stream) {
    if (iq_only(ggml_type)) {
        uint16_t* tmp = nullptr;
        const int64_t n = rows * cols;
        if (cudaMalloc(&tmp, (size_t) n * 2) != cudaSuccess) return;
        iq_dequant_f16(ggml_type, (const uint8_t*) blocks + (size_t) row0 * iq_row_bytes(ggml_type, cols), n, tmp,
                       stream);
        half_to_bf16_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>((__half*) tmp, out, n);
        cudaFree(tmp);
        return;
    }
    launch<uint16_t>(ggml_type, blocks, row0, rows, cols, out, stream);
}

void dequant_f32(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, float* out, void* stream) {
    if (iq_only(ggml_type)) {
        iq_dequant_f32(ggml_type, (const uint8_t*) blocks + (size_t) row0 * iq_row_bytes(ggml_type, cols), rows * cols,
                       out, stream);
        return;
    }
    launch<float>(ggml_type, blocks, row0, rows, cols, out, stream);
}

}  // namespace basalt::kernels
