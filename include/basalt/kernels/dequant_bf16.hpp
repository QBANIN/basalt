// include/basalt/kernels/dequant_bf16.hpp - native GGUF blocks -> FP16 on the device, for the
// tensor-core GEMMs of batched prompt processing.
//
// One thread per 32-element group, transcribed from the reference `dequantize_row_*` functions of the pinned
// llama.cpp (`ggml/src/ggml-quants.c`, MIT): Q4_0 (2), Q8_1 (9), Q2_K (10), Q5_0 (6), Q8_0 (8), Q3_K (11), Q4_K (12),
// Q5_K (13), Q6_K (14), Q8_K (15), IQ4_NL (20), IQ4_XS (23) and Q2_0 (42).  The IQ/FP4 types (IQ1_S, IQ2_*, IQ3_*,
// Q2_K, MXFP4, NVFP4, MXFP8) go through the iq_kernels dequantizers instead (`iq_only` in dequant_blocks.cuh).
// A row-major (n_rows, n_cols) tensor of blocks becomes a row-major FP16
// matrix; `n_cols` must be a multiple of the type's block size (and of 256 for the iq_kernels types).
#pragma once

#include <cstdint>

namespace basalt::kernels {

bool dequant_bf16_supported(int ggml_type) noexcept;

/// `rows` rows of `cols` values starting at block row `row0` (so a caller can dequantize a slice of a tensor), into FP16
/// bits (the prompt path's quantized-weight GEMMs: Q2_0 values are exact in FP16).
void dequant_f16(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, uint16_t* out,
                 void* stream);

}  // namespace basalt::kernels
