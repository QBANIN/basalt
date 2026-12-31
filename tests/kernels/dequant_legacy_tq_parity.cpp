// tests/kernels/dequant_legacy_tq_parity.cpp - Q4_0, Q4_1, Q1_0, TQ1_0 and TQ2_0 (ggml ids 2, 3, 41, 34, 35)
// against the pin 3cf03257 reference in ggml_quants.c, the single-block dequant.hpp forms, and the
// AVX2 / AVX-512 vec_dot tables.  These five were the only ggml block types (0-42) without a
// ggml_quants.c entry; IQ3_XS / IQ2_M / IQ3_M are MOSTLY_* recipes whose constituent blocks
// (IQ3_XXS/S, IQ2_XS/S, Q2_K..Q6_K) were already present.
#include "basalt/artifact/dequant.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert_layout.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace basalt::kernels::cpu {
bool cpu_avx2_ok() { return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"); }
bool cpu_avx512_ok() {
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl") &&
           __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("bmi2");
}
}  // namespace basalt::kernels::cpu

namespace {

int failures = 0;
#define CHECK(cond, msg)                                                                                                  \
    do {                                                                                                                  \
        if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg); ++failures; }                   \
    } while (0)

void check_traits(ggml_type t, const char* name, int64_t blck, size_t type_size) {
    const auto* tr = ggml_get_type_traits(t);
    CHECK(tr != nullptr, name);
    if (!tr) return;
    CHECK(tr->type_name != nullptr && std::strcmp(tr->type_name, name) == 0, "type_name");
    CHECK(tr->blck_size == blck, "blck_size");
    CHECK(tr->type_size == type_size, "type_size");
    CHECK(tr->to_float != nullptr && tr->from_float_ref != nullptr, "dequantize/quantize");
    CHECK(ggml_blck_size(t) == blck && ggml_type_size(t) == type_size, "accessors");
    CHECK(ggml_row_size(t, blck) == type_size, "row_size");
}

struct SingleBlock {
    ggml_type type;
    int64_t blck;
    void (*fn)(const uint8_t*, float*);
};

void check_single_block(const SingleBlock& sb, const std::vector<float>& in) {
    const size_t rs = ggml_row_size(sb.type, sb.blck);
    std::vector<uint8_t> buf(rs);
    CHECK(ggml_quantize_chunk(sb.type, in.data(), buf.data(), 0, 1, sb.blck) == rs, "quantize_chunk");
    std::vector<float> ref(sb.blck), got(sb.blck);
    ggml_get_type_traits(sb.type)->to_float(buf.data(), ref.data(), sb.blck);
    sb.fn(buf.data(), got.data());
    CHECK(std::memcmp(ref.data(), got.data(), sb.blck * sizeof(float)) == 0, "dequant.hpp bit-identical");
}

void check_vec_dot(ggml_type t, ggml_type act, const char* isa,
                   const ggml_type_traits_cpu* (*get)(ggml_type)) {
    const auto* tr = get(t);
    CHECK(tr != nullptr && tr->vec_dot != nullptr, isa);
    if (!tr || !tr->vec_dot) return;
    CHECK(tr->vec_dot_type == act, "vec_dot_type");
    const int64_t blck = ggml_blck_size(t);
    const int n = 256;  // multiple of every blck here (32 / 128 / 256)
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.f, 0.5f);
    std::vector<float> w(n), a(n);
    for (auto& v : w) v = nd(rng);
    for (auto& v : a) v = nd(rng);
    std::vector<uint8_t> wb(ggml_row_size(t, n)), ab(ggml_row_size(act, n));
    CHECK(ggml_quantize_chunk(t, w.data(), wb.data(), 0, 1, n) == wb.size(), "quantize weight");
    CHECK(ggml_quantize_chunk(act, a.data(), ab.data(), 0, 1, n) == ab.size(), "quantize activation");
    std::vector<float> dw(n), da(n);
    ggml_get_type_traits(t)->to_float(wb.data(), dw.data(), n);
    ggml_get_type_traits(act)->to_float(ab.data(), da.data(), n);
    double expect = 0.0;
    for (int i = 0; i < n; ++i) expect += (double) dw[i] * da[i];
    float got = 0.0f;
    tr->vec_dot(n, &got, wb.size(), wb.data(), 1, ab.data(), 1, 1);
    CHECK(std::fabs((double) got - expect) < 1e-3 + 1e-4 * std::fabs(expect), "vec_dot vs dequant dot");
}

}  // namespace

int main() {
    check_traits(GGML_TYPE_Q4_0, "q4_0", 32, 18);
    check_traits(GGML_TYPE_Q4_1, "q4_1", 32, 20);
    check_traits(GGML_TYPE_Q1_0, "q1_0", 128, 18);
    check_traits(GGML_TYPE_TQ1_0, "tq1_0", 256, 54);
    check_traits(GGML_TYPE_TQ2_0, "tq2_0", 256, 66);
    CHECK(ggml_get_type_traits((ggml_type) 43) == nullptr, "reserved 43");
    CHECK(ggml_get_type_traits((ggml_type) 999) == nullptr, "unknown id");
    CHECK(ggml_get_type_traits(GGML_TYPE_Q4_0)->from_float_ref != nullptr, "quantize");

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 0.5f);
    for (const SingleBlock sb : {SingleBlock{GGML_TYPE_Q4_0, 32, basalt::dequantize_q4_0},
                                 SingleBlock{GGML_TYPE_Q4_1, 32, basalt::dequantize_q4_1},
                                 SingleBlock{GGML_TYPE_Q1_0, 128, basalt::dequantize_q1_0},
                                 SingleBlock{GGML_TYPE_TQ1_0, 256, basalt::dequantize_tq1_0},
                                 SingleBlock{GGML_TYPE_TQ2_0, 256, basalt::dequantize_tq2_0}}) {
        std::vector<float> in(sb.blck);
        for (auto& v : in) v = nd(rng);
        check_single_block(sb, in);
    }

    using namespace basalt::kernels::cpu;
    if (cpu_avx2_ok()) {
        check_vec_dot(GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, "avx2", ggml_get_type_traits_cpu_avx2);
        check_vec_dot(GGML_TYPE_Q4_1, GGML_TYPE_Q8_1, "avx2", ggml_get_type_traits_cpu_avx2);
        check_vec_dot(GGML_TYPE_Q1_0, GGML_TYPE_Q8_0, "avx2", ggml_get_type_traits_cpu_avx2);
        check_vec_dot(GGML_TYPE_TQ1_0, GGML_TYPE_Q8_0, "avx2", ggml_get_type_traits_cpu_avx2);
        check_vec_dot(GGML_TYPE_TQ2_0, GGML_TYPE_Q8_0, "avx2", ggml_get_type_traits_cpu_avx2);
    }
    if (cpu_avx512_ok()) {
        check_vec_dot(GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, "avx512", ggml_get_type_traits_cpu_avx512);
        check_vec_dot(GGML_TYPE_Q4_1, GGML_TYPE_Q8_1, "avx512", ggml_get_type_traits_cpu_avx512);
        check_vec_dot(GGML_TYPE_Q1_0, GGML_TYPE_Q8_0, "avx512", ggml_get_type_traits_cpu_avx512);
        check_vec_dot(GGML_TYPE_TQ1_0, GGML_TYPE_Q8_0, "avx512", ggml_get_type_traits_cpu_avx512);
        check_vec_dot(GGML_TYPE_TQ2_0, GGML_TYPE_Q8_0, "avx512", ggml_get_type_traits_cpu_avx512);
    }
    if (failures) { std::fprintf(stderr, "%d failures\n", failures); return 1; }
    std::printf("dequant_legacy_tq_parity: OK\n");
    return 0;
}
