// The canonical block-type registry (include/basalt/core/model_format.hpp, registry 1):
// ids and geometry of llama.cpp at pin 3cf03257f219afbe7334045ff7c6a06ac68c627d, Basalt-only
// ids 44-46, and the EXL3/STQ ranges. Header-only: no engine, no GPU.
#include "basalt/core/model_format.hpp"

#include <cstdio>
#include <set>
#include <string>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL: %s\n", what);
    }
}
void expect(uint16_t id, const char* name, int64_t blck, size_t type_size) {
    const basalt::core::BlockType* e = basalt::core::block_type_by_id(id);
    check(e != nullptr, name);
    if (e == nullptr) return;
    check(e->name == std::string(name), name);
    check(e->blck_size == blck && e->type_size == type_size, name);
}
}  // namespace

int main() {
    using namespace basalt::core;
    // Pin geometry (ggml.h / ggml-common.h at 3cf03257), priority types first.
    expect(23, "iq4_xs", 256, 136);
    expect(21, "iq3_s", 256, 110);
    expect(18, "iq3_xxs", 256, 98);
    expect(17, "iq2_xs", 256, 74);
    expect(22, "iq2_s", 256, 82);
    expect(13, "q5_K", 256, 176);
    expect(14, "q6_K", 256, 210);
    expect(12, "q4_K", 256, 144);
    expect(11, "q3_K", 256, 110);
    expect(10, "q2_K", 256, 84);
    expect(20, "iq4_nl", 32, 18);
    expect(16, "iq2_xxs", 256, 66);
    expect(8, "q8_0", 32, 34);
    expect(34, "tq1_0", 256, 54);
    expect(35, "tq2_0", 256, 66);
    expect(41, "q1_0", 128, 18);
    expect(42, "q2_0", 64, 18);
    expect(44, "f8_e4m3", 1, 1);
    expect(45, "nvfp4_planes", 0, 0);
    expect(46, "mxfp8", 128, 132);
    // No duplicate ids, no id in a range, no reserved id in the table.
    std::set<uint16_t> ids;
    for (const BlockType& e : kBlockTypeRegistry) {
        check(ids.insert(e.id).second, "duplicate id in registry");
        check(!block_type_is_exl3_expert(e.id) && !block_type_is_exl3_ngram(e.id) && !block_type_is_stq(e.id),
              "range id in fixed table");
        check(e.id != 43, "reserved id 43 in table");
    }
    check(kBlockTypeRegistryCount == 38, "registry table size");
    // Row size: whole blocks only; ranges, planes and unknown ids give 0 (explicit error path).
    check(block_type_row_size(23, 256) == 136, "iq4_xs row 256");
    check(block_type_row_size(14, 512) == 420, "q6_k row 512");
    check(block_type_row_size(23, 100) == 0, "partial block refused");
    check(block_type_row_size(45, 256) == 0, "plane layout has no row size");
    check(block_type_row_size(162, 160) == 0, "EXL3 range id has no fixed row size");
    check(block_type_row_size(999, 256) == 0, "unknown id has no row size");
    // Ranges: EXL3 experts 160+2K (K=1..8), n-gram 180+K, STQ 192..227.
    check(block_type_is_exl3_expert(162) && block_type_is_exl3_expert(176) && !block_type_is_exl3_expert(160) &&
              !block_type_is_exl3_expert(161) && !block_type_is_exl3_expert(178),
          "EXL3 expert range");
    check(block_type_is_exl3_ngram(180) && block_type_is_exl3_ngram(187) && !block_type_is_exl3_ngram(179) &&
              !block_type_is_exl3_ngram(188),
          "EXL3 n-gram range");
    check(block_type_is_stq(192) && block_type_is_stq(227) && !block_type_is_stq(191) && !block_type_is_stq(228),
          "STQ range");
    // An engine from before registry 1 knows none of the new llama.cpp types by id lookup alone:
    // unknown ids resolve to nullptr, so dispatch must refuse them explicitly.
    check(block_type_by_id(43) == nullptr && block_type_by_id(47) == nullptr && block_type_by_id(100) == nullptr,
          "reserved/free ids resolve to nullptr");
    std::printf(failures == 0 ? "block_type_registry_test: OK\n" : "block_type_registry_test: %d failures\n", failures);
    return failures == 0 ? 0 : 1;
}
