#pragma once
// The .basalt model file: one file holds everything the engine, the server and the vision sidecar load.
//
// Layout (little-endian):
//   [0, 64 KiB)          FileHeader, then n_sections SectionEntry records (the table fits in the first 64 KiB)
//   every section        starts at a multiple of kSectionAlign, so it can be mapped, read with O_DIRECT and
//                        backed by huge pages; the bytes between sections are zero
//
// A pack too large for one file (Hugging Face caps a file at 500 GB) comes in parts, NAME-01.basalt, NAME-02.basalt, ...;
// a pack that fits in one file is NAME.basalt and is a one-part pack.  Part 1 holds the whole section table: each
// entry names the part that holds the section (`part`, from 0) and the offset inside that part's file, and a table of
// the other parts (size and pack id) follows the section table.  Every other part starts with its own header (its
// index in `part`, the same `pack_id`, a table of its own sections) and is refused as `--model`.  A section is never
// split across files.  `pack_id` is the SHA-256 of the section table (names, parts, offsets, sizes, hashes) and is
// zero in a one-file pack, in either version.  Every pack written now is version 3; version 2 packs (one file) still read.  An
// engine that reads version 2 only refuses a version 3 pack as a newer format.
//
// A section's bytes are opaque to the container; what each one holds is listed below.  Text sections are UTF-8.
// tools/model_file.py is the Python side of this layout and must stay byte-compatible with it.
//
// Sections (version 2; docs/basalt-file-changelog.md lists what each version holds):
//   meta                     JSON: format/version, model name, the source GGUF metadata the engine and the server read
//                            (`gguf_kv`, with the sampling defaults as general.sampling.*), the type, shape, size and
//                            offset in `gguf` of every source tensor (`tensors`), provenance (source files, sizes,
//                            sha256) and the license / attribution text
//   tokenizer/<file>         the tokenizer directory's files (tokenizer.json, vocab.json, merges.txt,
//                            token_type.json, chat_template.jinja)
//   dense                    the dense weight pool
//   dense.index              its tensor index (text, first line "# dense index v3")
//   experts                  the routed experts' blobs
//   experts.layout           their per-layer layout (text, first line "# experts v3"; offsets relative to `experts`)
//   gguf                     every non-expert tensor of the source GGUFs (token_embd.weight,
//                            per_layer_token_embd.weight, ...), raw bytes, each starting at a multiple of
//                            kTensorAlign within the section; meta.tensors[name].offset is relative to the section
//   engram                   an Engram table alone, rows of 256 values (IQ4_NL, Q2_0, Q4_K, Q5_K, Q6_K, MXFP4 or MXFP8);
//                            meta.engram has the geometry (type_id, row_values, row_bytes)
//   mtp/dense, mtp/dense.index, mtp/experts, mtp/draft_vocab
//                            the drafter (the files of an mtp runtime directory)
//   hc8                      the 8-bit copies of the hyper-connection matrices (model_file.hpp), required
//   dspark/gguf              a DSpark drafter GGUF, whole; optional, meta.dspark records it
//   vision/mmproj            the vision projector GGUF, whole
//   vision/<name>            anything else the vision sidecar reads
#include <cstddef>
#include <cstdint>

namespace basalt::core {

constexpr char kModelMagic[8] = {'B', 'A', 'S', 'A', 'L', 'T', 'M', 'F'};
constexpr uint32_t kModelVersion = 3;         ///< what a writer writes, one file or parts
constexpr uint32_t kModelVersionV2 = 2;       ///< read too: a pack of one file, never parts
constexpr uint64_t kSectionAlign = 2ull << 20;
constexpr uint64_t kHeaderBytes = 64ull << 10;
constexpr uint64_t kTensorAlign = 4096;

struct FileHeader {
    char magic[8];           ///< kModelMagic
    uint32_t version;        ///< kModelVersion, or kModelVersionV2 (extra_parts is 0)
    uint32_t n_sections;
    uint64_t file_bytes;     ///< this whole file, for a truncation check
    uint8_t part;            ///< this file's index in the pack, from 0 (0 for a one-file pack)
    uint8_t extra_parts;     ///< the files after the first (0 for a one-file pack)
    uint8_t reserved[6];
    uint8_t pack_id[32];     ///< identifies the pack across its parts; zero for a one-file pack
};
static_assert(sizeof(FileHeader) == 64);

struct SectionEntry {
    char name[64];           ///< NUL-padded
    uint64_t offset;         ///< from the start of the file, a multiple of kSectionAlign
    uint64_t bytes;
    uint8_t sha256[32];
    uint8_t part;            ///< the part (file) that holds the section, from 0; `offset` is inside that file
    uint8_t reserved[15];
};
static_assert(sizeof(SectionEntry) == 128);

/// Part 1 only: one record per later part, after the section table (extra_parts of them, parts 2, 3, ...).
struct PartEntry {
    uint64_t bytes;          ///< that part's file size
    uint8_t pack_id[32];     ///< the pack_id its header carries
};
static_assert(sizeof(PartEntry) == 40);

constexpr uint32_t kMaxSections = (uint32_t) ((kHeaderBytes - sizeof(FileHeader)) / sizeof(SectionEntry));
constexpr uint32_t kMaxParts = 99;   ///< two digits in the file names

// --- Block-type registry (docs/format-quantizations.md; registry version 1) ---
// The one canonical registry of block types a .basalt pack may name.  Ids 0..42 are the GGML ids of
// llama.cpp at pin 3cf03257f219afbe7334045ff7c6a06ac68c627d (ggml.h, ggml-common.h): a pack reuses them
// verbatim, so an id never means two geometries.  Basalt-only ids sit above the pin's GGML_TYPE_COUNT (43):
// 44 F8_E4M3, 45 NVFP4_PLANES, 46 MXFP8, then the EXL3 (160+) and STQ (192+) expert ranges.  43 is reserved
// and 47..159, 188..191 and 228+ are free; a future llama.cpp id >= 43 needs a registry bump first.
// `type_size` is 0 and `blck_size` 0 only for 45 (a plane layout, not a ggml block: row size comes from the
// dispatch, see docs/model-file/qwen38-27b.md); 44 is one byte per value plus a separate FP32 <name>.scale.
// Variable-geometry ranges (EXL3, STQ) are not in the table: use the predicates below and the geometry in
// the docs.  A pack without meta.quantization is a pre-registry pack and keeps the behaviour of its file
// version (see docs/basalt-file-changelog.md); a new type needs no file-version change.
constexpr uint32_t kQuantizationRegistryVersion = 1;

struct BlockType {
    uint16_t id;          ///< the id written in meta.tensors / dense.index / experts.layout / meta.engram
    const char* name;     ///< ggml type name ("q6_K", "iq4_xs", ...)
    int64_t blck_size;    ///< values per block (0 for a plane layout)
    size_t type_size;     ///< bytes per block (0 for a plane layout)
};

inline constexpr BlockType kBlockTypeRegistry[] = {
    {0, "f32", 1, 4},     {1, "f16", 1, 2},     {2, "q4_0", 32, 18},   {3, "q4_1", 32, 20},
    {6, "q5_0", 32, 22},  {7, "q5_1", 32, 24},   {8, "q8_0", 32, 34},   {9, "q8_1", 32, 36},
    {10, "q2_K", 256, 84}, {11, "q3_K", 256, 110}, {12, "q4_K", 256, 144}, {13, "q5_K", 256, 176},
    {14, "q6_K", 256, 210}, {15, "q8_K", 256, 292}, {16, "iq2_xxs", 256, 66}, {17, "iq2_xs", 256, 74},
    {18, "iq3_xxs", 256, 98}, {19, "iq1_s", 256, 50}, {20, "iq4_nl", 32, 18}, {21, "iq3_s", 256, 110},
    {22, "iq2_s", 256, 82}, {23, "iq4_xs", 256, 136}, {24, "i8", 1, 1},     {25, "i16", 1, 2},
    {26, "i32", 1, 4},    {27, "i64", 1, 8},    {28, "f64", 1, 8},     {29, "iq1_m", 256, 56},
    {30, "bf16", 1, 2},   {34, "tq1_0", 256, 54}, {35, "tq2_0", 256, 66}, {39, "mxfp4", 32, 17},
    {40, "nvfp4", 64, 36}, {41, "q1_0", 128, 18}, {42, "q2_0", 64, 18},  {44, "f8_e4m3", 1, 1},
    {45, "nvfp4_planes", 0, 0}, {46, "mxfp8", 128, 132},
};
constexpr size_t kBlockTypeRegistryCount = sizeof(kBlockTypeRegistry) / sizeof(kBlockTypeRegistry[0]);

/// The fixed-geometry entry for `id`, or nullptr for a range id (EXL3/STQ), a reserved id or an unknown id.
/// Callers must error explicitly on nullptr: never fall back to another type.
constexpr const BlockType* block_type_by_id(uint16_t id) {
    for (const BlockType& e : kBlockTypeRegistry) {
        if (e.id == id) return &e;
    }
    return nullptr;
}
/// Bytes of `ne` values of a fixed-geometry type; 0 for a range, plane or unknown type.
constexpr size_t block_type_row_size(uint16_t id, int64_t ne) {
    const BlockType* e = block_type_by_id(id);
    if (e == nullptr || e->blck_size == 0 || ne % e->blck_size != 0) return 0;
    return e->type_size * (size_t) (ne / e->blck_size);
}
/// EXL3 expert types 160 + 2K (K = 1..8): 160 values, 2 + 20K bytes per row (experts / experts.layout).
constexpr bool block_type_is_exl3_expert(uint16_t id) { return id > 160 && id <= 176 && id % 2 == 0; }
/// EXL3 n-gram row types 180 + K (K = 1..8): ne0 values (multiple of 16, at most 160), 2 + ne0*K/8 bytes.
constexpr bool block_type_is_exl3_ngram(uint16_t id) { return id >= 180 && id <= 187; }
/// STQ PAIR1 expert types 192..227 (W16 192..212, sub-24 213..216, W18 217..227; experts / stq).
constexpr bool block_type_is_stq(uint16_t id) { return id >= 192 && id <= 227; }

}  // namespace basalt::core
