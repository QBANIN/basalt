# `.basalt` block-type registry and quantization recipes

How a `.basalt` pack (BASALTMF, `include/basalt/core/model_format.hpp`) stores every
llama.cpp quantization. This is the only place that decides block-type ids, geometry
and the `meta.quantization` recipe; the converter, the CPU loader and the CUDA kernels
implement exactly this and invent no ids or `meta` fields of their own.

Reference, never guessed: llama.cpp at pin `3cf03257f219afbe7334045ff7c6a06ac68c627d`
(`ggml/include/ggml.h`, `ggml/src/ggml-common.h`, `ggml/src/ggml-quants.c`,
`src/llama-quant.cpp`, `tools/quantize/quantize.cpp`). Registry version: **1**
(`kQuantizationRegistryVersion` in `model_format.hpp`).

## 1. The registry: one id, one geometry

Ids **0–42 are the GGML ids of the pin, reused verbatim**. A pack never renumbers a GGML
type, so an id always means the same `blck_size` / `type_size` everywhere. The canonical
table is `kBlockTypeRegistry` in `model_format.hpp`; `ggml.h` carries the same ids as the
`ggml_type` enum. `row_size(id, ne) = type_size * ne / blck_size` (0 when `ne` is not a
whole number of blocks, or for a range/plane/unknown id — callers error explicitly, never
fall back).

| id | name | blck_size | type_size | id | name | blck_size | type_size |
|---:|---|---:|---:|---:|---|---:|---:|
| 0 | f32 | 1 | 4 | 24 | i8 | 1 | 1 |
| 1 | f16 | 1 | 2 | 25 | i16 | 1 | 2 |
| 2 | q4_0 | 32 | 18 | 26 | i32 | 1 | 4 |
| 3 | q4_1 | 32 | 20 | 27 | i64 | 1 | 8 |
| 6 | q5_0 | 32 | 22 | 28 | f64 | 1 | 8 |
| 7 | q5_1 | 32 | 24 | 29 | iq1_m | 256 | 56 |
| 8 | q8_0 | 32 | 34 | 30 | bf16 | 1 | 2 |
| 9 | q8_1 | 32 | 36 | 34 | tq1_0 | 256 | 54 |
| 10 | q2_K | 256 | 84 | 35 | tq2_0 | 256 | 66 |
| 11 | q3_K | 256 | 110 | 39 | mxfp4 | 32 | 17 |
| 12 | q4_K | 256 | 144 | 40 | nvfp4 | 64 | 36 |
| 13 | q5_K | 256 | 176 | 41 | q1_0 | 128 | 18 |
| 14 | q6_K | 256 | 210 | 42 | q2_0 | 64 | 18 |
| 15 | q8_K | 256 | 292 | 44 | f8_e4m3 | 1 | 1 |
| 16 | iq2_xxs | 256 | 66 | 45 | nvfp4_planes | 0 | 0 |
| 17 | iq2_xs | 256 | 74 | 46 | mxfp8 | 128 | 132 |
| 18 | iq3_xxs | 256 | 98 | | | | |
| 19 | iq1_s | 256 | 50 | | | | |
| 20 | iq4_nl | 32 | 18 | | | | |
| 21 | iq3_s | 256 | 110 | | | | |
| 22 | iq2_s | 256 | 82 | | | | |
| 23 | iq4_xs | 256 | 136 | | | | |

Ids 4, 5, 31–33, 36–38 are removed upstream (commented out in the pin's `ggml.h`) and
stay unused. **43 is reserved**: it is llama.cpp's `GGML_TYPE_COUNT` at the pin, so a
future upstream id ≥ 43 must bump the registry version *before* use — Basalt ids 44–46
are frozen. 47–159, 188–191 and 228+ are free.

Two fixed ids are not plain ggml blocks:

- **44 `f8_e4m3`** — one E4M3 code per value (`blck_size` 1, `type_size` 1); the FP32
  scale is a separate `<name>.scale` tensor (dense only, see §3). Not a quantizer of
  `ggml_quantize_chunk`.
- **45 `nvfp4_planes`** — the TMA plane layout (128×4-tiled UE4M3 scales), not a ggml
  block: `blck_size`/`type_size` are 0 and the row size comes from the dispatch
  (`docs/model-file/qwen38-27b.md`). Dense only.

### Variable-geometry ranges (not in the table)

| ids | name | geometry | where |
|---|---|---|---|
| 162, 164, …, 176 | EXL3 experts `160 + 2K`, K = 1..8 | 160 values, `2 + 20K` bytes per row | `experts` / `experts.layout` |
| 180–187 | EXL3 n-gram rows `180 + K`, K = 1..8 | `ne0` values (multiple of 16, ≤ 160), `2 + ne0·K/8` bytes; `ne0` is the tensor's | `gguf` (`per_layer_token_embd.weight`) |
| 192–212 | STQ PAIR1 W16 | 16×16 tiles, `rate_n` 24..64 even, `192 + (n−24)/2` | `experts` / `stq` |
| 213–216 | STQ PAIR1 sub-24 W16 | 16×16 tiles, `n` 16..22 even, `213 + (n−16)/2` | `experts` / `stq` |
| 217–227 | STQ PAIR1 W18 | 16×16 tiles, `n` 44..64 even, `217 + (n−44)/2` | `experts` / `stq` |

Predicates: `block_type_is_exl3_expert`, `block_type_is_exl3_ngram`, `block_type_is_stq`.
An engine from before a range refuses a pack using it, naming the type (§4).

## 2. The recipe in `meta.quantization`

New packs write, in the `meta` JSON:

```json
"quantization": {
  "recipe": "IQ3_XS",
  "registry": 1,
  "llama_cpp_pin": "3cf03257f219afbe7334045ff7c6a06ac68c627d",
  "roles": {
    "token_embd": 21, "attn_q": 18, "attn_k": 18, "attn_v": 21, "attn_output": 21,
    "ffn_gate": 18, "ffn_up": 18, "ffn_down": 21, "output": 13
  }
}
```

- `recipe` — a `QUANT_OPTIONS` name from `tools/quantize/quantize.cpp` at the pin
  (case-insensitive there; writers use the canonical uppercase form, aliases included:
  `Q3_K` → `Q3_K_M`, `Q4_K` → `Q4_K_M`, `Q5_K` → `Q5_K_M`). A recipe is a *mapping*, not
  a block type: `Q6_K` the recipe is mostly type 14, but `token_embd`/`output` resolve
  to 14/8/13 by the rules below.
- `registry` — the registry version this pack was written against (1). Readers refuse a
  higher version by name.
- `llama_cpp_pin` — the pin the recipe was transcribed from.
- `roles` — the resolved block-type id per tensor role, transcribed from
  `llama_tensor_get_type_impl` in `src/llama-quant.cpp` at the pin. Role names are the
  snake_case of its `tensor_category` (`token_embd`, `attn_q`, `attn_k`, `attn_v`,
  `attn_qkv`, `attn_kv_b`, `attn_output`, `ffn_gate`, `ffn_up`, `ffn_down`, `output`,
  `other`). Layer-dependent rules (`use_more_bits`, first/last eighth of layers,
  `n_gqa`/`n_expert` thresholds, `attn_v` counting, MoE `ne[2] > 1`) are resolved by the
  converter per tensor; `roles` records the *typical* resolution for the recipe and the
  per-tensor truth stays in `meta.tensors[name].type` (dense) / `dense.index` /
  `experts.layout`. `other` resolves to the recipe's base type (`Q8_0` for the IQ
  recipes' norms, `F32`/`BF16` kept unquantized as at the pin — see `llama-quant.cpp`).
- Priority recipes (PRIV-323/324/325): `IQ3_XS`, `IQ3_M`, `IQ2_M`, `Q5_K_M`, `Q6_K`,
  `Q4_K_M`, `Q4_K_S`, `Q5_K_S`, `Q3_K_S`, `Q3_K_M`, `Q3_K_L`, `Q2_K_S`. The full
  `QUANT_OPTIONS` list (Q1_0, Q2_0, Q4_0, Q4_1, Q5_0, Q5_1, IQ2_XXS/XS/S, IQ1_S/M,
  IQ3_XXS/S, IQ4_NL/XS, Q2_K, Q8_0, F16, BF16, TQ1_0, TQ2_0, MXFP4_MOE) uses the same
  shape.

**A pack without `meta.quantization` is a pre-registry pack**: it loads exactly as its
file version (2 or 3) did before this spec, and readers mark it `legacy` explicitly —
never guess a recipe from its types.

GGUF import writes `meta.quantization` from the source GGUF header: `recipe` from
`general.quantize.name` when present, otherwise omitted, and `roles` omitted; the
per-tensor ids are copied verbatim from the GGUF `type` fields (they are already GGML
ids, §1), so import needs no remapping.

## 3. Section × type matrix

`✓` = may hold the type; `—` = not applicable (reason in the note). `gguf` holds the
raw source tensors as imported; `dense`/`experts` hold converted weights.

| section | GGML block types (0–42) | 44 / 45 / 46 | EXL3 160+ | STQ 192+ |
|---|---|---|---|---|
| `dense` (+ `dense.index`) | ✓ any, by `dense.index` type | 44 ✓ (`.scale` beside), 45 ✓, 46 ✓ | — experts only | ✓ dense STQ only, via `stq`/`stq.layout` |
| `experts` (+ `experts.layout`) | ✓ any, by `gu_type`/`d_type` | 46 ✓, 44/45 — | ✓ `160+2K` | ✓ `192–227` |
| `gguf` (raw source tensors) | ✓ any, by `meta.tensors[name].type` | 44/45/46 only if the source GGUF used them | 180–187 ✓ (`per_layer_token_embd.weight`) | — |
| `engram` | ✓ fixed set only (below) | 44 — (raw F8 is id 43, below) | — | — |
| `mtp/*` | ✓ same rules as `dense`/`gguf` | as `dense` | — | — |
| `vision/*`, `dspark/gguf`, `dmtp` | whole GGUFs: types are those GGUFs' own, not this pack's | — | — | — |
| `tokenizer/*`, `hc8`, `stq.layout` text | — no weight blocks | — | — | — |

`engram` is the one documented exception: `meta.engram.type_id` uses the source table's
own ids and geometry (`ENGRAM_BLOCKS` in `tools/convert/arch/deepseek41.py` /
`src/models/deepseek41/engram_rows.hpp`): 20 `iq4_nl` (32, 18), 13 `q5_K` (256, 176),
14 `q6_K` (256, 210), 39 `mxfp4` (32, 17), 42 `q2_0` (64, 18), 12 `q4_K` (256, 144),
46 `mxfp8` as the **32-value, 33-byte** sub-block form (not the registry's 128/132),
and 43 raw F8_E4M3, one code per value, no scale (not registry 44). Migrating engram to
registry ids is PRIV-330; until then readers must use `meta.engram`, never the registry,
for this section.

## 4. Versioning: no file-version change

New block types need **no** change to the file version: one-file packs stay version 2,
packs in parts stay version 3, exactly as `tools/model_file.py` writes today — the
precedent of EXL3, STQ, 44, 45 and 46 (`docs/basalt-file-changelog.md`). A type is just
a new id in `meta.tensors` / `dense.index` / `experts.layout` / `meta.engram`.

The registry version (`meta.quantization.registry`) is the only version that moves for
types: bump it when (a) a new llama.cpp id ≥ 43 appears, (b) a range's geometry
changes, or (c) a new fixed id is added above 46. A version-4 file is required only for
a header/section-layout change, a renamed section, or a geometry that
`(blck_size, type_size)` cannot express.

An engine built before a type refuses a pack using it with an explicit error naming the
id and section (the existing pattern: "refuses such a pack as an expert format it has no
kernels for"). Unknown ids in `dense.index` / `experts.layout` / `meta.tensors` are
never silently mapped to another type.

## 5. Migration

- v2/v3 packs without `meta.quantization` load unchanged (legacy behaviour, §2).
- Import GGUF → `.basalt` copies GGUF `type` ids verbatim (§1) and records
  `meta.quantization` from the header when available; no re-quantizing, no remapping.
- Re-quantizing a pack to a new recipe rewrites the weights and `meta.quantization`
  together; the file version does not change (§4).
