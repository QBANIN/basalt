# `.basalt` quantization format: block-type registry, recipe in `meta`, versioning

The canonical specification for every quantization a `.basalt` (BASALTMF) pack
may hold. The converter (PRIV-323), the CPU/loader (PRIV-324) and CUDA
(PRIV-325) implement exactly this document; they invent no ids and no `meta`
fields beyond §3. The machine-readable registry is
`include/basalt/core/model_format.hpp` (`kBlockTypeRegistry`,
`kQuantRegistryVersion`, `kQuantPin`); this document is its prose form.

Reference pin, everywhere below: llama.cpp
`3cf03257f219afbe7334045ff7c6a06ac68c627d` (`ggml/include/ggml.h`,
`ggml/src/ggml-common.h`, `tools/quantize/quantize.cpp`,
`src/llama-quant.cpp`). No type, id or geometry is guessed from memory.

## 1. Decision: reuse GGML ids

**Ids 0–42 are the GGML ids at the pin and are reused verbatim.** The `.basalt`
header (`meta.tensors`, `dense.index`, `experts.layout`, `meta.engram`) stores
the GGML id, so a GGUF tensor's type crosses into a pack unchanged and
`ggml_blck_size` / `ggml_type_size` / `ggml_row_size` apply as-is. Basalt-only
types take new ids ≥ 43, following the precedent of EXL3 (160+) and STQ (192+).

Rules, with no exceptions:

1. An id < 43 always means the GGML type of that number at the pin — never a
   Basalt type. (GGML's `GGML_TYPE_COUNT` is 43 at the pin.)
2. An id ≥ 43 is Basalt-only. Shipped ids keep their numbers forever:
   44 `F8_E4M3`, 45 `NVFP4_PLANES`, 46 `MXFP8` (the changelog already relies
   on them). 43 is **reserved** for master's `F8_E4M3` (master id 43) and must
   not be assigned; the next free fixed id is 47.
3. Gaps (4, 5, 31–33, 36–38, 48–159, 177–180, 189–191, 228+) are unused and
   reserved. A new fixed type takes the lowest free id ≥ 43 in a registry
   bump; a new *range* (rate-dependent geometry) takes the lowest free range
   of ≥ 16 ids ≥ 160.
4. Duplicate ids are forbidden. In particular `F8_E4M3` is 44 in `.basalt`
   (master's 43 only ever appears in a GGUF header, mapped on import, §5) and
   `PTQ1_0` is 47 in `.basalt` (master's 143 on import).

## 2. Registry

`row_size(id, ne) = type_size * ne / blck_size`, defined only when `ne` is a
multiple of `blck_size`; otherwise the pack is corrupt. `type_size` is
`sizeof(block_*)` in `ggml_common.h` at the pin (the `static_assert`s there).
Paths are the sections a type may appear in (§4): **D** dense pool,
**E** experts blobs, **G** `gguf` raw tensors, **N** engram, **M** `mtp/*`,
**V** `vision/*`. `—` = not allowed (reason in §4).

| id | name | blck_size | type_size | row_size(ne) | paths |
|---|---|---|---|---|---|
| 0 | F32 | 1 | 4 | `4·ne` | D E G N M V |
| 1 | F16 | 1 | 2 | `2·ne` | D E G N M V |
| 2 | Q4_0 | 32 | 18 | `18·ne/32` | D E G M |
| 3 | Q4_1 | 32 | 20 | `20·ne/32` | D E G M |
| 6 | Q5_0 | 32 | 22 | `22·ne/32` | D E G M |
| 7 | Q5_1 | 32 | 24 | `24·ne/32` | D E G M |
| 8 | Q8_0 | 32 | 34 | `34·ne/32` | D E G N M V |
| 9 | Q8_1 | 32 | 36 | `36·ne/32` | G only (activations) |
| 10 | Q2_K | 256 | 84 | `84·ne/256` | D E G M |
| 11 | Q3_K | 256 | 110 | `110·ne/256` | D E G M |
| 12 | Q4_K | 256 | 144 | `144·ne/256` | D E G N M |
| 13 | Q5_K | 256 | 176 | `176·ne/256` | D E G N M |
| 14 | Q6_K | 256 | 210 | `210·ne/256` | D E G N M |
| 15 | Q8_K | 256 | 292 | `292·ne/256` | D E G M |
| 16 | IQ2_XXS | 256 | 66 | `66·ne/256` | D E G M |
| 17 | IQ2_XS | 256 | 74 | `74·ne/256` | D E G M |
| 18 | IQ3_XXS | 256 | 98 | `98·ne/256` | D E G M |
| 19 | IQ1_S | 256 | 50 | `50·ne/256` | D E G M |
| 20 | IQ4_NL | 32 | 18 | `18·ne/32` | D E G N M |
| 21 | IQ3_S | 256 | 110 | `110·ne/256` | D E G M |
| 22 | IQ2_S | 256 | 74 | `74·ne/256` | D E G M |
| 23 | IQ4_XS | 256 | 136 | `136·ne/256` | D E G M |
| 24 | I8 | 1 | 1 | `ne` | G only |
| 25 | I16 | 1 | 2 | `2·ne` | G only |
| 26 | I32 | 1 | 4 | `4·ne` | G only |
| 27 | I64 | 1 | 8 | `8·ne` | G only |
| 28 | F64 | 1 | 8 | `8·ne` | G only |
| 29 | IQ1_M | 256 | 44 | `44·ne/256` | D E G M |
| 30 | BF16 | 1 | 2 | `2·ne` | D E G N M V |
| 34 | TQ1_0 | 256 | 54 | `54·ne/256` | D E G M |
| 35 | TQ2_0 | 256 | 66 | `66·ne/256` | D E G M |
| 39 | MXFP4 | 32 | 17 | `17·ne/32` | D E G M |
| 40 | NVFP4 | 64 | 36 | `36·ne/64` | D E G M |
| 41 | Q1_0 | 16 | 4 | `4·ne/16` | D E G M |
| 42 | Q2_0 | 64 | 18 | `18·ne/64` | D E G N M |
| 44 | F8_E4M3 | 32 | 32 | `ne` | D G (scale is a separate `<name>.scale` F32 tensor, id 0) |
| 45 | NVFP4_PLANES | — | — | TMA plane layout, not a block | D G only (§4) |
| 46 | MXFP8 | 128 | 132 | `132·ne/128` | D E G N |
| 47 | PTQ1_0 | 128 | 24 | `24·ne/128` | D E G M |

Range types (geometry from the rate, not a fixed block):

| ids | family | geometry |
|---|---|---|
| 162–176 | EXL3 experts (`160 + 2K`, K = 1..8, plus half rates 163, 165, 167, 169) | `2 + ne·K/8` bytes per row of `ne` values (K = rate·2, half rates use the neighbouring codebook); see `kernels/cpu/exl3_cpu.hpp` |
| 181–188 | EXL3 n-gram rows (`180 + K`, K = 1..8) | `2 + ne·K/8` bytes per row of `ne` values, `ne` a multiple of 16, ≤ 160; bias `<name>.head_bias` is F16 |
| 192–212 | STQ PAIR1 experts, W16, `n` in 24..64 step 2 | `192 + (n − 24)/2`; tile layout of EXL3, `tools/convert/stq_pack.py` |
| 213–216 | STQ PAIR1 experts, W16 sub-24, `n` in 16..22 step 2 | `213 + (n − 16)/2` |
| 217–227 | STQ PAIR1 experts, W18, `n` in 44..64 step 2 | `217 + (n − 44)/2` |
| 192–212 | STQ `PAIR1` dense (`stq` section) | same ids as W16 experts; `meta.stq` / `stq.layout` |

`PTQ1_0` (47) is the only entry whose geometry is **not** from the pin:
`QK_PTQ1_0 = 128` exists only in master (id 143). It is registered now so no
later stage invents an id, but a pack using 47 must re-verify `ggml-common.h`
against the pin-bump commit before shipping (see `docs/quantizations.md` §1).
`NVFP4_PLANES` (45) has no `blck_size`/`type_size`: it is a TMA plane
layout, not a ggml block, and its row geometry is defined by
`docs/model-file/qwen38-27b.md`.

## 3. Recipe in `meta.quantization`

A pack written by the converter carries exactly one new `meta` field:

```json
"quantization": {
  "recipe": "Q4_K_M",
  "registry": 1,
  "pin": "3cf03257f219afbe7334045ff7c6a06ac68c627d",
  "roles": {
    "attn_q": 12, "attn_k": 12, "attn_v": 13, "attn_output": 13,
    "ffn_gate": 12, "ffn_up": 12, "ffn_down": 13,
    "token_embd": 30, "output": 13, "norm": 1
  }
}
```

- `recipe` — one of the 40 `QUANT_OPTIONS` names at the pin
  (`tools/quantize/quantize.cpp:34–74`), aliases included (`Q3_K`, `Q4_K`,
  `Q5_K`). Unknown names are an error.
- `registry` — `kQuantRegistryVersion` (1). A reader that knows a lower
  registry version refuses a pack with a higher one (§5).
- `pin` — the llama.cpp commit the recipe's role table was transcribed from.
- `roles` — tensor role → block id, exactly as
  `llama_tensor_get_type_impl` (`src/llama-quant.cpp`) assigns it for the
  recipe's `default_type` plus the category rules (attn/ffn/experts/embd/
  output/norm, first-layer and `use_more_bits` upgrades, imatrix
  dependence). Roles: `attn_q`, `attn_k`, `attn_v`, `attn_output`,
  `ffn_gate`, `ffn_up`, `ffn_down`, `experts_gate`, `experts_up`,
  `experts_down`, `token_embd`, `output`, `norm`. The converter writes the
  *resolved* ids for its model (layer-dependent upgrades included); the
  loader never re-derives them. The table below gives the defaults that
  the converter starts from; the full per-category rules are transcribed
  from the pin and pinned by PRIV-323's tests.

| recipe | default (`llama_tensor_get_type`) | embd / output default | notes |
|---|---|---|---|
| IQ3_XS | 21 (IQ3_S) | 21 | `IQ3_XS` is a mix, not a block type |
| Q5_K_M | 13 | 13 | first layers / `use_more_bits` → 14 |
| Q6_K | 14 | 14 | |
| Q4_K_M | 12 | 13 | `use_more_bits` → 13 |
| Q4_K_S | 12 | 13 | first 4 `attn_v` → 13 |
| Q5_K_S | 13 | 13 | |
| Q3_K_S | 11 | 11 | first 8 layers → 12 |
| Q3_K_M | 11 | 13 | first 8 layers → 12 |
| Q3_K_L | 11 | 13 | first 16 layers → 12 |
| Q2_K_S | 10 | 11 | first 8 layers → 12 |
| IQ3_M | 21 | 21 | `use_more_bits` → 12 |
| IQ2_M | 22 | 22 | attn/ffn base 10, upgraded per category |
| Q2_K | 10 | 11 | |
| Q4_K (alias) | = Q4_K_M | | |
| Q5_K (alias) | = Q5_K_M | | |
| Q3_K (alias) | = Q3_K_M | | |

All other pin recipes (`Q1_0` … `COPY`) map through the same two rules
(`llama_tensor_get_type` / `llama_tensor_get_type_impl`); the converter
transcribes them verbatim and the `roles` map records the outcome, so this
document does not duplicate 40 tables. A pack **without** `quantization`
is a pre-registry pack: it loads by the rules in force when it was written
(per-tensor ids in `meta.tensors` / `dense.index` / `experts.layout` only),
and a reader must treat it as `registry: 0` and must not assume any recipe.
Writers must always write the field.

## 4. Section × type matrix

| section | allowed | not allowed, with reason |
|---|---|---|
| `dense` (dense pool, `dense.index`) | registry ids in D column: all ggml block types, 44, 46, 47; EXL3/STQ only via `stq` (§4.1) | 9, 24–28 (activations / integer tables, not weights); 45 only as a whole tensor, never in a pool row |
| `experts` (`experts.layout`) | registry ids in E column; EXL3 162–176; STQ 192–227 | 9, 24–28, 44, 45 (no expert kernel reads them) |
| `gguf` (raw source tensors) | **any** registry id, incl. 9 and 24–28, and 44/45 with their companion `.scale` tensors | range ids 162+ (they live in `experts`/`stq`, not as raw GGUF tensors) |
| `engram` | 20, 42, 12, 13, 14, 39, 46 (geometry in `meta.engram`: `type_id`, `row_values`, `row_bytes`) | all other ids: the table dequantizer reads only these |
| `mtp/*` (`mtp/dense`, `mtp/experts`) | D/E columns respectively; `mtp/draft_vocab` is text | 44/45, 9, 24–28 |
| `vision/*` (`vision/mmproj`, `vision/<name>`) | raw GGUF tensors only: F32/F16/BF16/Q8_0 (30, 1, 0, 8) and any id a whole vision GGUF uses | `dense`/`experts` ids inside a vision GGUF are fine *inside* that GGUF; the section itself is opaque |
| `stq` (`stq.layout`) | STQ dense 192–212 only | everything else |

### 4.1 Why `stq` is a separate section

Dense STQ blobs need per-projection `(rate, offset, blob_bytes)` records that
neither `dense.index` nor `experts.layout` carries; the `stq` section reuses
the W16 expert ids (192–212) with `meta.stq` naming the window.

## 5. Versioning: no v4

**New block types fit in version 3** — the same precedent as EXL3, STQ,
`NVFP4_PLANES` (45), `F8_E4M3` (44), `MXFP8` (46) and `experts.layout` v7/v8,
all written under v3 / v2 with "no version change". The header `version`
stays 3; the *registry* version (`meta.quantization.registry`, §3) is what
advances when a type is added, because a type is only meaningful together
with its geometry. A v4 is required only for a header change (new field,
new section-table shape), not for a new type.

**Rejection by an older engine.** An engine built before a type existed
refuses a pack using it with an error naming the type and its id, e.g.
`unknown block type 47 (ptq1_0); update the engine`, and a pack with
`registry >` the engine's with `quantization.registry 2 > supported 1`.
Readers must check the id *before* sizing any row (a bad id must never
produce a size-0 or guessed row). The test
`tools/test_quant_registry.py` asserts the registry table, the id-collision
rules and this rejection contract, and the C++ registry in
`model_format.hpp` is the single source the loader checks against.

**Migration.** v2 and v3 packs with existing types load unchanged: no
rewrite, no re-quantizing, and a pack without `meta.quantization` keeps
its per-tensor ids exactly as written (registry 0). Adding the registry to
a pack is a `meta`-only rewrite (v3, registry 1, roles resolved from the
existing per-tensor ids) — never a re-quantization. GGUF import maps the
GGUF header's type ids through §1: 0–42 verbatim, master 43 → 44, master
143 → 47, EXL3/STQ ids verbatim; any other id is an import error naming
the tensor.
