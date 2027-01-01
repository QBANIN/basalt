# `.basalt` quantization format: block-type registry, recipe in `meta`, versioning

The canonical specification for every quantization a `.basalt` (BASALTMF) pack
may hold. Registry v1 was written for PRIV-329; this revision completes it
for PRIV-332 on the basis of the PRIV-316 audit (`docs/quantizations.md`):
a complete 39-entry `QUANT_OPTIONS` inventory (§3.1), role-key mapping
(§3.2), verification and acceptance rules (§6), and four geometry
corrections (§2.1). It is documentation only: no converter, engine or CUDA
code is changed by it, except the four registry constants that stated the
wrong geometry. The machine-readable registry is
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
| 22 | IQ2_S | 256 | 82 | `82·ne/256` | D E G M |
| 23 | IQ4_XS | 256 | 136 | `136·ne/256` | D E G M |
| 24 | I8 | 1 | 1 | `ne` | G only |
| 25 | I16 | 1 | 2 | `2·ne` | G only |
| 26 | I32 | 1 | 4 | `4·ne` | G only |
| 27 | I64 | 1 | 8 | `8·ne` | G only |
| 28 | F64 | 1 | 8 | `8·ne` | G only |
| 29 | IQ1_M | 256 | 56 | `56·ne/256` | D E G M |
| 30 | BF16 | 1 | 2 | `2·ne` | D E G N M V |
| 34 | TQ1_0 | 256 | 54 | `54·ne/256` | D E G M |
| 35 | TQ2_0 | 256 | 66 | `66·ne/256` | D E G M |
| 39 | MXFP4 | 32 | 17 | `17·ne/32` | D E G M |
| 40 | NVFP4 | 64 | 36 | `36·ne/64` | D E G M |
| 41 | Q1_0 | 128 | 18 | `18·ne/128` | D E G M |
| 42 | Q2_0 | 64 | 18 | `18·ne/64` | D E G N M |
| 44 | F8_E4M3 | 32 | 32 | `ne` | D G (scale is a separate `<name>.scale` F32 tensor, id 0) |
| 45 | NVFP4_PLANES | — | — | TMA plane layout, not a block | D G only (§4) |
| 46 | MXFP8 | 128 | 132 | `132·ne/128` | D E G N |
| 47 | PTQ1_0 | 128 | 28 | `28·ne/128` | D E G M |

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

### 2.1 Geometry corrections (PRIV-332)

Four rows above were wrong in registry v1 (PRIV-329) and are corrected here
without an id or version change. The values are recomputed from the
`static_assert`s in `ggml/src/ggml-common.h` at the pin (and, for `PTQ1_0`,
from master, where `QK_PTQ1_0 = 128`):

| id | name | was | now | evidence |
|---|---|---|---|---|
| 41 | Q1_0 | 16 / 4 | **128 / 18** | `QK1_0 = 128`; `sizeof(block_q1_0) == sizeof(ggml_half) + QK1_0/8` = 2 + 16 |
| 22 | IQ2_S | 256 / 74 | **256 / 82** | `sizeof(block_iq2_s) == 2 + QK_K/4 + QK_K/16` = 2 + 64 + 16 |
| 29 | IQ1_M | 256 / 44 | **256 / 56** | `sizeof(block_iq1_m) == QK_K/8 + QK_K/16 + QK_K/32` = 32 + 16 + 8 |
| 47 | PTQ1_0 | 128 / 24 | **128 / 28** | master: `2 + QK_PTQ1_0/64 + (QK_PTQ1_0 − 4·QK_PTQ1_0/64)/5` = 2 + 2 + 24 |

`tools/convert/quant_dispatch.py:BLOCK_GEOMETRY` already had the corrected
values for all four; the registry header, `src/artifact/gguf_file.cpp`
(`block_geometry`) and `tests/artifact/gguf_reader_test.cpp` carried the
wrong ones, so a GGUF import sized a `Q1_0`/`PTQ1_0` tensor 4×/1.17× too
small. A pack imported under the old geometry is corrupt by the definition
in §2 and must be re-imported. The converter's `quant_codecs.py` /
`quant_dispatch.py` quantizers are unchanged by this correction.
`ggml_blck_size` in `ggml.c` agrees (e.g. `QK1_0`, `QK_K` for the IQ types).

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

- `recipe` — one of the 39 `QUANT_OPTIONS` names at the pin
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

### 3.1 Complete `QUANT_OPTIONS` inventory (39 entries at the pin)

`tools/quantize/quantize.cpp:35–74` lists **39** entries (registry v1 said
40; `F32` and `COPY` share `LLAMA_FTYPE_ALL_F32`, so there are 38 distinct
`llama_ftype` values). Every entry is either in the format, an alias of
another entry, or explicitly out of scope — there is no fourth state.
`default` is `llama_ftype_get_default_type` (`src/llama-quant.cpp:847–886`);
`converter @ main` is the state of `tools/convert/quant_dispatch.py`
(`FTYPE_IDS` / `FTYPE_DEFAULTS` / `MOSTLY_RECIPES` / `QUANTIZERS`) and
`tools/convert/quantize_gguf.py` on `main` at this spec's writing, not of
the format. A recipe whose converter row says `DEFAULT-ONLY` is still a
valid `meta.quantization.recipe`: the format stores the *resolved* ids,
and the mixture rules in `llama_tensor_get_type_impl` are what a future
checkpoint→`.basalt` writer must transcribe.

| # | `QUANT_OPTIONS` | `llama.h` ftype | default block | mixture? | converter @ main |
|---|---|---|---|---|---|
| 1 | Q1_0 | 40 | Q1_0 (41) | no | default-only; quantizer in `quant_new` |
| 2 | Q2_0 | 41 | Q2_0 (42) | no | default-only; quantizer only in `quant_codecs.py` |
| 3 | Q4_0 | 2 | Q4_0 (2) | no | default-only; quantizer in `quant_new` |
| 4 | Q4_1 | 3 | Q4_1 (3) | no | default-only; quantizer in `quant_new` |
| 5 | MXFP4_MOE | 38 | MXFP4 (39) | no | **broken**: no `FTYPE_DEFAULTS` entry (`resolve_type` raises `KeyError`); no quantizer. OUT until fixed. |
| 6 | Q5_0 | 8 | Q5_0 (6) | no | default-only; quantizer in `quant_new` |
| 7 | Q5_1 | 9 | Q5_1 (7) | no | default-only; quantizer in `quant_new` |
| 8 | IQ2_XXS | 19 | IQ2_XXS (16) | yes | mixture; quantizer in `quant_new` |
| 9 | IQ2_XS | 20 | IQ2_XS (17) | yes | mixture; quantizer in `quant_new` |
| 10 | IQ2_S | 28 | IQ2_XS (17) | yes | mixture; quantizer `iq2_s` (default is IQ2_XS, not IQ2_S) |
| 11 | IQ2_M | 29 | IQ2_S (22) | yes | mixture; recipe only — resolves to IQ2_XS/IQ2_S/Q2_K per category |
| 12 | IQ1_S | 24 | IQ1_S (19) | yes | mixture; quantizer in `quant_new` |
| 13 | IQ1_M | 31 | IQ1_M (29) | yes | mixture; quantizer in `quant_new` |
| 14 | TQ1_0 | 36 | TQ1_0 (34) | yes | mixture; quantizer in `quant_new` |
| 15 | TQ2_0 | 37 | TQ2_0 (35) | yes | mixture; quantizer in `quant_new` |
| 16 | Q2_K | 10 | Q2_K (10) | no | default-only; quantizer in `quant_new` |
| 17 | Q2_K_S | 21 | Q2_K (10) | no | default-only; quantizer `q2_k` |
| 18 | IQ3_XXS | 23 | IQ3_XXS (18) | yes | mixture; quantizer in `quant_new` |
| 19 | IQ3_S | 26 | IQ3_S (21) | yes | mixture; quantizer in `quant_new` |
| 20 | IQ3_M | 27 | IQ3_S (21) | yes | mixture; recipe only — resolves to IQ3_S/Q4_K/Q5_K per category |
| 21 | Q3_K | 12 | Q3_K (11) | alias | alias of Q3_K_M; no `FTYPE_IDS` entry — resolve the alias first |
| 22 | IQ3_XS | 22 | IQ3_S (21) | yes | mixture; recipe only — resolves to IQ3_S/IQ3_XXS/Q3_K/Q4_K/Q5_K per category |
| 23 | Q3_K_S | 11 | Q3_K (11) | no | default-only; quantizer `q3_k` |
| 24 | Q3_K_M | 12 | Q3_K (11) | no | default-only; quantizer `q3_k` |
| 25 | Q3_K_L | 13 | Q3_K (11) | no | default-only; quantizer `q3_k` |
| 26 | IQ4_NL | 25 | IQ4_NL (20) | yes | mixture; quantizer in `quant_new` |
| 27 | IQ4_XS | 30 | IQ4_XS (23) | yes | mixture; quantizer in `quant_new` |
| 28 | Q4_K | 15 | Q4_K (12) | alias | alias of Q4_K_M; no `FTYPE_IDS` entry |
| 29 | Q4_K_S | 14 | Q4_K (12) | no | default-only; quantizer `q4_k` |
| 30 | Q4_K_M | 15 | Q4_K (12) | no | default-only; quantizer `q4_k` |
| 31 | Q5_K | 17 | Q5_K (13) | alias | alias of Q5_K_M; no `FTYPE_IDS` entry |
| 32 | Q5_K_S | 16 | Q5_K (13) | no | default-only; quantizer `q5_k_ref` |
| 33 | Q5_K_M | 17 | Q5_K (13) | no | default-only; quantizer `q5_k_ref` |
| 34 | Q6_K | 18 | Q6_K (14) | no | default-only; quantizer only in `quant_codecs.py` |
| 35 | Q8_0 | 7 | Q8_0 (8) | no | default-only; quantizer only in `quant_codecs.py` |
| 36 | F16 | 1 | F16 (1) | no | passthrough: keep the source dtype, no quantizer |
| 37 | BF16 | 32 | BF16 (30) | no | passthrough: keep the source dtype, no quantizer |
| 38 | F32 | 0 (`ALL_F32`) | F32 (0) | no | passthrough: keep the source dtype, no quantizer |
| 39 | COPY | 0 (`ALL_F32`) | F32 (0) | no | passthrough: copy tensors unchanged; no `FTYPE_IDS` entry |

Priority recipes from PRIV-316/PRIV-332 — `IQ3_XS`, `Q5_K_M`, `Q6_K`,
`Q4_K_M`, `Q4_K_S`, `Q5_K_S`, `Q3_K_S`, `Q3_K_M`, `Q3_K_L`, `Q2_K_S`,
`IQ3_M`, `IQ2_M` — are rows 22, 33, 34, 30, 29, 32, 23, 24, 25, 17, 20,
11. Note what the table says plainly: of those, only `IQ3_XS`, `IQ3_M`
and `IQ2_M` have a mixture in the converter today; the `*_K_*` rows are
default-only (every tensor gets the default block, no `use_more_bits` /
first-layer upgrades). That is a converter gap, not a format gap — the
format's `roles` map is per-role, so it can already hold the upgraded ids.

Two converter facts this spec does **not** bless (fix them in the
converter, do not copy them into the format):

- `FTYPE_IDS` in `quant_dispatch.py` is a local 0–34 numbering in
  `QUANT_OPTIONS` order, **not** the `llama.h` enum above.
  `quantize_gguf.py:108` writes it as `general.file_type`, so a GGUF
  reader expecting `llama.h` ids misreads it. The `.basalt` format
  never stores an ftype id — only the recipe *name* and resolved block
  ids — so this bug cannot leak into a pack.
- `PTQ1_0` is not a pin recipe at all: it is master-only
  (`GGML_TYPE_PTQ1_0 = 143`, `LLAMA_FTYPE_MOSTLY_PTQ1_0 = 129`).
  `quant_dispatch.py` already has its quantizer and maps it to 143;
  the format maps it to Basalt-only 47 (§1/§5). A pack with
  `recipe: "PTQ1_0"` is valid only after a pin bump (registry 2, §5).

### 3.2 Role keys

`roles` keys are Basalt names, not llama.cpp categories. The mapping is
the one `tools/migrations/basalt_v2_to_registry.py` already implements
from `meta.tensors` names, and a checkpoint→`.basalt` writer must use
the same table:

| `roles` key | llama.cpp category (`tensor_get_category`) | stored in |
|---|---|---|
| `attn_q` | `ATTENTION_Q` (`attn_q.weight`) | `dense.index` |
| `attn_k` | `ATTENTION_K` (`attn_k.weight`) | `dense.index` |
| `attn_v` | `ATTENTION_V` (`attn_v.weight`) | `dense.index` |
| `attn_output` | `ATTENTION_OUTPUT` (`attn_output.weight`) | `dense.index` |
| `ffn_gate` | `FFN_GATE` (`ffn_gate*`) | `dense.index` |
| `ffn_up` | `FFN_UP` (`ffn_up*`) | `dense.index` |
| `ffn_down` | `FFN_DOWN` (`ffn_down*`) | `dense.index` |
| `experts_gate` | `FFN_GATE` (`ffn_gate_exps*` / `ffn_gate_exp*`) | `experts.layout` |
| `experts_up` | `FFN_UP` (`ffn_up_exps*` / `ffn_up_exp*`) | `experts.layout` |
| `experts_down` | `FFN_DOWN` (`ffn_down_exps*` / `ffn_down_exp*`) | `experts.layout` |
| `token_embd` | `TOKEN_EMBD` | `gguf` / `meta.tensors` |
| `output` | `OUTPUT` | `gguf` / `meta.tensors` |
| `norm` | `OTHER` (`*_norm` tensors) | `gguf` / `meta.tensors` |

Fused `attn_qkv` / `attn_kv_b` and `OTHER` tensors have no `roles` key:
their resolved id lives only in their section index (`dense.index` /
`experts.layout` / `meta.tensors`). A writer must resolve a role's id
from the *actual* per-tensor ids it wrote (as the migration does and
must die on disagreement), never by re-deriving them from the recipe
name at load time. Norms are F16 (id 1) in the example above because
`llama_tensor_get_type_impl` leaves 1-D tensors at their source type;
a writer that quantizes a norm must say so with a different id, not
silently inherit the example.
The per-category rules (`llama_tensor_get_type_impl`) are transcribed
verbatim by the converter and pinned by its tests; this document records
their *outcome* in `roles`, not a second copy of the C++. A pack
**without** `quantization` is a pre-registry pack: it loads by the rules
in force when it was written (per-tensor ids in `meta.tensors` /
`dense.index` / `experts.layout` only), and a reader must treat it as
`registry: 0` and must not assume any recipe. Writers must always write
the field. Today only `tools/migrations/basalt_v2_to_registry.py` writes
it (from existing per-tensor ids); no checkpoint→`.basalt` path writes
it yet — see §6.3.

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

A *pin bump* (new `kQuantPin`) is a registry bump: re-verify every
`blck_size`/`type_size` in §2 against the new `ggml-common.h`, re-verify
the `QUANT_OPTIONS` inventory in §3.1 against the new `quantize.cpp`,
and advance `registry` — never reuse registry 1 for a different pin.
A geometry *correction* that changes no id and no pin (§2.1) is not a
registry bump, but packs sized with the wrong geometry must be
re-imported.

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

## 6. Verification and acceptance (PRIV-332)

This section is the acceptance gate for the spec, not a claim that the
converter/engine already pass it. `llama-quantize` built at the pin is
an *independent test oracle only* — golden bytes and cross-checks. The
deliverable is a converter that goes checkpoint (BF16/F16) → `.basalt`
directly; GGUF is an import input / secondary export, never the goal,
and no rule above assumes "Basalt reads GGUF" or a GGUF→GGUF path.

### 6.1 Golden-byte cross-check

For each recipe in §3.1, quantize the same checkpoint with
`llama-quantize` at the pin and with the Basalt converter, then compare
per tensor: block-type id, `row_size`, and the packed bytes. Byte
equality is required for the quantizers in `quant_new` (float32
accumulation, `qw` handling and recipe resolution as transcribed);
tolerances, if any, must be named per type in the test, not assumed.
Imatrix recipes (`IQ2_S`, `IQ4_XS`, `IQ4_NL` via `--quantize-imatrix`)
compare only with the same imatrix file. `--pure` compares against
`llama-quantize --pure` (no mixture). The existing
`tools/convert/test_quantize_gguf.py` / `test_quant_new.py` cover the
GGUF→GGUF requant path only; a checkpoint→`.basalt` golden test is
still owed.

### 6.2 Dequant parity vs `ggml-quants.c`

Every registry id in §2 must dequantize to the same floats as the
pin's `dequantize_row_*` in `ggml/src/ggml-quants.c` on the same
packed block (CPU reference in `include/basalt/artifact/dequant.hpp`,
CUDA in `src/kernels/cuda/dequant_blocks.cuh`). Range types (EXL3,
STQ) are checked against their own packers, not `ggml-quants.c`.
`NVFP4_PLANES` (45) has no block dequantizer; it is checked by the
`qwen38-27b` TMA path only. A type with no dequantizer on a path is
`MISSING` for that path in the PRIV-316 sense, however good its
quantizer is.

### 6.3 Known gaps at `main` (format is ready, implementation is not)

Recorded so a reader does not mistake this spec for done work:

1. No checkpoint→`.basalt` path writes `meta.quantization` and no
   checkpoint path applies a `MOSTLY_*` recipe; `--quantize` requantizes
   a single GGUF through `quantize_gguf.py` (GGUF→GGUF). Checkpoint
   converters hard-code per-architecture types.
2. `*_K_*` recipes are default-only in `quant_dispatch.resolve_type`
   (no `use_more_bits` / first-layer upgrades); `MXFP4_MOE` is broken
   (§3.1 row 5); `Q6_K`/`Q8_0`/`Q2_0` quantizers live only in
   `quant_codecs.py`, not in `quant_new`.
3. `FTYPE_IDS` is not the `llama.h` enum (§3.1); `general.file_type`
   written by `quantize_gguf.py` is therefore wrong for llama.cpp
   readers.

Closing 1–3 is converter work. It must not change any id, geometry or
`meta` field defined here.

### 6.4 Acceptance checklist

- [ ] Every one of the 39 `QUANT_OPTIONS` entries is `IN`, `ALIAS` or
      `OUT` in §3.1, with a reason for each `OUT` (`MXFP4_MOE` until
      fixed; `COPY`/`F16`/`BF16`/`F32` as passthrough, not quantizers).
- [ ] `tools/test_quant_registry.py` parses this document and asserts
      the 39 names, the §2 geometry (including the §2.1 corrections)
      and agreement with `quant_dispatch.BLOCK_GEOMETRY`.
- [ ] v2 and v3 packs without `meta.quantization` still load
      (registry 0, per-tensor ids unchanged) — existing
      `tests/core/model_file_test.cpp` + migration tests.
- [ ] A pack with `registry` above the engine's, or an unknown block
      id, is refused by name and id before any row is sized (§5).
- [ ] §6.1 and §6.2 pass for every priority recipe in §3.1.
- [ ] `PTQ1_0` / `F8_E4M3` master ids are used only after a pin bump
      (new `kQuantPin`, registry 2, re-verified `ggml-common.h`).

## 7. Out of scope

Integer types `I8`/`I16`/`I32`/`I64` and `F64` (ids 24–28) are
registry ids for raw GGUF tensors only, never quantized weights; the
removed split variants `Q4_0_4_4`/`Q4_0_4_8`/`Q4_0_8_8` (31–33),
`IQ4_NL_4_4`/`4_8`/`8_8` (36–38) and `Q4_2`/`Q4_3` (4, 5) are not
types at the pin; `EXL3`/`STQ` are Basalt formats, not llama.cpp
recipes; `MXFP4_MOE`'s MoE-only meaning is a converter concern, the
format only ever stores block id 39. No pp/tg or benchmark claim is
made by this document.
