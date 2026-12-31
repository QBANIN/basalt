# Quantization coverage: Basalt vs llama.cpp

Audit only (PRIV-316, stage 1 of 6). No engine or converter code was changed.
Every cell carries a `file:line` evidence pointer; `DONE` = present in that
path, `PARTIAL` = present but incomplete, `MISSING` = no evidence found.
A raw GGML block type (e.g. `Q6_K`, 256 values / 210 bytes) is **not** the
same thing as a `MOSTLY_*` recipe (e.g. `Q6_K` the recipe, or `IQ3_XS`),
which maps tensor roles (attn / ffn / experts / embedding / head / norms)
onto several raw block types. Both levels are audited separately below.

## Reference pin

Verified 2026-12-31 against `ggml-org/llama.cpp`:

- Pin commit `3cf03257f219afbe7334045ff7c6a06ac68c627d` exists upstream
  (`git fetch --depth 1 origin <sha>` succeeds; commit date
  `2026-09-20T16:08:11+08:00`, "CUDA: enable sparse fa for qwen4 (#28770)").
- `ggml/include/ggml.h`, `ggml/src/ggml-quants.c` and
  `tools/quantize/quantize.cpp` all exist at the pin.
- **No pin update needed.** Basalt already cites this commit in
  `include/basalt/ggml/ggml.h:4`, `src/kernels/cpu/ggml/ggml_quants.c:4`,
  `src/prefill/mmq/mmq.cuh:4`, `tools/ggufq.py:7`, and ~40 other files
  (`git grep 3cf03257`).
- Canonical sources at the pin: `ggml/src/ggml-quants.c` (dequantization,
  block sizes, quantizers), `ggml/src/ggml-common.h:89,180-288,447`
  (`QK_*` sizes, block structs), `tools/quantize/quantize.cpp:34-75`
  (`QUANT_OPTIONS`), `include/llama.h:119-159` (`LLAMA_FTYPE_MOSTLY_*`),
  `src/llama-quant.cpp:470-886` (role -> raw-type mapping in
  `get_new_type`).

Important correction to the issue text: at this pin there is **no raw
`GGML_TYPE_IQ3_XS`, `GGML_TYPE_IQ3_M` or `GGML_TYPE_IQ2_M`**
(0 hits in `ggml/include/ggml.h` and `ggml/src/ggml-quants.c`; the only
trace is `QI3_XS`/`QR3_XS` in `ggml/src/ggml-common.h:154-155`).
`IQ3_XS`, `IQ3_M` and `IQ2_M` are recipes only, expanded to existing raw
blocks in `src/llama-quant.cpp` (e.g. `IQ3_XS` -> `GGML_TYPE_IQ3_S` /
`IQ3_XXS` / `IQ4_XS` / `Q4_K` / `Q5_K`, lines 543-673; `IQ2_M` ->
`IQ2_S` / `IQ3_S`, lines 499-530, 879). `PTQ1_0` likewise appears nowhere
in the pin (no enum value, no `QUANT_OPTIONS` entry).

## Matrix 1 - raw block types

Block geometry (elements / bytes) is from
`src/artifact/gguf_file.cpp:169-299` (`block_geometry`), cross-checked
against `sizeof(block_*)` in `src/kernels/cpu/ggml/ggml_quants.c:1683-1710`.
`ggml.h` = enum + `ggml_type_traits` table in
`src/kernels/cpu/ggml/ggml_quants.c:1683-1710` (dequantize / quantize
function pointers); `dequant.hpp` = scalar reference in
`include/basalt/artifact/dequant.hpp`; `CPU` = `ggml_quants.c` plus
`src/kernels/cpu/kq_*.cpp`, `iq_*.cpp`, `ggml_cpu_dots.c`;
`CUDA dequant` = `src/kernels/cuda/dequant_blocks.cuh:201-247`
(`geometry()` / `launch`, numeric type codes) plus the `iq_only` path
`src/kernels/cuda/iq_kernels.cu:162-183` (`iq_row_bytes`) and
`src/kernels/cuda/iq_mmvq.cu:67`; `MMQ` = `src/prefill/mmq/mmq.cuh:948-964`
declarations + `src/prefill/mmq/instances/mmq_*.cu`; `MMVQ` =
`src/kernels/cuda/native_mmvq.cu:681-772` (`native_mmvq_supported` /
dispatch switch); `MoE/decode` = `src/prefill/moe_iq_*.cu`,
`src/prefill/moe_iq_internal.hpp:21-27`, `src/models/qwen4exp/kernels/s_gemv.cu`
(switch on `form.code_bits`, lines 353-668); `converter` =
`tools/convert/quant_codecs.py` (only quantizers: `q2_0:12`, `q8_0:59`,
`iq4_nl:153`, `q5_k:261`, `q6_k:346`).

| Raw type (id, elems/bytes) | ggml.h enum+traits | dequant.hpp | gguf_file geometry | CPU | CUDA dequant | MMQ | MMVQ | MoE/decode | Converter |
|---|---|---|---|---|---|---|---|---|---|
| F32 (0, 1/4) | MISSING enum `include/basalt/ggml/ggml.h:24-49` | DONE `dequant.hpp:388` | DONE `gguf_file.cpp:171-174` | PARTIAL (fp16 helpers only, `ggml.h:53-54`) | MISSING | MISSING | MISSING | MISSING | PARTIAL (BF16/F32 pass-through, `convert_args.py:124`) |
| F16 (1, 1/2) | MISSING enum | DONE `dequant.hpp:391` | DONE `gguf_file.cpp:175-179` | PARTIAL | PARTIAL (`dequant_bf16.cu:13-21` F16 output only) | MISSING | MISSING | MISSING | PARTIAL (pass-through) |
| BF16 (30, 1/2) | MISSING enum | DONE `dequant.hpp:394` | DONE `gguf_file.cpp:175-179` | MISSING | MISSING | MISSING | MISSING | MISSING | PARTIAL (checkpoint source format, `convert_args.py:124`) |
| Q4_0 (2, 32/18) | MISSING enum; no traits row (`ggml_quants.c:1683-1710`) | DONE `dequant.hpp:89` | DONE `gguf_file.cpp:180-183` | MISSING (no `GGML_TYPE_Q4_0` in `ggml_cpu_dots.c` type list) | DONE `dequant_blocks.cuh:202,236` (case 2) | MISSING (no `mmq_q4_0.cu`; `mmq.cuh:948-964`) | MISSING (no case 2, `native_mmvq.cu:696-772`) | MISSING | MISSING |
| Q4_1 (3, 32/20) | MISSING enum; no traits row | MISSING | DONE `gguf_file.cpp:184-187` | MISSING | MISSING (no case 3) | MISSING | MISSING | MISSING | MISSING |
| Q5_0 (6, 32/22) | DONE `ggml_quants.c:1687` | DONE `dequant.hpp:100` | DONE `gguf_file.cpp:188-191` | DONE `ggml_quants.c:246,59`; `kq_avx2.cpp:25-26` | DONE `dequant_blocks.cuh:203,237` | DONE `mmq_q5_0.cu` | DONE `native_mmvq.cu:698` (case 6) | PARTIAL | MISSING |
| Q5_1 (7, 32/24) | DONE `ggml_quants.c:1688` | DONE `dequant.hpp:115` | DONE `gguf_file.cpp:192-195` | DONE `ggml_quants.c:272,103`; `kq_avx2.cpp:26` | DONE `dequant_blocks.cuh:204,238` | DONE `mmq_q5_1.cu` | MISSING (no case 7) | PARTIAL | MISSING |
| Q8_0 (8, 32/34) | DONE `ggml_quants.c:1689` | DONE `dequant.hpp:82` | DONE `gguf_file.cpp:196-199` | DONE `ggml_quants.c:299,148`; `kq_avx2.cpp:26` | DONE `dequant_blocks.cuh:205,239` | DONE `mmq_q8_0.cu` | DONE `native_mmvq.cu:700,764` | DONE | DONE `quant_codecs.py:59` |
| Q8_1 (9, 32/36) | PARTIAL: enum `ggml.h:28`, traits `to_float = NULL` `ggml_quants.c:1690` | MISSING | DONE `gguf_file.cpp:200-203` | PARTIAL (quantize only `ggml_quants.c:183`) | MISSING | MISSING | MISSING | MISSING | MISSING |
| Q2_K (10, 256/84) | DONE `ggml_quants.c:1691` | MISSING (no `dequantize_q2_K` in `dequant.hpp`) | DONE `gguf_file.cpp:204-207` | DONE `ggml_quants.c:610,540`; `kq_avx2.cpp:25` | PARTIAL (`iq_row_bytes` case 10, `iq_kernels.cu:173`; not in `dequant_blocks.cuh:201-247`) | DONE `mmq_q2_k.cu` | PARTIAL (via `native_mmvq_kq.cuh`, no explicit case 10 in `native_mmvq.cu:696-772`) | DONE `moe_iq_internal.hpp:21`, `moe_iq_q2k.cu` | MISSING |
| Q3_K (11, 256/110) | DONE `ggml_quants.c:1692` | DONE `dequant.hpp:243` | DONE `gguf_file.cpp:208-211` | DONE `ggml_quants.c:729,644`; `kq_avx2.cpp:25` | DONE `dequant_blocks.cuh:207,240` | DONE `mmq_q3_k.cu` | DONE `native_mmvq.cu:702,766` | PARTIAL | MISSING |
| Q4_K (12, 256/144) | DONE `ggml_quants.c:1693` | DONE `dequant.hpp:189` | DONE `gguf_file.cpp:212-215` | DONE `ggml_quants.c:853,781`; `kq_avx2.cpp:25` | DONE `dequant_blocks.cuh:208,241` | DONE `mmq_q4_k.cu` | DONE `native_mmvq.cu:703,767` | PARTIAL | MISSING |
| Q5_K (13, 256/176) | DONE `ggml_quants.c:1694` | DONE `dequant.hpp:213` | DONE `gguf_file.cpp:216-219` | DONE `ggml_quants.c:966,879`; `kq_avx2.cpp:25` | DONE `dequant_blocks.cuh:209,242` | DONE `mmq_q5_k.cu` | DONE `native_mmvq.cu:704,768` | PARTIAL | DONE `quant_codecs.py:261` |
| Q6_K (14, 256/210) | DONE `ggml_quants.c:1695` | DONE `dequant.hpp:150` | DONE `gguf_file.cpp:220-223` | DONE `ggml_quants.c:1065,995`; `kq_avx2.cpp:25` | DONE `dequant_blocks.cuh:210,243` | DONE `mmq_q6_k.cu` | DONE `native_mmvq.cu:705,769` | PARTIAL | DONE `quant_codecs.py:346` |
| Q8_K (15, 256/292) | PARTIAL: traits `to_float = NULL` `ggml_quants.c:1696` | MISSING | DONE `gguf_file.cpp:224-227` | PARTIAL (quantize only, `ggml_cpu_dots.c:1877`) | MISSING | MISSING | MISSING | MISSING | MISSING |
| IQ2_XXS (16, 256/66) | DONE `ggml_quants.c:1697` (dequant only, `from_float_ref = NULL`) | MISSING | DONE `gguf_file.cpp:228-231` | DONE `ggml_quants.c:1098`; `ggml_cpu_dots.c` | DONE `iq_kernels.cu:164` | DONE `mmq_iq2_xxs.cu` | DONE `native_mmvq.cu:710` (case 16) | DONE `moe_iq_iq2xxs.cu` | MISSING |
| IQ2_XS (17, 256/74) | DONE `ggml_quants.c:1698` (dequant only) | MISSING | DONE `gguf_file.cpp:232-235` | DONE `ggml_quants.c:1126` | DONE `iq_kernels.cu:165` | DONE `mmq_iq2_xs.cu` | DONE `native_mmvq.cu:710` (case 17) | DONE `moe_iq_iq2xs.cu` | MISSING |
| IQ2_S (22, 256/82) | DONE `ggml_quants.c:1702` (dequant only) | MISSING | DONE `gguf_file.cpp:252-255` | DONE `ggml_quants.c:1153` | DONE `iq_kernels.cu:169` | DONE `mmq_iq2_s.cu` | DONE `native_mmvq.cu:710` (case 22) | DONE `moe_iq_internal.hpp:25` | MISSING |
| IQ3_XXS (18, 256/98) | DONE `ggml_quants.c:1699` (dequant only) | MISSING | DONE `gguf_file.cpp:236-239` | DONE `ggml_quants.c:1185` | DONE `iq_kernels.cu:166` | DONE `mmq_iq3_xxs.cu` | DONE `native_mmvq.cu:710` (case 18) | DONE `moe_iq_iq3xxs.cu` | MISSING |
| IQ3_S (21, 256/110) | DONE `ggml_quants.c:1701` (dequant only) | MISSING | DONE `gguf_file.cpp:248-251` | DONE `ggml_quants.c:1217` | DONE `iq_kernels.cu:168` | DONE `mmq_iq3_s.cu` | DONE `native_mmvq.cu:710` (case 21) | DONE `moe_iq_iq3s.cu` | MISSING |
| IQ1_S (19, 256/50) | DONE `ggml_quants.c:1704` (dequant only) | MISSING | DONE `gguf_file.cpp:240-243` | DONE `ggml_quants.c:1258`; `iq1_avx2.cpp` | DONE `iq_kernels.cu:171` | DONE `mmq_iq1_s.cu` | MISSING (no case 19, `native_mmvq.cu:710`) | PARTIAL (`moe_iq_internal.hpp:22`) | MISSING |
| IQ1_M (29, 256/56) | DONE `ggml_quants.c:1705` (dequant only) | MISSING | DONE `gguf_file.cpp:260-263` | DONE `ggml_quants.c:1283`; `iq1_avx2.cpp` | DONE `iq_kernels.cu:170` | DONE `mmq_iq1_m.cu` | DONE `native_mmvq.cu:710` (case 29) | PARTIAL | MISSING |
| IQ4_NL (20, 32/18) | DONE `ggml_quants.c:1700` (dequant only) | DONE `dequant.hpp:136` | DONE `gguf_file.cpp:244-247` | DONE `ggml_quants.c:1333` | DONE `dequant_blocks.cuh:206,244`; `iq_kernels.cu:167` | DONE `mmq_iq4_nl.cu` | DONE `native_mmvq.cu:701,765` | PARTIAL | DONE `quant_codecs.py:153` |
| IQ4_XS (23, 256/136) | DONE `ggml_quants.c:1703` (dequant only) | DONE `dequant.hpp:281` | DONE `gguf_file.cpp:256-259` | DONE `ggml_quants.c:1351`; `kq_avx512.cpp` | DONE `dequant_blocks.cuh:211,245`; `iq_kernels.cu:172` | DONE `mmq_iq4_xs.cu` | DONE `native_mmvq.cu:706,770` | PARTIAL | MISSING |
| I8 (24, 1/1) | MISSING enum | MISSING | DONE `gguf_file.cpp:264-267` | MISSING | MISSING | MISSING | MISSING | MISSING | PARTIAL (`--head-i8`, `convert_args.py:71`) |
| I16 (25), I32 (26), I64 (27), F64 (28) | MISSING enum | MISSING | MISSING | MISSING | MISSING | MISSING | MISSING | MISSING | MISSING |
| TQ1_0 (34, 256/54) | MISSING enum; no traits row | MISSING | MISSING (name only `gguf_file.cpp:67-70`; `block_geometry` default `false`, line 296) | MISSING | MISSING | MISSING | MISSING | MISSING | MISSING |
| TQ2_0 (35, 256/66) | MISSING enum; no traits row | MISSING | MISSING (name only `gguf_file.cpp:67-70`) | MISSING | MISSING | MISSING | MISSING | MISSING | MISSING |
| MXFP4 (39, 32/17) | DONE `ggml_quants.c:1706` | DONE `dequant.hpp:378` | DONE `gguf_file.cpp:268-271` | DONE `ggml_quants.c:1473,1439`; `mxfp4_avx2.cpp` | DONE `iq_kernels.cu:182`; `iq_kernels.cu:411` | DONE `mmq_mxfp4.cu` | MISSING (no case 39, `native_mmvq.cu:696-772`) | PARTIAL (`moe_fp4*.cu`) | PARTIAL (not in `quant_codecs.py`; `checkpoint_experts.py:33` NVFP4 path) |
| NVFP4 (40, 64/36) | DONE `ggml_quants.c:1707` | DONE `dequant.hpp:313` | DONE `gguf_file.cpp:272-275` | DONE `ggml_quants.c:1525,1564`; `nvfp4_avx2.cpp` | DONE `iq_kernels.cu:183,621` | DONE `mmq_nvfp4.cu` | PARTIAL (planes path `native_mmvq_planes.cuh`) | PARTIAL (`moe_fp4*.cu`) | PARTIAL (`checkpoint_experts.py:33`; `--nvfp4` `convert_args.py:34`) |
| Q1_0 (41, 128/18) | MISSING enum; no traits row | MISSING | MISSING (name only `gguf_file.cpp:75-78`) | MISSING | MISSING | MISSING | MISSING | MISSING | MISSING |
| Q2_0 (42, 64/18) | DONE `ggml_quants.c:1686` | DONE `dequant.hpp:70` | DONE `gguf_file.cpp:276-279` | DONE `ggml_quants.c:226,21`; `kq_avx2.cpp:25` | DONE `dequant_blocks.cuh:213,247` | DONE `mmq_q2_0.cu` | DONE `native_mmvq.cu:707,771` | DONE (qwen4exp experts `dequant.hpp:5`) | DONE `quant_codecs.py:12` |
| F8_E4M3 (44, 1/1) | MISSING (Basalt-only id; llama pin has no `GGML_TYPE_F8_E4M3`) | MISSING | DONE `gguf_file.cpp:79-82,280-283` | MISSING | MISSING | MISSING | MISSING | MISSING | PARTIAL (`quant_codecs.py:117-130` table) |
| MXFP8 (46, 128/132) | DONE `ggml_quants.c:1708` (Basalt-only id, not in llama pin) | DONE `dequant.hpp:369` | DONE `gguf_file.cpp:83-84,288-291` | DONE `ggml_quants.c:1612,1643` | MISSING | MISSING | MISSING | PARTIAL | PARTIAL (`--experts-mxfp8` `convert_args.py:30`) |
| PTQ1_0 | No enum value in the pin (0 hits, `ggml/include/ggml.h:389-434`) | MISSING | MISSING | MISSING | MISSING | MISSING | MISSING | MISSING | MISSING |

Engine-wide gaps (all raw types):

- `ggml_quantize_chunk` supports only legacy + K formats
  (`include/basalt/ggml/ggml.h:76-79`); every i-quant traits row has
  `from_float_ref = NULL` (`ggml_quants.c:1697-1705`). The engine can
  read i-quants but cannot quantize to them.
- No `imatrix` support anywhere in the converter: 0 hits for
  `imatrix` in `tools/convert/convert_args.py`, and no quantizer in
  `tools/convert/quant_codecs.py` takes an importance matrix.
- `src/program/model_registry.cpp` is labelling only (type-name ->
  display label, lines 28-165); it selects no kernel per type.
- `src/artifact/dequant.cpp` (`basalt-dequant` check CLI) exercises only
  types 42, 6, 20, 14, 12, 13, 11, 23 (lines 34, 75-77).

## Matrix 2 - `MOSTLY_*` recipes (`QUANT_OPTIONS`)

Source: `tools/quantize/quantize.cpp:34-75` at the pin. A recipe is
`DONE` only if a `--quantize <name>` flag maps tensor roles to raw types
as in `src/llama-quant.cpp:470-886`. **No such flag exists**:
`grep -n 'quantize|imatrix' tools/convert/convert_args.py` returns only
`--requant-dense-q6k` (line 97), `--experts-q5k` (35),
`--dense-q6k` (36), `--dense-q8-0` (102), `--ple-q` (93). Therefore
every recipe below is at best `PARTIAL` (raw-block coverage exists,
recipe mapping does not). Raw-block gaps are from Matrix 1.

| Recipe (`QUANT_OPTIONS` line) | Converter (flag + role map) | Raw blocks needed (llama-quant.cpp) | Priority |
|---|---|---|---|
| Q1_0 (35) | MISSING | Q1_0: MISSING everywhere | low |
| Q2_0 (36) | PARTIAL: codec `quant_codecs.py:12`, hard-coded experts `model_sections.py:526-527` | Q2_0 DONE | low |
| Q4_0 (37) | MISSING | Q4_0: PARTIAL (no MMQ/MMVQ/converter) | low |
| Q4_1 (38) | MISSING | Q4_1: MISSING except geometry | low |
| MXFP4_MOE (39) | PARTIAL: `--nvfp4`/`--mlp-nvfp4` `convert_args.py:34,131` | MXFP4 PARTIAL | low |
| Q5_0 (40) | MISSING | Q5_0 DONE except converter | low |
| Q5_1 (41) | MISSING | Q5_1 PARTIAL (no MMVQ/converter) | low |
| IQ2_XXS (42) | MISSING | IQ2_XXS DONE except converter | medium |
| IQ2_XS (43) | MISSING | IQ2_XS DONE except converter | medium |
| IQ2_S (44) | MISSING | IQ2_S DONE except converter | medium |
| IQ2_M (45) | MISSING | IQ2_S + IQ3_S + Q2_K (llama-quant.cpp:499-530) | **high** |
| IQ1_S (46) | MISSING | IQ1_S PARTIAL (no MMVQ/converter) | low |
| IQ1_M (47) | MISSING | IQ1_M DONE except converter | low |
| TQ1_0 (48) | MISSING | TQ1_0 MISSING everywhere | low |
| TQ2_0 (49) | MISSING | TQ2_0 MISSING everywhere | low |
| Q2_K (50) | MISSING | Q2_K PARTIAL (no converter; no `dequant.hpp` scalar) | medium |
| Q2_K_S (51) | MISSING | Q2_K + IQ2_S/IQ3_S/Q3_K mix (llama-quant.cpp:499-556) | **high** |
| IQ3_XXS (52) | MISSING | IQ3_XXS DONE except converter | medium |
| IQ3_S (53) | MISSING | IQ3_S DONE except converter | medium |
| IQ3_M (54) | MISSING | IQ3_S + IQ4_XS + Q4_K + Q5_K + Q6_K (llama-quant.cpp:546-660) | **high** |
| Q3_K (55, alias Q3_K_M) | MISSING | as Q3_K_M | **high** |
| IQ3_XS (56) | MISSING | IQ3_S + IQ3_XXS + IQ4_XS + Q4_K + Q5_K (llama-quant.cpp:543-673) | **high** |
| Q3_K_S (57) | MISSING | Q3_K + Q2_K (llama-quant.cpp:638-660) | **high** |
| Q3_K_M (58) | MISSING | Q3_K + Q4_K + Q5_K + Q6_K (llama-quant.cpp:656-660) | **high** |
| Q3_K_L (59) | MISSING | Q3_K + Q4_K + Q5_K + Q6_K (llama-quant.cpp:656-660) | **high** |
| IQ4_NL (60) | PARTIAL: codec `quant_codecs.py:153`; `--ple-q iq4_nl` `convert_args.py:93` | IQ4_NL DONE | low |
| IQ4_XS (61) | MISSING | IQ4_XS DONE except converter | medium |
| Q4_K (62, alias Q4_K_M) | MISSING | as Q4_K_M | **high** |
| Q4_K_S (63) | MISSING | Q4_K + Q5_K (llama-quant.cpp:623-649) | **high** |
| Q4_K_M (64) | MISSING | Q4_K + Q5_K + Q6_K (llama-quant.cpp:623-649) | **high** |
| Q5_K (65, alias Q5_K_M) | MISSING | as Q5_K_M | **high** |
| Q5_K_S (66) | MISSING | Q5_K + Q6_K (llama-quant.cpp:623-649) | **high** |
| Q5_K_M (67) | PARTIAL: codec `quant_codecs.py:261` only; no flag / role map | Q5_K + Q6_K (llama-quant.cpp:623, 660) | **high** |
| Q6_K (68) | PARTIAL: codec `quant_codecs.py:346`; `--dense-q6k` / `--experts-q5k` `convert_args.py:35-36` | Q6_K DONE | **high** |
| Q8_0 (69) | PARTIAL: codec `quant_codecs.py:59`; `--dense-q8-0` `convert_args.py:102` | Q8_0 DONE | low |
| F16 (70) | PARTIAL: pass-through (`convert_args.py:124`) | F16 PARTIAL | low |
| BF16 (71) | PARTIAL: pass-through (checkpoint source) | BF16 PARTIAL | low |
| F32 (72) | PARTIAL: pass-through | F32 PARTIAL | low |
| COPY (74) | MISSING | (no quantize; copy only) | low |

## Priority MISSING (stages 2-3 must implement exactly these)

Engine (stage 3): raw `Q4_1` dequant/CPU/CUDA; `Q8_K` dequant (CPU
`to_float`, CUDA, MMQ, MMVQ); `IQ1_S` MMVQ; `Q5_1` MMVQ; `MXFP4` MMVQ;
scalar `dequant.hpp` for `Q2_K`, `IQ2_*`, `IQ3_*`, `IQ1_*`; `Q1_0` and
`TQ1_0`/`TQ2_0` everywhere (enum, traits, geometry, dequant, CPU, CUDA,
MMQ, MMVQ); all i-quant `from_float_ref` quantizers; `ggml_quantize_chunk`
for i-quants. Converter (stage 2): quantizers for `Q2_K`, `Q3_K`,
`Q4_K`, `Q5_K` (raw `Q5_K`/`Q6_K` codecs exist), all i-quants, `TQ*`,
legacy `Q1_0/Q2_0/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0`; a `--quantize <recipe>`
flag implementing the role map of `src/llama-quant.cpp` at the pin
(priority recipes: `IQ3_XS`, `IQ3_M`, `IQ2_M`, `Q2_K_S`, `Q3_K_S/M/L`,
`Q4_K_S/M`, `Q5_K_S/M`, `Q6_K`); imatrix support.

## Out of scope (per PRIV-315)

`I16`/`I32`/`I64`/`F64` (integer/float64 raw types: no geometry, no
kernel), `PTQ1_0` (not present in the pin at all), `F8_E4M3`/`MXFP8`
(Basalt-only ids 44/46, already covered), EXL3/STQ/NVFP4_PLANES
(Basalt-only formats). New models, UI / `serve/` changes and formats
outside llama.cpp are out of scope per PRIV-315.
