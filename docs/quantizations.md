# Quantization coverage audit: Basalt vs llama.cpp

Audit for PRIV-316 (stage 1 of 6). Documentation only: no engine or
converter code changed in this stage. Stages 2 (converter) and 3 (engine)
implement exactly the `MISSING` rows below.

## Legend

- **DONE** — present and dispatched on that path (evidence `file:line`).
- **PARTIAL** — codec / enum / name exists, but no dispatch, no call site,
  or no role mapping on that path.
- **MISSING** — no evidence on that path.

Two different levels, kept separate throughout (as in
`tools/quantize/quantize.cpp` of llama.cpp):

1. **Raw block types** (`GGML_TYPE_*` in `ggml/include/ggml.h`): one
   self-contained block layout (block size, byte size, dequantizer).
2. **`MOSTLY_*` recipes** (`QUANT_OPTIONS` in
   `tools/quantize/quantize.cpp`): a named recipe mapping tensor *roles*
   (attn / ffn / MoE experts / embedding / head / norms) to raw block
   types. A recipe is not a block type.

Important correction: **`IQ3_XS`, `IQ2_M` and `IQ3_M` are recipes, not raw
block types.** Neither the pinned commit nor current master defines
`GGML_TYPE_IQ3_XS` / `GGML_TYPE_IQ2_M` / `GGML_TYPE_IQ3_M` in
`ggml/include/ggml.h`; the recipes resolve to mixtures of `IQ3_XXS`,
`IQ3_S`, `IQ2_XS`, `IQ2_S`, `Q3_K`, `Q4_K`, `Q5_K` etc. via
the role→block mapping in `src/llama-quant.cpp` (pin, e.g. lines 499–513), not in `tools/quantize/quantize.cpp` (pin lines 34–74 are only the `QUANT_OPTIONS` table).

## 1. Reference pin

Pinned commit (used everywhere in this repo):

```
3cf03257f219afbe7334045ff7c6a06ac68c627d
```

Evidence: `include/basalt/ggml/ggml.h:4`,
`include/basalt/ggml/ggml_common.h:3`, `include/basalt/artifact/dequant.hpp:69`,
`src/prefill/mmq/mmq.cuh:4`, `src/kernels/cpu/ggml/ggml_quants.c:4`,
`tools/ggufq.py:7`, `THIRD_PARTY_LICENSES:85`.

**Verdict: the pin is still a valid reference and is kept.** The commit
exists in `ggml-org/llama.cpp`; its `ggml/src/ggml-quants.c` and
`tools/quantize/quantize.cpp` are exactly what Basalt transcribes
(enum values, block sizes, `QUANT_OPTIONS`).

**Drift vs current master** (verified 2026-12-31, master
`4a1463166047b40dcb533ef91d66d15a485e9f75`): master adds raw types
`GGML_TYPE_F8_E4M3 = 43` and `GGML_TYPE_PTQ1_0 = 143`
(`GGML_TYPE_COUNT = 144`), neither of which exists at the pin. Basalt
itself has drifted from the pin in the other direction: it defines
`GGML_TYPE_MXFP8 = 46` and `GGML_TYPE_COUNT = 47`
(`include/basalt/ggml/ggml.h:47-48`) — `MXFP8` is in neither the pin nor
master — and names `F8_E4M3` as id 44 in `src/artifact/gguf_file.cpp:79`
(not 43 as in master). Updating the pin everywhere is therefore *not*
done in this stage: the transcribed dequantizers/quantizers are correct
against the pin, and a pin bump is a stage-2/3 decision that must be
paired with re-verifying `ggml-quants.c` against master. Stage 2/3 must
re-check this section before adding `F8_E4M3` / `PTQ1_0`.

Pin `QUANT_OPTIONS` (`tools/quantize/quantize.cpp:35-74`, 39 entries):
`Q1_0, Q2_0, Q4_0, Q4_1, MXFP4_MOE, Q5_0, Q5_1, IQ2_XXS, IQ2_XS, IQ2_S,
IQ2_M, IQ1_S, IQ1_M, TQ1_0, TQ2_0, Q2_K, Q2_K_S, IQ3_XXS, IQ3_S, IQ3_M,
Q3_K (alias), IQ3_XS, Q3_K_S, Q3_K_M, Q3_K_L, IQ4_NL, IQ4_XS, Q4_K (alias),
Q4_K_S, Q4_K_M, Q5_K (alias), Q5_K_S, Q5_K_M, Q6_K, Q8_0, F16, BF16, F32,
COPY`. (`PTQ1_0` is a master-only recipe.)

## 2. Matrix A — raw block types

Paths: **enum** `include/basalt/ggml/ggml.h:25-48`;
**traits** `ggml_blck_size` / `ggml_type_size` / `ggml_row_size` /
`ggml_quantize_chunk` via the traits table
`src/kernels/cpu/ggml/ggml_quants.c:1683-1708` (declaration
`include/basalt/ggml/ggml.h:56-59` (declarations), `:78` (`ggml_quantize_chunk`));
**dequant.hpp** `include/basalt/artifact/dequant.hpp`;
**gguf** `src/artifact/gguf_file.cpp` (`ggml_type_name` at line 15,
FP4/F8/MXFP8 geometry at lines 268-288);
**CPU** `src/kernels/cpu/{kq_avx2.cpp:25-26,kq_avx512.cpp:105-377,
iq_avx2.cpp:168,iq1_avx2.cpp:25,q2_avx2.cpp,mxfp4_avx2.cpp,nvfp4_avx2.cpp}`;
**CUDA dequant** `src/kernels/cuda/dequant_blocks.cuh:201-216,235-248,254`
(launch wrapper `src/kernels/cuda/dequant_bf16.cu:8-16`);
**MMQ** one instantiation per type in `src/prefill/mmq/instances/` (20 files; primary evidence) — `src/prefill/mmq/mmq.cuh:60-85` is only the `mmq_get_q8_1_ds_layout` switch, not the dispatch;
**native mmvq** `src/kernels/cuda/native_mmvq.cu:682-686`;
**decode/MoE/registry** `src/kernels/cuda/bf16_gemv.cu` (no `GGML_TYPE_*` —
BF16 only), `src/models/qwen4exp/kernels/dense_tc*.cuh` +
`moe_fused_iq_common.cuh:44-47`, CPU MoE `src/kernels/cpu/native_expert.cpp:83-92`,
registry `src/program/model_registry.cpp:53-170` (quant *labels* only, no
type dispatch). Note: `dequant_bf16_supported()` (`dequant_bf16.cu:8-11`) checks only `geometry()`, so all IQ types report `unsupported` through that probe even where the `iq_only` kernel path works — the CUDA-dequant column above means the `dequant_f16`/`iq_only` path, not this probe.

| Raw type | enum | traits | dequant.hpp | gguf | CPU | CUDA dequant | MMQ | native mmvq |
|---|---|---|---|---|---|---|---|---|
| F32 | MISSING | MISSING | DONE `dequant.hpp:388` | DONE `:16` | MISSING | MISSING | MISSING | MISSING |
| F16 | MISSING | MISSING | DONE `:391` | DONE `:18` | MISSING | MISSING | MISSING | MISSING |
| BF16 | MISSING | MISSING | DONE `:394` | DONE `:66` | MISSING | DONE `dequant_blocks.cuh:211` (id 30) | MISSING | DONE `native_mmvq.cu:685` (id 30) |
| Q4_0 | MISSING | MISSING | DONE `:89` | DONE `:22` | MISSING | DONE `:203` (id 2) | MISSING | DONE `:682` (id 2) |
| Q4_1 | MISSING | MISSING | MISSING | DONE `:24` | MISSING | MISSING | MISSING | MISSING |
| Q5_0 | DONE `:25` | DONE `:1687` | DONE `:100` | DONE `:30` | DONE `kq_avx2.cpp:26` | DONE `:205` (id 6) | DONE `mmq.cuh:64` | DONE `:682` (id 6) |
| Q5_1 | DONE `:26` | DONE `:1688` | DONE `:116` | DONE `:32` | DONE `kq_avx2.cpp:26` | DONE `:206` (id 7) | DONE `mmq.cuh:68` | DONE `:682` (id 7) |
| Q8_0 | DONE `:27` | DONE `:1689` | DONE `:82` | DONE `:34` | DONE `kq_avx2.cpp:26` | DONE `:207` (id 8) | DONE `mmq.cuh:62` | DONE `:682` (id 8) |
| Q8_1 | DONE `:28` | PARTIAL `:1690` (`to_float` NULL) | MISSING | DONE `:36` | MISSING | MISSING | MISSING | MISSING |
| Q2_K | DONE `:29` | DONE `:1691` | MISSING | DONE `:38` | DONE `kq_avx2.cpp:25` | MISSING | DONE `mmq.cuh:66` | MISSING |
| Q3_K | DONE `:30` | DONE `:1692` | DONE `:243` | DONE `:40` | DONE `kq_avx2.cpp:25` | DONE `:209` (id 11) | DONE `mmq.cuh:73` | DONE `:682` (id 11) |
| Q4_K | DONE `:31` | DONE `:1693` | DONE `:189` | DONE `:42` | DONE `kq_avx2.cpp:25` | DONE `:210` (id 12) | DONE `mmq.cuh:69` | DONE `:683` (id 12) |
| Q5_K | DONE `:32` | DONE `:1694` | DONE `:213` | DONE `:44` | DONE `kq_avx2.cpp:25` | DONE `:211` (id 13) | DONE `mmq.cuh:70` | DONE `:683` (id 13) |
| Q6_K | DONE `:33` | DONE `:1695` | DONE `:150` | DONE `:46` | DONE `kq_avx2.cpp:25` | DONE `:212` (id 14) | DONE `mmq.cuh:74` | DONE `:683` (id 14) |
| Q8_K | DONE `:34` | PARTIAL `:1696` (`to_float` NULL) | MISSING | DONE `:48` | MISSING | MISSING | MISSING | MISSING |
| IQ2_XXS | DONE `:35` | PARTIAL `:1697` (`from_float` NULL) | MISSING | DONE `:50` | DONE `iq_avx2.cpp:168` (16) | DONE `:254` (16) | DONE `mmq.cuh:76` | DONE `:684` (16) |
| IQ2_XS | DONE `:36` | PARTIAL `:1698` | MISSING | DONE `:52` | DONE `iq_avx2.cpp:168` (17) | DONE `:254` (17) | DONE `mmq.cuh:77` | DONE `:684` (17) |
| IQ3_XXS | DONE `:37` | PARTIAL `:1699` | MISSING | DONE `:54` | DONE `iq_avx2.cpp:168` (18) | DONE `:254` (18) | DONE `mmq.cuh:79` | DONE `:684` (18) |
| IQ1_S | DONE `:38` | PARTIAL `:1704` | MISSING | DONE `:56` | DONE `iq1_avx2.cpp:25` | MISSING (kernel `iq_kernels_dequant.cuh:376` exists, but `iq_only()` `dequant_blocks.cuh:255` is `{16,17,18,21,22,29}` — no 19; `dequant_f16` falls to `launch<H16>` → `geometry(19)` → `default` → `std::exit(1)`) | DONE `mmq.cuh:71` | MISSING (19) |
| IQ4_NL | DONE `:39` | PARTIAL `:1700` | DONE `:136` | DONE `:58` | PARTIAL (rows exist `iq_avx2_rows.inc:714`, but `iq256_supported` `iq_avx2.cpp:168` excludes 20) | DONE `:213` (id 20) | DONE `mmq.cuh:83` | DONE `:683` (20) |
| IQ3_S | DONE `:40` | PARTIAL `:1701` | MISSING | DONE `:60` | DONE `iq_avx2.cpp:168` (21) | DONE `:254` (21) | DONE `mmq.cuh:80` | DONE `:684` (21) |
| IQ2_S | DONE `:41` | PARTIAL `:1702` | MISSING | DONE `:62` | DONE `iq_avx2.cpp:168` (22) | DONE `:254` (22) | DONE `mmq.cuh:78` | DONE `:684` (22) |
| IQ4_XS | DONE `:42` | PARTIAL `:1703` | DONE `:281` | DONE `:64` | DONE `kq_avx512.cpp:193,377` | DONE `:214` (id 23) | DONE `mmq.cuh:82` | DONE `:683` (id 23) |
| IQ1_M | DONE `:43` | PARTIAL `:1705` | MISSING | DONE `:68` | DONE `iq1_avx2.cpp:25` | DONE `:254` (29) | DONE `mmq.cuh:75` | DONE `:684` (29) |
| TQ1_0 | MISSING | MISSING | MISSING | DONE `:70` (name only) | MISSING | MISSING | MISSING | MISSING |
| TQ2_0 | MISSING | MISSING | MISSING | DONE `:72` (name only) | MISSING | MISSING | MISSING | MISSING |
| Q1_0 | MISSING | MISSING | MISSING | DONE `:76` (name only) | MISSING | MISSING | MISSING | MISSING |
| Q2_0 | DONE `:46` | DONE `:1686` | DONE `:70` | DONE `:78` | DONE `q2_avx2.cpp` | DONE `:215` (id 42) | DONE `mmq.cuh:60` | DONE `:684` (42) |
| MXFP4 | DONE `:44` | DONE `:1706` | DONE `:378` | DONE `:74` | DONE `mxfp4_avx2.cpp` | MISSING | DONE `mmq.cuh:84` | MISSING |
| NVFP4 | DONE `:45` | DONE `:1707` | DONE `:313` | DONE `:76` | DONE `nvfp4_avx2.cpp` | MISSING | DONE `mmq.cuh:85` | MISSING |
| MXFP8 (Basalt-only id 46) | DONE `:47` | DONE `:1708` | DONE `:369` | DONE `:83` | DONE `native_expert.cpp:489-491` (`mx8_gu_rows`) | MISSING | MISSING | DONE `native_mmvq.cu:685` (46) |
| F8_E4M3 (Basalt id 44; master id 43) | MISSING | MISSING | MISSING | DONE `:79` (name only) | MISSING | MISSING | MISSING | MISSING |
| PTQ1_0 (master-only id 143) | MISSING | MISSING | MISSING | MISSING | MISSING | MISSING | MISSING | MISSING |
| IQ3_XS / IQ2_M / IQ3_M | n/a — recipes, not block types (see §1) | | | | | | | | |

Decode / MoE / registry notes (not per-type dispatched in most places):
`bf16_gemv.cu` is BF16-only. Qwen4Exp `dense_tc*` / `dense_sk*` use Q8_0
(`dense_sk_q8.cu`, `draft_kv.cpp:42`) and NVFP4 (`prefill/experts.hpp:102`);
MoE IQ dispatch is `moe_fused_iq_common.cuh:44-47` (IQ2_XXS/XS/S, IQ3_XXS/S,
IQ4_XS, IQ4_NL, Q2_0, Q4_K, Q8_0). CPU MoE `native_expert.cpp:83-92`
covers Q2_K/Q3_K/Q4_K/Q5_K/Q6_K, Q5_0/Q8_0/Q5_1, plus MXFP8
(`native_expert.cpp:490`). `model_registry.cpp` has no block-type dispatch
at all — it only labels a pack's quant from tensor type *names*
(`:113-125,164-172`).

## 3. Matrix B — `MOSTLY_*` recipes in the converter

Converter evidence: codecs `tools/convert/quant_codecs.py:12` (`q2_0`),
`:59` (`q8_0`), `:153` (`iq4_nl`), `:261` (`q5_k`), `:346` (`q6_k`);
call sites `tools/convert/checkpoint_tensors.py:669` and
`tools/convert/exl3_checkpoint.py:514` (Q6_K else Q8_0),
`tools/convert/checkpoint_draft.py:151` (IQ4_NL else Q8_0),
`tools/convert/checkpoint_draft.py:322` (Q2_0),
`tools/convert/model_sections.py:851,869` (Q6_K);
CLI `tools/convert/convert_args.py:97-101` (only `--requant-dense-q6k`,
no `--quantize`); imatrix: **absent** — no `imatrix` in any
`tools/convert/*.py` except the metadata prefix
`tools/convert/model_sections.py:93`. Tensor-role mapping: none — the
converter hard-codes per-checkpoint choices, it does not implement
`get_best_row_type()`.

| Recipe (pin `quantize.cpp`) | Converter | Note |
|---|---|---|
| Q6_K `:68` | PARTIAL | codec + call sites, but no role mapping / no `--quantize` |
| Q8_0 `:69` | PARTIAL | codec + fallback everywhere |
| Q2_0 `:36` | PARTIAL | codec + `checkpoint_draft.py:322` and `model_sections.py:526-527` |
| IQ4_NL `:60` | PARTIAL | codec + `checkpoint_draft.py:151` and `model_sections.py:655,678` |
| Q5_K `:65` | PARTIAL | codec (`quant_codecs.py:261`) with call site `hy4flash_bf16.py:42,154-155` (`KQUANTS`, Hy4.1 experts only; no role mapping / no `--quantize`) |
| MXFP4_MOE `:39` | PARTIAL | NVFP4/MXFP4 checkpoint decode (`checkpoint.py:8-15`, NVFP4 path), no recipe name / no `--quantize` |
| F16 `:70` | MISSING | no F16 quantizer |
| BF16 `:71` | PARTIAL | BF16 kept as-is (`checkpoint.py:11-15`), no recipe |
| F32 `:72` / COPY `:74` | PARTIAL | F32 norms / BF16 kept as-is (`checkpoint.py:10-11`), but no `--quantize` flag and no recipe |
| Q1_0 `:35`, Q4_0 `:37`, Q4_1 `:38`, Q5_0 `:40`, Q5_1 `:41` | MISSING | no codec |
| IQ2_XXS `:42`, IQ2_XS `:43`, IQ2_S `:44`, IQ2_M `:45` | MISSING | no codec |
| IQ1_S `:46`, IQ1_M `:47` | MISSING | no codec |
| TQ1_0 `:48`, TQ2_0 `:49` | MISSING | no codec |
| Q2_K `:50`, Q2_K_S `:51` | MISSING | no codec |
| IQ3_XXS `:52`, IQ3_S `:53`, IQ3_M `:54`, IQ3_XS `:56` | MISSING | no codec |
| Q3_K_S `:57`, Q3_K_M `:58`, Q3_K_L `:59` (Q3_K `:55` alias) | MISSING | no codec |
| IQ4_XS `:61` | MISSING | no codec |
| Q4_K_S `:63`, Q4_K_M `:64` (Q4_K `:62` alias) | MISSING | no codec |
| Q5_K_S `:66`, Q5_K_M `:67` | MISSING | codec `q5_k` only, no recipe |
| PTQ1_0 (master only) | MISSING | not in pin |

## 4. Priority `MISSING` (for stages 2–3)

Converter recipes (stage 2): **IQ3_XS, Q5_K_M, Q6_K** (as a recipe),
**Q4_K_M, Q4_K_S, Q5_K_S, Q3_K_S, Q3_K_M, Q3_K_L, Q2_K_S, IQ3_M, IQ2_M**,
plus a `--quantize <recipe>` flag with tensor-role mapping and imatrix
support. Engine raw types (stage 3): **Q4_1, Q8_1, Q8_K, Q2_K** (CUDA
dequant + native mmvq), **IQ2_XXS/XS/S, IQ3_XXS/S, IQ1_S/M** (dequant.hpp), **IQ1_S** (CUDA dequant: add 19 to `iq_only()`),
**Q4_0** (MMQ), **Q8_K** (MMQ + CUDA), **Q1_0, TQ1_0, TQ2_0** (all paths),
**MXFP4, NVFP4** (CUDA dequant), **MXFP8** (MMQ), **F8_E4M3, PTQ1_0**
(master only — re-pin first).

## 5. Explicitly out of scope

Integer types `I8/I16/I32/I64`, `F64`, and removed `Q4_2/Q4_3`
(`ggml/include/ggml.h` at pin, commented out); `EXL3` / `STQ` formats
(`src/kernels/cpu/exl3_*.cpp`, `tools/convert/exl3*.py`) which are not
llama.cpp GGML types; `Q4_0_4_4`/`Q4_0_4_8`/`Q4_0_8_8` split variants.
