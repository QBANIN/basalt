#!/usr/bin/env python3
"""Generate quant_tables.py verbatim from llama.cpp @ 3cf03257f219afbe7334045ff7c6a06ac68c627d.

Usage: python3 gen_quant_tables.py --pin-dir /path/to/llama.cpp --out quant_tables.py
Tables are copied, not re-derived: GGML_TABLE_BEGIN blocks from ggml/src/ggml-common.h
and the kgrid_* arrays from ggml/src/ggml-quants.c (iq2xs_init_impl / iq3xs_init_impl).
"""
import argparse, re
from pathlib import Path

B = chr(92)  # backslash, to keep the regex readable below

def extract_block(text, name):
    pat = "GGML_TABLE_BEGIN" + B + "((" + B + "w+)," + B + "s*" + name + "," + B + "s*([^)]*)" + B + ")" + B + "s*(.*?)" + B + "s*GGML_TABLE_END" + B + "(" + B + ")"
    m = re.search(pat, text, re.S)
    if not m:
        raise SystemExit(f"table {name} not found")
    vals = [int(v, 0) for v in re.findall(r"-?0x[0-9a-fA-F]+|-?\d+", m.group(3))]
    return m.group(1), m.group(2), vals

def extract_array(text, name):
    m = re.search("static const uint16_t " + re.escape(name) + r"\[[^\]]*\] = \{(.*?)\};", text, re.S)
    if not m:
        raise SystemExit(f"array {name} not found")
    return [int(v, 0) for v in re.findall(r"-?0x[0-9a-fA-F]+|-?\d+", m.group(1))]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pin-dir", required=True)
    ap.add_argument("--out", default="quant_tables.py")
    a = ap.parse_args()
    common = (Path(a.pin_dir) / "ggml/src/ggml-common.h").read_text()
    quants = (Path(a.pin_dir) / "ggml/src/ggml-quants.c").read_text()
    tables = {}
    for name in ["kmask_iq2xs", "ksigns_iq2xs", "ksigns64", "iq2xxs_grid", "iq2xs_grid",
                 "iq2s_grid", "iq3xxs_grid", "iq3s_grid", "kvalues_iq4nl", "kvalues_fp4", "iq1s_grid"]:
        tables[name] = extract_block(common, name)
    arrays = {n: extract_array(quants, n) for n in
              ["kgrid_2bit_256", "kgrid_2bit_512", "kgrid_1bit_2048", "kgrid_2bit_1024",
               "kgrid_256", "kgrid_512"]}
    out = ['"""Quantization codebooks and grids transcribed verbatim from llama.cpp',
           'at pin 3cf03257f219afbe7334045ff7c6a06ac68c627d (ggml/src/ggml-common.h,',
           'ggml/src/ggml-quants.c). Regenerate with gen_quant_tables.py; do not edit by hand."""',
           'import numpy as np', '']
    for name, (typ, size, vals) in tables.items():
        np_dtype = {"uint8_t": "np.uint8", "uint16_t": "np.uint16", "uint32_t": "np.uint32",
                    "uint64_t": "np.uint64", "int8_t": "np.int8"}[typ]
        out.append(f"{name} = np.array({vals}, dtype={np_dtype})  # {typ}[{size}]")
    out.append("")
    for name, vals in arrays.items():
        out.append(f"{name} = np.array({vals}, dtype=np.uint16)  # kgrid_* from ggml-quants.c")
    Path(a.out).write_text("\n".join(out) + "\n")
    print(f"wrote {a.out}")

if __name__ == "__main__":
    main()
