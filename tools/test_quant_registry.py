"""PRIV-329/332: the canonical block-type registry in model_format.hpp matches
docs/format-quantizations.md, ids do not collide, and an older engine's
rejection contract holds.  No GPU, no build: parses the header table.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HEADER = (ROOT / "include/basalt/core/model_format.hpp").read_text()
DOC = (ROOT / "docs/format-quantizations.md").read_text()
CHANGELOG = (ROOT / "docs/basalt-file-changelog.md").read_text()

# id -> (name, blck_size, type_size), from ggml_common.h at pin 3cf03257
# (static_asserts there); 44/45/46 shipped Basalt ids, 47 from master.
EXPECTED = {
    0: ("f32", 1, 4), 1: ("f16", 1, 2), 2: ("q4_0", 32, 18),
    3: ("q4_1", 32, 20), 6: ("q5_0", 32, 22), 7: ("q5_1", 32, 24),
    8: ("q8_0", 32, 34), 9: ("q8_1", 32, 36), 10: ("q2_k", 256, 84),
    11: ("q3_k", 256, 110), 12: ("q4_k", 256, 144), 13: ("q5_k", 256, 176),
    14: ("q6_k", 256, 210), 15: ("q8_k", 256, 292), 16: ("iq2_xxs", 256, 66),
    17: ("iq2_xs", 256, 74), 18: ("iq3_xxs", 256, 98), 19: ("iq1_s", 256, 50),
    20: ("iq4_nl", 32, 18), 21: ("iq3_s", 256, 110), 22: ("iq2_s", 256, 82),
    23: ("iq4_xs", 256, 136), 24: ("i8", 1, 1), 25: ("i16", 1, 2),
    26: ("i32", 1, 4), 27: ("i64", 1, 8), 28: ("f64", 1, 8),
    29: ("iq1_m", 256, 56), 30: ("bf16", 1, 2), 34: ("tq1_0", 256, 54),
    35: ("tq2_0", 256, 66), 39: ("mxfp4", 32, 17), 40: ("nvfp4", 64, 36),
    41: ("q1_0", 128, 18), 42: ("q2_0", 64, 18), 44: ("f8_e4m3", 32, 32),
    45: ("nvfp4_planes", 0, 0), 46: ("mxfp8", 128, 132), 47: ("ptq1_0", 128, 28),
}

def parse_registry():
    table = HEADER[HEADER.index("kBlockTypeRegistry"):HEADER.index("};", HEADER.index("kBlockTypeRegistry"))]
    out = {}
    for m in re.finditer(r"\{(\d+),\s*\"(\w+)\",\s*(\d+),\s*(\d+)\}", table):
        out[int(m.group(1))] = (m.group(2), int(m.group(3)), int(m.group(4)))
    return out

def test_registry_matches_pin_geometry():
    assert parse_registry() == EXPECTED

def test_ids_unique_and_collision_rules():
    ids = list(parse_registry())
    assert len(ids) == len(set(ids)), "duplicate block type id"
    assert all(i < 43 or i >= 44 for i in ids), "id 43 must stay reserved"
    assert 43 not in ids and 47 in ids  # PTQ1_0, not master 143
    assert all(i < 43 or i >= 44 for i in ids)

def test_ranges_do_not_overlap_fixed_ids():
    for lo, hi in [(162, 176), (181, 188), (192, 227)]:
        assert not (set(range(lo, hi + 1)) & set(parse_registry()))

def test_doc_agrees_with_header():
    for i, (name, blck, size) in EXPECTED.items():
        if size:  # NVFP4_PLANES has no block geometry
            assert re.search(rf"\| {i} \| [A-Z0-9_]+ \| {blck} \| {size} \|", DOC), i
    assert "kQuantRegistryVersion = 1" in HEADER
    assert "3cf03257f219afbe7334045ff7c6a06ac68c627d" in HEADER
    assert '"quantization"' in DOC and '"registry": 1' in DOC
    assert "no v4" in DOC.lower() and "Quantization registry v1, no version change" in CHANGELOG

def test_old_engine_rejection_contract():
    # A reader built before type 47 / registry 1 refuses it by name and id.
    assert "unknown block type 47 (ptq1_0)" in DOC
    assert "quantization.registry 2 > supported 1" in DOC


# PRIV-332: the §3.1 inventory is complete and agrees with the converter.
import ast

QUANT_OPTIONS = [
    "Q1_0", "Q2_0", "Q4_0", "Q4_1", "MXFP4_MOE", "Q5_0", "Q5_1",
    "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M", "IQ1_S", "IQ1_M", "TQ1_0",
    "TQ2_0", "Q2_K", "Q2_K_S", "IQ3_XXS", "IQ3_S", "IQ3_M", "Q3_K",
    "IQ3_XS", "Q3_K_S", "Q3_K_M", "Q3_K_L", "IQ4_NL", "IQ4_XS", "Q4_K",
    "Q4_K_S", "Q4_K_M", "Q5_K", "Q5_K_S", "Q5_K_M", "Q6_K", "Q8_0",
    "F16", "BF16", "F32", "COPY",
]
ALIASES = {"Q3_K": "Q3_K_M", "Q4_K": "Q4_K_M", "Q5_K": "Q5_K_M"}
MIXTURE = {"IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M",
           "IQ3_XXS", "IQ3_S", "IQ3_M", "IQ3_XS", "IQ4_NL", "IQ4_XS",
           "TQ1_0", "TQ2_0"}


def _converter_tables():
    tree = ast.parse((ROOT / "tools/convert/quant_dispatch.py").read_text())
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") in (
                "FTYPE_IDS", "FTYPE_DEFAULTS", "MOSTLY_RECIPES", "BLOCK_GEOMETRY", "TYPE_IDS"):
            out[node.targets[0].id] = ast.literal_eval(node.value)
    return out


def test_quant_options_inventory_is_complete():
    assert len(QUANT_OPTIONS) == 39 and len(set(QUANT_OPTIONS)) == 39
    section = DOC[DOC.index("### 3.1"):DOC.index("### 3.2")]
    for name in QUANT_OPTIONS:
        assert re.search(rf"\| \d+ \| {name} \|", section), name
    for alias, target in ALIASES.items():
        assert f"alias of {target}" in section
    assert "MXFP4_MOE" in section and "no `FTYPE_DEFAULTS` entry" in section


def test_inventory_agrees_with_converter():
    tables = _converter_tables()
    # Every non-alias entry except the known gaps is addressable, and the
    # mixture set in the doc is exactly MOSTLY_RECIPES.
    missing = set(QUANT_OPTIONS) - set(tables["FTYPE_IDS"])
    assert missing == {"COPY", *ALIASES}, missing
    assert set(tables["FTYPE_DEFAULTS"]) == set(tables["FTYPE_IDS"]) - {"MXFP4_MOE"}
    assert tables["MOSTLY_RECIPES"] == MIXTURE
    # Defaults named in the doc table match llama_ftype_get_default_type
    # (transcribed in FTYPE_DEFAULTS, by block name).
    for name in ("IQ2_S", "IQ2_M", "IQ3_M", "IQ3_XS"):
        assert tables["FTYPE_DEFAULTS"][name] in tables["TYPE_IDS"]


def test_block_geometry_agrees_with_converter():
    # quant_dispatch.BLOCK_GEOMETRY uses (blck_size, type_size) keyed by
    # upper-case name; PTQ1_0 is master id 143 there, Basalt 47 here.
    tables = _converter_tables()
    for name, (blck, size) in tables["BLOCK_GEOMETRY"].items():
        entry = next((e for e in EXPECTED.values() if e[0] == name.lower()), None)
        assert entry == (name.lower(), blck, size), (name, entry, blck, size)
