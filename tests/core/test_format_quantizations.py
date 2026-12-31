"""docs/format-quantizations.md vs include/basalt/core/model_format.hpp (PRIV-329):
the registry table in the docs is the header table, ids are unique, the meta.quantization
example is valid JSON whose roles are the llama-quant.cpp categories and whose ids are in
the registry, and the changelog records the no-version-change decision."""
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HEADER = (ROOT / "include/basalt/core/model_format.hpp").read_text()
DOC = (ROOT / "docs/format-quantizations.md").read_text()
CHANGELOG = (ROOT / "docs/basalt-file-changelog.md").read_text()

ROLES = {"token_embd", "attn_q", "attn_k", "attn_v", "attn_qkv", "attn_kv_b", "attn_output",
         "ffn_gate", "ffn_up", "ffn_down", "output", "other"}


def header_entries():
    return [(int(i), n, int(b), int(s)) for i, n, b, s in
            re.findall(r'\{(\d+),\s*"([^"]+)",\s*(\d+),\s*(\d+)\}', HEADER)]


def doc_entries():
    return [(int(i), n, int(b), int(s)) for i, n, b, s in
            re.findall(r'\|\s*(\d+)\s*\|\s*([A-Za-z0-9_]+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*(?=\|)', DOC)]


class TestRegistry(unittest.TestCase):
    def test_docs_table_is_header_table(self):
        self.assertEqual({e[0]: e for e in doc_entries()}, {e[0]: e for e in header_entries()})

    def test_ids_unique_and_43_reserved(self):
        ids = [e[0] for e in header_entries()]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertNotIn(43, ids)
        self.assertTrue(all(i < 47 for i in ids))

    def test_meta_quantization_example(self):
        m = re.search(r'```json\n(.*?)```', DOC, re.S)
        self.assertIsNotNone(m)
        q = json.loads("{" + m.group(1) + "}")["quantization"]
        self.assertEqual(q["registry"], 1)
        self.assertEqual(q["llama_cpp_pin"], "3cf03257f219afbe7334045ff7c6a06ac68c627d")
        self.assertTrue(set(q["roles"]) <= ROLES)
        known = {e[0] for e in header_entries()}
        self.assertTrue(all(v in known for v in q["roles"].values()))

    def test_no_version_change_recorded(self):
        self.assertIn("llama.cpp block types, no version change", CHANGELOG)
        self.assertIn("format-quantizations.md", CHANGELOG)

    def test_ranges_documented(self):
        for needle in ("160 + 2K", "180 + K", "192", "227", "meta.quantization"):
            self.assertIn(needle, DOC)


if __name__ == "__main__":
    unittest.main()
