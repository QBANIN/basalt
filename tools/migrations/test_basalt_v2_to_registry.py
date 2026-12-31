"""Tests for basalt_v2_to_registry.py on a tiny pre-registry v2 pack.

    python3 -m unittest discover -s tools/migrations -p 'test_*.py'"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import basalt_v2_to_registry as M  # noqa: E402
from model_file import ModelFile, ModelWriter  # noqa: E402


class Migrate(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)
        self.meta = {
            "format": "basalt", "version": 2, "name": "Tiny",
            "gguf_kv": {"general.architecture": "tiny"},
            "tensors": {
                "blk.0.attn_q.weight": {"type_id": 12, "shape": [256, 4], "offset": 0},
                "blk.0.attn_k.weight": {"type_id": 12, "shape": [256, 4], "offset": 0},
                "blk.0.attn_v.weight": {"type_id": 13, "shape": [256, 4], "offset": 0},
                "blk.0.attn_output.weight": {"type_id": 13, "shape": [256, 4], "offset": 0},
                "blk.0.ffn_gate.weight": {"type_id": 12, "shape": [256, 4], "offset": 0},
                "blk.0.ffn_up.weight": {"type_id": 12, "shape": [256, 4], "offset": 0},
                "blk.0.ffn_down.weight": {"type_id": 13, "shape": [256, 4], "offset": 0},
                "blk.0.attn_norm.weight": {"type_id": 1, "shape": [64], "offset": 0},
                "token_embd.weight": {"type_id": 30, "shape": [64, 8], "offset": 0},
                "output.weight": {"type_id": 13, "shape": [64, 8], "offset": 0},
            },
        }
        self.sections = [("dense", bytes(range(64))), ("gguf", b"G" * 128),
                         ("tokenizer/vocab.json", b'{"a":0}')]
        self.old = self.t / "old.basalt"
        w = ModelWriter(str(self.old))
        for n, b in self.sections:
            w.add_bytes(n, b)
        w.add_bytes("meta", json.dumps(self.meta).encode())
        w.close()

    def tearDown(self):
        self.tmp.cleanup()

    def test_migrate_keeps_weight_bytes_and_registers_roles(self):
        out = self.t / "new.basalt"
        M.migrate(self.old, out)
        m = ModelFile(str(out))
        for n, b in self.sections:
            self.assertEqual(m.read(n), b, n)
            self.assertTrue(m.verify(n), n)
        meta = json.loads(m.read("meta"))
        self.assertEqual(meta["name"], "Tiny")
        self.assertEqual(meta["tensors"], self.meta["tensors"])
        q = meta["quantization"]
        self.assertEqual(q["registry"], 1)
        self.assertEqual(q["pin"], "3cf03257f219afbe7334045ff7c6a06ac68c627d")
        self.assertEqual(q["roles"], {
            "attn_q": 12, "attn_k": 12, "attn_v": 13, "attn_output": 13,
            "ffn_gate": 12, "ffn_up": 12, "ffn_down": 13,
            "norm": 1, "token_embd": 30, "output": 13})

    def test_second_migration_is_refused(self):
        out = self.t / "new.basalt"
        M.migrate(self.old, out)
        with self.assertRaises(SystemExit):
            M.migrate(out, self.t / "again.basalt")

    def test_unknown_type_id_is_refused(self):
        self.meta["tensors"]["blk.0.attn_q.weight"]["type_id"] = 48
        bad = self.t / "bad.basalt"
        w = ModelWriter(str(bad))
        for n, b in self.sections:
            w.add_bytes(n, b)
        w.add_bytes("meta", json.dumps(self.meta).encode())
        w.close()
        with self.assertRaises(SystemExit) as ctx:
            M.migrate(bad, self.t / "out.basalt")
        self.assertIn("48", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
