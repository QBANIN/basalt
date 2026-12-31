"""PRIV-330 criterion 4: GGUF import maps header type ids into the .basalt registry
(tools/gguf_reader.py:basalt_type_id, mirroring basalt::gguf_type_to_basalt in C++).

    python3 -m pytest tools/convert/test_gguf_import_registry.py -q"""
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gguf_reader import GGUFFile, basalt_type_id  # noqa: E402


def write_gguf(path: Path, tensors):
    with open(path, "wb") as fh:
        fh.write(struct.pack("<IIQQ", 0x46554747, 3, len(tensors), 0))
        for name, type_id, shape in tensors:
            fh.write(struct.pack("<Q", len(name)))
            fh.write(name.encode())
            fh.write(struct.pack("<I", len(shape)))
            for d in shape:
                fh.write(struct.pack("<Q", d))
            fh.write(struct.pack("<IQ", type_id, 0))


class ImportMapping(unittest.TestCase):
    def test_mapping_matches_cpp_registry(self):
        self.assertEqual(basalt_type_id(12, "w"), 12)    # Q4_K verbatim
        self.assertEqual(basalt_type_id(43, "w"), 44)    # master F8_E4M3 -> Basalt 44
        self.assertEqual(basalt_type_id(143, "w"), 47)   # master PTQ1_0 -> Basalt 47
        self.assertEqual(basalt_type_id(192, "w"), 192)  # STQ range verbatim
        with self.assertRaises(ValueError) as ctx:
            basalt_type_id(999, "blk.0.attn_q.weight")
        self.assertIn("blk.0.attn_q.weight", str(ctx.exception))
        self.assertIn("999", str(ctx.exception))

    def test_gguf_header_keeps_raw_ids_for_import(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "m.gguf"
            write_gguf(p, [("a.weight", 43, [64]), ("b.weight", 143, [128]),
                           ("c.weight", 12, [256]), ("d.weight", 999, [16])])
            g = GGUFFile(p)
            self.assertEqual([t.type_id for t in g.tensors], [43, 143, 12, 999])
            self.assertEqual([basalt_type_id(t.type_id, t.name) for t in g.tensors[:3]], [44, 47, 12])
            with self.assertRaises(ValueError):
                basalt_type_id(g.tensors[3].type_id, g.tensors[3].name)


if __name__ == "__main__":
    unittest.main()
