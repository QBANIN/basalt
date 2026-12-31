"""Adds `meta.quantization` (registry 1) to a pre-registry v2/v3 .basalt pack.

    python3 tools/migrations/basalt_v2_to_registry.py OLD.basalt NEW.basalt [--force]

Every section except `meta` is copied byte for byte (weights are never re-quantized);
`meta` keeps every field and gains `quantization` with `registry` 1, the llama.cpp pin
and `roles` resolved from the pack's own per-tensor ids in `meta.tensors` (the same
ids the loader already reads). A pack that already has `meta.quantization` is refused.
One-file packs only: a pack in parts is joined first (tools/resplit.py).

The header stays what ModelWriter writes for a one-file pack (version 2); the registry
version lives in `meta.quantization.registry`, never in the header (docs/format-quantizations.md §5).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
from model_file import ModelFile, ModelWriter  # noqa: E402

REGISTRY = 1
PIN = "3cf03257f219afbe7334045ff7c6a06ac68c627d"

# Fixed registry ids (model_format.hpp kBlockTypeRegistry) plus the rate ranges.
FIXED_IDS = {0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
             23, 24, 25, 26, 27, 28, 29, 30, 34, 35, 39, 40, 41, 42, 44, 45, 46, 47}


def is_known_id(tid: int) -> bool:
    return tid in FIXED_IDS or 162 <= tid <= 176 or 181 <= tid <= 188 or 192 <= tid <= 227


def role_of(name: str) -> str | None:
    stem = name.rsplit(".", 1)[0] if name.endswith(".weight") else name
    short = stem.rsplit(".", 1)[-1]
    if short in ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down",
                 "token_embd", "output"):
        return short
    if short in ("ffn_gate_exps", "ffn_gate_exp"):
        return "experts_gate"
    if short in ("ffn_up_exps", "ffn_up_exp"):
        return "experts_up"
    if short in ("ffn_down_exps", "ffn_down_exp"):
        return "experts_down"
    if short.endswith("_norm"):
        return "norm"
    return None


def roles_from_meta(meta: dict) -> dict:
    roles: dict[str, int] = {}
    for name, t in (meta.get("tensors") or {}).items():
        role = role_of(name)
        if role is None:
            continue
        tid = t.get("type_id") if isinstance(t, dict) else None
        if not isinstance(tid, int) or not is_known_id(tid):
            die(f"tensor {name}: unknown block type {tid!r}; cannot resolve role {role!r}")
        if role in roles and roles[role] != tid:
            die(f"role {role}: tensors disagree ({roles[role]} vs {tid} for {name})")
        roles[role] = tid
    if not roles:
        die("no recognizable role tensors in meta.tensors; nothing to register")
    return roles


def new_meta(meta: dict) -> dict:
    if "quantization" in meta:
        die(f"meta already has quantization (registry {meta['quantization'].get('registry')}); nothing to migrate")
    meta = dict(meta)
    meta["quantization"] = {"registry": REGISTRY, "pin": PIN, "roles": roles_from_meta(meta)}
    return meta


def die(msg: str):
    raise SystemExit(f"migration: {msg}")


def migrate(old: Path, new: Path):
    src = ModelFile(str(old), one_file=True)
    meta = json.loads(src.read("meta"))
    if not isinstance(meta, dict):
        die("meta is not a JSON object")
    updated = new_meta(meta)
    partial = Path(str(new) + ".partial")
    partial.unlink(missing_ok=True)
    w = ModelWriter(str(partial))
    t0 = time.time()
    ok = False
    try:
        for name in src.names():
            if name == "meta":
                continue
            off, size = src.section(name)
            w.add_file(name, str(old), off, size)
            if w.entries[-1][3] != src.sections[name][2]:
                die(f"section {name}: its bytes do not match the SHA-256 in {old}'s table")
            print(f"  {name:<44} {size / (1 << 30):9.3f} GiB", flush=True)
        w.add_bytes("meta", json.dumps(updated, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    finally:
        if not ok:
            w.f.close()
            partial.unlink(missing_ok=True)
    os.replace(partial, new)
    print(f"done: {len(w.entries)} sections, {new.stat().st_size / (1 << 30):.3f} GiB, "
          f"{time.time() - t0:.1f} s -> {new}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old", help="the pre-registry v2/v3 .basalt file (read only)")
    ap.add_argument("new", help="the migrated .basalt file to write")
    ap.add_argument("--force", action="store_true", help="overwrite NEW")
    a = ap.parse_args()
    src, out = Path(a.old), Path(a.new)
    if not src.is_file():
        die(f"missing input: {src}")
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    if out.exists() and out.resolve() == src.resolve():
        die("NEW must be another file than OLD")
    migrate(src, out)


if __name__ == "__main__":
    main()
