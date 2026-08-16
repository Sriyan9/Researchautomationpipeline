from __future__ import annotations

import hashlib

from research_factory.canonical import canonical_json, sha256_file, sha256_value, write_json


def test_canonical_json_is_order_independent_and_newline_terminated() -> None:
    left = {"z": [3, 2, 1], "a": {"unicode": "μ", "flag": True}}
    right = {"a": {"flag": True, "unicode": "μ"}, "z": [3, 2, 1]}

    assert canonical_json(left) == canonical_json(right)
    assert canonical_json(left).endswith("\n")
    assert sha256_value(left) == sha256_value(right)


def test_file_hash_covers_the_exact_written_bytes(tmp_path) -> None:
    artifact = write_json(tmp_path / "artifact.json", {"b": 2, "a": 1}, canonical=True)

    assert sha256_file(artifact) == hashlib.sha256(artifact.read_bytes()).hexdigest()
    assert artifact.read_text(encoding="utf-8") == '{"a":1,"b":2}\n'
