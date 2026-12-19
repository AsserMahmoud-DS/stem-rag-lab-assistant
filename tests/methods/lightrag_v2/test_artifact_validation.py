"""V2 rejection of corrupt or incomplete persisted LightRAG artifacts."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import pytest

from stem_rag_lab_assistant.index.lightrag_graph_store import LightRAGGraphStore

from ._helpers import (
    _expansion_fixture,
)


@pytest.mark.parametrize("bad_vector", [[0, 0], [float("nan"), 1], [float("inf"), 1]])
@pytest.mark.parametrize("filename", ["vdb_entities.json", "vdb_relationships.json"])
def test_graph_vector_validation_is_lazy_and_rejects_invalid_norms(
    tmp_path: Path, filename: str, bad_vector: list[float],
) -> None:
    fixture = _expansion_fixture(tmp_path)
    field, name = ("entity_name", "Z") if filename == "vdb_entities.json" else ("tgt_id", "N_A")
    fixture.change_vector(filename, field, name, bad_vector)
    assert fixture.store.get_entities_for_chunks(["seed"])
    with pytest.raises(ValueError, match="embedding"):
        fixture.store.validate_embeddings(2)
    assert fixture.store._vector_dim is None


@pytest.mark.parametrize("corruption", ["dimension", "matrix_length", "base64", "unknown_id", "duplicate_id", "missing_field"])
def test_corrupt_entity_vector_artifacts_fail_before_caching(tmp_path: Path, corruption: str) -> None:
    fixture = _expansion_fixture(tmp_path)
    path = tmp_path / "vdb_entities.json"
    data = json.loads(path.read_text())
    if corruption == "dimension":
        data["embedding_dim"] = 3
    elif corruption == "matrix_length":
        data["matrix"] = base64.b64encode(b"short").decode()
    elif corruption == "base64":
        data["matrix"] = "invalid@base64"
    elif corruption == "unknown_id":
        data["data"][0]["entity_name"] = "UNKNOWN"
    elif corruption == "duplicate_id":
        data["data"][0] = data["data"][1]
    else:
        del data["data"][0]["entity_name"]
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        fixture.store.validate_embeddings(2)
    assert fixture.store._vector_dim is None


def test_unknown_relation_endpoints_are_rejected(tmp_path: Path) -> None:
    fixture = _expansion_fixture(tmp_path)
    path = tmp_path / "vdb_relationships.json"
    data = json.loads(path.read_text())
    data["data"][0]["src_id"] = "UNKNOWN"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="unique edges"):
        fixture.store.validate_embeddings(2)


@pytest.mark.parametrize("filename", ["kv_store_entity_chunks.json", "kv_store_relation_chunks.json"])
def test_missing_mappings_fail_for_v2_but_not_legacy_lookups(tmp_path: Path, filename: str) -> None:
    fixture = _expansion_fixture(tmp_path)
    (tmp_path / filename).unlink()
    store = LightRAGGraphStore(tmp_path)
    assert store.get_entity_descriptions(["Z"]) == [("Z", "Z")]
    with pytest.raises(FileNotFoundError, match="Required v2 graph mapping"):
        store.validate_embeddings(2)


def test_graph_vectors_are_cached_readonly_with_canonical_edge_ids(tmp_path: Path) -> None:
    fixture = _expansion_fixture(tmp_path)
    query = np.array([2, 0], dtype=np.float32)
    assert fixture.store.score_entities(query, ["Z", "Z"]) == {"Z": 1.0}
    assert fixture.store.score_relations(query, [("N_B", "Z"), ("Z", "N_B")]) == {("N_B", "Z"): 1.0}
    assert query.tolist() == [2, 0]
    assert all(not v.flags.writeable for v in fixture.store._entity_vectors.values())
    assert all(not v.flags.writeable for v in fixture.store._relation_vectors.values())
    (tmp_path / "vdb_entities.json").unlink()
    assert fixture.store.score_entities(query, ["Z"]) == {"Z": 1.0}
    with pytest.raises(ValueError, match="dimension"):
        fixture.store.validate_embeddings(3)
