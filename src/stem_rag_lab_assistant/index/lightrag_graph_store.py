"""LightRAG graph store — reads persisted LightRAG artifacts (NO lightrag-hku import).

Reads GraphML and KV JSONs from ``lightrag_data/`` directly via ``networkx``
and ``json``. Preserves the legacy graph interface and lazily reads persisted
entity/relation vectors for v2's relevance-ranked expansion.
"""

from __future__ import annotations

import base64
import binascii
import json
import logging
import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import networkx
import numpy as np

from stem_rag_lab_assistant.config import LIGHTRAG_WORKING_DIR, get_config

logger = logging.getLogger(__name__)

_CFG = get_config()

_CHUNK_SUFFIX_RE = re.compile(r"-chunk-\d+$")


def _normalize_chunk_id(cid: str) -> str:
    """Strip LightRAG's ``-chunk-NNN`` suffix so chunk_ids match chunks.json."""
    return _CHUNK_SUFFIX_RE.sub("", cid)


class LightRAGGraphStore:
    """Query-side graph reader over LightRAG's persisted artifacts.

    Reads ``graph_chunk_entity_relation.graphml`` (entity adjacency) plus
    ``kv_store_entity_chunks.json`` (inverted → chunk→entities) and
    ``kv_store_relation_chunks.json`` (Conservative-A relation expansion)
    from ``lightrag_data/``.

    Same interface as ``index/graph_store.py:GraphStore``.
    """

    def __init__(self, working_dir: Path) -> None:
        self._working_dir = working_dir
        self._entity_nodes: dict[str, dict[str, Any]] = {}
        self._adjacency: dict[str, set[str]] = {}
        self._chunk_to_entities: dict[str, set[str]] = {}
        self._relation_keys: dict[str, set[str]] = {}
        self._relation_chunks: dict[str, set[str]] = {}
        self._edges: list[tuple[str, str, dict[str, Any]]] = []
        self._entity_vectors: dict[str, np.ndarray] | None = None
        self._relation_vectors: dict[tuple[str, str], np.ndarray] | None = None
        self._vector_dim: int | None = None

        self._load_graphml()
        self._load_entity_chunks()
        self._load_relation_chunks()

        logger.info(
            "LightRAGGraphStore loaded: %d entities, %d adjacency entries, "
            "%d inverted chunk→entity entries, %d relations",
            len(self._entity_nodes),
            sum(len(v) for v in self._adjacency.values()),
            len(self._chunk_to_entities),
            len(self._relation_chunks),
        )

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def _load_graphml(self) -> None:
        graphml_path = self._working_dir / "graph_chunk_entity_relation.graphml"
        if not graphml_path.exists():
            raise FileNotFoundError(
                f"LightRAG graphml not found at {graphml_path}. "
                "Run the lightrag baseline insert first."
            )

        g = networkx.read_graphml(graphml_path)

        for node_id, data in g.nodes(data=True):
            entity_id = data.get("entity_id", node_id)
            self._entity_nodes[entity_id] = dict(data)
            self._adjacency.setdefault(entity_id, set())

        for src, dst, data in g.edges(data=True):
            self._adjacency.setdefault(src, set()).add(dst)
            self._adjacency.setdefault(dst, set()).add(src)
            self._edges.append((src, dst, dict(data)))

        logger.debug("graphml: %d nodes, %d edges loaded", len(g.nodes), len(g.edges))

    def _load_entity_chunks(self) -> None:
        path = self._working_dir / "kv_store_entity_chunks.json"
        if not path.exists():
            logger.warning("kv_store_entity_chunks.json not found at %s", path)
            return

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        for entity_name, entry in data.items():
            for raw_cid in entry.get("chunk_ids", []):
                cid = _normalize_chunk_id(raw_cid)
                self._chunk_to_entities.setdefault(cid, set()).add(entity_name)

        logger.debug("entity_chunks: %d chunk→entity entries", len(self._chunk_to_entities))

    def _load_relation_chunks(self) -> None:
        path = self._working_dir / "kv_store_relation_chunks.json"
        if not path.exists():
            logger.warning("kv_store_relation_chunks.json not found at %s", path)
            return

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        for relation_key, entry in data.items():
            chunks = {_normalize_chunk_id(cid) for cid in entry.get("chunk_ids", [])}
            if not chunks:
                continue

            self._relation_chunks[relation_key] = chunks

            if "<SEP>" in relation_key:
                src, dst = relation_key.split("<SEP>", 1)
                self._relation_keys.setdefault(src, set()).add(relation_key)
                self._relation_keys.setdefault(dst, set()).add(relation_key)

        logger.debug(
            "relation_chunks: %d relations, %d entity→relation entries",
            len(self._relation_chunks),
            sum(len(v) for v in self._relation_keys.values()),
        )

    # ------------------------------------------------------------------
    # Query interface  (compatible with index/graph_store.py:GraphStore)
    # ------------------------------------------------------------------

    def _load_vectors(
        self, filename: str, embedding_dim: int,
    ) -> tuple[list[dict[str, Any]], np.ndarray]:
        """Decode and normalize a persisted NanoVectorDB matrix without writes."""
        path = self._working_dir / filename
        with path.open(encoding="utf-8") as f:
            data = json.load(f)
        records = data.get("data")
        if data.get("embedding_dim") != embedding_dim or not isinstance(records, list):
            raise ValueError(f"Invalid embedding dimension or records in {path}")
        try:
            matrix = np.frombuffer(
                base64.b64decode(data["matrix"], validate=True), dtype=np.float32,
            ).reshape(len(records), embedding_dim).copy()
        except (KeyError, TypeError, ValueError, binascii.Error) as exc:
            raise ValueError(f"Invalid embedding matrix in {path}") from exc
        if not np.isfinite(matrix).all():
            raise ValueError(f"Non-finite embeddings in {path}")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or np.any(norms == 0):
            raise ValueError(f"Invalid embedding norms in {path}")
        matrix /= norms
        matrix.flags.writeable = False
        return records, matrix

    def validate_embeddings(self, embedding_dim: int) -> None:
        """Load v2's graph vectors once and require complete graph/mapping coverage.

        Legacy graph queries do not load or depend on these vector artifacts.
        """
        if self._vector_dim is not None:
            if self._vector_dim != embedding_dim:
                raise ValueError("Query embedding dimension differs from cached graph vectors")
            return
        for filename in ("kv_store_entity_chunks.json", "kv_store_relation_chunks.json"):
            if not (self._working_dir / filename).is_file():
                raise FileNotFoundError(f"Required v2 graph mapping not found: {filename}")

        entity_records, entity_matrix = self._load_vectors("vdb_entities.json", embedding_dim)
        relation_records, relation_matrix = self._load_vectors("vdb_relationships.json", embedding_dim)
        try:
            entity_vectors = {
                record["entity_name"]: entity_matrix[i]
                for i, record in enumerate(entity_records)
            }
            relation_vectors = {
                tuple(sorted((record["src_id"], record["tgt_id"]))): relation_matrix[i]
                for i, record in enumerate(relation_records)
            }
        except (KeyError, TypeError) as exc:
            raise ValueError("Invalid entity/relation identifiers in graph vectors") from exc
        graph_relations = {tuple(sorted((src, dst))) for src, dst, _ in self._edges}
        if len(entity_vectors) != len(entity_records) or set(entity_vectors) != set(self._entity_nodes):
            raise ValueError("Entity vectors do not match the graph's unique entity IDs")
        if len(relation_vectors) != len(relation_records) or set(relation_vectors) != graph_relations:
            raise ValueError("Relation vectors do not match the graph's unique edges")
        mapped_entities = set().union(*self._chunk_to_entities.values())
        if mapped_entities != set(self._entity_nodes):
            raise ValueError("Entity chunk mapping does not match the graph's entities")
        mapped_relations: set[tuple[str, str]] = set()
        for key in self._relation_chunks:
            if "<SEP>" not in key:
                raise ValueError(f"Invalid relation chunk mapping key: {key}")
            mapped_relations.add(tuple(sorted(key.split("<SEP>", 1))))
        if mapped_relations != graph_relations:
            raise ValueError("Relation chunk mapping does not match the graph's edges")

        self._entity_vectors = entity_vectors
        self._relation_vectors = relation_vectors
        self._vector_dim = embedding_dim

    def _query_vector(self, query_embedding: Sequence[float]) -> np.ndarray:
        """Validate and normalize a query while leaving its supplied values intact."""
        vector = np.asarray(query_embedding, dtype=np.float32)
        if vector.ndim != 1 or not np.isfinite(vector).all():
            raise ValueError("Query embedding must be a finite one-dimensional vector")
        self.validate_embeddings(vector.size)
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError("Query embedding must have a finite, nonzero norm")
        return vector / norm

    def score_entities(
        self, query_embedding: Sequence[float], names: Iterable[str],
    ) -> dict[str, float]:
        """Cosine-score only the supplied eligible entities, without global search."""
        query = self._query_vector(query_embedding)
        assert self._entity_vectors is not None
        return {name: float(self._entity_vectors[name] @ query) for name in sorted(set(names))}

    def score_relations(
        self, query_embedding: Sequence[float], pairs: Iterable[tuple[str, str]],
    ) -> dict[tuple[str, str], float]:
        """Cosine-score supplied edges by canonical undirected endpoint IDs."""
        query = self._query_vector(query_embedding)
        assert self._relation_vectors is not None
        keys = sorted({tuple(sorted(pair)) for pair in pairs})
        return {key: float(self._relation_vectors[key] @ query) for key in keys}

    def get_neighbours(self, name: str) -> list[str]:
        """Return all adjacent entity IDs, uncapped and deterministically ordered."""
        return sorted(self._adjacency.get(name, set()))

    def get_source_chunks(self, name: str) -> list[str]:
        """Return normalized provenance IDs for one entity, without selecting them."""
        node = self._entity_nodes[name]
        return sorted({
            _normalize_chunk_id(cid)
            for cid in node.get("source_id", "").split("<SEP>")
            if cid.strip()
        })

    def get_entities_for_chunks(
        self, chunk_ids: list[str],
    ) -> list[dict[str, Any]]:
        """Find entities whose source_chunk_ids intersect *chunk_ids*.

        Returns list of dicts with ``entity_id``, ``name``, ``type``,
        ``description``, ``source_chunk_ids`` — same keys as
        ``GraphStore.get_entities_for_chunks``.
        """
        cid_set = set(chunk_ids)
        matched: list[dict[str, Any]] = []

        for entity_name in sorted(set().union(
            *(self._chunk_to_entities.get(cid, set()) for cid in cid_set),
        )):
            node = self._entity_nodes.get(entity_name, {})
            source_ids_raw = node.get("source_id", "")
            source_chunk_ids = sorted({
                _normalize_chunk_id(cid)
                for cid in source_ids_raw.split("<SEP>")
                if cid.strip()
            })

            matched.append(
                {
                    "entity_id": entity_name,
                    "name": entity_name,
                    "type": node.get("entity_type", ""),
                    "description": node.get("description", ""),
                    "source_chunk_ids": source_chunk_ids,
                }
            )

        logger.debug(
            "%d entities matched from %d seed chunk_ids",
            len(matched), len(chunk_ids),
        )
        return matched

    def expand_one_hop(
        self,
        entity_names: set[str],
        neighbour_cap: int = _CFG.graph_neighbour_cap,
        entity_cap: int = _CFG.graph_seed_entities_cap,
        chunk_cap_per_neighbour: int = _CFG.graph_neighbour_cap,
    ) -> set[str]:
        """One-hop expansion: for each seed entity, collect neighbour
        entity chunks via relation edges.

        Returns a set of **chunk_ids** from neighbour entities.
        """
        neighbour_chunks: set[str] = set()

        for ename in sorted(entity_names)[:entity_cap]:
            neighbours = self._adjacency.get(ename, set())
            for nid in sorted(neighbours)[:neighbour_cap]:
                node = self._entity_nodes.get(nid)
                if node is None:
                    continue
                source_ids_raw = node.get("source_id", "")
                chunks = {
                    _normalize_chunk_id(cid)
                    for cid in source_ids_raw.split("<SEP>")
                    if cid.strip()
                }
                for cid in sorted(chunks)[:chunk_cap_per_neighbour]:
                    neighbour_chunks.add(cid)

        logger.debug(
            "One-hop expansion: %d seed entities → %d neighbour chunk_ids",
            min(len(entity_names), entity_cap),
            len(neighbour_chunks),
        )
        return neighbour_chunks

    def expand_relations(
        self, seed_entity_names: set[str],
    ) -> set[str]:
        """Conservative-A relation expansion.

        For each relation where a seed entity appears as src or dst,
        return the union of that relation's chunk_ids.

        This recovers chunks that the neighbour cap truncated in
        ``expand_one_hop`` — relations touch the seed entity directly
        and are not subject to the neighbour cap.
        """
        relation_chunks: set[str] = set()

        for ename in seed_entity_names:
            for rkey in self._relation_keys.get(ename, set()):
                relation_chunks |= self._relation_chunks.get(rkey, set())

        logger.debug(
            "Relation expansion: %d seed entities → %d relation chunk_ids",
            len(seed_entity_names),
            len(relation_chunks),
        )
        return relation_chunks

    def get_entity(self, entity_id: str) -> dict[str, Any] | None:
        """Return entity node data by name."""
        return self._entity_nodes.get(entity_id)

    def get_entity_descriptions(
        self, names: list[str],
    ) -> list[tuple[str, str]]:
        """Return ``(name, description)`` for the named entities (non-empty)."""
        out: list[tuple[str, str]] = []
        for name in names:
            node = self._entity_nodes.get(name)
            if not node:
                continue
            desc = (node.get("description") or "").strip()
            if desc:
                out.append((name, desc))
        return out

    def get_relations_for_entities(
        self, names: set[str] | list[str], cap: int | None = None,
    ) -> list[tuple[str, str, str]]:
        """Return ``(src, dst, description)`` for edges touching *names*.

        Used to build a LightRAG-style relation context for hybrid v2.
        """
        wanted = set(names)
        out: list[tuple[str, str, str]] = []
        for src, dst, data in self._edges:
            if src not in wanted and dst not in wanted:
                continue
            desc = (data.get("description") or "").strip()
            if desc:
                out.append((src, dst, desc))
            if cap is not None and len(out) >= cap:
                break
        return out

    def get_entity_names_for_chunks(
        self, chunk_ids: list[str],
    ) -> dict[str, int]:
        """Return ``{entity_name: count}`` for entities backing *chunk_ids*.

        Count = how many of the given chunks reference the entity, used to
        order the graph-text context by centrality to the returned evidence.
        """
        counts: dict[str, int] = {}
        for cid in chunk_ids:
            for name in self._chunk_to_entities.get(cid, set()):
                counts[name] = counts.get(name, 0) + 1
        return counts

    def get_relations_among(
        self, names: set[str] | list[str],
    ) -> list[tuple[str, str, str]]:
        """Return ``(src, dst, description)`` for edges with BOTH endpoints in *names*.

        Induced-subgraph relations, so the context is focused on the returned
        evidence's entity set rather than every edge touching it.
        """
        wanted = set(names)
        out: list[tuple[str, str, str]] = []
        for src, dst, data in self._edges:
            if src in wanted and dst in wanted:
                desc = (data.get("description") or "").strip()
                if desc:
                    out.append((src, dst, desc))
        return out


# ------------------------------------------------------------------
# Singleton loader
# ------------------------------------------------------------------

_lightrag_graph_store: LightRAGGraphStore | None = None


def load_lightrag_graph_store(
    working_dir: Path | None = None,
) -> LightRAGGraphStore:
    """Load LightRAGGraphStore singleton from persisted artifacts."""
    global _lightrag_graph_store
    if _lightrag_graph_store is None:
        wd = working_dir or LIGHTRAG_WORKING_DIR
        _lightrag_graph_store = LightRAGGraphStore(wd)
    return _lightrag_graph_store


# ------------------------------------------------------------------
# Smoke test
# ------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    store = load_lightrag_graph_store()

    # Test entity lookup
    entities = store.get_entities_for_chunks(["chap 3 DC&AC BRIDGES::ch_00042"])
    print(f"\nEntities for 'chap 3 DC&AC BRIDGES::ch_00042': {len(entities)}")
    for e in entities[:5]:
        print(f"  {e['name']} ({e['type']}): {e['description'][:100]}...")

    # Test one-hop expansion
    if "Wheatstone Bridge" in store._entity_nodes:
        one_hop = store.expand_one_hop({"Wheatstone Bridge"})
        print(f"\nOne-hop from 'Wheatstone Bridge': {len(one_hop)} chunk_ids")
        for cid in sorted(one_hop)[:5]:
            print(f"  {cid}")

    # Test relation expansion
    if "Wheatstone Bridge" in store._entity_nodes:
        rel = store.expand_relations({"Wheatstone Bridge"})
        print(f"\nRelation expansion from 'Wheatstone Bridge': {len(rel)} chunk_ids")
        for cid in sorted(rel)[:5]:
            print(f"  {cid}")
