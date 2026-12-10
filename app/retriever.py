"""Schema retrieval: full schema for small databases, embeddings for larger ones."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from app.config import Settings, get_settings
from app.llm import OllamaClient
from app.schema import SchemaInfo

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


class SchemaRetriever:
    """Selects the most relevant tables for a natural-language question."""

    COLLECTION_NAME = "nl2sql_schema"
    HASH_FILE = "schema.hash"

    def __init__(
        self,
        schema: SchemaInfo,
        llm: OllamaClient,
        settings: Settings | None = None,
    ) -> None:
        self.schema = schema
        self.llm = llm
        self.settings = settings or get_settings()
        self._client: Any | None = None
        self._collection: Any | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def tables_for(self, question: str) -> list[str]:
        """Return table names relevant to ``question``.

        Databases with at most ``full_schema_table_limit`` tables always send
        the complete schema. Larger databases use ChromaDB embeddings, with a
        keyword fallback when embeddings are unavailable.
        """
        all_tables = self.schema.table_names
        if len(all_tables) <= self.settings.full_schema_table_limit:
            return all_tables

        try:
            selected = self._embedding_search(question)
        except Exception as exc:
            logger.warning("Embedding retrieval failed (%s); falling back to keyword matching", exc)
            logger.debug("Embedding retrieval traceback", exc_info=True)
            selected = self._keyword_search(question)

        if not selected:
            selected = all_tables[: self.settings.top_k_tables]
        return self._expand_with_foreign_keys(selected)

    def context_for(self, question: str, tables: list[str] | None = None) -> str:
        """Return DDL context for the selected tables."""
        selected = tables if tables is not None else self.tables_for(question)
        return self.schema.ddl(selected)

    def warm_up(self) -> None:
        """Build or validate the vector index at application startup.

        Small schemas use the full DDL and need no index. Failures are logged
        and deliberately non-fatal: retrieval can still fall back to keywords,
        and the index will be rebuilt lazily on the next query.
        """
        if len(self.schema.tables) <= self.settings.full_schema_table_limit:
            return
        try:
            collection = self._ensure_index()
            logger.info("Schema index ready (%d tables)", collection.count())
        except Exception as exc:
            logger.warning("Schema index warm-up failed (%s); using lazy fallback", exc)
            logger.debug("Schema index warm-up traceback", exc_info=True)

    # ------------------------------------------------------------------
    # Embedding index
    # ------------------------------------------------------------------
    def _embedding_search(self, question: str) -> list[str]:
        """Query the Chroma collection for the top-k table descriptions."""
        collection = self._ensure_index()
        count = collection.count()
        if count == 0:
            return []

        embedding = self.llm.embed([question])[0]
        response = collection.query(
            query_embeddings=[embedding],
            n_results=min(self.settings.top_k_tables, count),
            include=["metadatas", "distances"],
        )
        metadatas = _first(response, "metadatas")
        names: list[str] = []
        for metadata in metadatas:
            if isinstance(metadata, dict) and metadata.get("table"):
                names.append(str(metadata["table"]))
        logger.info("Embedding retrieval selected: %s", ", ".join(names))
        return names

    def _ensure_index(self) -> Any:
        """Create or refresh the Chroma collection when the schema changed."""
        if self._collection is not None:
            return self._collection

        import chromadb
        from chromadb.config import Settings as ChromaSettings

        chroma_path = Path(self.settings.chroma_dir)
        chroma_path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(chroma_path),
            settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
        )

        schema_hash = self.schema.hash
        hash_path = chroma_path / self.HASH_FILE
        stored_hash = hash_path.read_text(encoding="utf-8").strip() if hash_path.exists() else ""

        try:
            collection = self._client.get_collection(self.COLLECTION_NAME)
        except Exception:
            collection = None

        if (
            collection is not None
            and stored_hash == schema_hash
            and collection.count() == len(self.schema.tables)
        ):
            self._collection = collection
            return collection

        if collection is not None:
            self._client.delete_collection(self.COLLECTION_NAME)

        collection = self._client.create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        names = self.schema.table_names
        documents = [self.schema.describe_table(name) for name in names]
        if names:
            embeddings = self.llm.embed(documents)
            collection.add(
                ids=names,
                documents=documents,
                embeddings=embeddings,
                metadatas=[{"table": name} for name in names],
            )
        hash_path.write_text(schema_hash, encoding="utf-8")
        logger.info("Rebuilt Chroma schema index with %d tables", len(names))
        self._collection = collection
        return collection

    # ------------------------------------------------------------------
    # Fallbacks / helpers
    # ------------------------------------------------------------------
    def _keyword_search(self, question: str) -> list[str]:
        """Rank tables by token overlap with names and columns."""
        tokens = {token for token in _TOKEN_RE.findall(question.lower()) if len(token) > 2}
        scored: list[tuple[int, str]] = []
        for name in self.schema.table_names:
            table = self.schema.tables[name]
            haystack = " ".join(
                [name, *table.column_names, *(fk.referred_table for fk in table.foreign_keys)]
            ).lower()
            score = sum(1 for token in tokens if token in haystack)
            if name.lower() in question.lower():
                score += 2
            scored.append((score, name))
        scored.sort(key=lambda item: (-item[0], item[1]))
        relevant = [name for score, name in scored if score > 0]
        if not relevant:
            relevant = [name for _, name in scored]
        return relevant[: self.settings.top_k_tables]

    def _expand_with_foreign_keys(self, names: list[str]) -> list[str]:
        """Add one hop of FK-connected tables so joins are possible."""
        ordered: list[str] = []
        seen: set[str] = set()

        def add(name: str) -> None:
            table = self.schema.find_table(name)
            if table is None or table.name in seen:
                return
            seen.add(table.name)
            ordered.append(table.name)

        for name in names:
            add(name)

        for name in list(ordered):
            table = self.schema.find_table(name)
            if table is None:
                continue
            for foreign_key in table.foreign_keys:
                add(foreign_key.referred_table)
            for other in self.schema.tables.values():
                if any(
                    fk.referred_table.lower() == table.name.lower() for fk in other.foreign_keys
                ):
                    add(other.name)

        logger.debug("Tables after FK expansion: %s", ", ".join(ordered))
        return ordered


def _first(response: Any, key: str) -> list[Any]:
    """Read the first result list from a Chroma query response."""
    value = response.get(key) if isinstance(response, dict) else getattr(response, key, None)
    if not value:
        return []
    first = value[0]
    return list(first) if first is not None else []
