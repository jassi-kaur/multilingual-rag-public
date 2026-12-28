"""FAISS index construction, retrieval, persistence and verification."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from multilingual_rag.embeddings.integrity import (
    sha256_chunk_ids,
    validate_sha256,
)
from multilingual_rag.embeddings.validation import NORM_ATOL
from multilingual_rag.retrieval.corpus import (
    LoadedCorpus,
    load_corpus,
)
from multilingual_rag.retrieval.ranking import (
    SearchResult,
    order_results,
    validate_query_and_k,
)


EMBEDDING_DIMENSION = 384
FAISS_FORMAT_VERSION = "1.0.0"
INDEX_FILENAME = "index.faiss"
CHUNK_IDS_FILENAME = "chunk_ids.json"
MANIFEST_FILENAME = "index_manifest.json"

PROJECT_ROOT = Path(__file__).resolve().parents[3]

MANIFEST_KEYS = {
    "format_version",
    "scope",
    "index_type",
    "metric",
    "dimension",
    "vector_count",
    "faiss_version",
    "model_name",
    "model_revision",
    "chunk_id_sequence_sha256",
    "chunk_metadata_sha256",
    "vector_sha256",
    "index_sha256",
    "sidecar_sha256",
}


@dataclass(frozen=True)
class LoadedFaissIndex:
    """A FAISS index associated with its verified source corpus."""

    index: faiss.Index
    corpus: LoadedCorpus


def _sha256_bytes(payload: bytes) -> str:
    """Return the SHA-256 digest of bytes."""

    return hashlib.sha256(payload).hexdigest()


def _canonical_json_bytes(value: Any) -> bytes:
    """Serialize JSON deterministically for integrity hashing."""

    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _metadata_records(corpus: LoadedCorpus) -> list[dict[str, Any]]:
    """Return complete metadata records in corpus chunk-ID order."""

    records = []

    for chunk_id in corpus.chunk_ids:
        try:
            chunk = corpus.chunks_by_id[chunk_id]
        except KeyError as exc:
            raise ValueError(
                "Corpus metadata is missing a chunk referenced by its IDs"
            ) from exc

        if not hasattr(chunk, "model_dump"):
            raise ValueError(
                "Corpus chunk metadata must support model_dump"
            )

        records.append(chunk.model_dump(mode="json"))

    return records


def _metadata_sha256(corpus: LoadedCorpus) -> str:
    """Hash the ordered, complete chunk metadata records."""

    return _sha256_bytes(
        _canonical_json_bytes(_metadata_records(corpus))
    )


def _read_json_bytes(
    payload: bytes,
    description: str,
) -> Any:
    """Parse UTF-8 JSON while rejecting duplicate object keys."""

    def reject_duplicate_keys(
        pairs: list[tuple[str, Any]],
    ) -> dict[str, Any]:
        result = {}

        for key, value in pairs:
            if key in result:
                raise ValueError(
                    f"{description} contains a duplicate JSON key"
                )
            result[key] = value

        return result

    try:
        return json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=reject_duplicate_keys,
        )
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"{description} is not valid UTF-8"
        ) from exc
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"{description} is invalid JSON"
        ) from exc


def _require_exact_keys(
    value: Any,
    expected_keys: set[str],
    description: str,
) -> None:
    """Require a JSON object with exactly the expected keys."""

    if not isinstance(value, dict) or set(value) != expected_keys:
        raise ValueError(
            f"{description} has an unexpected structure"
        )


def _require_non_empty_string(
    value: Any,
    field_name: str,
) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"Manifest field {field_name!r} must be a non-empty string"
        )

    return value


def _require_integer(
    value: Any,
    field_name: str,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"Manifest field {field_name!r} must be an integer"
        )

    return value


def _validate_source_manifest(
    corpus: LoadedCorpus,
) -> dict[str, str]:
    """Validate and extract source values from the embedding manifest."""

    if not isinstance(corpus.manifest, Mapping):
        raise ValueError("Corpus manifest must be a mapping")

    manifest = corpus.manifest

    if manifest.get("artifact_type") != "multilingual_e5_embeddings":
        raise ValueError(
            "Corpus manifest is not a multilingual E5 embedding manifest"
        )

    if manifest.get("scope") != corpus.scope:
        raise ValueError(
            "Corpus scope does not match its source manifest"
        )

    if corpus.scope not in {"full", "public"}:
        raise ValueError("Corpus scope must be 'full' or 'public'")

    model = manifest.get("model")
    corpus_section = manifest.get("corpus")
    vectors_section = manifest.get("vectors")

    if not isinstance(model, Mapping):
        raise ValueError("Source manifest model section is invalid")

    if not isinstance(corpus_section, Mapping):
        raise ValueError("Source manifest corpus section is invalid")

    if not isinstance(vectors_section, Mapping):
        raise ValueError("Source manifest vectors section is invalid")

    model_name = _require_non_empty_string(
        model.get("model_name"),
        "model.model_name",
    )
    model_revision = _require_non_empty_string(
        model.get("revision"),
        "model.revision",
    )

    source_count = _require_integer(
        corpus_section.get("chunk_count"),
        "corpus.chunk_count",
    )

    if source_count != len(corpus.chunk_ids):
        raise ValueError(
            "Source manifest chunk count does not match the loaded corpus"
        )

    source_ids_hash = _require_non_empty_string(
        corpus_section.get("chunk_id_sequence_sha256"),
        "corpus.chunk_id_sequence_sha256",
    )
    validate_sha256(
        source_ids_hash,
        "corpus.chunk_id_sequence_sha256",
    )

    computed_ids_hash = sha256_chunk_ids(list(corpus.chunk_ids))

    if computed_ids_hash != source_ids_hash:
        raise ValueError(
            "Corpus chunk IDs do not match the source manifest hash"
        )

    source_vector_hash = _require_non_empty_string(
        vectors_section.get("sha256"),
        "vectors.sha256",
    )
    validate_sha256(
        source_vector_hash,
        "vectors.sha256",
    )

    source_chunk_ids = manifest.get("chunk_ids")

    if not isinstance(source_chunk_ids, list):
        raise ValueError("Source manifest chunk_ids must be a list")

    if source_chunk_ids != list(corpus.chunk_ids):
        raise ValueError(
            "Corpus chunk ID order does not match the source manifest"
        )

    return {
        "model_name": model_name,
        "model_revision": model_revision,
        "chunk_id_sequence_sha256": source_ids_hash,
        "vector_sha256": source_vector_hash,
    }


def _build_persistence_manifest(
    corpus: LoadedCorpus,
    index_bytes: bytes,
    sidecar_bytes: bytes,
) -> dict[str, Any]:
    """Build the deterministic FAISS persistence manifest."""

    source = _validate_source_manifest(corpus)

    return {
        "format_version": FAISS_FORMAT_VERSION,
        "scope": corpus.scope,
        "index_type": "IndexFlatIP",
        "metric": "inner_product",
        "dimension": EMBEDDING_DIMENSION,
        "vector_count": len(corpus.chunk_ids),
        "faiss_version": str(faiss.__version__),
        "model_name": source["model_name"],
        "model_revision": source["model_revision"],
        "chunk_id_sequence_sha256": (
            source["chunk_id_sequence_sha256"]
        ),
        "chunk_metadata_sha256": _metadata_sha256(corpus),
        "vector_sha256": source["vector_sha256"],
        "index_sha256": _sha256_bytes(index_bytes),
        "sidecar_sha256": _sha256_bytes(sidecar_bytes),
    }


def _validate_manifest(
    manifest: Any,
    corpus: LoadedCorpus,
    index_bytes: bytes,
    sidecar_bytes: bytes,
) -> None:
    """Validate every persisted manifest field against source data."""

    _require_exact_keys(
        manifest,
        MANIFEST_KEYS,
        "FAISS index manifest",
    )

    source = _validate_source_manifest(corpus)

    expected = {
        "format_version": FAISS_FORMAT_VERSION,
        "scope": corpus.scope,
        "index_type": "IndexFlatIP",
        "metric": "inner_product",
        "dimension": EMBEDDING_DIMENSION,
        "vector_count": len(corpus.chunk_ids),
        "faiss_version": str(faiss.__version__),
        "model_name": source["model_name"],
        "model_revision": source["model_revision"],
        "chunk_id_sequence_sha256": (
            source["chunk_id_sequence_sha256"]
        ),
        "chunk_metadata_sha256": _metadata_sha256(corpus),
        "vector_sha256": source["vector_sha256"],
        "index_sha256": _sha256_bytes(index_bytes),
        "sidecar_sha256": _sha256_bytes(sidecar_bytes),
    }

    for field_name in (
        "format_version",
        "scope",
        "index_type",
        "metric",
        "faiss_version",
        "model_name",
        "model_revision",
    ):
        _require_non_empty_string(
            manifest[field_name],
            field_name,
        )

    _require_integer(manifest["dimension"], "dimension")
    _require_integer(manifest["vector_count"], "vector_count")

    for field_name in (
        "chunk_id_sequence_sha256",
        "chunk_metadata_sha256",
        "vector_sha256",
        "index_sha256",
        "sidecar_sha256",
    ):
        value = _require_non_empty_string(
            manifest[field_name],
            field_name,
        )
        validate_sha256(value, field_name)

    for field_name, expected_value in expected.items():
        if manifest[field_name] != expected_value:
            raise ValueError(
                f"FAISS index manifest field {field_name!r} "
                "does not match the source corpus or stored files"
            )


def _validate_reconstructed_vectors(
    index: faiss.Index,
    corpus: LoadedCorpus,
) -> None:
    """Require exact equality between FAISS and source vectors."""

    if not isinstance(index, faiss.IndexFlatIP):
        raise ValueError("Stored FAISS index must be IndexFlatIP")

    if index.metric_type != faiss.METRIC_INNER_PRODUCT:
        raise ValueError(
            "Stored FAISS index must use inner-product metric"
        )

    if index.d != EMBEDDING_DIMENSION:
        raise ValueError(
            f"Stored FAISS index must have {EMBEDDING_DIMENSION} dimensions"
        )

    if index.ntotal != len(corpus.chunk_ids):
        raise ValueError(
            "Stored FAISS index vector count does not match corpus"
        )

    reconstructed = index.reconstruct_n(
        0,
        int(index.ntotal),
    )

    if not np.array_equal(reconstructed, corpus.vectors):
        raise ValueError(
            "Stored FAISS vectors do not exactly match corpus vectors"
        )


def _deserialize_index(index_bytes: bytes) -> faiss.Index:
    """Deserialize an index from the exact bytes that were hashed."""

    try:
        serialized = np.frombuffer(
            index_bytes,
            dtype=np.uint8,
        )
        return faiss.deserialize_index(serialized)
    except Exception as exc:
        raise ValueError(
            "Stored FAISS index bytes cannot be deserialized"
        ) from exc


def build_faiss_index(
    corpus: LoadedCorpus,
) -> LoadedFaissIndex:
    """Build an exact inner-product FAISS index from a loaded corpus."""

    if not isinstance(corpus, LoadedCorpus):
        raise ValueError("corpus must be a LoadedCorpus instance")

    vectors = corpus.vectors

    if not isinstance(vectors, np.ndarray):
        raise ValueError("corpus vectors must be a NumPy array")

    if vectors.ndim != 2:
        raise ValueError("corpus vectors must be a 2-D array")

    if vectors.dtype != np.dtype(np.float32):
        raise ValueError("corpus vectors must have dtype float32")

    if vectors.shape[1] != EMBEDDING_DIMENSION:
        raise ValueError(
            f"corpus vectors must have {EMBEDDING_DIMENSION} dimensions"
        )

    if not np.isfinite(vectors).all():
        raise ValueError("corpus vectors must contain only finite values")

    if vectors.shape[0] == 0:
        raise ValueError("corpus must contain at least one vector")

    if vectors.shape[0] != len(corpus.chunk_ids):
        raise ValueError(
            "corpus vector count must match the number of chunk IDs"
        )

    if len(set(corpus.chunk_ids)) != len(corpus.chunk_ids):
        raise ValueError("corpus chunk IDs must be unique")

    vector_norms = np.linalg.norm(
        vectors.astype(np.float64),
        axis=1,
    )

    if np.any(np.abs(vector_norms - 1.0) > NORM_ATOL):
        raise ValueError(
            "corpus vectors must be L2-normalized "
            f"within tolerance {NORM_ATOL}"
        )

    index = faiss.IndexFlatIP(EMBEDDING_DIMENSION)

    index_vectors = np.ascontiguousarray(
        vectors,
        dtype=np.float32,
    )

    index.add(index_vectors)

    return LoadedFaissIndex(
        index=index,
        corpus=corpus,
    )


def search_faiss(
    loaded: LoadedFaissIndex,
    query_embedding: np.ndarray,
    k: int = 5,
) -> list[SearchResult]:
    """Search all indexed vectors and return deterministic top-K results."""

    if not isinstance(loaded, LoadedFaissIndex):
        raise ValueError("loaded must be a LoadedFaissIndex instance")

    corpus = loaded.corpus

    query_vector = validate_query_and_k(
        corpus=corpus,
        query_embedding=query_embedding,
        k=k,
    )

    index = loaded.index
    ntotal = int(index.ntotal)

    if ntotal != len(corpus.chunk_ids):
        raise ValueError(
            "FAISS index vector count does not match corpus chunk IDs"
        )

    if ntotal <= 0:
        raise ValueError("FAISS index must contain at least one vector")

    if index.d != EMBEDDING_DIMENSION:
        raise ValueError(
            f"FAISS index must have {EMBEDDING_DIMENSION} dimensions"
        )

    faiss_scores, positions = index.search(
        np.ascontiguousarray(
            query_vector.astype(np.float32)
        ),
        ntotal,
    )

    returned_positions = positions[0]

    if np.any(returned_positions < 0) or np.any(
        returned_positions >= ntotal
    ):
        raise ValueError("FAISS search returned an invalid position")

    if len(np.unique(returned_positions)) != ntotal:
        raise ValueError("FAISS search returned repeated positions")

    corpus_order_scores = np.empty(
        ntotal,
        dtype=np.float64,
    )

    corpus_order_scores[returned_positions] = faiss_scores[0]

    return order_results(
        corpus=corpus,
        scores=corpus_order_scores,
        k=k,
    )


def _check_target_is_ignored(target: Path) -> None:
    """Require repository-local output targets to be git-ignored."""

    try:
        relative_path = target.resolve().relative_to(
            PROJECT_ROOT.resolve()
        )
    except ValueError:
        return

    result = subprocess.run(
        [
            "git",
            "check-ignore",
            "-q",
            relative_path.as_posix(),
        ],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
    )

    if result.returncode != 0:
        raise ValueError(
            "FAISS output target inside the repository must be git-ignored"
        )


def _index_bytes(index: faiss.Index) -> bytes:
    """Serialize a FAISS index and return its exact byte representation."""

    try:
        return faiss.serialize_index(index).tobytes()
    except Exception as exc:
        raise ValueError("Unable to serialize FAISS index") from exc


def save_faiss_index(
    loaded: LoadedFaissIndex,
    directory: str | Path,
) -> dict[str, Any]:
    """Save, reload-verify and publish a FAISS index transactionally."""

    if not isinstance(loaded, LoadedFaissIndex):
        raise ValueError("loaded must be a LoadedFaissIndex instance")

    target = Path(directory).resolve()

    if target.exists():
        raise FileExistsError(
            "FAISS output target already exists; refusing to overwrite"
        )

    _check_target_is_ignored(target)

    corpus = loaded.corpus
    _validate_source_manifest(corpus)

    target.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_directory = Path(
        tempfile.mkdtemp(
            prefix=f".{target.name}.tmp-",
            dir=target.parent,
        )
    )

    try:
        index_bytes = _index_bytes(loaded.index)

        sidecar_bytes = (
            json.dumps(
                list(corpus.chunk_ids),
                ensure_ascii=False,
                separators=(",", ":"),
            )
            + "\n"
        ).encode("utf-8")

        manifest = _build_persistence_manifest(
            corpus=corpus,
            index_bytes=index_bytes,
            sidecar_bytes=sidecar_bytes,
        )

        (temporary_directory / INDEX_FILENAME).write_bytes(
            index_bytes
        )
        (temporary_directory / CHUNK_IDS_FILENAME).write_bytes(
            sidecar_bytes
        )
        (temporary_directory / MANIFEST_FILENAME).write_bytes(
            (
                json.dumps(
                    manifest,
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                )
                + "\n"
            ).encode("utf-8")
        )

        # Reload from disk and verify before publishing the directory.
        verified = load_faiss_index(
            temporary_directory,
            corpus,
        )

        _validate_reconstructed_vectors(
            verified.index,
            corpus,
        )

        if target.exists():
            raise FileExistsError(
                "FAISS output target appeared during save; refusing to overwrite"
            )

        temporary_directory.rename(target)

        return {
            "scope": corpus.scope,
            "vector_count": len(corpus.chunk_ids),
            "dimension": EMBEDDING_DIMENSION,
            "index_sha256": manifest["index_sha256"],
            "sidecar_sha256": manifest["sidecar_sha256"],
            "chunk_id_sequence_sha256": (
                manifest["chunk_id_sequence_sha256"]
            ),
            "chunk_metadata_sha256": (
                manifest["chunk_metadata_sha256"]
            ),
            "vector_sha256": manifest["vector_sha256"],
        }

    except Exception:
        shutil.rmtree(
            temporary_directory,
            ignore_errors=True,
        )
        raise


def load_faiss_index(
    directory: str | Path,
    corpus: LoadedCorpus,
) -> LoadedFaissIndex:
    """Load and fully verify a persisted FAISS index."""

    if not isinstance(corpus, LoadedCorpus):
        raise ValueError("corpus must be a LoadedCorpus instance")

    directory = Path(directory)

    index_path = directory / INDEX_FILENAME
    sidecar_path = directory / CHUNK_IDS_FILENAME
    manifest_path = directory / MANIFEST_FILENAME

    try:
        index_bytes = index_path.read_bytes()
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Required FAISS file is missing: {INDEX_FILENAME}"
        )
    except OSError as exc:
        raise ValueError(
            f"Unable to read FAISS file: {INDEX_FILENAME}"
        ) from exc

    try:
        sidecar_bytes = sidecar_path.read_bytes()
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Required FAISS file is missing: {CHUNK_IDS_FILENAME}"
        )
    except OSError as exc:
        raise ValueError(
            f"Unable to read FAISS file: {CHUNK_IDS_FILENAME}"
        ) from exc

    try:
        manifest_bytes = manifest_path.read_bytes()
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Required FAISS file is missing: {MANIFEST_FILENAME}"
        )
    except OSError as exc:
        raise ValueError(
            f"Unable to read FAISS file: {MANIFEST_FILENAME}"
        ) from exc

    manifest = _read_json_bytes(
        manifest_bytes,
        "FAISS index manifest",
    )

    _validate_manifest(
        manifest=manifest,
        corpus=corpus,
        index_bytes=index_bytes,
        sidecar_bytes=sidecar_bytes,
    )

    chunk_ids = _read_json_bytes(
        sidecar_bytes,
        "FAISS chunk ID sidecar",
    )

    if not isinstance(chunk_ids, list):
        raise ValueError("FAISS chunk ID sidecar must contain a JSON list")

    if any(
        not isinstance(chunk_id, str) or not chunk_id
        for chunk_id in chunk_ids
    ):
        raise ValueError(
            "FAISS chunk ID sidecar contains an invalid ID"
        )

    if chunk_ids != list(corpus.chunk_ids):
        raise ValueError(
            "FAISS chunk ID sidecar order does not match corpus"
        )

    if sha256_chunk_ids(chunk_ids) != manifest[
        "chunk_id_sequence_sha256"
    ]:
        raise ValueError(
            "FAISS chunk ID sidecar hash does not match manifest"
        )

    index = _deserialize_index(index_bytes)

    _validate_reconstructed_vectors(
        index,
        corpus,
    )

    return LoadedFaissIndex(
        index=index,
        corpus=corpus,
    )


def main() -> None:
    """Build and save the requested full or public FAISS index."""

    parser = argparse.ArgumentParser(
        description="Build and persist an exact FAISS index."
    )
    parser.add_argument(
        "--scope",
        choices=("full", "public"),
        required=True,
    )

    args = parser.parse_args()

    corpus = load_corpus(args.scope)
    loaded = build_faiss_index(corpus)

    output_directory = (
        PROJECT_ROOT / "artifacts" / "faiss" / args.scope
    )

    summary = save_faiss_index(
        loaded,
        output_directory,
    )

    print(f"Scope: {summary['scope']}")
    print(f"Vector count: {summary['vector_count']}")
    print(f"Dimension: {summary['dimension']}")
    print(f"Index SHA-256: {summary['index_sha256']}")
    print(f"Sidecar SHA-256: {summary['sidecar_sha256']}")
    print(
        "Chunk ID sequence SHA-256: "
        f"{summary['chunk_id_sequence_sha256']}"
    )
    print(
        "Chunk metadata SHA-256: "
        f"{summary['chunk_metadata_sha256']}"
    )
    print(f"Vector SHA-256: {summary['vector_sha256']}")


if __name__ == "__main__":
    main()
